#!/usr/bin/env python3
# Copyright 2026 The ODML Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""64-bit native LiteRT-LM local sidecar for MedGemma 2 E4B (macOS / Linux).

Runs `medgemma-2-e4b-it.litertlm` (4.69 GB) in 64-bit native address space via
`litert-lm-api` (`litert_lm.Engine`), completely bypassing Chrome's 4.00 GiB
`wasm32` linear memory ceiling while streaming live tokens and benchmark metrics
into the LiteRT-LM Biosafety Docs Web Demo UI (`/api/native-litert`).

Quickstart (one command via launcher):
  bash js/apps/chat/scripts/run_mac_demo.sh --native-medgemma2
"""

from __future__ import annotations

import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import pathlib
import sys
import tempfile
import threading
import time
from typing import Any


SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
CHAT_APP_DIR = SCRIPT_DIR.parent
DEFAULT_HF_REPO = "litert-community/medgemma-2-e4b-it-litert-lm"
DEFAULT_HF_FILENAME = "medgemma-2-e4b-it.litertlm"
LOCAL_WEB_BUNDLE = CHAT_APP_DIR / "models" / "medgemma-2-e4b-it-web.litertlm"


def _import_litert_lm():
  try:
    import litert_lm  # type: ignore
    return litert_lm
  except ModuleNotFoundError as exc:
    raise SystemExit(
        "Missing `litert-lm-api` package.\n"
        "Install it in a Python 3.11/3.12 virtualenv:\n"
        '  pip install -U "litert-lm-api>=0.20.1" huggingface_hub'
    ) from exc


def _resolve_model_path(
    explicit_model: pathlib.Path | None,
    repo_id: str,
    filename: str,
    token: str | None,
) -> pathlib.Path:
  if explicit_model is not None:
    p = explicit_model.expanduser().resolve()
    if not p.is_file():
      raise FileNotFoundError(f"Model file not found: {p}")
    return p

  try:
    from huggingface_hub import hf_hub_download
  except ModuleNotFoundError as exc:
    if LOCAL_WEB_BUNDLE.is_file():
      return LOCAL_WEB_BUNDLE
    raise SystemExit(
        "Missing `huggingface_hub`. Install with: "
        'pip install -U "litert-lm-api>=0.20.1" huggingface_hub'
    ) from exc

  # First try instant offline lookup from `~/.cache/huggingface/hub/` so an
  # already-downloaded 4.69 GB bundle loads immediately without network I/O.
  try:
    cached = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        token=token,
        local_files_only=True,
    )
    return pathlib.Path(cached)
  except Exception:
    pass

  if LOCAL_WEB_BUNDLE.is_file():
    return LOCAL_WEB_BUNDLE

  print(f"[Native LiteRT-LM] Downloading `{repo_id}/{filename}` from Hugging Face...")
  downloaded = hf_hub_download(
      repo_id=repo_id,
      filename=filename,
      token=token,
  )
  return pathlib.Path(downloaded)


def _backend_instance(litert_lm_mod: Any, name: str) -> Any:
  attr = getattr(litert_lm_mod.Backend, name.upper())
  return attr() if callable(attr) else attr


def _create_native_engine(
    litert_lm_mod: Any,
    model_path: pathlib.Path,
    preferred_backend: str,
    max_num_tokens: int,
) -> tuple[Any, str]:
  backends_to_try = (
      ["GPU", "CPU"] if preferred_backend == "auto" else [preferred_backend.upper()]
  )
  last_err: Exception | None = None
  for b_name in backends_to_try:
    try:
      print(
          f"[Native LiteRT-LM] Initializing 64-bit {b_name} engine for "
          f"`{model_path.name}` ({model_path.stat().st_size / 1e9:.2f} GB)..."
      )
      backend_obj = _backend_instance(litert_lm_mod, b_name)
      engine = litert_lm_mod.Engine(
          str(model_path),
          backend=backend_obj,
          max_num_tokens=max_num_tokens,
          enable_benchmark=True,
      )
      print(f"[Native LiteRT-LM] Ready on 64-bit {b_name} backend!")
      return engine, b_name.lower()
    except Exception as err:  # pylint: disable=broad-exception-caught
      print(f"[Native LiteRT-LM] {b_name} init failed ({err});", flush=True)
      last_err = err
  assert last_err is not None
  raise last_err


def _extract_chunk_dict(msg_obj: Any) -> dict[str, Any]:
  if isinstance(msg_obj, dict):
    return msg_obj
  for method_name in ("to_json", "to_dict"):
    fn = getattr(msg_obj, method_name, None)
    if callable(fn):
      res = fn()
      if isinstance(res, str):
        return json.loads(res)
      if isinstance(res, dict):
        return res
  raw_json = getattr(msg_obj, "_json", None)
  if isinstance(raw_json, dict):
    return raw_json
  content = getattr(msg_obj, "content", None) or getattr(msg_obj, "text", None)
  finish_reason = getattr(msg_obj, "finish_reason", None)
  out: dict[str, Any] = {"role": "assistant"}
  if content is not None:
    out["content"] = str(content)
  if finish_reason is not None:
    out["finish_reason"] = finish_reason
  return out


def _convert_incoming_message(
    litert_lm_mod: Any, msg: Any, tmp_files: list[str]
) -> Any:
  if isinstance(msg, str):
    return msg
  if not isinstance(msg, dict):
    return str(msg)
  content = msg.get("content", "")
  if isinstance(content, str):
    return content
  if not isinstance(content, list):
    return str(content)

  has_media = any(
      isinstance(p, dict) and p.get("type") != "text" for p in content
  )
  if not has_media:
    return "".join(
        str(p.get("text", "")) for p in content if isinstance(p, dict)
    )

  parts = []
  for part in content:
    if not isinstance(part, dict):
      continue
    ptype = part.get("type")
    if ptype == "text":
      parts.append(litert_lm_mod.Content.Text(str(part.get("text", ""))))
    elif ptype == "image" and isinstance(part.get("data_url"), str):
      raw_b64 = part["data_url"].split("base64,", 1)[-1]
      fd, tmp_p = tempfile.mkstemp(suffix=".png")
      with os.fdopen(fd, "wb") as f:
        f.write(base64.b64decode(raw_b64))
      tmp_files.append(tmp_p)
      parts.append(litert_lm_mod.Content.ImageFile(tmp_p))
  return litert_lm_mod.Contents.of(*parts)


class SidecarState:
  def __init__(
      self,
      litert_lm_mod: Any,
      engine: Any,
      model_path: pathlib.Path,
      backend_name: str,
  ):
    self.litert_lm = litert_lm_mod
    self.engine = engine
    self.model_path = model_path
    self.backend_name = backend_name
    self.lock = threading.Lock()
    self.active_conv: Any = None


def _make_handler(state: SidecarState):
  class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
      sys.stderr.write(f"[Native LiteRT-LM] {fmt % args}\n")

    def _send_json(self, code: int, payload: dict[str, Any]) -> None:
      raw = json.dumps(payload).encode("utf-8")
      self.send_response(code)
      self.send_header("Content-Type", "application/json; charset=utf-8")
      self.send_header("Content-Length", str(len(raw)))
      self.send_header("Cache-Control", "no-store")
      self.send_header("Access-Control-Allow-Origin", "*")
      self.end_headers()
      self.wfile.write(raw)

    def do_OPTIONS(self) -> None:
      self.send_response(204)
      self.send_header("Access-Control-Allow-Origin", "*")
      self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
      self.send_header("Access-Control-Allow-Headers", "Content-Type")
      self.end_headers()

    def do_GET(self) -> None:
      path = self.path.split("?", 1)[0].rstrip("/")
      if path.endswith("/health"):
        self._send_json(
            200,
            {
                "ok": True,
                "model_name": "MedGemma 2 E4B (64-bit Native)",
                "model_path": str(state.model_path),
                "backend": state.backend_name,
                "size_bytes": state.model_path.stat().st_size,
            },
        )
        return
      self._send_json(404, {"ok": False, "error": "Not found"})

    def do_POST(self) -> None:
      path = self.path.split("?", 1)[0].rstrip("/")
      length = int(self.headers.get("Content-Length", "0") or "0")
      raw_body = self.rfile.read(length) if length > 0 else b"{}"

      if path.endswith("/cancel"):
        conv = state.active_conv
        if conv is not None:
          try:
            conv.cancel_process()
          except Exception:
            pass
        self._send_json(200, {"ok": True})
        return

      if not path.endswith("/stream"):
        self._send_json(404, {"ok": False, "error": "Not found"})
        return

      try:
        req_data = json.loads(raw_body.decode("utf-8"))
      except Exception as exc:
        self._send_json(400, {"error": f"Invalid JSON: {exc}"})
        return

      self.send_response(200)
      self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
      self.send_header("Cache-Control", "no-store")
      self.send_header("Connection", "close")
      self.send_header("Access-Control-Allow-Origin", "*")
      self.end_headers()

      def write_event(obj: dict[str, Any]) -> bool:
        try:
          line = (json.dumps(obj) + "\n").encode("utf-8")
          self.wfile.write(line)
          self.wfile.flush()
          return True
        except (BrokenPipeError, ConnectionResetError):
          return False

      tmp_files: list[str] = []
      with state.lock:
        try:
          preface_messages: list[dict[str, Any]] = []
          sys_prompt = str(req_data.get("system_prompt") or "").strip()
          if sys_prompt:
            preface_messages.append({"role": "system", "content": sys_prompt})

          for hist_msg in req_data.get("history") or []:
            if isinstance(hist_msg, dict) and hist_msg.get("role") in (
                "user",
                "assistant",
            ):
              hist_content = hist_msg.get("content", "")
              if isinstance(hist_content, str) and hist_content:
                preface_messages.append(
                    {"role": hist_msg["role"], "content": hist_content}
                )

          max_out = int(req_data.get("max_output_tokens") or 2048)
          conv_kwargs: dict[str, Any] = {
              "max_output_tokens": max_out,
              "extra_context": {
                  "enable_thinking": bool(req_data.get("enable_thinking", False))
              },
          }
          if preface_messages:
            conv_kwargs["messages"] = preface_messages

          user_input = _convert_incoming_message(
              state.litert_lm, req_data.get("message", ""), tmp_files
          )

          t0 = time.perf_counter()
          first_token_t: float | None = None
          emitted_chunks = 0

          with state.engine.create_conversation(**conv_kwargs) as conv:
            state.active_conv = conv
            if hasattr(conv, "send_message_stream"):
              for chunk in conv.send_message_stream(user_input):
                if first_token_t is None:
                  first_token_t = time.perf_counter()
                chunk_dict = _extract_chunk_dict(chunk)
                if chunk_dict.get("finish_reason") is None:
                  emitted_chunks += 1
                if not write_event({"chunk": chunk_dict}):
                  conv.cancel_process()
                  break
            else:
              reply = conv.send_message(user_input)
              first_token_t = time.perf_counter()
              reply_dict = _extract_chunk_dict(reply)
              emitted_chunks = 1
              write_event({"chunk": reply_dict})
              write_event(
                  {"chunk": {"role": "assistant", "finish_reason": "stop"}}
              )

            t_end = time.perf_counter()
            bench_payload: dict[str, Any] = {}
            try:
              b = conv.get_benchmark_info()
              bench_payload = {
                  "lastPrefillTokenCount": int(
                      getattr(b, "last_prefill_token_count", 0) or 0
                  ),
                  "lastPrefillTokensPerSecond": float(
                      getattr(b, "last_prefill_tokens_per_second", 0.0) or 0.0
                  ),
                  "lastDecodeTokenCount": int(
                      getattr(b, "last_decode_token_count", emitted_chunks)
                      or emitted_chunks
                  ),
                  "lastDecodeTokensPerSecond": float(
                      getattr(b, "last_decode_tokens_per_second", 0.0) or 0.0
                  ),
                  "timeToFirstTokenInSecond": float(
                      getattr(b, "time_to_first_token_in_second", 0.0)
                      or ((first_token_t - t0) if first_token_t else 0.0)
                  ),
              }
            except Exception:
              decode_dt = max(1e-3, t_end - (first_token_t or t0))
              bench_payload = {
                  "lastDecodeTokenCount": emitted_chunks,
                  "lastDecodeTokensPerSecond": emitted_chunks / decode_dt,
              }
            write_event({"benchmark": bench_payload})
        except Exception as exc:  # pylint: disable=broad-exception-caught
          write_event({"error": str(exc)})
        finally:
          state.active_conv = None
          for p in tmp_files:
            try:
              os.remove(p)
            except OSError:
              pass

  return Handler


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
  parser = argparse.ArgumentParser(
      description=(
          "Run MedGemma 2 E4B in 64-bit native LiteRT-LM address space and "
          "serve streaming responses to the Biosafety Docs Web Demo."
      )
  )
  parser.add_argument(
      "--model",
      type=pathlib.Path,
      default=None,
      help="Optional path to a local .litertlm file (defaults to HF cache).",
  )
  parser.add_argument(
      "--repo",
      default=DEFAULT_HF_REPO,
      help=f"Hugging Face repo ID (default: {DEFAULT_HF_REPO}).",
  )
  parser.add_argument(
      "--filename",
      default=DEFAULT_HF_FILENAME,
      help=f"Hugging Face filename (default: {DEFAULT_HF_FILENAME}).",
  )
  parser.add_argument(
      "--token",
      default=os.environ.get("HF_TOKEN") or None,
      help="Hugging Face token (defaults to $HF_TOKEN or `hf auth login` cache).",
  )
  parser.add_argument(
      "--backend",
      choices=("auto", "gpu", "cpu"),
      default="auto",
      help="Execution backend: auto (GPU then CPU fallback), gpu, or cpu.",
  )
  parser.add_argument(
      "--max-num-tokens",
      type=int,
      default=4096,
      help="KV cache context window size (default: 4096).",
  )
  parser.add_argument(
      "--host",
      default="127.0.0.1",
      help="Bind host (default: 127.0.0.1).",
  )
  parser.add_argument(
      "--port",
      type=int,
      default=9381,
      help="Bind port (default: 9381).",
  )
  return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
  args = parse_args(argv)
  litert_lm_mod = _import_litert_lm()
  model_path = _resolve_model_path(
      args.model, args.repo, args.filename, args.token
  )
  engine, backend_name = _create_native_engine(
      litert_lm_mod, model_path, args.backend, args.max_num_tokens
  )
  state = SidecarState(litert_lm_mod, engine, model_path, backend_name)

  ThreadingHTTPServer.allow_reuse_address = True
  server = ThreadingHTTPServer((args.host, args.port), _make_handler(state))
  print(
      f"[Native LiteRT-LM] Listening on http://{args.host}:{args.port}/api/native-litert/health",
      flush=True,
  )
  try:
    server.serve_forever()
  except KeyboardInterrupt:
    print("\n[Native LiteRT-LM] Shutting down...")
  finally:
    server.server_close()
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
