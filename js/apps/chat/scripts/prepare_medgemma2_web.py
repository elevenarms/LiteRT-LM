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
"""Downloads MedGemma 2 E4B and repacks a <4.00 GiB web-ready .litertlm bundle.

Why this script is needed for browser WebGPU (`wasm32`):
1. `litert-community/medgemma-2-e4b-it-litert-lm` requires accepting Google's
   Health AI Developer Foundations (HAI-DEF) terms on Hugging Face.
2. The full `medgemma-2-e4b-it.litertlm` bundle (~4.69 GB / 4.37 GiB) includes
   an unused ~1.1 GB audio encoder section that pushes the bundle past the
   4.00 GiB (`4,294,967,296` bytes) `wasm32` linear memory ceiling.
3. Browser WebGPU requires TFLite weights to be externalized (`TFLiteWeights`
   sections at the end of the `.litertlm` container, `weights_in_model_graph=False`).

This helper downloads `medgemma-2-e4b-it.litertlm` (or takes `--input`), strips
all audio encoder/adapter sections while preserving Text + Vision + Tokenizer +
LlmMetadata, externalizes TFLite weights for WebGPU streaming, and writes
`js/apps/chat/models/medgemma-2-e4b-it-web.litertlm` (~3.4 GB, <4.00 GiB).

Quickstart (macOS / Linux):
  python3 -m venv .venv-medgemma
  source .venv-medgemma/bin/activate
  pip install -U "litert-lm-builder>=0.20.1" huggingface_hub
  export HF_TOKEN=hf_...   # or run `hf auth login` after accepting HAI-DEF terms
  python3 js/apps/chat/scripts/prepare_medgemma2_web.py
"""

from __future__ import annotations

import argparse
import os
import pathlib
import shutil
import sys
import tempfile
from typing import Any


def _sanitize_sys_path_for_litert_builder() -> None:
  """Prevents repo-root `runtime/proto` C++ sources from shadowing the wheel."""
  cleaned: list[str] = []
  for entry in sys.path:
    candidate = pathlib.Path(entry or ".").resolve()
    proto_dir = candidate / "runtime" / "proto"
    if proto_dir.is_dir() and not (proto_dir / "llm_metadata_pb2.py").is_file():
      continue
    cleaned.append(entry)
  sys.path[:] = cleaned


_sanitize_sys_path_for_litert_builder()

try:
  import tomllib  # Python 3.11+
except ModuleNotFoundError:  # pragma: no cover
  try:
    import tomli as tomllib  # type: ignore
  except ModuleNotFoundError as exc:  # pragma: no cover
    raise SystemExit(
        "Missing TOML parser. Use Python 3.11+ or run: pip install tomli"
    ) from exc


DEFAULT_HF_REPO = "litert-community/medgemma-2-e4b-it-litert-lm"
DEFAULT_HF_FILENAME = "medgemma-2-e4b-it.litertlm"
WASM32_MAX_BYTES = 4 * 1024 * 1024 * 1024  # 4.00 GiB (4,294,967,296 bytes)

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
CHAT_APP_DIR = SCRIPT_DIR.parent
DEFAULT_OUTPUT_PATH = (
    CHAT_APP_DIR / "models" / "medgemma-2-e4b-it-web.litertlm"
)


def _format_toml_scalar(value: Any) -> str:
  if isinstance(value, bool):
    return "true" if value else "false"
  if isinstance(value, (int, float)):
    return str(value)
  escaped = (
      str(value)
      .replace("\\", "\\\\")
      .replace('"', '\\"')
      .replace("\n", "\\n")
      .replace("\r", "\\r")
      .replace("\t", "\\t")
  )
  return f'"{escaped}"'


def _write_filtered_model_toml(
    toml_path: pathlib.Path,
    system_entries: list[dict[str, Any]],
    sections: list[dict[str, Any]],
) -> None:
  """Writes `model.toml` compatible with `LitertLmFileBuilder.from_toml_file`."""
  lines: list[str] = []
  if system_entries:
    lines.append("[system_metadata]")
    lines.append("entries = [")
    for entry in system_entries:
      lines.append(
          f'  {{ key = {_format_toml_scalar(entry["key"])},'
          f' value_type = {_format_toml_scalar(entry["value_type"])},'
          f' value = {_format_toml_scalar(entry["value"])} }},'
      )
    lines.append("]")
    lines.append("")

  for section in sections:
    lines.append("[[section]]")
    for key, value in section.items():
      if key == "additional_metadata":
        if value:
          lines.append("additional_metadata = [")
          for item in value:
            lines.append(
                f'  {{ key = {_format_toml_scalar(item["key"])},'
                f' value_type = {_format_toml_scalar(item["value_type"])},'
                f' value = {_format_toml_scalar(item["value"])} }},'
            )
          lines.append("]")
      else:
        lines.append(f"{key} = {_format_toml_scalar(value)}")
    lines.append("")

  toml_path.write_text("\n".join(lines), encoding="utf-8")


def _should_strip_section(
    section: dict[str, Any],
    *,
    keep_audio: bool = False,
    keep_vision: bool = False,
    keep_drafter: bool = False,
) -> bool:
  section_type = str(section.get("section_type", ""))
  model_type = str(section.get("model_type", "")).lower()
  if section_type not in ("TFLiteModel", "TFLiteWeights"):
    return False
  if not keep_audio and "audio" in model_type:
    return True
  if not keep_vision and "vision" in model_type:
    return True
  if not keep_drafter and ("mtp" in model_type or "drafter" in model_type):
    return True
  return False


def _floor_blockwise_int4_scales(tflite_path: pathlib.Path) -> int:
  """Optionally floors zero/subnormal float16 INT4 scales for CPU XNNPACK."""
  import mmap
  import numpy as np

  schema_mod = None
  for mod_name in (
      "ai_edge_litert.schema_py_generated",
      "tensorflow.lite.python.schema_py_generated",
  ):
    try:
      candidate = __import__(mod_name, fromlist=["*"])
      if hasattr(candidate, "BlockwiseQuantization"):
        schema_mod = candidate
        break
    except Exception:
      continue
  if schema_mod is None:
    raise RuntimeError(
        "Repairing INT4 scales requires `ai-edge-litert` (`pip install ai-edge-litert numpy`)."
    )

  floor = np.float16(6.58e-5)
  fixed = 0
  seen: set[int] = set()
  with tflite_path.open("r+b") as f:
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_WRITE)
    model = schema_mod.Model.GetRootAs(mm, 0)
    for sg_idx in range(model.SubgraphsLength()):
      sg = model.Subgraphs(sg_idx)
      for t_idx in range(sg.TensorsLength()):
        quant = sg.Tensors(t_idx).Quantization()
        if (
            quant is None
            or quant.DetailsType()
            != schema_mod.QuantizationDetails.BlockwiseQuantization
        ):
          continue
        bq = schema_mod.BlockwiseQuantization()
        bq.Init(quant.Details().Bytes, quant.Details().Pos)
        scale_tensor = sg.Tensors(bq.Scales())
        buf = model.Buffers(scale_tensor.Buffer())
        if (
            scale_tensor.Type() != schema_mod.TensorType.FLOAT16
            or buf.Offset() <= 1
            or buf.Offset() in seen
        ):
          continue
        seen.add(buf.Offset())
        scales = np.frombuffer(
            mm, dtype=np.float16, count=buf.Size() // 2, offset=buf.Offset()
        ).copy()
        bad = ~(np.isfinite(scales) & (scales >= np.float16(6.104e-5)))
        if bad.any():
          fixed += int(bad.sum())
          mm[buf.Offset() : buf.Offset() + buf.Size()] = (
              np.where(bad, floor, scales).astype(np.float16).tobytes()
          )
    mm.flush()
    del model
    mm.close()
  return fixed


def _import_litertlm_builder():
  try:
    from litert_lm_builder import litertlm_builder
    return litertlm_builder
  except ModuleNotFoundError as exc:
    raise SystemExit(
        "Missing `litert-lm-builder` package.\n"
        "Install the required Python packages first:\n"
        '  pip install -U "litert-lm-builder>=0.20.1" huggingface_hub'
    ) from exc


def _download_from_hf(
    repo_id: str,
    filename: str,
    revision: str | None,
    token: str | None,
    cache_dir: str | None,
) -> pathlib.Path:
  try:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError
  except ModuleNotFoundError as exc:
    raise SystemExit(
        "Missing `huggingface_hub` package.\n"
        "Install it with:\n"
        '  pip install -U "litert-lm-builder>=0.20.1" huggingface_hub'
    ) from exc

  print(f"[1/3] Resolving `{repo_id}/{filename}` from Hugging Face...")
  try:
    downloaded = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        revision=revision,
        token=token,
        cache_dir=cache_dir,
    )
    return pathlib.Path(downloaded)
  except GatedRepoError as exc:
    raise SystemExit(
        f"\nAccess denied for gated repository `{repo_id}`.\n"
        "To download MedGemma 2 E4B:\n"
        f"  1. Visit https://huggingface.co/{repo_id} and accept the HAI-DEF Terms of Use.\n"
        "  2. Authenticate via `hf auth login` or set `export HF_TOKEN=hf_...`.\n"
        "  3. Re-run this script."
    ) from exc
  except HfHubHTTPError as exc:
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status in (401, 403):
      raise SystemExit(
          f"\nAuthentication required (HTTP {status}) for `{repo_id}`.\n"
          f"  1. Accept the HAI-DEF license at https://huggingface.co/{repo_id}\n"
          "  2. Run `hf auth login` or export `HF_TOKEN=hf_...`.\n"
          "  3. Re-run this script."
      ) from exc
    raise


def repack_for_web(
    input_path: pathlib.Path,
    output_path: pathlib.Path,
    *,
    work_root: pathlib.Path | None = None,
    keep_audio: bool = False,
    keep_vision: bool = False,
    keep_drafter: bool = False,
    repair_int4_scales: bool = False,
) -> tuple[list[str], int]:
  """Unpacks `input_path`, strips non-text sections, and repacks for WebGPU."""
  litertlm_builder = _import_litertlm_builder()

  if not input_path.is_file():
    raise FileNotFoundError(f"Input .litertlm file not found: {input_path}")

  output_path.parent.mkdir(parents=True, exist_ok=True)
  temp_parent = work_root or output_path.parent
  temp_parent.mkdir(parents=True, exist_ok=True)

  work_dir = pathlib.Path(
      tempfile.mkdtemp(prefix=".medgemma2_web_unpack_", dir=str(temp_parent))
  )
  tmp_output = output_path.with_name(f".{output_path.name}.tmp.{os.getpid()}")

  try:
    print(f"[2/3] Unpacking `{input_path.name}` ({input_path.stat().st_size / 1e9:.2f} GB)...")
    toml_file = pathlib.Path(
        litertlm_builder.unpack(str(input_path), str(work_dir))
    )
    toml_data = tomllib.loads(toml_file.read_text(encoding="utf-8"))

    system_entries = list(
        toml_data.get("system_metadata", {}).get("entries", [])
    )
    raw_sections: list[dict[str, Any]] = list(toml_data.get("section", []))

    kept_sections: list[dict[str, Any]] = []
    removed_descriptions: list[str] = []

    for section in raw_sections:
      if _should_strip_section(
          section,
          keep_audio=keep_audio,
          keep_vision=keep_vision,
          keep_drafter=keep_drafter,
      ):
        sec_type = section.get("section_type", "unknown")
        mod_type = section.get("model_type", "unknown")
        data_rel = section.get("data_path", "")
        removed_bytes = 0
        if data_rel:
          data_file = (toml_file.parent / data_rel).resolve()
          if data_file.is_file() and work_dir in data_file.parents:
            removed_bytes = data_file.stat().st_size
            data_file.unlink()
        removed_descriptions.append(
            f"{sec_type}:{mod_type} ({removed_bytes / 1e6:.1f} MB)"
        )
      else:
        kept_sections.append(section)

    if removed_descriptions:
      print(
          "      Stripped unused modality/drafter sections: "
          + ", ".join(removed_descriptions)
      )
    else:
      print("      No sections stripped (keeping all existing sections).")

    if repair_int4_scales:
      repaired_count = 0
      for tflite_file in sorted(work_dir.glob("*.tflite")):
        repaired_count += _floor_blockwise_int4_scales(tflite_file)
      print(f"      Floored {repaired_count} zero/subnormal float16 INT4 scales.")

    _write_filtered_model_toml(toml_file, system_entries, kept_sections)

    print(
        "[3/3] Packing web-ready `.litertlm` with externalized & deduplicated "
        "TFLiteWeights (`weights_in_model_graph=False, dedupe_shared_weights=True`)..."
    )
    litertlm_builder.pack(
        str(toml_file),
        str(tmp_output),
        weights_in_model_graph=False,
        dedupe_shared_weights=True,
    )

    final_bytes = tmp_output.stat().st_size
    tmp_output.replace(output_path)
    return removed_descriptions, final_bytes
  finally:
    shutil.rmtree(work_dir, ignore_errors=True)
    if tmp_output.exists():
      try:
        tmp_output.unlink()
      except OSError:
        pass


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
  parser = argparse.ArgumentParser(
      description=(
          "Download MedGemma 2 E4B and build a <4.00 GiB text-focused web-ready "
          ".litertlm bundle for the LiteRT-LM Biosafety Docs Web Demo."
      )
  )
  parser.add_argument(
      "--input",
      type=pathlib.Path,
      default=None,
      help=(
          "Optional path to an already-downloaded local medgemma-2-e4b-it.litertlm "
          "file (skips Hugging Face download)."
      ),
  )
  parser.add_argument(
      "--repo",
      default=DEFAULT_HF_REPO,
      help=f"Hugging Face repository ID (default: {DEFAULT_HF_REPO}).",
  )
  parser.add_argument(
      "--filename",
      default=DEFAULT_HF_FILENAME,
      help=f"Model filename in the Hugging Face repo (default: {DEFAULT_HF_FILENAME}).",
  )
  parser.add_argument(
      "--revision",
      default=None,
      help="Optional Hugging Face branch, tag, or commit SHA.",
  )
  parser.add_argument(
      "--token",
      default=os.environ.get("HF_TOKEN") or None,
      help="Hugging Face access token (defaults to $HF_TOKEN or `hf auth login` cache).",
  )
  parser.add_argument(
      "--cache-dir",
      default=None,
      help="Optional Hugging Face download cache directory.",
  )
  parser.add_argument(
      "--output",
      type=pathlib.Path,
      default=DEFAULT_OUTPUT_PATH,
      help=f"Output web-ready .litertlm path (default: {DEFAULT_OUTPUT_PATH}).",
  )
  parser.add_argument(
      "--work-dir",
      type=pathlib.Path,
      default=None,
      help="Optional scratch directory for temporary unpack artifacts.",
  )
  parser.add_argument(
      "--keep-audio",
      action="store_true",
      help="Keep audio encoder/adapter sections.",
  )
  parser.add_argument(
      "--keep-vision",
      action="store_true",
      help="Keep vision encoder/adapter sections (costs ~450-600 MB extra wasm32 RAM).",
  )
  parser.add_argument(
      "--keep-drafter",
      action="store_true",
      help="Keep MTP speculative decoding drafter section.",
  )
  parser.add_argument(
      "--repair-int4-scales",
      action="store_true",
      help="Floor zero/subnormal float16 blockwise INT4 scales for CPU XNNPACK.",
  )
  parser.add_argument(
      "--force",
      action="store_true",
      help="Rebuild even if the output file already exists and is <4.00 GiB.",
  )
  return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
  args = parse_args(argv)
  output_path: pathlib.Path = args.output.expanduser().resolve()

  if (
      output_path.is_file()
      and not args.force
      and 0 < output_path.stat().st_size < WASM32_MAX_BYTES
  ):
    existing_bytes = output_path.stat().st_size
    print(
        f"Web-ready bundle already exists at `{output_path}` "
        f"({existing_bytes / 1e9:.2f} GB / {existing_bytes / (1024 ** 3):.2f} GiB). "
        "Pass --force to rebuild (e.g. to strip vision + drafter sections too)."
    )
    return 0

  if args.input is not None:
    input_path = args.input.expanduser().resolve()
  else:
    input_path = _download_from_hf(
        repo_id=args.repo,
        filename=args.filename,
        revision=args.revision,
        token=args.token,
        cache_dir=args.cache_dir,
    )

  _, final_bytes = repack_for_web(
      input_path=input_path,
      output_path=output_path,
      work_root=args.work_dir.expanduser().resolve() if args.work_dir else None,
      keep_audio=args.keep_audio,
      keep_vision=args.keep_vision,
      keep_drafter=args.keep_drafter,
      repair_int4_scales=args.repair_int4_scales,
  )

  gib = final_bytes / (1024 ** 3)
  gb = final_bytes / 1e9
  print(f"\nSaved: {output_path}")
  print(f"Size : {gb:.2f} GB ({gib:.2f} GiB / {final_bytes:,} bytes)")

  if final_bytes >= WASM32_MAX_BYTES:
    print(
        f"\nWARNING: Output bundle ({gib:.2f} GiB) still exceeds the 4.00 GiB "
        "wasm32 browser memory ceiling and may fail to load in Chrome.",
        file=sys.stderr,
    )
    return 2

  print(
      "\nReady for Chrome WebGPU (< 4.00 GiB wasm32 limit)!\n"
      "To use in the Biosafety Docs Web Demo:\n"
      "  1. Start the demo: npm --prefix js --workspace=litertlm_web_demo run dev -- --open \"/?mode=biosafety\"\n"
      "  2. Expand 'Disclaimer' in the Biosafety banner and click 'Select MedGemma 2 E4B'\n"
      "     (automatically detects `./models/medgemma-2-e4b-it-web.litertlm`), or click 'Upload .litertlm'."
  )
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
