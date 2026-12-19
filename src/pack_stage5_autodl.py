"""Pack Stage-5 Neurocomputing supplementary experiment bundles for AutoDL RTX 4090.

Produces TWO clean archives in the project root:
  1. neurocomp_stage5_code.tar.gz (~70 KB):
       Lightweight code + manifests + tests + prior Stage 1-4 ledger + launcher.
       Use on an EXISTING AutoDL instance that already has
       /root/autodl-tmp/time_uncertainty_rec (and optionally Stage 1-4 runs).
  2. neurocomp_stage5_full.tar.gz (~15-30 MB):
       100% self-contained archive including all 36 SHA256-verified frozen dataset
       CSVs under data_frozen/ so it runs immediately on ANY brand-new AutoDL RTX 4090
       instance with zero prior data or checkpoints.

All shell scripts are written with strict Unix LF newlines and executable (0755) mode.
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import tarfile
import time
from typing import Iterable, List, Tuple

from .protocol import sha256_file

RUN_STAGE5_SH = """#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

export PYTHONPATH="$SCRIPT_DIR"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

# 1. Auto-detect DATA_ROOT (prefer existing server time_uncertainty_rec, else packed data_frozen)
if [[ -z "${DATA_ROOT:-}" ]]; then
  if [[ -f "/root/autodl-tmp/time_uncertainty_rec/processed/diagnostic_a/MovieLens-1M/file_order.csv" ]]; then
    DATA_ROOT="/root/autodl-tmp/time_uncertainty_rec"
  elif [[ -f "$SCRIPT_DIR/data_frozen/processed/diagnostic_a/MovieLens-1M/file_order.csv" ]]; then
    DATA_ROOT="$SCRIPT_DIR/data_frozen"
  else
    echo "[ERROR] Could not locate frozen datasets. Set DATA_ROOT explicitly or use neurocomp_stage5_full.tar.gz." >&2
    exit 1
  fi
fi

# 2. Auto-detect any prior Stage 1-4 runs to reuse 5C_refs / absp_mean / tim4rec_lbsp checkpoints
if [[ -z "${EXTRA_RUNS_ROOTS:-}" ]]; then
  FOUND_EXTRA=()
  for cand in /root/autodl-tmp/neurocomp_rev*/runs /root/autodl-tmp/neurocomp_*/runs /root/autodl-tmp/runs; do
    if [[ -d "$cand" && "$cand" != "${RUNS_ROOT:-/root/autodl-tmp/neurocomp_stage5_runs}" ]]; then
      FOUND_EXTRA+=("$cand")
    fi
  done
  if (( ${#FOUND_EXTRA[@]} > 0 )); then
    EXTRA_RUNS_ROOTS="$(IFS=,; echo "${FOUND_EXTRA[*]}")"
  else
    EXTRA_RUNS_ROOTS=""
  fi
fi

RUNS_ROOT="${RUNS_ROOT:-/root/autodl-tmp/neurocomp_stage5_runs}"
WORKERS="${WORKERS:-6}"
BLOCKS="${BLOCKS:-all}"

mkdir -p "$RUNS_ROOT"
LOG_FILE="$RUNS_ROOT/stage5_master.log"

echo "========================================================================" | tee -a "$LOG_FILE"
echo "[Stage-5 Launch] $(date -u '+%Y-%m-%d %H:%M:%S UTC')" | tee -a "$LOG_FILE"
echo "  SCRIPT_DIR       = $SCRIPT_DIR" | tee -a "$LOG_FILE"
echo "  DATA_ROOT        = $DATA_ROOT" | tee -a "$LOG_FILE"
echo "  RUNS_ROOT        = $RUNS_ROOT" | tee -a "$LOG_FILE"
echo "  EXTRA_RUNS_ROOTS = ${EXTRA_RUNS_ROOTS:-<none>}" | tee -a "$LOG_FILE"
echo "  WORKERS          = $WORKERS | BLOCKS = $BLOCKS" | tee -a "$LOG_FILE"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null | tee -a "$LOG_FILE" || true
echo "========================================================================" | tee -a "$LOG_FILE"

echo "[Step 1/4] Running fast bit-exact invariance & dataset contract pre-flight check..." | tee -a "$LOG_FILE"
python3 -u -m tests.test_stage5_smoke \\
  --data-root "$DATA_ROOT" \\
  --project-root "$SCRIPT_DIR" \\
  --fast 2>&1 | tee -a "$LOG_FILE"

echo "[Step 2/4] Running Stage-5 multi-worker training suite (blocks=$BLOCKS, workers=$WORKERS)..." | tee -a "$LOG_FILE"
python3 -u -m src.run_stage5_suite \\
  --blocks "$BLOCKS" \\
  --workers "$WORKERS" \\
  --data-root "$DATA_ROOT" \\
  --project-root "$SCRIPT_DIR" \\
  --runs-root "$RUNS_ROOT" \\
  --extra-runs-roots "$EXTRA_RUNS_ROOTS" 2>&1 | tee -a "$LOG_FILE"

echo "[Step 3/4] Running Stage-5 post-hoc diagnostics, 3-seed contrasts & GPU cost profiling..." | tee -a "$LOG_FILE"
python3 -u -m src.eval_stage5_diagnostics \\
  --data-root "$DATA_ROOT" \\
  --project-root "$SCRIPT_DIR" \\
  --runs-root "$RUNS_ROOT" \\
  --extra-runs-roots "$EXTRA_RUNS_ROOTS" 2>&1 | tee -a "$LOG_FILE"

echo "[Step 4/4] Packing lightweight Stage-5 results archive (excluding heavy .pt / predictions_*.csv)..." | tee -a "$LOG_FILE"
OUT_TAR="$RUNS_ROOT/stage5_results_download.tar.gz"
python3 -u - "$RUNS_ROOT" "$OUT_TAR" <<'PYEOF'
import sys, tarfile
from pathlib import Path

runs_root = Path(sys.argv[1])
out_tar = Path(sys.argv[2])
keep_names = {"config.json", "metrics.json", "training_log.csv", "COMPLETED.json", "REUSED_POINTER.json", "stage5_master.log"}

count = 0
with tarfile.open(out_tar, "w:gz") as tf:
    res_dir = runs_root / "stage5_results"
    if res_dir.is_dir():
        for p in sorted(res_dir.rglob("*")):
            if p.is_file():
                tf.add(p, arcname=str(p.relative_to(runs_root)).replace("\\\\", "/"))
                count += 1
    for p in sorted(runs_root.rglob("*")):
        if not p.is_file():
            continue
        if p.name in keep_names and "stage5_results" not in p.parts:
            tf.add(p, arcname=str(p.relative_to(runs_root)).replace("\\\\", "/"))
            count += 1
print(f"[Pack] Wrote {out_tar} ({count} files, {out_tar.stat().st_size / (1024*1024):.2f} MB)", flush=True)
PYEOF

date -u '+%Y-%m-%dT%H:%M:%SZ' > "$RUNS_ROOT/STAGE5_ALL_DONE.txt"
echo "========================================================================" | tee -a "$LOG_FILE"
echo "[Stage-5 COMPLETE] Download results archive from: $OUT_TAR" | tee -a "$LOG_FILE"
echo "========================================================================" | tee -a "$LOG_FILE"
"""


def _add_bytes(tf: tarfile.TarFile, arcname: str, data: bytes, mode: int = 0o644) -> None:
    ti = tarfile.TarInfo(name=arcname)
    ti.size = len(data)
    ti.mtime = int(time.time())
    ti.mode = mode
    tf.addfile(ti, io.BytesIO(data))


def _collect_code_files(project_root: Path) -> List[Tuple[Path, str]]:
    items: List[Tuple[Path, str]] = []
    # All Python source files under src/
    for p in sorted((project_root / "src").glob("*.py")):
        items.append((p, f"src/{p.name}"))
    # Manifests (JSON contracts + legacy manifest + item_maps CSVs)
    for p in sorted((project_root / "manifests").rglob("*")):
        if p.is_file():
            rel = p.relative_to(project_root).as_posix()
            items.append((p, rel))
    # Stage-5 tests
    test_p = project_root / "tests" / "test_stage5_smoke.py"
    if test_p.is_file():
        items.append((test_p, "tests/test_stage5_smoke.py"))
    # Prior Stage 1-4 ledger for complete paired contrasts
    ledger_p = project_root / "results_neurocomputing_264" / "suite_ledger.csv"
    if ledger_p.is_file():
        items.append((ledger_p, "results_neurocomputing_264/suite_ledger.csv"))
    return items


def _collect_frozen_data_files(project_root: Path, data_root: Path) -> List[Tuple[Path, str]]:
    contracts = json.loads((project_root / "manifests" / "dataset_contracts.json").read_text(encoding="utf-8"))
    rel_paths: List[Tuple[str, str]] = []  # (rel_path, expected_sha256)
    seen = set()
    for ds_tag, spec in contracts["datasets"].items():
        shas = spec["sha256"]
        for key in ("event_source", "train", "val", "test"):
            rp = spec[key]
            if rp not in seen:
                seen.add(rp)
                rel_paths.append((rp, shas[key]))
        for ps, rp in spec["perm_files"].items():
            if rp not in seen:
                seen.add(rp)
                rel_paths.append((rp, shas[f"perm_seed{ps}"]))

    out: List[Tuple[Path, str]] = []
    for rp, want_sha in rel_paths:
        src = data_root / rp
        if not src.is_file():
            raise FileNotFoundError(f"Missing frozen data file: {src}")
        got_sha = sha256_file(src)
        if got_sha != want_sha:
            raise RuntimeError(f"SHA256 mismatch on {src}: {got_sha} != {want_sha}")
        out.append((src, f"data_frozen/{rp}"))
    return out


def build_tarball(
    out_path: Path,
    file_pairs: Iterable[Tuple[Path, str]],
    prefix: str = "neurocomp_stage5",
) -> Tuple[int, int]:
    count = 0
    with tarfile.open(out_path, "w:gz", compresslevel=6) as tf:
        for src, rel in file_pairs:
            tf.add(src, arcname=f"{prefix}/{rel}")
            count += 1
        # Add Unix-LF executable run_stage5_autodl.sh + tests/__init__.py
        sh_bytes = RUN_STAGE5_SH.replace("\r\n", "\n").encode("utf-8")
        _add_bytes(tf, f"{prefix}/run_stage5_autodl.sh", sh_bytes, mode=0o755)
        _add_bytes(tf, f"{prefix}/tests/__init__.py", b"", mode=0o644)
        count += 2
    return count, out_path.stat().st_size


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()

    code_files = _collect_code_files(args.project_root)
    print(f"[Pack] Collected {len(code_files)} code/manifest/test/ledger files.", flush=True)

    code_tar = args.project_root / "neurocomp_stage5_code.tar.gz"
    n_code, sz_code = build_tarball(code_tar, code_files)
    print(f"[Pack] Built {code_tar.name}: {n_code} entries, {sz_code / 1024:.1f} KB", flush=True)

    print("[Pack] Verifying SHA256 of all 36 frozen dataset CSVs...", flush=True)
    data_files = _collect_frozen_data_files(args.project_root, args.data_root)
    print(f"[Pack] Verified {len(data_files)}/36 frozen dataset CSVs (100% SHA256 match).", flush=True)

    full_tar = args.project_root / "neurocomp_stage5_full.tar.gz"
    n_full, sz_full = build_tarball(full_tar, code_files + data_files)
    print(f"[Pack] Built {full_tar.name}: {n_full} entries, {sz_full / (1024*1024):.2f} MB", flush=True)


if __name__ == "__main__":
    main()
