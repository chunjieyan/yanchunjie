"""Pack ultra-lightweight (~200 KB) Extended Suite I (Part B) incremental update for existing AutoDL instance.

Extracts directly over /root/autodl-tmp/neurocomp_rev2/ (preserving existing data_frozen/,
data_onlineretail/, legacy_sasrec_pts/, and ALL 151 completed Ext-1 checkpoints in
/root/autodl-tmp/neurocomp_rev2_runs/), adding:
  - Optimized src/ (TF32, GPU-resident fast validation, O(BLD) canonical fast paths,
    ReaRec [2B] batched PRL forward, R6 whole-bucket truncation, GPU-vectorized R3 profiler)
  - src/run_ext2_suite.py (3-wave Plan-1 ALL-IN orchestrator, ~9.5-11h on 1x RTX 4090)
  - src/eval_ext2_diagnostics.py (5 new Extended Suite I-B CSVs + refreshed Ext-1 CSVs)
  - run_rev3_autodl.sh (auto-installs scipy, runs 5-step pipeline, packs rev3_results_download.tar.gz,
    optional AUTO_SHUTDOWN=1 safe power-off!)
"""

from __future__ import annotations

import argparse
import io
from pathlib import Path
import tarfile
import time
from typing import List, Tuple

RUN_EXT2_SH = """#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

export PYTHONPATH="$SCRIPT_DIR"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

# Ensure scipy is installed BEFORE training starts (prevents post-training crash!)
python3 -c "import scipy" 2>/dev/null || pip install -q scipy

# 1. Auto-detect DATA_ROOT
if [[ -z "${DATA_ROOT:-}" ]]; then
  if [[ -f "/root/autodl-tmp/time_uncertainty_rec/processed/diagnostic_a/MovieLens-1M/file_order.csv" ]]; then
    DATA_ROOT="/root/autodl-tmp/time_uncertainty_rec"
  elif [[ -f "$SCRIPT_DIR/data_frozen/processed/diagnostic_a/MovieLens-1M/file_order.csv" ]]; then
    DATA_ROOT="$SCRIPT_DIR/data_frozen"
  else
    echo "[ERROR] Frozen datasets not found. Set DATA_ROOT." >&2
    exit 1
  fi
fi

# 2. Reuse ALL 151 existing Ext-1 checkpoints in /root/autodl-tmp/neurocomp_rev2_runs!
RUNS_ROOT="${RUNS_ROOT:-/root/autodl-tmp/neurocomp_rev2_runs}"
if [[ -z "${EXTRA_RUNS_ROOTS:-}" ]]; then
  FOUND_EXTRA=()
  for cand in /root/autodl-tmp/neurocomp_rev*/runs /root/autodl-tmp/neurocomp_*/runs /root/autodl-tmp/runs; do
    if [[ -d "$cand" && "$cand" != "$RUNS_ROOT" ]]; then
      FOUND_EXTRA+=("$cand")
    fi
  done
  if (( ${#FOUND_EXTRA[@]} > 0 )); then
    EXTRA_RUNS_ROOTS="$(IFS=,; echo "${FOUND_EXTRA[*]}")"
  else
    EXTRA_RUNS_ROOTS=""
  fi
fi

HEAVY_WORKERS="${HEAVY_WORKERS:-6}"
LIGHT_WORKERS="${LIGHT_WORKERS:-8}"
L200_WORKERS="${L200_WORKERS:-4}"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-0}"

mkdir -p "$RUNS_ROOT"
LOG_FILE="$RUNS_ROOT/rev3_master.log"

echo "========================================================================" | tee -a "$LOG_FILE"
echo "[Extended Suite I (Part B) Launch] $(date -u '+%Y-%m-%d %H:%M:%S UTC')" | tee -a "$LOG_FILE"
echo "  SCRIPT_DIR       = $SCRIPT_DIR" | tee -a "$LOG_FILE"
echo "  DATA_ROOT        = $DATA_ROOT" | tee -a "$LOG_FILE"
echo "  RUNS_ROOT        = $RUNS_ROOT" | tee -a "$LOG_FILE"
echo "  EXTRA_RUNS_ROOTS = ${EXTRA_RUNS_ROOTS:-<none>}" | tee -a "$LOG_FILE"
echo "  WORKERS          = heavy:$HEAVY_WORKERS | light:$LIGHT_WORKERS | l200:$L200_WORKERS" | tee -a "$LOG_FILE"
echo "  AUTO_SHUTDOWN    = $AUTO_SHUTDOWN" | tee -a "$LOG_FILE"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null | tee -a "$LOG_FILE" || true
echo "========================================================================" | tee -a "$LOG_FILE"

echo "[Step 1/5] Pre-flight bit-exact invariance & dataset check..." | tee -a "$LOG_FILE"
python3 -u -m tests.test_invariance_extended_smoke \\
  --data-root "$DATA_ROOT" \\
  --project-root "$SCRIPT_DIR" \\
  --fast 2>&1 | tee -a "$LOG_FILE"

echo "[Step 2/5] Running Extended Suite I (Part B) incremental training (3 waves, auto-reusing Ext-1)..." | tee -a "$LOG_FILE"
python3 -u -m src.run_ext2_suite \\
  --heavy-workers "$HEAVY_WORKERS" \\
  --light-workers "$LIGHT_WORKERS" \\
  --l200-workers "$L200_WORKERS" \\
  --data-root "$DATA_ROOT" \\
  --project-root "$SCRIPT_DIR" \\
  --runs-root "$RUNS_ROOT" \\
  --extra-runs-roots "$EXTRA_RUNS_ROOTS" 2>&1 | tee -a "$LOG_FILE"

echo "[Step 3/5] Refreshing Ext-1 diagnostic CSVs with all new 3-seed/5-seed/coarsening/Shuffle runs..." | tee -a "$LOG_FILE"
python3 -u -m src.eval_ext1_diagnostics \\
  --data-root "$DATA_ROOT" \\
  --project-root "$SCRIPT_DIR" \\
  --runs-root "$RUNS_ROOT" \\
  --extra-runs-roots "$EXTRA_RUNS_ROOTS" \\
  --skip-cost-bench 2>&1 | tee -a "$LOG_FILE"

echo "[Step 4/5] Running Extended Suite I (Part B) diagnostics: R1 28-pair, R3 5x Cost, R6 Basket+WBT, R7 Swap, R8 Grid..." | tee -a "$LOG_FILE"
python3 -u -m src.eval_ext2_diagnostics \\
  --data-root "$DATA_ROOT" \\
  --project-root "$SCRIPT_DIR" \\
  --runs-root "$RUNS_ROOT" \\
  --extra-runs-roots "$EXTRA_RUNS_ROOTS" 2>&1 | tee -a "$LOG_FILE"

echo "[Step 5/5] Packing lightweight Ext-2 results archive (rev2_results + rev3_results + metadata)..." | tee -a "$LOG_FILE"
OUT_TAR="$RUNS_ROOT/rev3_results_download.tar.gz"
python3 -u - "$RUNS_ROOT" "$OUT_TAR" <<'PYEOF'
import sys, tarfile
from pathlib import Path

runs_root = Path(sys.argv[1])
out_tar = Path(sys.argv[2])
keep_names = {"config.json", "metrics.json", "training_log.csv", "COMPLETED.json", "REUSED_POINTER.json", "rev2_master.log", "rev3_master.log"}

count = 0
with tarfile.open(out_tar, "w:gz") as tf:
    for sub in ("rev2_results", "rev3_results"):
        res_dir = runs_root / sub
        if res_dir.is_dir():
            for p in sorted(res_dir.rglob("*")):
                if p.is_file():
                    tf.add(p, arcname=str(p.relative_to(runs_root)).replace("\\\\", "/"))
                    count += 1
    for p in sorted(runs_root.rglob("*")):
        if not p.is_file():
            continue
        if p.name in keep_names and "rev2_results" not in p.parts and "rev3_results" not in p.parts:
            tf.add(p, arcname=str(p.relative_to(runs_root)).replace("\\\\", "/"))
            count += 1
print(f"[Pack] Wrote {out_tar} ({count} files, {out_tar.stat().st_size / (1024*1024):.2f} MB)", flush=True)
PYEOF

date -u '+%Y-%m-%dT%H:%M:%SZ' > "$RUNS_ROOT/EXT2_ALL_DONE.txt"
sync
echo "========================================================================" | tee -a "$LOG_FILE"
echo "[Extended Suite I-B Ext-2 COMPLETE] Download results archive from: $OUT_TAR" | tee -a "$LOG_FILE"
echo "========================================================================" | tee -a "$LOG_FILE"

if [[ "$AUTO_SHUTDOWN" == "1" ]]; then
  echo "[AutoShutdown] All 5 steps succeeded! Sleeping 15s for disk flush then shutting down..." | tee -a "$LOG_FILE"
  sleep 15
  /usr/bin/shutdown -h now
fi
"""


def _add_bytes(tf: tarfile.TarFile, arcname: str, data: bytes, mode: int = 0o644) -> None:
    ti = tarfile.TarInfo(name=arcname)
    ti.size = len(data)
    ti.mtime = int(time.time())
    ti.mode = mode
    tf.addfile(ti, io.BytesIO(data))


def _collect_rev3_overlay(project_root: Path) -> List[Tuple[Path, str]]:
    items: List[Tuple[Path, str]] = []
    skip_src = {"run_stage5_suite.py", "pack_stage5_autodl.py", "pack_for_autodl.py"}
    for p in sorted((project_root / "src").glob("*.py")):
        if p.name in skip_src:
            continue
        items.append((p, f"src/{p.name}"))
    tp = project_root / "tests" / "test_invariance_extended_smoke.py"
    if tp.is_file():
        items.append((tp, "tests/test_invariance_extended_smoke.py"))
    ledger_p = project_root / "results_neurocomputing_264" / "suite_ledger.csv"
    if ledger_p.is_file():
        items.append((ledger_p, "results_neurocomputing_264/suite_ledger.csv"))
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()

    files = _collect_rev3_overlay(args.project_root)
    out_path = args.project_root / "neurocomp_rev3_overlay.tar.gz"
    prefix = "neurocomp_rev2"  # Extracts cleanly RIGHT ON TOP OF existing /root/autodl-tmp/neurocomp_rev2/!
    count = 0
    with tarfile.open(out_path, "w:gz", compresslevel=6) as tf:
        for src, rel in files:
            tf.add(src, arcname=f"{prefix}/{rel}")
            count += 1
        sh_bytes = RUN_EXT2_SH.replace("\r\n", "\n").encode("utf-8")
        _add_bytes(tf, f"{prefix}/run_rev3_autodl.sh", sh_bytes, mode=0o755)
        count += 1
    print(f"[Pack-Ext2] Built {out_path} ({count} entries, {out_path.stat().st_size / 1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
