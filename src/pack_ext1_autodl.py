"""Pack Extended Suite I experiment bundles for AutoDL RTX 4090.

Produces TWO clean archives in D:\\谷歌\\t3\\拒稿修改\\:
  1. neurocomp_rev2_code.tar.gz (~5 MB):
       All code, manifests, tests, Stage 1-4 ledger, launcher, PLUS the 9 newly frozen
       UCI Online Retail CSVs under data_onlineretail/. Use on an EXISTING AutoDL instance
       that already has /root/autodl-tmp/time_uncertainty_rec (and optionally Stage 1-4 runs).
  2. neurocomp_rev2_full.tar.gz (~61 MB):
       100% self-contained archive including ALL 45 SHA-256 verified frozen CSVs across all
       5 datasets (ML-1M, Beauty, Sports, Toys, Online Retail) under data_frozen/. Works on
       ANY brand-new AutoDL RTX 4090 instance with zero prior uploads.

All shell scripts use strict Unix LF newlines and 0755 executable permissions.
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import tarfile
import time
from typing import Iterable, List, Tuple

from .protocol import _resolve_data_file, sha256_file

RUN_EXT1_SH = """#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

export PYTHONPATH="$SCRIPT_DIR"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

# 1. Auto-detect DATA_ROOT (prefer existing time_uncertainty_rec, else packed data_frozen)
if [[ -z "${DATA_ROOT:-}" ]]; then
  if [[ -f "/root/autodl-tmp/time_uncertainty_rec/processed/diagnostic_a/MovieLens-1M/file_order.csv" ]]; then
    DATA_ROOT="/root/autodl-tmp/time_uncertainty_rec"
  elif [[ -f "$SCRIPT_DIR/data_frozen/processed/diagnostic_a/MovieLens-1M/file_order.csv" ]]; then
    DATA_ROOT="$SCRIPT_DIR/data_frozen"
  else
    echo "[ERROR] Frozen datasets not found. Set DATA_ROOT or use neurocomp_rev2_full.tar.gz." >&2
    exit 1
  fi
fi

# 2. Auto-detect any prior Stage 1-4 runs to reuse matching checkpoints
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

WORKERS="${WORKERS:-8}"
L200_WORKERS="${L200_WORKERS:-4}"
BLOCKS="${BLOCKS:-all}"

mkdir -p "$RUNS_ROOT"
LOG_FILE="$RUNS_ROOT/rev2_master.log"

echo "========================================================================" | tee -a "$LOG_FILE"
echo "[Neurocomputing Ext-1 Launch] $(date -u '+%Y-%m-%d %H:%M:%S UTC')" | tee -a "$LOG_FILE"
echo "  SCRIPT_DIR       = $SCRIPT_DIR" | tee -a "$LOG_FILE"
echo "  DATA_ROOT        = $DATA_ROOT" | tee -a "$LOG_FILE"
echo "  RUNS_ROOT        = $RUNS_ROOT" | tee -a "$LOG_FILE"
echo "  EXTRA_RUNS_ROOTS = ${EXTRA_RUNS_ROOTS:-<none>}" | tee -a "$LOG_FILE"
echo "  WORKERS          = $WORKERS | L200_WORKERS = $L200_WORKERS | BLOCKS = $BLOCKS" | tee -a "$LOG_FILE"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null | tee -a "$LOG_FILE" || true
echo "========================================================================" | tee -a "$LOG_FILE"

echo "[Step 1/4] Fast bit-exact invariance, fast O(BLD) Max, tied-pos & dataset pre-flight check..." | tee -a "$LOG_FILE"
python3 -u -m tests.test_invariance_extended_smoke \\
  --data-root "$DATA_ROOT" \\
  --project-root "$SCRIPT_DIR" \\
  --fast 2>&1 | tee -a "$LOG_FILE"

echo "[Step 2/4] Running Extended Suite I training suite (blocks=$BLOCKS, workers=$WORKERS, l200=$L200_WORKERS)..." | tee -a "$LOG_FILE"
python3 -u -m src.run_ext1_suite \\
  --blocks "$BLOCKS" \\
  --workers "$WORKERS" \\
  --l200-workers "$L200_WORKERS" \\
  --data-root "$DATA_ROOT" \\
  --project-root "$SCRIPT_DIR" \\
  --runs-root "$RUNS_ROOT" \\
  --extra-runs-roots "$EXTRA_RUNS_ROOTS" 2>&1 | tee -a "$LOG_FILE"

echo "[Step 3/4] Running Extended Suite I 10-CSV diagnostics, M8 probes & single-process GPU profiler..." | tee -a "$LOG_FILE"
python3 -u -m src.eval_ext1_diagnostics \\
  --data-root "$DATA_ROOT" \\
  --project-root "$SCRIPT_DIR" \\
  --runs-root "$RUNS_ROOT" \\
  --extra-runs-roots "$EXTRA_RUNS_ROOTS" 2>&1 | tee -a "$LOG_FILE"

echo "[Step 4/4] Packing lightweight Ext-1 results archive (excluding heavy .pt weights)..." | tee -a "$LOG_FILE"
OUT_TAR="$RUNS_ROOT/rev2_results_download.tar.gz"
python3 -u - "$RUNS_ROOT" "$OUT_TAR" <<'PYEOF'
import sys, tarfile
from pathlib import Path

runs_root = Path(sys.argv[1])
out_tar = Path(sys.argv[2])
keep_names = {"config.json", "metrics.json", "training_log.csv", "COMPLETED.json", "REUSED_POINTER.json", "rev2_master.log"}

count = 0
with tarfile.open(out_tar, "w:gz") as tf:
    res_dir = runs_root / "rev2_results"
    if res_dir.is_dir():
        for p in sorted(res_dir.rglob("*")):
            if p.is_file():
                tf.add(p, arcname=str(p.relative_to(runs_root)).replace("\\\\", "/"))
                count += 1
    for p in sorted(runs_root.rglob("*")):
        if not p.is_file():
            continue
        if p.name in keep_names and "rev2_results" not in p.parts:
            tf.add(p, arcname=str(p.relative_to(runs_root)).replace("\\\\", "/"))
            count += 1
print(f"[Pack] Wrote {out_tar} ({count} files, {out_tar.stat().st_size / (1024*1024):.2f} MB)", flush=True)
PYEOF

date -u '+%Y-%m-%dT%H:%M:%SZ' > "$RUNS_ROOT/EXT1_ALL_DONE.txt"
echo "========================================================================" | tee -a "$LOG_FILE"
echo "[Extended Suite I COMPLETE] Download results archive from: $OUT_TAR" | tee -a "$LOG_FILE"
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
    skip_src = {
        "run_stage5_suite.py",
        "pack_stage5_autodl.py",
        "pack_for_autodl.py",
    }
    for p in sorted((project_root / "src").glob("*.py")):
        if p.name in skip_src:
            continue
        items.append((p, f"src/{p.name}"))
    for p in sorted((project_root / "manifests").rglob("*")):
        if p.is_file():
            items.append((p, p.relative_to(project_root).as_posix()))
    tp = project_root / "tests" / "test_invariance_extended_smoke.py"
    if tp.is_file():
        items.append((tp, "tests/test_invariance_extended_smoke.py"))
    ledger_p = project_root / "results_neurocomputing_264" / "suite_ledger.csv"
    if ledger_p.is_file():
        items.append((ledger_p, "results_neurocomputing_264/suite_ledger.csv"))
    return items


def _collect_dataset_files(
    project_root: Path, data_root: Path, ds_tags: Iterable[str], dest_prefix: str
) -> List[Tuple[Path, str]]:
    contracts = json.loads((project_root / "manifests" / "dataset_contracts.json").read_text(encoding="utf-8"))
    out: List[Tuple[Path, str]] = []
    seen = set()
    for tag in ds_tags:
        spec = contracts["datasets"][tag]
        shas = spec["sha256"]
        pairs = [(spec[k], shas[k]) for k in ("event_source", "train", "val", "test")]
        for ps, rp in spec["perm_files"].items():
            pairs.append((rp, shas[f"perm_seed{ps}"]))
        for rp, want_sha in pairs:
            if rp in seen:
                continue
            seen.add(rp)
            src = _resolve_data_file(data_root, project_root, rp)
            if not src.is_file():
                raise FileNotFoundError(f"Missing frozen data file for {tag}: {src}")
            got_sha = sha256_file(src)
            if got_sha != want_sha:
                raise RuntimeError(f"SHA256 mismatch on {src}: {got_sha} != {want_sha}")
            out.append((src, f"{dest_prefix}/{rp}"))
    return out


def build_tarball(
    out_path: Path,
    file_pairs: Iterable[Tuple[Path, str]],
    prefix: str = "neurocomp_rev2",
) -> Tuple[int, int]:
    count = 0
    with tarfile.open(out_path, "w:gz", compresslevel=6) as tf:
        for src, rel in file_pairs:
            tf.add(src, arcname=f"{prefix}/{rel}")
            count += 1
        sh_bytes = RUN_EXT1_SH.replace("\r\n", "\n").encode("utf-8")
        _add_bytes(tf, f"{prefix}/run_rev2_autodl.sh", sh_bytes, mode=0o755)
        _add_bytes(tf, f"{prefix}/tests/__init__.py", b"", mode=0o644)
        count += 2
    return count, out_path.stat().st_size


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()

    code_files = _collect_code_files(args.project_root)
    or_files_code = _collect_dataset_files(args.project_root, args.data_root, ["onlineretail"], "data_onlineretail")
    print(f"[Pack-Ext1] Collected {len(code_files)} code/manifest files + {len(or_files_code)} Online Retail CSVs.", flush=True)

    code_tar = args.project_root / "neurocomp_rev2_code.tar.gz"
    nc, sc = build_tarball(code_tar, code_files + or_files_code)
    print(f"[Pack-Ext1] Built {code_tar.name}: {nc} entries, {sc / (1024*1024):.2f} MB", flush=True)

    print("[Pack-Ext1] Verifying SHA-256 of all 45 frozen CSVs across all 5 datasets...", flush=True)
    all5_files = _collect_dataset_files(
        args.project_root, args.data_root, ["ml1m", "beauty", "sports", "toys", "onlineretail"], "data_frozen"
    )
    print(f"[Pack-Ext1] Verified {len(all5_files)}/45 frozen dataset CSVs (100% SHA-256 match).", flush=True)

    full_tar = args.project_root / "neurocomp_rev2_full.tar.gz"
    nf, sf = build_tarball(full_tar, code_files + all5_files)
    print(f"[Pack-Ext1] Built {full_tar.name}: {nf} entries, {sf / (1024*1024):.2f} MB", flush=True)


if __name__ == "__main__":
    main()
