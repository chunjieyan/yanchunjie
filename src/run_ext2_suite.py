"""Extended Suite I (Part B) High-Throughput Incremental Orchestrator.

100% Plan 1 ALL-IN coverage of R1-R8 + Minor 1-10 while auto-reusing ALL completed
Ext-1 / legacy_42 / Stage 1-4 checkpoints under --runs-root and --extra-runs-roots:
  Wave 1 (ML1M_HEAVY, workers=6, Longest-Job-First):
    - R1: 28-pair ID-Canon completion on ML-1M (ReaRec, TiSASRec, TiCoSeRec, BSARec, GRU4Rec x3; SASRec +2)
    - R4: ML-1M Table 8a 1-seed -> 3-seed (LB-TiedPos +2, Shuffle+Canon +2)
    - R5: ML-1M Coarsening retrained Control @ 3600s & 86400s (x3) + 86400s LBSP-Mean/LB-TiedPos (+2 each)
          + ML-1M plain Shuffle unpooled OOD-free reference (x3)
    - R6: ML-1M Whole-Bucket Truncation (SASRec none/lbsp_mean x3)
  Wave 2 (LIGHT_FAST, workers=8, Longest-Job-First):
    - R4 + Minor 9: Beauty/Sports/Toys/OnlineRetail ALL 1-seed -> 3-seed (Shuffle+LBSP-Mean -> 5-seed;
                    add Shuffle+Pop-Canon x3 on Beauty & OnlineRetail)
    - R5: Plain Shuffle unpooled OOD-free reference on Beauty, Sports, Toys, OnlineRetail (x3)
    - R6: OnlineRetail TiM4Rec/BSARec/GRU4Rec (+2 each -> 3-seed) + Whole-Bucket Truncation (SASRec & TiM4Rec x3)
    - R8: Beauty true validation-guided 2x2 factorial grid search (SASRec & GRU4Rec) + auto 3-seed confirm on winner
    - Minor 5: TiSASRec Sports & Toys (x3) for Table 3 cross-seed canonical overlap
  Wave 3 (L200_WAVE, workers=4, 1 single wave):
    - R4: ML-1M SASRec L=200 Control + LBSP-Mean (+2 each -> 3-seed)

Resume-safe via COMPLETED.json; never re-runs already completed Ext-1 or Ext-2 jobs!
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

from .eval_stage5_diagnostics import discover_legacy_sasrec

SEEDS_3 = (42, 2026, 3407)
SEEDS_5 = (42, 2026, 3407, 1001, 2025)

# Approximate relative cost weight (minutes) for Longest-Job-First scheduling (minimizes tail stragglers!)
_COST_WEIGHT = {
    ("ml1m", "rearec"): 100.0,
    ("ml1m", "tisasrec"): 50.0,
    ("ml1m", "ticoserec"): 48.0,
    ("ml1m", "tim4rec"): 42.0,
    ("ml1m", "bsarec"): 26.0,
    ("ml1m", "sasrec"): 20.0,
    ("ml1m", "gru4rec"): 14.0,
    ("sports", "tisasrec"): 14.0,
    ("toys", "tisasrec"): 10.0,
    ("beauty", "sasrec"): 6.0,
    ("sports", "sasrec"): 6.5,
    ("onlineretail", "tim4rec"): 5.5,
    ("onlineretail", "sasrec"): 4.5,
    ("toys", "sasrec"): 3.8,
    ("onlineretail", "bsarec"): 3.5,
    ("onlineretail", "gru4rec"): 2.2,
    ("beauty", "gru4rec"): 2.2,
}


def _make_job(
    block: str,
    dataset: str,
    backbone: str,
    pooling: str,
    seed: int,
    max_len: int = 50,
    hidden_size: int = 64,
    dropout: float = 0.2,
    lr: float = 0.001,
    strict_train: bool = False,
    train_shuffle: bool = False,
    time_grain: int = 1,
    whole_bucket_trunc: bool = False,
) -> dict:
    parts = [dataset, backbone, pooling]
    if train_shuffle:
        parts.append("shuftr")
    if strict_train:
        parts.append("strict")
    if whole_bucket_trunc:
        parts.append("wbt")
    if max_len != 50:
        parts.append(f"L{max_len}")
    if hidden_size != 64:
        parts.append(f"d{hidden_size}")
    if abs(dropout - 0.2) > 1e-6:
        parts.append(f"do{int(round(dropout * 100))}")
    if abs(lr - 0.001) > 1e-7:
        parts.append(f"lr{lr:g}")
    if time_grain != 1:
        parts.append(f"g{time_grain}s")
    parts.append(f"seed{seed}")
    return {
        "block": block,
        "dataset": dataset,
        "backbone": backbone,
        "pooling": pooling,
        "seed": seed,
        "max_len": max_len,
        "hidden_size": hidden_size,
        "dropout": dropout,
        "lr": lr,
        "strict_train": strict_train,
        "train_shuffle": train_shuffle,
        "time_grain": time_grain,
        "whole_bucket_trunc": whole_bucket_trunc,
        "job_id": "__".join(parts),
    }


def build_rev3_static_jobs(smoke: bool = False) -> List[dict]:
    """Build all static Plan 1 ALL-IN jobs (R1-R7 + Minor 5/9 + R8 2x2 grid scan)."""
    jobs: List[dict] = []
    s3 = (42,) if smoke else SEEDS_3
    s5 = (42,) if smoke else SEEDS_5

    # ------------------------------------------------------------------
    # R1: 28-pair ID-Canon vs LBSP-Mean on ML-1M (Amazon 21/28 == Control!)
    # ------------------------------------------------------------------
    ml1m_r1_bbs = ("gru4rec",) if smoke else ("rearec", "tisasrec", "ticoserec", "bsarec", "gru4rec", "sasrec")
    for bb in ml1m_r1_bbs:
        for seed in s3:
            jobs.append(_make_job("R1_m1_baselines", "ml1m", bb, "lbsp_canon", seed))

    # ------------------------------------------------------------------
    # R4 + Minor 9: Eliminate ALL 1-seed rows in Table 8a & add Shuffle+Pop-Canon
    # ------------------------------------------------------------------
    # Beauty (matching 5-seed Shuffle+LBSP-Mean; 3-seed Pop-Canon, Shuffle+Pop-Canon, Card, AB-TiedPos)
    for seed in s5:
        jobs.append(_make_job("R1_m1_baselines", "beauty", "sasrec", "lbsp_mean", seed, train_shuffle=True))
    beauty_aux = (
        (("lbsp_pop_canon", True),)
        if smoke
        else (
            ("lbsp_pop_canon", False),
            ("lbsp_pop_canon", True),
            ("lbsp_mean_card", False),
            ("ab_tied_pos", False),
        )
    )
    for pool, shuf in beauty_aux:
        for seed in s3:
            jobs.append(_make_job("R1_m1_baselines", "beauty", "sasrec", pool, seed, train_shuffle=shuf))

    # ML-1M, Sports, Toys SASRec Table 8a -> 3-seed
    # Note: On Amazon (Sports, Toys), raw logs are 100.0% ascending ASIN so ID-Canon training == Control;
    # only ML-1M requires trained ID-Canon (already queued above), while LB-TiedPos & Shuffle+Canon run on all 3!
    if not smoke:
        for ds in ("ml1m", "sports", "toys"):
            for pool, shuf in (
                ("lb_tied_pos", False),
                ("lbsp_canon", True),
            ):
                for seed in s3:
                    jobs.append(_make_job("R1_m1_baselines", ds, "sasrec", pool, seed, train_shuffle=shuf))

    # ------------------------------------------------------------------
    # R5: Plain unpooled Shuffle (OOD-free reference on Amazon & Online Retail; ML-1M already in Table 4)
    # ------------------------------------------------------------------
    shuf_ds = ("beauty",) if smoke else ("beauty", "sports", "toys", "onlineretail")
    for ds in shuf_ds:
        for seed in s3:
            jobs.append(_make_job("R1_m1_baselines", ds, "sasrec", "none", seed, train_shuffle=True))

    # ------------------------------------------------------------------
    # R5: ML-1M Coarsening Retrained Control @ 3600s & 86400s + 3-seed fill @ 86400s
    # ------------------------------------------------------------------
    if not smoke:
        for g in (3600, 86400):
            for seed in s3:
                jobs.append(_make_job("R4_m7_retail_grain", "ml1m", "sasrec", "none", seed, time_grain=g))
        for pool in ("lbsp_mean", "lb_tied_pos"):
            for seed in s3:
                jobs.append(_make_job("R4_m7_retail_grain", "ml1m", "sasrec", pool, seed, time_grain=86400))

    # ------------------------------------------------------------------
    # R4 + R6: Online Retail ALL Table 9a rows -> 3-seed + Shuffle+Pop-Canon
    # ------------------------------------------------------------------
    or_sas_specs = (
        (("none", False),)
        if smoke
        else (
            ("lbsp_pop_canon", False),
            ("lbsp_canon", True),
            ("lbsp_pop_canon", True),
            ("lbsp_mean_card", False),
            ("ab_tied_pos", False),
        )
    )
    for pool, shuf in or_sas_specs:
        for seed in s3:
            jobs.append(_make_job("R4_m7_retail_grain", "onlineretail", "sasrec", pool, seed, train_shuffle=shuf))
    or_bbs = () if smoke else ("tim4rec", "bsarec", "gru4rec")
    for bb in or_bbs:
        for pool in ("none", "lbsp_mean"):
            for seed in s3:
                jobs.append(_make_job("R4_m7_retail_grain", "onlineretail", bb, pool, seed))

    # ------------------------------------------------------------------
    # R6: Whole-Bucket Truncation on Online Retail (SASRec, TiM4Rec) & ML-1M (SASRec)
    # ------------------------------------------------------------------
    wbt_specs = [("onlineretail", "sasrec")] if smoke else [
        ("onlineretail", "sasrec"),
        ("onlineretail", "tim4rec"),
        ("ml1m", "sasrec"),
    ]
    for ds, bb in wbt_specs:
        for pool in ("none", "lbsp_mean"):
            for seed in s3:
                jobs.append(
                    _make_job("R6_whole_bucket_trunc", ds, bb, pool, seed, whole_bucket_trunc=True)
                )

    # ------------------------------------------------------------------
    # R8: Beauty 2x2 Validation-Guided Grid Scan (seed 42 for the 2 new orthogonal corners)
    # Existing corners: (d=64, do=0.2, lr=1e-3) & (d=128, do=0.3, lr=5e-4)
    # New corners:      (d=64, do=0.3, lr=5e-4) & (d=128, do=0.2, lr=1e-3)
    # ------------------------------------------------------------------
    grid_bbs = ("gru4rec",) if smoke else ("sasrec", "gru4rec")
    grid_corners = ((64, 0.3, 0.0005),) if smoke else ((64, 0.3, 0.0005), (128, 0.2, 0.001))
    for bb in grid_bbs:
        for hs, do, lr in grid_corners:
            for pool in ("none", "lbsp_mean"):
                jobs.append(
                    _make_job(
                        "R3_m6_tuning_l200", "beauty", bb, pool, 42,
                        hidden_size=hs, dropout=do, lr=lr,
                    )
                )

    # ------------------------------------------------------------------
    # R4: ML-1M SASRec L=200 -> 3-seed
    # ------------------------------------------------------------------
    if not smoke:
        for pool in ("none", "lbsp_mean"):
            for seed in s3:
                jobs.append(_make_job("R3_m6_tuning_l200", "ml1m", "sasrec", pool, seed, max_len=200))

    # ------------------------------------------------------------------
    # Minor 5: TiSASRec Sports & Toys (3-seed) for Table 3 Cross-Seed Overlap
    # ------------------------------------------------------------------
    if not smoke:
        for ds in ("sports", "toys"):
            for seed in s3:
                jobs.append(_make_job("R5_refs_m8", ds, "tisasrec", "none", seed))

    # Deduplicate preserving order
    seen = set()
    uniq = []
    for j in jobs:
        if j["job_id"] not in seen:
            seen.add(j["job_id"])
            uniq.append(j)
    return uniq


def _is_standard_job(job: dict) -> bool:
    return (
        job["max_len"] == 50
        and job["hidden_size"] == 64
        and abs(job["dropout"] - 0.2) < 1e-6
        and abs(job["lr"] - 0.001) < 1e-7
        and not job["strict_train"]
        and not job["train_shuffle"]
        and not job["whole_bucket_trunc"]
        and job["time_grain"] == 1
    )


def _find_existing_checkpoint(
    job: dict,
    runs_root: Path,
    extra_roots: List[Path],
    legacy_sasrec_pts: Dict[Tuple[str, str, int], Path],
) -> Optional[Tuple[Path, str]]:
    own_dir = runs_root / job["block"] / job["job_id"]
    if (own_dir / "COMPLETED.json").is_file() and (own_dir / "best_model.pt").is_file():
        return own_dir / "best_model.pt", "own_completed"

    # Also search any block inside runs_root (in case Ext-1 saved the same job_id under another block)
    for cand in runs_root.glob(f"*/{job['job_id']}"):
        if (cand / "COMPLETED.json").is_file() and (cand / "best_model.pt").is_file():
            return cand / "best_model.pt", "rev2_existing"

    if not _is_standard_job(job) or job["dataset"] == "onlineretail":
        return None

    if job["backbone"] == "sasrec" and job["pooling"] in ("none", "lbsp_mean"):
        leg = legacy_sasrec_pts.get((job["dataset"], job["pooling"], int(job["seed"])))
        if leg is not None and leg.is_file():
            return leg, "legacy_42"

    base_name = f"{job['dataset']}__{job['backbone']}__{job['pooling']}__seed{job['seed']}"
    for root in extra_roots:
        if not root.is_dir():
            continue
        for cand in root.rglob(base_name):
            if (cand / "COMPLETED.json").is_file() and (cand / "best_model.pt").is_file():
                return cand / "best_model.pt", "extra_stage_run"
    return None


def _run_one_job(task: Tuple[dict, str, str, str, bool, bool]) -> Tuple[str, int, float, str]:
    job, data_root, project_root, runs_root, allow_cpu, smoke = task
    out_dir = Path(runs_root) / job["block"] / job["job_id"]
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "worker.log"

    cmd = [
        sys.executable, "-u", "-m", "src.train_eval",
        "--dataset", job["dataset"],
        "--backbone", job["backbone"],
        "--pooling", job["pooling"],
        "--seed", str(job["seed"]),
        "--max-len", str(job["max_len"]),
        "--hidden-size", str(job["hidden_size"]),
        "--dropout", str(job["dropout"]),
        "--lr", str(job["lr"]),
        "--time-grain", str(job["time_grain"]),
        "--data-root", data_root,
        "--project-root", project_root,
        "--output-dir", str(out_dir),
        "--skip-hash-check",
        "--no-save-perm-csvs",
    ]
    if job["strict_train"]:
        cmd.append("--strict-cross-bucket-train")
    if job["train_shuffle"]:
        cmd.append("--train-shuffle-buckets")
    if job["whole_bucket_trunc"]:
        cmd.append("--whole-bucket-trunc")
    if allow_cpu:
        cmd.append("--allow-cpu")
    if smoke:
        cmd.append("--smoke")

    env = os.environ.copy()
    env["PYTHONPATH"] = project_root
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"

    t0 = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
    dt = time.perf_counter() - t0
    tail = ""
    if proc.returncode != 0:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        tail = "\n".join(lines[-20:])
    return job["job_id"], proc.returncode, dt, tail


def _run_wave(
    wave_name: str,
    jobs: List[dict],
    workers: int,
    data_root: Path,
    project_root: Path,
    runs_root: Path,
    allow_cpu: bool,
    smoke: bool,
) -> List[Tuple[str, int]]:
    if not jobs:
        return []
    # Longest-Job-First sorting minimizes tail straggler idle time!
    sorted_jobs = sorted(
        jobs,
        key=lambda j: (
            -_COST_WEIGHT.get((j["dataset"], j["backbone"]), 5.0) * (1.5 if j["hidden_size"] == 128 else 1.0),
            j["job_id"],
        ),
    )
    print(f"[Ext2 | {wave_name}] Launching {len(sorted_jobs)} jobs (LJF) with workers={workers}...", flush=True)
    tasks = [(j, str(data_root), str(project_root), str(runs_root), allow_cpu, smoke) for j in sorted_jobs]
    t0 = time.perf_counter()
    done = 0
    failures = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_run_one_job, t): t[0] for t in tasks}
        for fut in as_completed(futs):
            jid, rc, dt, tail = fut.result()
            done += 1
            elapsed = (time.perf_counter() - t0) / 60.0
            if rc == 0:
                print(f"[{wave_name} {done:3d}/{len(sorted_jobs)}] OK   {jid} ({dt:.1f}s | {elapsed:.1f}m)", flush=True)
            else:
                print(f"[{wave_name} {done:3d}/{len(sorted_jobs)}] FAIL {jid} rc={rc} ({dt:.1f}s)\n{tail}", flush=True)
                failures.append((jid, rc))
    return failures


def _build_r8_winner_confirm_jobs(runs_root: Path, smoke: bool) -> List[dict]:
    """Inspect all 4 corners of the Beauty 2x2 grid (seed 42 Control) and queue 3-seed confirmation
    for whichever config wins validation NDCG@10 (if not already 3-seed!)."""
    if smoke:
        return []
    corners = [
        (64, 0.2, 0.001),
        (64, 0.3, 0.0005),
        (128, 0.2, 0.001),
        (128, 0.3, 0.0005),
    ]
    confirm: List[dict] = []
    for bb in ("sasrec", "gru4rec"):
        best_val = -1.0
        best_c = None
        for hs, do, lr in corners:
            j = _make_job("R3_m6_tuning_l200", "beauty", bb, "none", 42, hidden_size=hs, dropout=do, lr=lr)
            # Locate metrics.json across any block in runs_root
            val_nd = None
            for cand in runs_root.glob(f"*/{j['job_id']}/metrics.json"):
                m = json.loads(cand.read_text(encoding="utf-8"))
                val_nd = float(m.get("best_validation", {}).get("ndcg10", -1.0))
                break
            # Fallback: default corner (64, 0.2, 1e-3) may have been evaluated on seed 42 in R1 or R5
            if val_nd is not None and val_nd > best_val:
                best_val = val_nd
                best_c = (hs, do, lr)
        if best_c is not None:
            hs, do, lr = best_c
            print(f"[Ext2 | R8-Grid] Validation-best Beauty {bb}: d={hs}, do={do}, lr={lr} (val_ndcg10={best_val*1000:.3f}e-3)", flush=True)
            for pool in ("none", "lbsp_mean"):
                for seed in SEEDS_3:
                    cand_j = _make_job("R3_m6_tuning_l200", "beauty", bb, pool, seed, hidden_size=hs, dropout=do, lr=lr)
                    out_dir = runs_root / cand_j["block"] / cand_j["job_id"]
                    if not (out_dir / "COMPLETED.json").is_file():
                        # Skip default (64,0.2,1e-3) if already exists in R1_m1_baselines
                        if not list(runs_root.glob(f"*/{cand_j['job_id']}/COMPLETED.json")):
                            confirm.append(cand_j)
    return confirm


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heavy-workers", type=int, default=6)
    parser.add_argument("--light-workers", type=int, default=8)
    parser.add_argument("--l200-workers", type=int, default=4)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--extra-runs-roots", default="")
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    extra_roots = [Path(p.strip()) for p in args.extra_runs_roots.split(",") if p.strip()]
    legacy_pts = discover_legacy_sasrec(args.project_root, args.data_root, args.project_root / "legacy_sasrec_pts")
    jobs = build_rev3_static_jobs(smoke=args.smoke)

    pending = []
    skipped = 0
    for j in jobs:
        found = _find_existing_checkpoint(j, args.runs_root, extra_roots, legacy_pts)
        if found is not None:
            skipped += 1
        else:
            pending.append(j)

    l200_jobs = [j for j in pending if j["max_len"] > 50]
    heavy_jobs = [j for j in pending if j["max_len"] <= 50 and j["dataset"] == "ml1m"]
    light_jobs = [j for j in pending if j["max_len"] <= 50 and j["dataset"] != "ml1m"]

    print(
        f"[Ext2] Total static={len(jobs)} | Already Completed/Reused={skipped} | Pending={len(pending)} "
        f"(Wave1_ML1M={len(heavy_jobs)}, Wave2_Light={len(light_jobs)}, Wave3_L200={len(l200_jobs)})",
        flush=True,
    )
    if args.dry_run:
        for wname, wjobs in [("Wave1_ML1M", heavy_jobs), ("Wave2_Light", light_jobs), ("Wave3_L200", l200_jobs)]:
            print(f"  --- {wname} ({len(wjobs)}) ---")
            for j in wjobs:
                print(f"    {j['block']}/{j['job_id']}")
        return

    t_all = time.perf_counter()
    failures: List[Tuple[str, int]] = []
    failures.extend(_run_wave("ML1M", heavy_jobs, args.heavy_workers, args.data_root, args.project_root, args.runs_root, args.allow_cpu, args.smoke))
    failures.extend(_run_wave("LIGHT", light_jobs, args.light_workers, args.data_root, args.project_root, args.runs_root, args.allow_cpu, args.smoke))

    # Dynamic R8 Winner Confirmation (auto-queues +2 seeds on whichever grid corner won val NDCG@10!)
    r8_confirm = _build_r8_winner_confirm_jobs(args.runs_root, args.smoke)
    if r8_confirm:
        failures.extend(_run_wave("R8_CONFIRM", r8_confirm, args.light_workers, args.data_root, args.project_root, args.runs_root, args.allow_cpu, args.smoke))

    failures.extend(_run_wave("L200", l200_jobs, args.l200_workers, args.data_root, args.project_root, args.runs_root, args.allow_cpu, args.smoke))

    tot_min = (time.perf_counter() - t_all) / 60.0
    if failures:
        print(f"[Ext2] Finished in {tot_min:.1f} min with {len(failures)} failures: {failures}", flush=True)
        sys.exit(1)
    print(f"[Ext2] ALL Extended Suite I (Part B) training waves completed cleanly in {tot_min:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
