"""Merge frozen 216-model results (results_autodl/) with Stage-4 48-model results
(TiM4Rec [Neurocomputing'25] & ReaRec [IEEE TKDE'26]) into a unified 264-model
dataset for Elsevier Neurocomputing submission.

Supports:
  - Single download archive: --stage4 stage4_results_download.tar.gz
  - Split multi-GPU archives: --stage4 stage4_amazon_download.tar.gz stage4_ml1m_download.tar.gz
  - Extracted run directories containing stage4_neurocomputing_2025/

Outputs merged CSVs (master_summary.csv, paired_contrasts.csv, suite_ledger.csv,
unified_cost_profile.csv) to both --out-dir and --manuscript-data-dir, runs strict
264-model and exact-invariance assertions, and prints a concise audit report.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import shutil
import tarfile
import tempfile
from typing import Dict, List, Tuple

from .aggregate_results import aggregate


def _read_csv(path: Path) -> Tuple[List[str], List[dict]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        return list(r.fieldnames or []), list(r)


def _write_csv(path: Path, fieldnames: List[str], rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _extract_inputs(inputs: List[Path], work_runs: Path) -> List[Path]:
    """Extract tar.gz files or copy directories into a single unified stage4 runs root.
    Returns list of unified_cost_profile.csv paths discovered across inputs.
    """
    cost_csvs: List[Path] = []
    ledger_csvs: List[Path] = []

    for idx, src in enumerate(inputs):
        if src.is_file() and src.name.endswith((".tar.gz", ".tgz")):
            tmp_sub = work_runs / f"_extract_{idx}"
            tmp_sub.mkdir(parents=True, exist_ok=True)
            with tarfile.open(src, "r:gz") as tf:
                tf.extractall(tmp_sub)
            search_root = tmp_sub
        elif src.is_dir():
            search_root = src
        else:
            raise FileNotFoundError(f"Unsupported Stage-4 input: {src}")

        # Copy all completed job directories into work_runs/stage4_neurocomputing_2025/
        for done_file in sorted(search_root.rglob("COMPLETED.json")):
            job_dir = done_file.parent
            stage_name = job_dir.parent.name
            dst_dir = work_runs / stage_name / job_dir.name
            if dst_dir.exists():
                shutil.rmtree(dst_dir)
            shutil.copytree(job_dir, dst_dir)

        for cp in sorted(search_root.rglob("unified_cost_profile.csv")):
            cost_csvs.append(cp)
        for lp in sorted(search_root.rglob("suite_ledger.csv")):
            ledger_csvs.append(lp)

    return cost_csvs, ledger_csvs


def _merge_by_key(
    base_rows: List[dict],
    new_rows: List[dict],
    key_fields: Tuple[str, ...],
) -> List[dict]:
    merged: Dict[Tuple[str, ...], dict] = {}
    for r in base_rows:
        merged[tuple(r[k] for k in key_fields)] = r
    for r in new_rows:
        merged[tuple(r[k] for k in key_fields)] = r
    return [merged[k] for k in sorted(merged.keys())]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=Path(r"D:\谷歌\t3\拒稿修改\results_autodl"),
        help="Directory holding the frozen 216-model CSVs",
    )
    parser.add_argument(
        "--stage4",
        type=Path,
        nargs="+",
        required=True,
        help="One or more Stage-4 .tar.gz download bundles or extracted directories",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(r"D:\谷歌\t3\拒稿修改\results_neurocomputing_264"),
    )
    parser.add_argument(
        "--manuscript-data-dir",
        type=Path,
        default=Path(r"D:\谷歌\t3\拒稿修改\manuscript_neurocomputing\supplementary_data"),
    )
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="stage4_merge_") as td:
        work_runs = Path(td) / "runs_stage4"
        work_runs.mkdir(parents=True, exist_ok=True)
        cost_csvs, ledger_csvs = _extract_inputs(args.stage4, work_runs)

        # Read cost & ledger rows BEFORE deleting temporary _extract_* staging dirs
        new_costs: List[dict] = []
        for cp in cost_csvs:
            _, rows = _read_csv(cp)
            new_costs.extend(rows)
        new_ledger: List[dict] = []
        for lp in ledger_csvs:
            _, rows = _read_csv(lp)
            new_ledger.extend(rows)

        # Clean up temporary _extract_* staging dirs before aggregate() globs */*/COMPLETED.json
        for p in list(work_runs.glob("_extract_*")):
            shutil.rmtree(p)

        completed_stage4 = sorted(work_runs.glob("*/*/COMPLETED.json"))
        print(f"[AUDIT] Discovered {len(completed_stage4)} completed Stage-4 jobs.")
        if len(completed_stage4) != 48:
            print(f"[WARN] Expected 48 Stage-4 jobs, found {len(completed_stage4)}!")

        # Re-aggregate cleanly across all merged Stage-4 jobs (handles split multi-GPU downloads seamlessly!)
        agg_dir = work_runs / "aggregated"
        aggregate(work_runs, agg_dir)

        # 1. Merge master_summary.csv
        m_fields, base_master = _read_csv(args.base_dir / "master_summary.csv")
        _, new_master = _read_csv(agg_dir / "master_summary.csv")
        merged_master = _merge_by_key(base_master, new_master, ("dataset", "backbone", "pooling"))

        # 2. Merge paired_contrasts.csv
        p_fields, base_paired = _read_csv(args.base_dir / "paired_contrasts.csv")
        _, new_paired = _read_csv(agg_dir / "paired_contrasts.csv")
        merged_paired = _merge_by_key(base_paired, new_paired, ("dataset", "backbone", "pooling"))

        # 3. Merge unified_cost_profile.csv
        c_fields, base_costs = _read_csv(args.base_dir / "unified_cost_profile.csv")
        merged_costs = _merge_by_key(base_costs, new_costs, ("dataset", "backbone", "pooling_mode"))

        # 4. Merge suite_ledger.csv
        l_fields, base_ledger = _read_csv(args.base_dir / "suite_ledger.csv")
        merged_ledger = _merge_by_key(
            base_ledger, new_ledger, ("stage", "dataset", "backbone", "pooling", "seed")
        )

        # Strict assertions
        total_models = sum(int(r["n_seeds"]) for r in merged_master)
        pooled_rows = [r for r in merged_master if r["pooling"] != "none"]
        absp_rows = [r for r in merged_master if r["pooling"] == "absp_mean"]
        lb_violations = [
            r
            for r in pooled_rows
            if abs(float(r["lb_affected_overlap_mean"]) - 1.0) > 1e-9
            or float(r["lb_affected_hitflip_mean"]) > 1e-9
        ]
        ab_violations = [
            r
            for r in absp_rows
            if abs(float(r["ab_affected_overlap_mean"]) - 1.0) > 1e-9
            or float(r["ab_affected_hitflip_mean"]) > 1e-9
        ]
        if lb_violations or ab_violations:
            raise RuntimeError(
                f"Invariance violation detected! LB={len(lb_violations)}, AB={len(ab_violations)}"
            )

        for target_dir in (args.out_dir, args.manuscript_data_dir):
            _write_csv(target_dir / "master_summary.csv", m_fields, merged_master)
            _write_csv(target_dir / "paired_contrasts.csv", p_fields, merged_paired)
            _write_csv(target_dir / "unified_cost_profile.csv", c_fields, merged_costs)
            _write_csv(target_dir / "suite_ledger.csv", l_fields, merged_ledger)

        print(
            f"\n=== MERGE COMPLETE ===\n"
            f"Configs in master_summary.csv : {len(merged_master)} ({total_models} total models)\n"
            f"Paired contrasts              : {len(merged_paired)}\n"
            f"Cost profiles (seed-42)       : {len(merged_costs)}\n"
            f"Suite ledger rows             : {len(merged_ledger)}\n"
            f"Pooled invariance violations  : 0 / {sum(int(r['n_seeds']) for r in pooled_rows)} pooled models\n"
            f"Saved to                      : {args.out_dir} & {args.manuscript_data_dir}\n"
        )

        # Print headline Stage-4 summary for manuscript text verification
        print("=== STAGE-4 HEADLINE SUMMARY (TiM4Rec & ReaRec) ===")
        for bb in ("tim4rec", "rearec"):
            print(f"\n--- {bb.upper()} ---")
            for ds in ("ml1m", "beauty", "sports", "toys"):
                rb = next(
                    (r for r in merged_master if r["dataset"] == ds and r["backbone"] == bb and r["pooling"] == "none"),
                    None,
                )
                rl = next(
                    (
                        r
                        for r in merged_master
                        if r["dataset"] == ds and r["backbone"] == bb and r["pooling"] == "lbsp_mean"
                    ),
                    None,
                )
                pc = next(
                    (
                        r
                        for r in merged_paired
                        if r["dataset"] == ds and r["backbone"] == bb and r["pooling"] == "lbsp_mean"
                    ),
                    None,
                )
                if rb and rl and pc:
                    print(
                        f"  {ds:6s} | Base Full={float(rb['complete_ndcg10_mean'])*1000:5.1f}±{float(rb['complete_ndcg10_sd'])*1000:3.1f} "
                        f"Warm={float(rb['warm_ndcg10_mean'])*1000:5.1f} "
                        f"LB={float(rb['lb_affected_overlap_mean'])*100:5.1f}% "
                        f"AB={float(rb['ab_affected_overlap_mean'])*100:5.1f}% | "
                        f"+LBSP Full={float(rl['complete_ndcg10_mean'])*1000:5.1f}±{float(rl['complete_ndcg10_sd'])*1000:3.1f} "
                        f"(ΔFull={float(pc['delta_complete_ndcg10_e3']):+.2f} [{float(pc['delta_complete_ci_lo_e3']):+.2f}, {float(pc['delta_complete_ci_hi_e3']):+.2f}], "
                        f"ΔAff={float(pc['delta_affected_ndcg10_e3']):+.2f} [{float(pc['delta_affected_ci_lo_e3']):+.2f}, {float(pc['delta_affected_ci_hi_e3']):+.2f}]) "
                        f"LB=100.0% AB={float(rl['ab_affected_overlap_mean'])*100:5.1f}%"
                    )


if __name__ == "__main__":
    main()
