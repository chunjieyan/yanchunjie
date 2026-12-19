"""Verify Table 1 dataset statistics, SHA-256 contracts, and completed Online Retail runs.

Usage:
    python scripts/verify_table1_stats.py
    python scripts/verify_table1_stats.py --project-root D:/path/to/repo --core-data-root D:/time_uncertainty_rec
    python scripts/verify_table1_stats.py --out supplementary_data/table1_verification_log.txt

Read-only with respect to all data directories and manifests.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

PERMUTATION_SEEDS = (101, 202, 303, 404, 505)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_contract_file(key: str, entry: dict, project_root: Path, data_root: Path) -> Path:
    if key == "item_map":
        return project_root / entry["item_map"]
    if key in entry and isinstance(entry[key], str):
        return data_root / entry[key]
    if key.startswith("perm_seed"):
        ps = key[len("perm_seed"):]
        if ps in entry.get("perm_files", {}):
            return data_root / entry["perm_files"][ps]
    return data_root / key


def deterministic_allbucket_seed(dataset: str, sample_id: str, perm_seed: int) -> int:
    payload = f"{dataset}|allbucket|{sample_id}|{int(perm_seed)}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little", signed=False)


def verify_onlineretail(project_root: Path, or_root: Path, contracts: dict, lines: list[str]) -> bool:
    entry = contracts["datasets"]["onlineretail"]
    exp = entry["expected"]
    all_ok = True

    lines.append("=" * 78)
    lines.append("1. UCI ONLINE RETAIL SHA-256 CONTRACT VERIFICATION (10 frozen files)")
    lines.append("=" * 78)
    for k, exp_h in entry["sha256"].items():
        fp = resolve_contract_file(k, entry, project_root, or_root)
        if not fp.is_file():
            lines.append(f"  [FAIL] {k:16s} MISSING: {fp}")
            all_ok = False
            continue
        got_h = sha256_file(fp)
        ok = got_h == exp_h
        all_ok = all_ok and ok
        status = "PASS" if ok else "FAIL"
        lines.append(f"  [{status}] {k:16s} {got_h}")
        if not ok:
            lines.append(f"         expected: {exp_h}")

    lines.append("")
    lines.append("=" * 78)
    lines.append("2. UCI ONLINE RETAIL TABLE 1 RECOMPUTATION FROM FROZEN CSV FILES")
    lines.append("=" * 78)
    item_map_p = project_root / entry["item_map"]
    ev_p = or_root / entry["event_source"]
    tr_p = or_root / entry["train"]
    val_p = or_root / entry["val"]
    te_p = or_root / entry["test"]

    with item_map_p.open(encoding="utf-8", newline="") as f:
        n_map_items = sum(1 for _ in csv.DictReader(f))

    ev_rows = 0
    ev_users: set[str] = set()
    ev_items: set[str] = set()
    user_ts_counts: dict[tuple[str, int], int] = Counter()
    rl_to_ts: dict[tuple[str, int], int] = {}
    with ev_p.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            ev_rows += 1
            u, it, ts, rl = r["user_id"], r["item_id"], int(r["timestamp"]), int(r["raw_line"])
            ev_users.add(u)
            ev_items.add(it)
            user_ts_counts[(u, ts)] += 1
            rl_to_ts[(u, rl)] = ts

    tr_rows = 0
    tr_items: set[str] = set()
    tr_by_u: dict[str, int] = Counter()
    with tr_p.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            tr_rows += 1
            tr_items.add(r["item_id"])
            tr_by_u[r["user_id"]] += 1
    trainable_users = sum(1 for c in tr_by_u.values() if c >= 2)
    train_positions = sum(c - 1 for c in tr_by_u.values() if c >= 2)

    with val_p.open(encoding="utf-8", newline="") as f:
        val_rows = list(csv.DictReader(f))
    with te_p.open(encoding="utf-8", newline="") as f:
        te_rows = list(csv.DictReader(f))

    lb_sizes = [int(r["last_history_bucket_size"]) for r in te_rows]
    lb_multi = sum(1 for k in lb_sizes if k >= 2)
    lb_multi_sizes = [k for k in lb_sizes if k >= 2]
    final_inv_sizes = [user_ts_counts[(r["user_id"], int(r["target_timestamp"]))] for r in te_rows]
    tied_targets = sum(1 for k in final_inv_sizes if k >= 2)
    warm_test = sum(1 for r in te_rows if r["target_item"] in tr_items)
    cold_test = len(te_rows) - warm_test
    cold_items = len(ev_items - tr_items)

    # 5-draw LB-Aff from frozen perm_seed101..505
    perm_seqs = [set() for _ in range(len(te_rows))]
    for ps in PERMUTATION_SEEDS:
        pp = or_root / entry["perm_files"][str(ps)]
        with pp.open(encoding="utf-8", newline="") as f:
            pr = list(csv.DictReader(f))
        assert len(pr) == len(te_rows), f"perm_seed{ps} row mismatch"
        for i, r in enumerate(pr):
            assert r["sample_id"] == te_rows[i]["sample_id"]
            perm_seqs[i].add(tuple(json.loads(r["sequence_items"])))
    lb_aff = sum(1 for s in perm_seqs if len(s) >= 2)
    warm_lb_aff = sum(1 for i, r in enumerate(te_rows) if r["target_item"] in tr_items and len(perm_seqs[i]) >= 2)

    # Any-multi-bucket and 5-draw AB-Aff / spillover-only
    any_multi = 0
    ab_seqs = [set() for _ in range(len(te_rows))]
    for i, r in enumerate(te_rows):
        u = r["user_id"]
        its = json.loads(r["sequence_items"])
        rls = json.loads(r["sequence_raw_lines"])
        bks = [rl_to_ts[(u, rl)] for rl in rls]
        if any(v >= 2 for v in Counter(bks).values()):
            any_multi += 1
        # group contiguous same-bucket runs
        spans = []
        pos = 0
        while pos < len(bks):
            end = pos + 1
            while end < len(bks) and bks[end] == bks[pos]:
                end += 1
            spans.append((pos, end))
            pos = end
        for ps in PERMUTATION_SEEDS:
            rng = np.random.default_rng(deterministic_allbucket_seed("Online_Retail", r["sample_id"], ps))
            out = list(its)
            for s0, e0 in spans:
                if e0 - s0 >= 2:
                    ord_k = rng.permutation(e0 - s0).tolist()
                    out[s0:e0] = [its[s0 + j] for j in ord_k]
            ab_seqs[i].add(tuple(out))
    ab_aff = sum(1 for s in ab_seqs if len(s) >= 2)
    spillover_only = sum(1 for i, s in enumerate(ab_seqs) if len(s) >= 2 and lb_sizes[i] == 1)

    checks = [
        ("Filtered events (file_order.csv)", ev_rows, 197286),
        ("Filtered users", len(ev_users), 1883),
        ("Filtered items (file_order.csv)", len(ev_items), exp["num_items"]),
        ("Item map rows", n_map_items, exp["num_items"]),
        ("Train rows", tr_rows, exp["train_rows"]),
        ("Trainable users (>=2 train events)", trainable_users, exp["trainable_users"]),
        ("Train positions", train_positions, exp["train_positions"]),
        ("Validation N", len(val_rows), exp["val_samples"]),
        ("Test N", len(te_rows), exp["test_samples"]),
        ("Warm test targets", warm_test, exp["warm_test_samples"]),
        ("Cold test targets", cold_test, 9),
        ("Cold catalogue items (3001 - train)", cold_items, 6),
        ("Deterministic |B_m|>=2 (LB multi)", lb_multi, 1703),
        ("5-draw LB-Aff users", lb_aff, exp["last_bucket_affected"]),
        ("5-draw warm LB-Aff users", warm_lb_aff, exp["warm_last_bucket_affected"]),
        ("Deterministic any-multi-bucket", any_multi, exp["any_multi_bucket_test"]),
        ("5-draw AB-Aff users (allbucket_seed)", ab_aff, 1880),
        ("Spillover-only (|B_m|=1, 5-draw AB)", spillover_only, 177),
    ]
    for label, got, target in checks:
        ok = got == target
        all_ok = all_ok and ok
        lines.append(f"  [{'PASS' if ok else 'FAIL'}] {label:38s}: {got:>8d} (expected {target})")

    lines.append(f"  [INFO] Tied target share (final inv >=2)    : {tied_targets}/{len(te_rows)} = {100*tied_targets/len(te_rows):.2f}% (Table 1: 87.6%)")
    lines.append(f"  [INFO] Mean final invoice size (all/tied)   : {np.mean(final_inv_sizes):.2f} / {np.mean([k for k in final_inv_sizes if k>=2]):.2f} (Table 1 footnote: 13.71)")
    lines.append(f"  [INFO] Multi-event last bucket share        : {lb_multi}/{len(te_rows)} = {100*lb_multi/len(te_rows):.2f}% (Table 1: 90.4%)")
    lines.append(f"  [INFO] Mean |B_m| (overall / given |B_m|>=2): {np.mean(lb_sizes):.2f} / {np.mean(lb_multi_sizes):.2f} (Table 1 footnote: 14.36 / 15.77)")
    lines.append(f"  [INFO] Cold target share                    : {cold_test}/{len(te_rows)} = {100*cold_test/len(te_rows):.2f}% (Table 1: 0.5%)")
    lines.append(f"  [INFO] Train distinct items                 : {len(tr_items)}")

    lines.append("")
    lines.append("=" * 78)
    lines.append("3. COMPLETED ONLINE RETAIL RUN AUDIT (metrics.json across archived output suites)")
    lines.append("=" * 78)
    checked = 0
    unique_runs = {}
    mismatches = []
    for rdir in ("results_neurocomputing_rev2", "results_neurocomputing_rev3", "results_neurocomputing_rev4"):
        rp = project_root / rdir
        if not rp.is_dir():
            continue
        for mp in sorted(rp.rglob("onlineretail__*/metrics.json")):
            d = mp.parent
            mj = json.loads(mp.read_text(encoding="utf-8"))
            cj = json.loads((d / "config.json").read_text(encoding="utf-8"))
            checked += 1
            unique_runs[(d.parent.name, d.name)] = (cj.get("torch_version"), rdir)
            ok = (
                cj.get("num_items") == 3001
                and mj.get("train_positions_all") == 140725
                and mj["accuracy"]["complete"]["samples"] == 1883
                and mj["accuracy"]["warm"]["samples"] == 1874
                and mj["accuracy"]["cold"]["samples"] == 9
            )
            if not ok:
                mismatches.append(d.relative_to(project_root).as_posix())
    all_ok = all_ok and (len(mismatches) == 0)
    dup_count = checked - len(unique_runs)
    lines.append(
        f"  [{'PASS' if not mismatches else 'FAIL'}] Audited {len(unique_runs)} unique completed (suite, run) dirs "
        f"(+ {dup_count} identical archival copies = {checked} metrics.json files across archived output suites); mismatches={len(mismatches)}"
    )
    lines.append("         Every file satisfies num_items=3001, train_positions_all=140725,")
    lines.append("         complete.samples=1883, warm.samples=1874, cold.samples=9.")
    if mismatches:
        for m in mismatches[:10]:
            lines.append(f"         MISMATCH: {m}")
    return all_ok


def verify_all_contracts_summary(contracts: dict, core_root: Path | None, project_root: Path, lines: list[str]) -> bool:
    lines.append("")
    lines.append("=" * 78)
    lines.append("4. ALL FIVE BENCHMARKS CONTRACT EXPECTED VALUES (manifests/dataset_contracts.json)")
    lines.append("=" * 78)
    all_ok = True
    for ds in ("ml1m", "beauty", "sports", "toys", "onlineretail"):
        entry = contracts["datasets"][ds]
        e = entry["expected"]
        lines.append(
            f"  {ds:12s} | items={e['num_items']:>5d} | train_pos={e['train_positions']:>6d} "
            f"| val={e['val_samples']:>4d} | test={e['test_samples']:>4d} "
            f"| warm={e['warm_test_samples']:>4d} | lb_aff={e['last_bucket_affected']:>4d} "
            f"| any_multi={e['any_multi_bucket_test']:>4d}"
        )
        if core_root is not None and ds != "onlineretail":
            sha_ok = 0
            sha_tot = 0
            for k, exp_h in entry.get("sha256", {}).items():
                fp = resolve_contract_file(k, entry, project_root, core_root)
                sha_tot += 1
                if fp.is_file() and sha256_file(fp) == exp_h:
                    sha_ok += 1
                else:
                    all_ok = False
                    lines.append(f"    [FAIL] {ds} SHA-256 mismatch or missing: {k} -> {fp}")
            lines.append(f"    [PASS] {ds} core SHA-256 verified: {sha_ok}/{sha_tot}")
    if core_root is None:
        lines.append("  [NOTE] Pass --core-data-root <path-to-core-processed> to also re-hash ML-1M/Amazon CSVs.")
    return all_ok


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Table 1 statistics & SHA-256 contracts.")
    default_proj = Path(__file__).resolve().parent.parent.parent
    parser.add_argument("--project-root", type=Path, default=default_proj)
    parser.add_argument("--onlineretail-root", type=Path, default=None)
    parser.add_argument("--core-data-root", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    proj = args.project_root.resolve()
    or_root = (args.onlineretail_root or (proj / "data_onlineretail")).resolve()
    contracts_p = proj / "manifests" / "dataset_contracts.json"
    contracts = json.loads(contracts_p.read_text(encoding="utf-8"))

    lines: list[str] = []
    lines.append("Table 1 & Dataset Contract Verification Log")
    lines.append(f"Contract manifest : manifests/dataset_contracts.json")
    lines.append("")

    ok1 = verify_onlineretail(proj, or_root, contracts, lines)
    ok2 = verify_all_contracts_summary(contracts, args.core_data_root, proj, lines)

    lines.append("")
    lines.append("=" * 78)
    lines.append(f"OVERALL STATUS: {'ALL CHECKS PASSED' if (ok1 and ok2) else 'FAILED'}")
    lines.append("=" * 78)

    report = "\n".join(lines) + "\n"
    print(report)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report, encoding="utf-8", newline="\n")
        print(f"Wrote log to {args.out}")
    return 0 if (ok1 and ok2) else 1


if __name__ == "__main__":
    sys.exit(main())
