"""Freeze UCI Online Retail (genuine simultaneous checkout invoices) into the exact strict-protocol CSV format.

Applies (user, item) first-interaction deduplication (matching MovieLens-1M and Amazon 5-core so
visible-history seen-item masking is 100% consistent with zero repeat-purchase bias) and 5-core
filtering with >= 3 distinct invoice timestamps per user. Every multi-item invoice creates genuine
simultaneous timestamp ties at minute precision.

Writes all files under D:\\谷歌\\t3\\拒稿修改\\data_onlineretail\\ (never touches D:\\time_uncertainty_rec)
and registers the audited SHA-256 contract entry ``onlineretail`` in manifests/dataset_contracts.json.
"""

from __future__ import annotations

import csv
import datetime
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

import numpy as np

PROJECT = Path(r"D:\谷歌\t3\拒稿修改")
OUT_ROOT = PROJECT / "data_onlineretail"
RAW_ZIP = OUT_ROOT / "online_retail_uci.zip"
PERMUTATION_SEEDS = (101, 202, 303, 404, 505)
MAX_LEN = 50


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def seed_u64(tag: str) -> int:
    return int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:8], "little", signed=False)


def main() -> None:
    if not RAW_ZIP.is_file():
        raise FileNotFoundError(f"Missing {RAW_ZIP}")

    with zipfile.ZipFile(RAW_ZIP) as outer_zf:
        xlsx_bytes = outer_zf.read("Online Retail.xlsx")

    NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    EXCEL_EPOCH = datetime.datetime(1899, 12, 30, tzinfo=datetime.timezone.utc)

    with zipfile.ZipFile(io.BytesIO(xlsx_bytes)) as xzf:
        shared = []
        with xzf.open("xl/sharedStrings.xml") as f:
            for _, elem in ET.iterparse(f, events=("end",)):
                if elem.tag == f"{NS}si":
                    shared.append("".join(elem.itertext()))
                    elem.clear()

        raw_events = []
        raw_line = 0
        with xzf.open("xl/worksheets/sheet1.xml") as f:
            for _, elem in ET.iterparse(f, events=("end",)):
                if elem.tag == f"{NS}row":
                    r_idx = int(elem.attrib.get("r", "0"))
                    if r_idx > 1:
                        raw_line += 1
                        vals = {}
                        for c in elem:
                            ref = c.attrib.get("r", "")
                            col = "".join(ch for ch in ref if ch.isalpha())
                            if col not in ("A", "B", "D", "E", "G"):
                                continue
                            t = c.attrib.get("t", "")
                            v_el = c.find(f"{NS}v")
                            if v_el is None or v_el.text is None:
                                continue
                            txt = v_el.text
                            vals[col] = shared[int(txt)] if t == "s" else txt
                        inv = vals.get("A", "").strip()
                        stock = vals.get("B", "").strip().upper()
                        qty_s = vals.get("D", "")
                        dt_s = vals.get("E", "")
                        cust_s = vals.get("G", "").strip()
                        if inv and not inv.upper().startswith("C") and stock and cust_s and dt_s and qty_s:
                            if stock not in {"POST", "D", "M", "BANK CHARGES", "PADS", "DOT", "CRUK"}:
                                try:
                                    if float(qty_s) > 0:
                                        cust_id = str(int(float(cust_s)))
                                        ts = int(round((EXCEL_EPOCH + datetime.timedelta(days=float(dt_s))).timestamp()))
                                        raw_events.append((cust_id, stock, ts, raw_line))
                                except ValueError:
                                    pass
                    elem.clear()

    # Keep first purchase of each (user, item) pair (strictly ordered by (ts, raw_line))
    raw_events.sort(key=lambda x: (x[2], x[3]))
    dedup = []
    seen_ui = set()
    for u, it, ts, rl in raw_events:
        if (u, it) not in seen_ui:
            seen_ui.add((u, it))
            dedup.append((u, it, ts, rl))

    # Iterative 5-core with >= 3 distinct invoice timestamps per user
    cur = dedup
    for _ in range(20):
        ic = Counter(e[1] for e in cur)
        uc = Counter(e[0] for e in cur)
        ut = defaultdict(set)
        for u, it, ts, rl in cur:
            ut[u].add(ts)
        nxt = [e for e in cur if ic[e[1]] >= 5 and uc[e[0]] >= 5 and len(ut[e[0]]) >= 3]
        if len(nxt) == len(cur):
            break
        cur = nxt

    # Re-index raw_line cleanly preserving exact source order
    cur.sort(key=lambda x: (x[2], x[3]))
    indexed_events = [(u, it, ts, i) for i, (u, it, ts, _) in enumerate(cur)]

    by_u = defaultdict(list)
    for u, it, ts, rl in indexed_events:
        by_u[u].append((ts, rl, it))
    for u in by_u:
        by_u[u].sort(key=lambda x: (x[0], x[1]))

    # Write item_id_map.csv (sorted lexicographically, 1-indexed)
    items_sorted = sorted({e[1] for e in indexed_events})
    item_map_path = PROJECT / "manifests" / "item_maps" / "onlineretail_item_id_map.csv"
    with item_map_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["raw_item_id", "item_idx"])
        for idx, raw_it in enumerate(items_sorted, start=1):
            w.writerow([raw_it, idx])

    # Write event_source (file_order.csv)
    ev_path = OUT_ROOT / "processed" / "diagnostic_a" / "Online_Retail" / "file_order.csv"
    ev_path.parent.mkdir(parents=True, exist_ok=True)
    with ev_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["user_id", "item_id", "rating", "timestamp", "l", "r", "g", "time_bucket", "raw_line"])
        for u, it, ts, rl in indexed_events:
            w.writerow([u, it, "1.0", ts, ts, ts + 59, "minute", ts, rl])

    # Strict cross-bucket invoice-level split:
    #   train = all events with ts <= T_{m-2}
    #   val   = target = first raw_line item in T_{m-1}; history = last <=50 events with ts <= T_{m-2}
    #   test  = target = first raw_line item in T_m;     history = last <=50 events with ts <= T_{m-1}
    train_rows = []
    val_rows = []
    test_rows = []
    train_items_set = set()
    trainable_users = 0
    train_positions = 0

    for u in sorted(by_u.keys()):
        evs = by_u[u]
        dts = sorted({e[0] for e in evs})
        t_val, t_test = dts[-2], dts[-1]
        tr_evs = [e for e in evs if e[0] < t_val]
        val_evs = [e for e in evs if e[0] == t_val]
        test_evs = [e for e in evs if e[0] == t_test]
        if len(tr_evs) >= 2:
            trainable_users += 1
            train_positions += len(tr_evs) - 1
        for ts, rl, it in tr_evs:
            train_rows.append((u, it, ts, rl))
            train_items_set.add(it)

        def _make_panel_row(split: str, hist_evs: list, tgt_ev: tuple) -> dict:
            vis = hist_evs[-MAX_LEN:]
            last_b = vis[-1][0]
            lb_sz = sum(1 for e in vis if e[0] == last_b)
            t_ts, t_rl, t_it = tgt_ev
            assert t_ts > last_b, "Strict cross-bucket violated!"
            assert t_it not in {e[2] for e in vis}, "Repeat item leaked into test target!"
            return {
                "sample_id": f"Online_Retail__{split}__{t_rl}",
                "user_id": u,
                "target_item": t_it,
                "target_raw_line": t_rl,
                "target_timestamp": t_ts,
                "target_bucket": t_ts,
                "ambiguous_last_bucket": 1 if lb_sz >= 2 else 0,
                "last_history_bucket_size": lb_sz,
                "fixed_history_len": len(vis),
                "sequence_items": json.dumps([e[2] for e in vis]),
                "sequence_raw_lines": json.dumps([e[1] for e in vis]),
            }

        val_rows.append(_make_panel_row("val", tr_evs, val_evs[0]))
        hist_before_test = [e for e in evs if e[0] < t_test]
        test_rows.append(_make_panel_row("test", hist_before_test, test_evs[0]))

    # Write train.csv
    tr_path = OUT_ROOT / "processed" / "diagnostic_a_splits" / "Online_Retail" / "file_order" / "train.csv"
    tr_path.parent.mkdir(parents=True, exist_ok=True)
    with tr_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["user_id", "item_id", "rating", "timestamp", "l", "r", "g", "time_bucket", "raw_line"])
        for u, it, ts, rl in train_rows:
            w.writerow([u, it, "1.0", ts, ts, ts + 59, "minute", ts, rl])

    panel_fields = [
        "sample_id", "user_id", "target_item", "target_raw_line", "target_timestamp",
        "target_bucket", "ambiguous_last_bucket", "last_history_bucket_size",
        "fixed_history_len", "sequence_items", "sequence_raw_lines",
    ]

    val_path = OUT_ROOT / "processed" / "strict_diagnostic_a" / "Online_Retail" / "file_order" / "val.csv"
    val_path.parent.mkdir(parents=True, exist_ok=True)
    with val_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=panel_fields)
        w.writeheader()
        w.writerows(val_rows)

    test_path = OUT_ROOT / "processed" / "strict_diagnostic_a" / "Online_Retail" / "file_order" / "test.csv"
    with test_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=panel_fields)
        w.writeheader()
        w.writerows(test_rows)

    # Generate 5 frozen last-bucket permutation test panels (perm_seed101..505)
    perm_paths = {}
    perm_seqs_by_row = [set() for _ in range(len(test_rows))]
    for ps in PERMUTATION_SEEDS:
        p_rows = []
        for idx, r in enumerate(test_rows):
            its = json.loads(r["sequence_items"])
            rls = json.loads(r["sequence_raw_lines"])
            k = int(r["last_history_bucket_size"])
            if k >= 2:
                rng = np.random.default_rng(seed_u64(f"Online_Retail|lb_perm|{r['sample_id']}|{ps}"))
                ord_k = rng.permutation(k).tolist()
                n = len(its)
                its = its[: n - k] + [its[n - k + j] for j in ord_k]
                rls = rls[: n - k] + [rls[n - k + j] for j in ord_k]
            perm_seqs_by_row[idx].add(tuple(its))
            p_rows.append({
                **r,
                "sequence_items": json.dumps(its),
                "sequence_raw_lines": json.dumps(rls),
            })
        pp = OUT_ROOT / "processed" / "strict_last_bucket_only" / "Online_Retail" / f"perm_seed{ps}" / "test.csv"
        pp.parent.mkdir(parents=True, exist_ok=True)
        with pp.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=panel_fields)
            w.writeheader()
            w.writerows(p_rows)
        perm_paths[str(ps)] = pp

    # Compute exact summary stats & source-row correlation
    n_test = len(test_rows)
    n_lb_aff = sum(1 for s in perm_seqs_by_row if len(s) >= 2)
    n_lb_multi = sum(1 for r in test_rows if int(r["last_history_bucket_size"]) >= 2)
    n_warm = sum(1 for r in test_rows if r["target_item"] in train_items_set)
    n_warm_aff = sum(1 for i, r in enumerate(test_rows) if r["target_item"] in train_items_set and len(perm_seqs_by_row[i]) >= 2)
    lb_sizes = [int(r["last_history_bucket_size"]) for r in test_rows]

    # Count any_multi_bucket_test
    rl_to_ts = {(u, rl): ts for u, it, ts, rl in indexed_events}
    any_multi = 0
    for r in test_rows:
        u = r["user_id"]
        rls = json.loads(r["sequence_raw_lines"])
        bc = Counter(rl_to_ts[(u, rl)] for rl in rls)
        if any(v >= 2 for v in bc.values()):
            any_multi += 1

    print(f"=== FROZEN UCI ONLINE RETAIL (first-purchase 5-core, >=3 invoices) ===")
    print(f"  Total events: {len(indexed_events)} | Items: {len(items_sorted)} | Users (val/test): {n_test}")
    print(f"  Train rows: {len(train_rows)} | Trainable users: {trainable_users} | Train positions: {train_positions}")
    print(f"  Test warm: {n_warm}/{n_test} ({100*n_warm/n_test:.1f}%) | Warm LB-affected: {n_warm_aff}")
    print(f"  Test LB multi-event: {n_lb_multi}/{n_test} ({100*n_lb_multi/n_test:.1f}%), 5-sample LB-affected: {n_lb_aff} ({100*n_lb_aff/n_test:.1f}%), mean |B_m|={np.mean(lb_sizes):.2f}")
    print(f"  Test any-multi-bucket: {any_multi}/{n_test} ({100*any_multi/n_test:.1f}%)")

    # Register in manifests/dataset_contracts.json (without altering the 4 existing datasets)
    contracts_p = PROJECT / "manifests" / "dataset_contracts.json"
    contracts = json.loads(contracts_p.read_text(encoding="utf-8"))
    contracts["datasets"]["onlineretail"] = {
        "dataset": "Online_Retail",
        "native_time_unit": "Invoice minute (Unix second)",
        "sort_mode": "raw_line",
        "item_map": "manifests/item_maps/onlineretail_item_id_map.csv",
        "event_source": "processed/diagnostic_a/Online_Retail/file_order.csv",
        "train": "processed/diagnostic_a_splits/Online_Retail/file_order/train.csv",
        "val": "processed/strict_diagnostic_a/Online_Retail/file_order/val.csv",
        "test": "processed/strict_diagnostic_a/Online_Retail/file_order/test.csv",
        "perm_files": {
            str(ps): f"processed/strict_last_bucket_only/Online_Retail/perm_seed{ps}/test.csv"
            for ps in PERMUTATION_SEEDS
        },
        "expected": {
            "num_items": len(items_sorted),
            "train_rows": len(train_rows),
            "trainable_users": trainable_users,
            "train_positions": train_positions,
            "val_samples": len(val_rows),
            "test_samples": n_test,
            "last_bucket_affected": n_lb_aff,
            "warm_test_samples": n_warm,
            "warm_last_bucket_affected": n_warm_aff,
            "any_multi_bucket_test": any_multi,
            "any_distinct_multi_bucket_test": any_multi,
        },
        "sha256": {
            "item_map": sha256_file(item_map_path),
            "event_source": sha256_file(ev_path),
            "train": sha256_file(tr_path),
            "val": sha256_file(val_path),
            "test": sha256_file(test_path),
            **{f"perm_seed{ps}": sha256_file(perm_paths[str(ps)]) for ps in PERMUTATION_SEEDS},
        },
    }
    contracts_p.write_text(json.dumps(contracts, indent=2) + "\n", encoding="utf-8")
    print(f"Registered SHA-256 contract 'onlineretail' in {contracts_p}", flush=True)


if __name__ == "__main__":
    main()
