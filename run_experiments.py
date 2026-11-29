"""ノイズ条件 × 乱数シードで生成→解析→評価を繰り返し、結果を集計する。

python run_experiments.py --seeds 10 --out out/experiments
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import time

from drawmatch.evaluate import evaluate, load_gt
from drawmatch.generator import PRESETS, generate
from drawmatch.pipeline import analyze

CONDITIONS = PRESETS
VARIANTS = {
    "full": {},
    "greedy_label": {"assoc_method": "greedy"},
    "no_global_refit": {"global_refit": False},
}


def flat(e):
    return {
        "sheet_cls": e["sheet_classification_acc"],
        "reg_max_err_mm": e["registration_max_err_mm"],
        "det_col_f1": e["detection"]["column"]["f1"],
        "det_beam_f1": e["detection"]["beam"]["f1"],
        "label_acc": e["label_association"]["accuracy"],
        "label_wrong": e["label_association"].get("wrong", 0) + e["label_association"].get("spurious", 0),
        "link_f1": e["cross_page_linking"]["f1"],
        "mark_acc": e["instance_mark_acc"],
        "mark_acc_labeled": e["instance_mark_acc_labeled"],
        "fill_in": f'{e["mark_fill_in"]["recovered"]}/{e["mark_fill_in"]["of"]}',
        "type_link_acc": e["type_link_acc"],
        "conflict_p": e["conflicts"]["overall"]["precision"],
        "conflict_r": e["conflicts"]["overall"]["recall"],
        "ref_f1": e["references"]["f1"],
        "search_f1": e["search_by_mark"]["f1"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--out", default="out/experiments")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rows = []
    for cname, noise in CONDITIONS.items():
        for seed in range(args.seeds):
            pdf = f"{args.out}/{cname}_{seed}.pdf"
            gtp = f"{args.out}/{cname}_{seed}_gt.json"
            generate(pdf, gtp, seed=seed, noise=noise)
            gt = load_gt(gtp)
            for vname, kw in VARIANTS.items():
                if cname == "clean" and vname != "full":
                    continue
                db = f"{args.out}/{cname}_{seed}_{vname}.db"
                t0 = time.time()
                res = analyze(pdf, db, **kw)
                dt = time.time() - t0
                e = evaluate(res, gt, db)
                r = {"condition": cname, "variant": vname, "seed": seed, "pages": len(gt["sheets"]),
                     "sec": round(dt, 2), **flat(e), "conflicts_by_type": e["conflicts"]["by_type"]}
                rows.append(r)
                print(cname, vname, seed, {k: r[k] for k in ("link_f1", "label_acc", "mark_acc", "conflict_p",
                                                             "conflict_r", "search_f1", "reg_max_err_mm")})
    with open(f"{args.out}/results.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    summary = summarize(rows)
    with open(f"{args.out}/summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


def summarize(rows):
    keys = ["reg_max_err_mm", "det_col_f1", "det_beam_f1", "label_acc", "label_wrong", "link_f1", "mark_acc",
            "mark_acc_labeled", "type_link_acc", "conflict_p", "conflict_r", "ref_f1", "search_f1", "sec"]
    out = {}
    for c in dict.fromkeys(r["condition"] for r in rows):
        for v in dict.fromkeys(r["variant"] for r in rows):
            rs = [r for r in rows if r["condition"] == c and r["variant"] == v]
            if not rs:
                continue
            d = {}
            for k in keys:
                vals = [r[k] for r in rs if r[k] is not None]
                d[k] = {"mean": round(statistics.mean(vals), 4), "min": round(min(vals), 4),
                        "max": round(max(vals), 4)} if vals else None
            d["n"] = len(rs)
            out[f"{c}/{v}"] = d
    return out


if __name__ == "__main__":
    main()
