"""コマンドライン

  python -m drawmatch generate out/set.pdf out/gt.json --seed 1 --noise realistic
  python -m drawmatch analyze  out/set.pdf out/graph.db [--gt out/gt.json] [--report out/report.html]
  python -m drawmatch search   out/graph.db "C3 2F"
  python -m drawmatch search   out/graph.db "2F X2 Y2"
  python -m drawmatch search   out/graph.db "3FL Y1 X1-X2"
  python -m drawmatch search   out/graph.db S-03
"""
from __future__ import annotations

import argparse
import json

from .evaluate import evaluate, load_gt
from .generator import PRESETS, generate
from .pipeline import analyze
from .report import build_report
from .search import format_result, query


def main():
    ap = argparse.ArgumentParser(prog="drawmatch")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate", help="合成図面セットと正解データを作る")
    g.add_argument("pdf"); g.add_argument("gt")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--noise", choices=["clean", "realistic", "hard"], default="realistic")
    a = sub.add_parser("analyze", help="PDFを解析して部材グラフ(SQLite)を作る")
    a.add_argument("pdf"); a.add_argument("db")
    a.add_argument("--gt", help="正解データ(あれば評価する)")
    a.add_argument("--report", help="HTMLレポートの出力先")
    a.add_argument("--plan-column-story", choices=["below", "same"], default="below",
                   help="伏図に描かれる柱の階: below=下階の柱(既定) / same=同じ階")
    s = sub.add_parser("search", help="部材グラフを検索する")
    s.add_argument("db"); s.add_argument("q")
    args = ap.parse_args()

    if args.cmd == "generate":
        generate(args.pdf, args.gt, seed=args.seed, noise=PRESETS[args.noise])
        print(f"wrote {args.pdf}, {args.gt}")
    elif args.cmd == "analyze":
        res = analyze(args.pdf, args.db, plan_column_story=args.plan_column_story)
        print(f"シート {len(res['sheets'])} / 部材 {len(res['instances'])} / 出現 {len(res['appearances'])} / "
              f"リスト定義 {len(res['types'])} / 矛盾 {len(res['conflicts'])}")
        metrics = None
        if args.gt:
            metrics = evaluate(res, load_gt(args.gt), args.db)
            print(json.dumps(metrics, ensure_ascii=False, indent=1))
        if args.report:
            marks = sorted({i["mark"] for i in res["instances"].values() if i["mark"]})
            qs = []
            if marks:
                qs.append(marks[0])
            cols = [i for i in res["instances"].values() if i["kind"] == "column" and i["key"]]
            if cols:
                k = cols[len(cols) // 2]["key"]
                qs.append(f"{k[1]} {k[2]} {k[3]}")
            plans = [x for x in res["sheets"] if x["kind"] == "plan"]
            if plans:
                qs.append(plans[0]["sheet_no"])
            build_report(args.pdf, args.db, res, args.report, metrics, qs)
            print(f"wrote {args.report}")
    elif args.cmd == "search":
        print(format_result(query(args.db, args.q)))


if __name__ == "__main__":
    main()
