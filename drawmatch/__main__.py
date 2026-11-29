"""コマンドライン

  uv run python -m drawmatch generate out/set.pdf out/gt.json --seed 1 --noise realistic
  uv run python -m drawmatch analyze  # test_pdfs/ 内のPDFを一括解析
  uv run python -m drawmatch analyze out/set.pdf out/graph.db [--gt out/gt.json] [--report out/report.html]
  uv run python -m drawmatch search out/graph.db "C3 2F"
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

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
    a.add_argument("pdf", nargs="?", help="省略すると test_pdfs/ 内のPDFを解析")
    a.add_argument("db", nargs="?", help="省略時は out/<PDF名>.db")
    a.add_argument("--gt", help="正解データ(あれば評価する)")
    a.add_argument("--report", help="HTMLレポートの出力先")
    a.add_argument("--plan-column-story", choices=["below", "same"], default="below",
                   help="伏図に描かれる柱の階: below=下階の柱(既定) / same=同じ階")
    s = sub.add_parser("search", help="部材グラフを検索する")
    s.add_argument("db"); s.add_argument("q", nargs="?", help="省略すると対話モード")
    args = ap.parse_args()

    if args.cmd == "generate":
        generate(args.pdf, args.gt, seed=args.seed, noise=PRESETS[args.noise])
        print(f"wrote {args.pdf}, {args.gt}")
    elif args.cmd == "analyze":
        if args.pdf is None:
            if args.db or args.gt or args.report:
                ap.error("フォルダ一括解析では db、--gt、--report を指定できません")
            folder = Path("test_pdfs")
            pdfs = sorted(p for p in folder.glob("*.pdf") if p.is_file())
            if not pdfs:
                ap.error("test_pdfs/ にPDFがありません")
        else:
            pdfs = [Path(args.pdf)]
        for pdf in pdfs:
            db = args.db or str(Path("out") / f"{pdf.stem}.db")
            report = args.report or (str(Path("out") / f"{pdf.stem}.html") if args.pdf is None else None)
            Path(db).parent.mkdir(parents=True, exist_ok=True)
            if report:
                Path(report).parent.mkdir(parents=True, exist_ok=True)
            print(f"解析中: {pdf}")
            res = analyze(str(pdf), db, plan_column_story=args.plan_column_story)
            print(f"シート {len(res['sheets'])} / 部材 {len(res['instances'])} / 出現 {len(res['appearances'])} / "
                  f"リスト定義 {len(res['types'])} / 矛盾 {len(res['conflicts'])}")
            metrics = None
            if args.gt:
                metrics = evaluate(res, load_gt(args.gt), db)
                print(json.dumps(metrics, ensure_ascii=False, indent=1))
            if report:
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
                build_report(str(pdf), db, res, report, metrics, qs)
                print(f"wrote {report}")
    elif args.cmd == "search":
        if args.q is not None:
            print(format_result(query(args.db, args.q)))
        else:
            print("検索語を入力してください（終了: exit / quit、または Ctrl-D）")
            while True:
                try:
                    q = input("検索> ").strip()
                except (EOFError, KeyboardInterrupt):
                    print()
                    break
                if q.lower() in {"exit", "quit"}:
                    break
                if q:
                    print(format_result(query(args.db, q)))


if __name__ == "__main__":
    main()
