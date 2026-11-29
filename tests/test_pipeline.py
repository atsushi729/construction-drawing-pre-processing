"""生成→解析→評価を通しで回す回帰テスト。  python -m pytest -q"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from drawmatch.evaluate import evaluate, load_gt  # noqa: E402
from drawmatch.generator import PRESETS, generate  # noqa: E402
from drawmatch.pipeline import analyze  # noqa: E402
from drawmatch.search import query  # noqa: E402


def _run(preset, seed):
    d = tempfile.mkdtemp()
    pdf, gtp, db = f"{d}/s.pdf", f"{d}/gt.json", f"{d}/g.db"
    generate(pdf, gtp, seed=seed, noise=PRESETS[preset])
    res = analyze(pdf, db)
    return res, evaluate(res, load_gt(gtp), db), db


def test_clean_is_exact():
    for seed in range(3):
        _, m, _ = _run("clean", seed)
        assert m["cross_page_linking"]["f1"] == 1.0
        assert m["conflicts"]["overall"]["f1"] == 1.0
        assert m["search_by_mark"]["f1"] == 1.0


def test_realistic_thresholds():
    for seed in range(3):
        _, m, _ = _run("realistic", seed)
        assert m["cross_page_linking"]["f1"] >= 0.99
        assert m["instance_mark_acc_labeled"] >= 0.97
        assert m["conflicts"]["overall"]["recall"] >= 0.8


def test_search_forms():
    res, _, db = _run("clean", 1)
    col = next(i for i in res["instances"].values() if i["kind"] == "column")
    _, story, gx, gy = col["key"]
    r = query(db, f"{story} {gx} {gy}")
    assert r["type"] == "location" and len(r["result"]) == 1
    assert len(r["result"][0]["appearances"]) == 3   # 伏図 + 2方向の軸組図
    r = query(db, col["mark"])
    assert r["type"] == "mark" and any(it["id"] == col["id"] for it in r["result"])
    plan = next(s for s in res["sheets"] if s["kind"] == "plan")
    r = query(db, plan["sheet_no"])
    assert r["type"] == "sheet" and r["result"]["shares_members_with"]
