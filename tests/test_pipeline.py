"""生成→解析→評価を通しで回す回帰テスト。  uv run pytest -q"""
import json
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


def _rotate_pdf(src_path, dst_path):
    """見た目は同じまま、縦長の用紙に /Rotate 90 を付けたPDFに作り直す(CAD出力でよくある形)。"""
    import pymupdf
    src, out = pymupdf.open(src_path), pymupdf.open()
    for i, sp in enumerate(src):
        w, h = sp.rect.width, sp.rect.height
        p = out.new_page(width=h, height=w)
        p.set_rotation(90)
        p.show_pdf_page(pymupdf.Rect(0, 0, h, w), src, i, rotate=90)
    out.save(dst_path)
    out = pymupdf.open(dst_path)

    def ink(page):   # 描画結果の黒い画素
        px = page.get_pixmap(dpi=30, colorspace=pymupdf.csGRAY)
        return [v < 128 for v in px.samples]
    a, b = ink(src[0]), ink(out[0])
    assert out[0].rotation == 90 and a == b   # 見た目が元と同じであること


def test_rotated_pages():
    d = tempfile.mkdtemp()
    pdf, rot, gtp, db = f"{d}/s.pdf", f"{d}/r.pdf", f"{d}/gt.json", f"{d}/g.db"
    generate(pdf, gtp, seed=0, noise=PRESETS["clean"])
    _rotate_pdf(pdf, rot)
    res = analyze(rot, db)
    assert all(s["kind"] != "unknown" for s in res["sheets"])
    m = evaluate(res, load_gt(gtp), db)
    assert m["cross_page_linking"]["f1"] == 1.0
    assert m["conflicts"]["overall"]["f1"] == 1.0


def test_title_block_value_below_label():
    """図面名称の値がラベルの下のセルに複数行で入り、図番にラベルがない表題欄(実図面のCAD出力の例)。"""
    from drawmatch.extract import PageData, Seg, Span, read_title_block
    pd = PageData(0, 1191, 842)
    pd.spans = [
        Span("X1", 900, 730, 906, 736),                       # 表題欄の外にある通り芯符号
        Span("図面名称", 1089, 701.4, 1107, 705.9),
        Span("3階柱壁4階床梁伏図", 1095, 726.8, 1151, 733.1),
        Span("4階柱壁R階床梁伏図", 1095, 734.1, 1151, 740.3),
        Span("(A・B棟)", 1110, 741.4, 1135, 747.6),
        Span("縮尺", 1090, 770.9, 1098, 775.3),
        Span("1/200", 1143, 770.4, 1157, 775.8),
        Span("C-013", 1105, 784.3, 1141, 798.7),
        Span("A1", 1146, 800.6, 1152, 804.1),                  # 図番の形式に合う小さい文字
    ]
    pd.segs = [Seg(1088, y, 1158, y, 0.2, False) for y in (699, 769, 777)]
    tb = read_title_block(pd)
    assert tb["title"] == "3階柱壁4階床梁伏図 4階柱壁R階床梁伏図 (A・B棟)"
    assert tb["sheet_no"] == "C-013"
    assert tb["scale"] == "1/200"


def _cad_style_plan_sheet(path):
    """実図面のCAD出力に近い伏図シートを1ページ作る。
    伏図2つを左右に並べ、通り芯は角丸の符号と一点鎖線(実線の切れ端)、X方向は a/b の2系列、
    実際の縮尺は1/400 だが表題欄は原図の 1/200 のまま(A1→A3縮小出力)。"""
    import pymupdf
    from drawmatch.extract import MM
    s = MM / 400
    doc = pymupdf.open()
    page = doc.new_page(width=1191, height=842)
    xs = {"X1a": 0, "X2a": 8400, "X1b": 3000, "X2b": 11400}
    ys = {"Y1": 0, "Y2": 6000, "Y3": 12000}

    def chain(p0, p1):   # 一点鎖線を短い実線の繰り返しで描く
        (x0, y0), (x1, y1) = p0, p1
        n = int(max(abs(x1 - x0), abs(y1 - y0)) // 13) + 1
        for k in range(n):
            t0, t1, t2 = k / n, (k + 10 / 13) / n, (k + 11.5 / 13) / n
            for a, b in ((t0, t1), (t2, min(t2 + 0.5 / 13 / n * n, 1))):
                page.draw_line((x0 + (x1 - x0) * a, y0 + (y1 - y0) * a), (x0 + (x1 - x0) * b, y0 + (y1 - y0) * b),
                               width=0.24)

    def bubble(cx, cy, label):
        page.draw_rect(pymupdf.Rect(cx - 5.5, cy - 7.2, cx + 5.5, cy + 7.2), width=0.36, radius=0.5)
        page.insert_text((cx - 4, cy + 2), label, fontsize=5)

    for k, title in enumerate(("1階柱壁 2階床梁伏図", "2階柱壁 3階床梁伏図")):
        ox, oy = 150 + 480 * k, 600
        top, bottom = oy - 12000 * s - 10, oy + 10
        right = ox + 11400 * s + 10
        for lab, x in xs.items():
            px = ox + x * s
            chain((px, top), (px, bottom))
            bubble(px, bottom + 25 if lab.endswith("a") else top - 25, lab)
        for lab, y in ys.items():
            py = oy - y * s
            chain((ox - 10, py), (right, py))
            bubble(right + 25, py, lab)
        for a, b, yy in (("X1a", "X2a", oy + 18), ("X1b", "X2b", top - 12)):
            page.insert_text((ox + (xs[a] + xs[b]) / 2 * s - 6, yy), "8400", fontsize=5)
        for a, b in (("Y1", "Y2"), ("Y2", "Y3")):
            page.insert_text((ox - 20, oy - (ys[a] + ys[b]) / 2 * s + 6), "6000", fontsize=5, rotate=90)
        page.insert_text((ox, oy + 62), title, fontname="japan", fontsize=7)
    for y in (699, 769, 777):
        page.draw_line((1088, y), (1158, y), width=0.2)
    page.insert_text((1089, 706), "図面名称", fontname="japan", fontsize=4.4)
    page.insert_text((1095, 733), "1階柱壁2階床梁伏図", fontname="japan", fontsize=6)
    page.insert_text((1090, 775), "縮尺", fontname="japan", fontsize=4.4)
    page.insert_text((1143, 775), "1/200", fontsize=5)
    page.insert_text((1105, 798), "C-012", fontsize=14)
    doc.save(path)


def test_cad_style_plan_views():
    from drawmatch.extract import MM, classify, load_page, read_title_block
    from drawmatch.register import register_plan, split_views, view_title
    import pymupdf
    path = f"{tempfile.mkdtemp()}/c.pdf"
    _cad_style_plan_sheet(path)
    pd = load_page(pymupdf.open(path)[0], 0)
    tb = read_title_block(pd)
    assert tb["sheet_no"] == "C-012" and tb["scale"] == "1/200"
    views = split_views(pd)
    assert [view_title(v) for v in views] == ["1階柱壁 2階床梁伏図", "2階柱壁 3階床梁伏図"]
    assert [classify({"title": view_title(v)}).get("level") for v in views] == ["2FL", "3FL"]
    for v in views:
        r = register_plan(v, MM / 200)
        mx, my = r["x"], r["y"]
        assert abs(MM / mx.s - 400) < 4 and abs(MM / my.s - 400) < 4
        assert {l: round(c) for l, c in mx.coords.items()} == {"X1a": 0, "X1b": 3000, "X2a": 8400, "X2b": 11400}
        assert {l: round(c) for l, c in my.coords.items()} == {"Y1": 0, "Y2": 6000, "Y3": 12000}
    # パイプラインでは図ごとに枝番付きのシートになる
    res = analyze(path, f"{tempfile.mkdtemp()}/g.db")
    assert [(s["sheet_no"], s["kind"], s.get("level")) for s in res["sheets"]] == \
        [("C-12-1", "plan", "2FL"), ("C-12-2", "plan", "3FL")]


def test_plan_members_from_marks():
    """柱が閉じた図形で描かれていない伏図では、符号の文字と通り芯から柱・梁を決める
    (配置は実図面 C-12 の1階柱壁2階床梁伏図にならう)。"""
    from drawmatch.detect import detect_plan_members
    from drawmatch.extract import MM, PageData, Span
    from drawmatch.register import AxisMap
    s = MM / 400

    def axis(coords, a, sign, ax):
        return AxisMap(list(coords), coords, a, s, sign, "dims", 0, axis=ax)
    mx = axis({"X1a": 0, "X1b": 3000, "X2a": 8400, "X2b": 11400}, 100, 1, "x")
    my = axis({"Y1a": 0, "Y2a": 6000, "Y1b": 9000, "Y2b": 15000}, 700, -1, "y")
    pd = PageData(0, 1191, 842)

    def put(text, X, Y, vertical=False):   # 建物座標(mm)に文字を置く
        x, y = mx.to_pt(X), my.to_pt(Y)
        pd.spans.append(Span(text, x - 3, y - 2, x + 3, y + 2, vertical=vertical))
    put("C1", 1124, 816)            # X1a/Y1a の柱(符号は交点の右上)
    put("C21", 4280, 9816)          # X1b/Y1b の柱(B棟: b系列の通り芯を優先)
    put("C2", 9232, 6814)           # X2a/Y2a の柱
    put("G2(-1210)", 4200, 450)     # Y1a 上の X1a-X2a の大梁(A棟の梁は a 系列のスパン)
    put("C24", 9232, 9816)          # B棟の Y1b 上でも、a 系列の X2a に柱がある
    put("C23", 12554, 9816)         # X2b/Y1b の柱
    put("G22(+490)", 6200, 9480)    # Y1b 上の X1b-X2b の大梁 → 柱で区切られて X1b-X2a
    put("G23", 9979, 9480)          # 同じ通りの X2a-X2b の大梁
    put("G11", 137, 3000, vertical=True)    # X1a 上の Y1a-Y2a の大梁
    put("B50A", 5153, 3000, vertical=True)  # 通り芯から外れた小梁
    put("B10", 9000, 12000)                 # B棟の横方向の小梁(X方向で最も近い通り芯は a 系列の X2a)
    ms = detect_plan_members(pd, {"x": mx, "y": my}, "2FL", "1F")
    got = {m.label: m.key for m in ms}
    assert got["C1"] == ("column", "1F", "X1a", "Y1a")
    assert got["C21"] == ("column", "1F", "X1b", "Y1b")
    assert got["C2"] == ("column", "1F", "X2a", "Y2a")
    assert got["G2"] == ("beam", "2FL", "Y1a", "X1a", "X2a")
    assert got["C24"] == ("column", "1F", "X2a", "Y1b")
    assert got["G22"] == ("beam", "2FL", "Y1b", "X1b", "X2a")
    assert got["G23"] == ("beam", "2FL", "Y1b", "X2a", "X2b")
    assert got["G11"] == ("beam", "2FL", "X1a", "Y1a", "Y2a")
    assert got["B50A"] == ("beam", "2FL", "X1a~X2a", "Y1a", "Y2a")
    assert got["B10"] == ("beam", "2FL", "Y1b~Y2b", "X1b", "X2b")
    # 柱を描かない基礎梁の伏図(1階床梁伏図)も、梁の符号から決める
    pd.spans = []
    put("FG13", 4200, 450)
    put("FB1(+2490)", 137, 3000, vertical=True)
    put("FCG2(+1990)", 5153, 3000, vertical=True)
    got = {m.label: m.key for m in detect_plan_members(pd, {"x": mx, "y": my}, "1FL", "1F")}
    assert got == {"FG13": ("beam", "1FL", "Y1a", "X1a", "X2a"), "FB1": ("beam", "1FL", "X1a", "Y1a", "Y2a"),
                   "FCG2": ("beam", "1FL", "X1a~X2a", "Y1a", "Y2a")}


def _cad_style_elev_sheet(path):
    """実図面 C-14 にならった軸組図シート。1枚に2つの軸組図、階は文字の下端に沿う実線、
    通り芯は図の下の角丸の符号から伸びる一点鎖線。符号は1階の柱と一部の梁だけに書く。
    実際の縮尺は 1/400、表題欄は 1/200。"""
    import pymupdf
    from drawmatch.extract import MM
    s = MM / 400
    doc = pymupdf.open()
    page = doc.new_page(width=1191, height=842)
    xs = {"X1a": 0, "X2a": 8400, "X3a": 10200, "X4a": 14200}
    zs = {"1FL": 0, "2FL": 5200, "3FL": 8100}

    def chain(p0, p1):
        (x0, y0), (x1, y1) = p0, p1
        n = int(abs(y1 - y0) // 13) + 1
        for k in range(n):
            a, b = k / n, (k + 10 / 13) / n
            page.draw_line((x0, y0 + (y1 - y0) * a), (x1, y0 + (y1 - y0) * b), width=0.24)

    for k, frame in enumerate(("Y1a", "Y2a")):
        ox, oy = 150 + 480 * k, 500
        top = oy - 8100 * s - 15
        for lab, x in xs.items():
            px = ox + x * s
            chain((px, top), (px, oy + 30))
            page.draw_rect(pymupdf.Rect(px - 5.5, oy + 48, px + 5.5, oy + 62), width=0.36, radius=0.5)
            page.insert_text((px - 4, oy + 57), lab, fontsize=5)
        for lab, z in zs.items():   # 階の線は文字の右の寸法線のあたりで途切れる
            py = oy - z * s
            page.draw_line((ox - 45, py), (ox - 30, py), width=0.24)
            page.draw_line((ox - 12, py), (ox + 14200 * s + 10, py), width=0.24)
            page.insert_text((ox - 40, py), lab, fontsize=5)
        page.draw_line((ox - 50, oy + 500 * s), (ox + 14200 * s + 10, oy + 500 * s), width=0.24)   # GL の線
        page.insert_text((ox - 50, oy + 500 * s), "GL", fontsize=5)
        for a, b, t in (("1FL", "2FL", "5200"), ("2FL", "3FL", "2900")):
            page.insert_text((ox - 20, oy - (zs[a] + zs[b]) / 2 * s + 6), t, fontsize=5, rotate=90)
        for a, b, t in (("X1a", "X2a", "8400"), ("X2a", "X3a", "1800"), ("X3a", "X4a", "4000")):
            page.insert_text((ox + (xs[a] + xs[b]) / 2 * s - 6, oy + 40), t, fontsize=5)

        def put(text, X, Z):
            page.insert_text((ox + X * s - 4, oy - Z * s), text, fontsize=5)
        put("C1", -700, 2600); put("C2", 8400 - 700, 2600); put("C3", 14200 - 700, 2600)
        put("G2", 4000, 5450)            # 2FL の X1a-X2a
        put("G3", 12000, 5450)           # 2FL の X2a-X4a(X3a には柱がない)
        put("FG1", 4000, -450)           # 1FL の基礎梁(線の下に書く)
        # 開口の寸法(縦書き)。通り芯の間・階の間に多く並び、寸法の候補に紛れ込む
        for X in (1500, 3000, 5000, 6500, 9000):
            for Z, t in ((1200, "1210"), (5900, "1200"), (6600, "1210")):
                page.insert_text((ox + X * s, oy - Z * s), t, fontsize=4, rotate=90)
        page.insert_text((ox, oy + 80), f"{frame}通り軸組図", fontname="japan", fontsize=7)
    for y in (699, 769, 777):
        page.draw_line((1088, y), (1158, y), width=0.2)
    page.insert_text((1089, 706), "図面名称", fontname="japan", fontsize=4.4)
    page.insert_text((1095, 733), "軸組図(1)", fontname="japan", fontsize=6)
    page.insert_text((1090, 775), "縮尺", fontname="japan", fontsize=4.4)
    page.insert_text((1143, 775), "1/200", fontsize=5)
    page.insert_text((1105, 798), "C-014", fontsize=14)
    doc.save(path)


def test_cad_style_elevation_views_stacked():
    """軸組図を上下に並べ、通り芯の丸のすぐ下から次の図の通り芯が始まるシート(実図面 C-15)。
    丸には上下どちらの線も近いが、自分の図の線(丸の上)を選ぶこと。図名は図の左に離して置く。"""
    import pymupdf
    from drawmatch.extract import MM
    from drawmatch.register import split_views, view_title
    from drawmatch.extract import load_page
    s = MM / 400
    path = f"{tempfile.mkdtemp()}/s.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=1191, height=842)
    ys = {"Y1a": 0, "Y2a": 6000, "Y3a": 12000}
    for k, frame in enumerate(("X2a", "X1a")):
        ox, oy = 300, 200 + 190 * k
        for lab, y in ys.items():
            px = ox + y * s
            for a in range(0, 150, 13):   # 一点鎖線。丸の上 20pt で終わる
                page.draw_line((px, oy - 140 + a), (px, min(oy - 140 + a + 10, oy + 10)), width=0.24)
            page.draw_rect(pymupdf.Rect(px - 5.5, oy + 23, px + 5.5, oy + 37), width=0.36, radius=0.5)
            page.insert_text((px - 4, oy + 32), lab, fontsize=5)
        for lab, z in (("1FL", 0), ("2FL", 5200), ("3FL", 8100)):
            py = oy - z * s
            page.draw_line((ox - 45, py), (ox + 12000 * s + 10, py), width=0.24)
            page.insert_text((ox - 40, py), lab, fontsize=5)
        page.insert_text((ox - 190, oy), f"{frame}通り軸組図", fontname="japan", fontsize=7)
    doc.save(path)
    views = split_views(load_page(pymupdf.open(path)[0], 0))
    assert [view_title(v) for v in views] == ["X2a通り軸組図", "X1a通り軸組図"]


def test_cad_style_elevation_views():
    path = f"{tempfile.mkdtemp()}/e.pdf"
    _cad_style_elev_sheet(path)
    res = analyze(path, f"{tempfile.mkdtemp()}/g.db")
    assert [(s["sheet_no"], s["kind"], s.get("frame")) for s in res["sheets"]] == \
        [("C-14-1", "elev", "Y1a"), ("C-14-2", "elev", "Y2a")]
    z = res["registration"]["C-14-1"]["z"]
    assert z["coords"] == {"1FL": 0, "2FL": 5200, "3FL": 8100} and abs(z["scale_den"] - 400) < 4
    got = {(a["sheet"], a["label"]): tuple(a["key"]) for a in res["appearances"]}
    assert got[("C-14-1", "C1")] == ("column", "1F", "X1a", "Y1a")
    assert got[("C-14-1", "C3")] == ("column", "1F", "X4a", "Y1a")
    assert got[("C-14-2", "C2")] == ("column", "1F", "X2a", "Y2a")
    assert got[("C-14-1", "G2")] == ("beam", "2FL", "Y1a", "X1a", "X2a")
    assert got[("C-14-1", "G3")] == ("beam", "2FL", "Y1a", "X2a", "X4a")
    assert got[("C-14-1", "FG1")] == ("beam", "1FL", "Y1a", "X1a", "X2a")
    assert not [c for c in res["conflicts"] if c["type"] == "grid_coord_mismatch"]


def test_align_grid_axes():
    """シートごとに原点の違う通り芯座標を、共通する通り芯でそろえる。
    (A・B棟の伏図は X1a=0、浴室棟の伏図と軸組図は X1c=0)"""
    from drawmatch.pipeline import align_grid_axes
    ab = {"X1a": 0, "X2a": 8400, "X3a": 10200, "X4a": 14200}
    bath = {"X1c": 0, "X2c": 6000, "X3c": 10500, "X1a": 17300}
    elev = {"X1c": 0, "X2c": 6000, "X3c": 10500, "X1a": 17300, "X2a": 25700, "X4a": 31500}
    assert align_grid_axes([ab, bath]) == [0, -17300]          # 伏図どうしで台帳を作る
    ledger = {"X1a": 0, "X2a": 8400, "X3a": 10200, "X4a": 14200, "X1c": -17300, "X2c": -11300, "X3c": -6800}
    assert align_grid_axes([elev], ref=ledger) == [-17300]      # 軸組図は台帳に合わせる
    assert align_grid_axes([{"X1": 0, "X2": 6000}, {"X1": 0, "X2": 6010}]) == [0, 0]   # 先頭がそろっていれば動かさない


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


def test_search_real_style_ids(tmp_path):
    """実図面の図番(C-12-1)と、棟ごとの小文字付き通り芯(X1a)で検索できる。"""
    import sqlite3
    db = tmp_path / "g.db"
    con = sqlite3.connect(db)
    con.executescript("""
      CREATE TABLE sheets(sheet_no, title, page, kind);
      CREATE TABLE instances(id, kind, floor, mark, mark_state, key_json, type_json);
      CREATE TABLE appearances(instance_id, sheet_no, page, bbox_json, label, measured_json, inferred_from);
      CREATE TABLE conflicts(instance_id, type, sheet_no, detail_json);
      CREATE TABLE types(kind, mark, floor, B, D, notes_json, sheet_no, bbox_json);
      CREATE TABLE refs(sheet_no, detail, target, state);""")
    con.execute("INSERT INTO sheets VALUES('C-12-1','1階伏図',7,'plan')")
    for key, mark in [(["column", "2F", "X1a", "Y3a"], "C4"), (["column", "2F", "X1b", "Y3a"], "C5"),
                      (["beam", "1FL", "X3a", "Y3a", "Y4a", "1/2"], "FB4"),
                      (["beam", "1FL", "X3a", "Y3a", "Y4a", "2/2"], "FB8")]:
        iid = "|".join(key)
        con.execute("INSERT INTO instances VALUES(?,?,?,?,?,?,NULL)",
                    (iid, key[0], key[1], mark, "verified", json.dumps(key)))
        con.execute("INSERT INTO appearances VALUES(?,'C-12-1',7,'[0,0,1,1]',?,'{}',NULL)", (iid, mark))
    con.commit()
    r = query(db, "C-12-1")
    assert r["type"] == "sheet" and len(r["result"]["members"]) == 4
    r = query(db, "2f x1a y3a")
    assert r["type"] == "location" and [i["mark"] for i in r["result"]] == ["C4"]
    r = query(db, "1FL X3a Y4a-Y3a")
    assert [i["mark"] for i in r["result"]] == ["FB4", "FB8"]     # 途中で切れた梁は両方
    assert query(db, "2F")["result"] == []                         # 通り芯なしは全件にしない


def _axis(coords, a, sign, ax, den=400):
    from drawmatch.extract import MM
    from drawmatch.register import AxisMap
    return AxisMap(list(coords), coords, a, MM / den, sign, "dims", 0, axis=ax)


def test_titles_and_marks():
    """実図面の図名・符号の書き方(基礎伏図、屋根床梁伏図、「X1a-通り」、基礎の符号、±0、片持ち小梁)。"""
    from drawmatch.detect import mark_kind, mark_name
    from drawmatch.extract import classify
    from drawmatch.schedule import header_marks
    assert classify({"title": "基礎伏図"})["kind"] == "fdn_plan"
    assert classify({"title": "基礎リスト(A棟)"})["kind"] == "fdn_list"
    assert (lambda i: (i["kind"], i["level"]))(classify({"title": "柱壁・屋根床梁伏図"})) == ("plan", "RFL")
    i = classify({"title": "1階柱壁R階床梁伏図"})
    assert (i["level"], i["col_story"]) == ("RFL", "1F")
    assert classify({"title": "X1a-通り軸組図"})["frame"] == "X1a"
    assert [(mark_kind(t), mark_name(t)) for t in ("F23 <+640>", "F21(t=500)", "G2 (±0)", "CB2", "SG1")] == \
        [("footing", "F23"), ("footing", "F21"), ("beam", "G2"), ("beam", "CB2"), ("beam", "SG1")]
    assert header_marks("G2,G16") == ["G2", "G16"]
    assert header_marks("G12(A)") == ["G12", "G12A"]


def test_cad_style_schedule():
    """実図面 C-19 にならったリスト。「符号」の行に符号(複数をまとめた欄を含む)、行見出しは「4」と「階」を
    縦に並べたもの、寸法はセルの断面図の数字(横書き=B、縦書き=D)。斜線だけのセルは部材なし。
    階の行がない表(基礎梁リスト)は全階共通。"""
    from drawmatch.extract import PageData, Seg, Span
    from drawmatch.schedule import parse_schedule
    pd = PageData(0, 1191, 842)

    def t(text, x, y, v=False):
        pd.spans.append(Span(text, x - 3, y - 2.5, x + 3, y + 2.5, vertical=v))

    def line(x0, y0, x1, y1):
        pd.segs.append(Seg(x0, y0, x1, y1, 0.1, False))

    def table(y0, marks, rows):
        """rows: [(行見出しの文字のリスト, [セル: (B, D) または None])]"""
        xs = [45, 70] + [70 + 60 * (k + 1) for k in range(len(marks))]
        line(xs[0], y0 - 5, xs[-1], y0 - 5)
        line(xs[0], y0 + 5, xs[-1], y0 + 5)
        t("符号", 57, y0)
        for k, mk in enumerate(marks):
            t(mk, xs[k + 1] + 30, y0)
        y = y0 + 5
        for heads, cells in rows:
            for n, h in enumerate(heads):
                t(h, 57, y + 15 + 10 * n)
            for k, c in enumerate(cells):
                if c:
                    t(str(c[0]), xs[k + 1] + 20, y + 40)
                    t(str(c[1]), xs[k + 1] + 45, y + 20, v=True)
            t("上端筋", 57, y + 50)
            t("4-D22", xs[1] + 20, y + 50)
            line(xs[0], y + 47, xs[-1], y + 47)   # 配筋の欄の罫線
            y += 60
            line(xs[0], y, xs[-1], y)
        for x in xs:
            line(x, y0 - 5, x, y)
    table(50, ["G1", "G2,G16", "G12(A)"], [(["R", "階"], [(400, 800), (350, 600), None]),
                                          (["4", "階"], [(400, 850), (350, 600), (400, 700)])])
    table(300, ["FG1", "FB2"], [(["断", "面"], [(400, 1000), (300, 1650)])])
    got = {(t["mark"], t["floor"]): (t["B"], t["D"]) for t in parse_schedule(pd)}
    assert got == {("G1", "RFL"): (400, 800), ("G2", "RFL"): (350, 600), ("G16", "RFL"): (350, 600),
                   ("G1", "4FL"): (400, 850), ("G2", "4FL"): (350, 600), ("G16", "4FL"): (350, 600),
                   ("G12", "4FL"): (400, 700), ("G12A", "4FL"): (400, 700),
                   ("FG1", None): (400, 1000), ("FB2", None): (300, 1650)}


def test_offset_level_is_roof():
    """平屋の軸組図(実図面 C-42)は、最上階を「1FL+3050」のように基準階からの差で書く。
    基準階の文字と同じ列にあるものだけを屋根(RFL)とし、離れた位置の差つきのレベルは使わない。"""
    from drawmatch.extract import MM, PageData, Seg, Span
    from drawmatch.register import find_levels
    pd = PageData(0, 1191, 842)
    for text, x, y in (("1FL", 50, 200), ("1FL+3050", 50, 180), ("1FL+3150", 400, 178)):
        pd.spans.append(Span(text, x, y - 5, x + 6 * len(text) / 2, y))
        pd.segs.append(Seg(x, y + 0.5, x + 120 * MM, y + 0.5, 0.1, False))
    assert sorted(find_levels(pd)) == [("1FL", 200.5), ("RFL", 180.5)]


def test_small_beam_from_lines_and_split_spans():
    """小梁は符号の脇の二重線(間隔がリストの梁幅に合うもの)から位置を決め、通り芯から外れていれば
    挟む通り芯の組と位置でキーを作る(実図面 C-12-1 の B50A: 線は X=7919/8273、X2a=8400)。
    1つのスパンに別々の符号が2つあれば、途中で切れた2本の梁として 1/2, 2/2 を付ける。"""
    from drawmatch.detect import detect_plan_by_marks
    from drawmatch.extract import PageData, Seg, Span
    mx = _axis({"X1a": 0, "X1b": 3000, "X2a": 8400, "X2b": 11400}, 100, 1, "x")
    my = _axis({"Y1a": 0, "Y2a": 6000, "Y1b": 9000, "Y2b": 15000}, 700, -1, "y")
    pd = PageData(0, 1191, 842)

    def put(text, X, Y, vertical=False):
        x, y = mx.to_pt(X), my.to_pt(Y)
        w, h = (2, 6) if vertical else (6, 2)
        pd.spans.append(Span(text, x - w, y - h, x + w, y + h, vertical=vertical))
    for X in (7919, 8273):   # B50A の二重線
        pd.segs.append(Seg(mx.to_pt(X), my.to_pt(6000), mx.to_pt(X), my.to_pt(0), 0.1, False))
    for X in (8460, 8640):   # X2a 上の壁(厚さ 180mm)の二重線。梁幅に合わないので使わない
        pd.segs.append(Seg(mx.to_pt(X), my.to_pt(6000), mx.to_pt(X), my.to_pt(0), 0.1, False))
    put("B50A", 8150, 3000, vertical=True)
    put("G22", 6000, 9450)   # 柱のない Y1b 上の X1b-X2b に2本の梁
    put("G23", 10000, 9450)
    ms = detect_plan_by_marks(pd, {"x": mx, "y": my}, "2FL", "1F", {("B50A", None): 350})
    got = {m.label: m.key for m in ms}
    assert got["B50A"] == ("beam", "2FL", "X1a~X2a@8100", "Y1a", "Y2a")
    assert got["G22"] == ("beam", "2FL", "Y1b", "X1b", "X2b", "1/2")
    assert got["G23"] == ("beam", "2FL", "Y1b", "X1b", "X2b", "2/2")


def test_plan_footings():
    """基礎伏図の基礎は符号から最寄りの交点に置く。同じ交点に別々の符号が集まったら、遠い方は
    通り芯から外れた基礎とする(実図面 C-41-1 の F48 と F43)。"""
    from drawmatch.detect import detect_plan_footings
    from drawmatch.extract import PageData, Span
    mx = _axis({"X1c": 0, "X2c": 6000}, 100, 1, "x")
    my = _axis({"Y2c": 12000, "Y3c": 18000}, 700, -1, "y")
    pd = PageData(0, 1191, 842)
    for text, X, Y in (("F48", 300, 18800), ("F43", 400, 15800), ("F41 <+640>", 6500, 12700)):
        x, y = mx.to_pt(X), my.to_pt(Y)
        pd.spans.append(Span(text, x - 4, y - 2, x + 4, y + 2))
    got = {m.label: m.key for m in detect_plan_footings(pd, {"x": mx, "y": my})}
    assert got == {"F48": ("footing", "FDN", "X1c", "Y3c"), "F43": ("footing", "FDN", "X1c", "Y2c~Y3c"),
                   "F41": ("footing", "FDN", "X2c", "Y2c")}


def test_infer_omitted_marks():
    """軸組図の注記「柱符号は下階に倣う」「梁符号は上階に倣う」で符号を補う。部材があることは伏図の出現で
    確かめ、その階にその符号のリスト定義がなければ補わない。最も低い階(基礎梁)には補わない。"""
    from drawmatch.pipeline import infer_omitted_marks, read_mark_notes
    from drawmatch.extract import PageData, Span
    pd = PageData(0, 1191, 842)
    pd.spans = [Span("・柱符号は下階に倣う", 0, 0, 50, 5), Span("・梁符号は上階に倣う", 0, 6, 50, 11)]
    notes = read_mark_notes(pd)
    assert notes == {"column": "below", "beam": "above"}
    mu = _axis({"X1": 0, "X2": 6000}, 100, 1, "x")
    mz = _axis({"1FL": 0, "2FL": 4000, "3FL": 7000, "RFL": 10000}, 500, -1, "y")
    sheets = [{"sheet_no": "E", "kind": "elev", "frame": "Y1", "page": 0}]

    def app(id_, sheet, kind, key, label):
        floor = key[1]
        return {"id": id_, "sheet": sheet, "kind": kind, "key": key, "floor": floor, "label": label,
                "label_bbox": [0, 0, 1, 1]}
    apps = [app("E#0", "E", "column", ("column", "1F", "X1", "Y1"), "C1"),
            app("E#1", "E", "beam", ("beam", "RFL", "Y1", "X1", "X2"), "G1"),
            app("P#0", "P", "column", ("column", "2F", "X1", "Y1"), "C1"),
            app("P#1", "P", "column", ("column", "3F", "X1", "Y1"), "C1"),   # リストに C1@3F がない
            app("P#2", "P", "beam", ("beam", "3FL", "Y1", "X1", "X2"), "G1"),
            app("P#3", "P", "beam", ("beam", "1FL", "Y1", "X1", "X2"), "FG1")]
    tindex = {("column", "C1", "1F"): {}, ("column", "C1", "2F"): {}}
    got = infer_omitted_marks(sheets, {"E": {"u": mu, "z": mz}}, apps, {0: notes}, tindex)
    assert sorted((a["key"], a["label"], a["inferred_from"]) for a in got) == \
        [(("beam", "3FL", "Y1", "X1", "X2"), "G1", "E#1"), (("column", "2F", "X1", "Y1"), "C1", "E#0")]
