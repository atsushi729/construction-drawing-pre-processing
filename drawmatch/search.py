"""部材グラフ(SQLite)に対する検索。

  search_mark(db, "C1", floor="2F")      符号で検索 → 部材と全出現箇所
  search_location(db, "2F X2 Y3")         位置で検索 → その部材の全出現箇所とリスト定義
  sheet_info(db, "S-03")                  シートに載っている部材と、参照の出入り
  query(db, text)                         上の3つを自動判別
"""
from __future__ import annotations

import json
import re
import sqlite3

J = json.loads


def _con(db):
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    return con


def _instance(con, iid):
    i = con.execute("SELECT * FROM instances WHERE id=?", (iid,)).fetchone()
    apps = con.execute("""SELECT a.*, s.title FROM appearances a JOIN sheets s ON s.sheet_no=a.sheet_no
                          WHERE instance_id=? ORDER BY a.sheet_no""", (iid,)).fetchall()
    confl = con.execute("SELECT type, sheet_no, detail_json FROM conflicts WHERE instance_id=?", (iid,)).fetchall()
    t = J(i["type_json"]) if i["type_json"] else None
    tdef = None
    if t:
        tdef = con.execute("SELECT * FROM types WHERE kind=? AND mark=? AND floor IS ?",
                           (i["kind"], t["mark"], t["floor"])).fetchone()
    return {
        "id": i["id"], "kind": i["kind"], "floor": i["floor"], "mark": i["mark"], "mark_state": i["mark_state"],
        "type": None if not tdef else {"mark": tdef["mark"], "floor": tdef["floor"], "B": tdef["B"], "D": tdef["D"],
                                       "notes": J(tdef["notes_json"]), "sheet": tdef["sheet_no"], "bbox": J(tdef["bbox_json"])},
        "appearances": [{"sheet": a["sheet_no"], "title": a["title"], "page": a["page"], "bbox": J(a["bbox_json"]),
                         "label": a["label"], "measured": J(a["measured_json"]),
                         "inferred_from": a["inferred_from"]} for a in apps],
        "conflicts": [{"type": c["type"], "sheet": c["sheet_no"], "detail": J(c["detail_json"])} for c in confl],
    }


def search_mark(db, mark, floor=None):
    con = _con(db)
    q, args = "SELECT id FROM instances WHERE mark=?", [mark]
    if floor:
        q += " AND floor=?"; args.append(floor)
    ids = [r["id"] for r in con.execute(q + " ORDER BY id", args)]
    return [_instance(con, i) for i in ids]


LEVEL_TOK = r"(?:\d+|R)FL|(?:\d+|R)F|FDN"
GRID_TOK = r"[A-Za-z]+\d+[a-z]?(?:~[A-Za-z]+\d+[a-z]?@\d+)?"


def search_location(db, text):
    """位置で検索する。通り芯の大文字・小文字は区別しない(X1a = x1a)。
      '2F X2 Y3'      その階の柱          'X2 Y3'      全階の柱
      '3FL Y1 X1-X2'  その梁(両端の順は問わない。途中で切れた梁 1/2, 2/2 はすべて)
      '3FL Y1'        その通りに関わる梁  'FDN X2 Y3'  基礎
    通り芯が1つもなければ0件。"""
    con = _con(db)
    toks = re.findall(rf"(?<![A-Za-z0-9~@])(?:{LEVEL_TOK}|{GRID_TOK})(?![A-Za-z0-9])", text.replace("-", " "),
                      re.I)
    floor = next((t.upper() for t in toks if re.fullmatch(LEVEL_TOK, t, re.I)), None)
    grids = {t.lower() for t in toks if not re.fullmatch(LEVEL_TOK, t, re.I)}
    if not grids:
        return []
    if floor == "FDN":
        kinds = ("footing",)
    elif floor and floor.endswith("FL"):
        kinds = ("beam",)
    else:
        kinds = ("column",)
    q = f"SELECT id, key_json FROM instances WHERE kind IN ({','.join('?' * len(kinds))})"
    args = list(kinds)
    if floor:
        q += " AND floor=?"; args.append(floor)
    ids = []
    for r in con.execute(q, args):
        key = J(r["key_json"]) if r["key_json"] and r["key_json"] != "null" else r["id"].split("|")
        parts = {g.lower() for g in key[2:] if "/" not in g}
        if grids <= parts:
            ids.append(r["id"])
    return [_instance(con, i) for i in sorted(ids)]


def sheet_info(db, sheet_no):
    con = _con(db)
    s = con.execute("SELECT * FROM sheets WHERE sheet_no=?", (sheet_no,)).fetchone()
    if not s:
        return None
    members = con.execute("""SELECT i.id, i.mark, i.kind, COUNT(*) n FROM appearances a JOIN instances i ON i.id=a.instance_id
                             WHERE a.sheet_no=? GROUP BY i.id ORDER BY i.id""", (sheet_no,)).fetchall()
    out_refs = con.execute("SELECT detail, target, state FROM refs WHERE sheet_no=?", (sheet_no,)).fetchall()
    in_refs = con.execute("SELECT sheet_no, detail FROM refs WHERE target=?", (sheet_no,)).fetchall()
    # 部材を共有しているシート(暗黙の参照)
    shared = con.execute("""SELECT b.sheet_no, COUNT(DISTINCT a.instance_id) n FROM appearances a
                            JOIN appearances b ON a.instance_id=b.instance_id AND b.sheet_no<>a.sheet_no
                            WHERE a.sheet_no=? GROUP BY b.sheet_no ORDER BY n DESC""", (sheet_no,)).fetchall()
    return {"sheet": dict(s), "members": [dict(m) for m in members],
            "references_out": [dict(r) for r in out_refs], "references_in": [dict(r) for r in in_refs],
            "shares_members_with": [dict(r) for r in shared]}


def query(db, text):
    t = text.strip()
    # シート番号: DB にある図番(C-12-1 など)そのもの、または表記揺れを正規化したもの(S03 → S-03)
    from .extract import norm_sheet_no
    con = _con(db)
    for cand in (t, t.upper(), norm_sheet_no(t)):
        if cand and con.execute("SELECT 1 FROM sheets WHERE sheet_no=?", (cand,)).fetchone():
            return {"type": "sheet", "result": sheet_info(db, cand)}
    m = re.match(r"^([A-Z]{1,2}\d+[A-Za-z]?)(?:\s+((?:\d+|R)FL?))?$", t, re.I)
    if m and not re.match(r"^[XY]\d+$", m.group(1), re.I):
        return {"type": "mark", "result": search_mark(db, m.group(1).upper(), m.group(2).upper() if m.group(2) else None)}
    return {"type": "location", "result": search_location(db, t)}


def format_result(res) -> str:
    lines = []
    if res["type"] == "sheet":
        r = res["result"]
        if not r:
            return "該当するシートがありません"
        s = r["sheet"]
        lines.append(f"{s['sheet_no']} {s['title']} (p.{s['page'] + 1}) 部材{len(r['members'])}件")
        for x in r["references_out"]:
            lines.append(f"  参照→ {x['target']} [{x['state']}] (詳細{x['detail']})")
        for x in r["references_in"]:
            lines.append(f"  被参照← {x['sheet_no']}")
        lines.append("  部材を共有するシート: " + ", ".join(f"{x['sheet_no']}({x['n']})" for x in r["shares_members_with"]))
        return "\n".join(lines)
    items = res["result"]
    lines.append(f"{len(items)}件")
    for it in items:
        t = it["type"]
        tdesc = f"{t['B']}×{t['D']} ({t['sheet']})" if t else "リスト定義なし"
        lines.append(f"■ {it['id']}  符号={it['mark']} [{it['mark_state']}]  定義: {tdesc}")
        for a in it["appearances"]:
            meas = ", ".join(f"{k}={v}" for k, v in a["measured"].items())
            how = " (注記から補完)" if a["inferred_from"] else ""
            lines.append(f"    {a['sheet']} {a['title']:<10} p.{a['page'] + 1:<3} 符号={a['label'] or '(なし)':<5}{how}" + (f" 実測 {meas}" if meas else ""))
        for c in it["conflicts"]:
            lines.append(f"    ⚠ {c['type']} {c['sheet'] or ''} {c['detail']}")
    return "\n".join(lines)
