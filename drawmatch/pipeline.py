"""解析パイプライン: PDF → シート分類 → 位置合わせ → 部材検出 → 部材グラフ(SQLite)。

マスターデータの考え方
  instance(部材インスタンス) : 位置キー(種別, 階/レベル, 通り芯...)で一意。符号は属性。
  appearance(出現)          : 各シート上の検出結果。出典(シート, bbox)・測定寸法・符号・紐付けコストを持つ。
  type(部材タイプ)           : 柱リスト/梁リストの1セル。(符号, 階/レベル)で一意。
  fact / conflict            : 図面間の一致・矛盾を上書きせずに記録する。
"""
from __future__ import annotations

import json
import re
import sqlite3
import statistics
from collections import Counter, defaultdict

import numpy as np
import pymupdf
from scipy.optimize import linear_sum_assignment

from .detect import (associate_labels, detect_elev_members, detect_plan_by_marks, detect_plan_footings,
                     detect_plan_members, mark_prefix)
from .extract import MM, classify, load_page, norm_sheet_no, read_title_block
from .register import (level_key, natural_key, refit_with_global, register_elev, register_plan, split_views,
                       view_title)
from .schedule import parse_schedule

SIZE_TOL = 30  # mm


def analyze(pdf_path: str, db_path: str, assoc_method="hungarian", plan_column_story="below",
            global_refit=True) -> dict:
    doc = pymupdf.open(pdf_path)
    # 1ページに複数の図があれば、図ごとに1シートとして扱う(図番に枝番 -1, -2… を付ける)。
    # 以降の pages は、シートと同じ並びの図ごとの PageData。
    sheets, pages = [], []
    page_types = []   # 複数の図に分けたページのリスト。表は図から離れて描かれるので、ページ全体から読む
    page_notes = {}   # ページ -> 符号の省略についての注記({"column": "below", "beam": "above"})
    for i, p in enumerate(doc):
        pd = load_page(p, i)
        page_notes[i] = read_mark_notes(pd)
        tb = read_title_block(pd)
        sn = norm_sheet_no(tb.get("sheet_no")) or f"P{pd.index + 1}"
        views = split_views(pd)
        if len(views) == 1:
            info = classify(tb)
            info.update(sheet_no=sn, page=pd.index)
            sheets.append(info); pages.append(pd)
            continue
        for k, vpd in enumerate(views, 1):
            info = classify({"title": view_title(vpd), "scale": tb.get("scale")})
            info.update(sheet_no=f"{sn}-{k}", page=pd.index, split=True)
            sheets.append(info); pages.append(vpd)
        page_types += [dict(t, sheet=sn) for t in parse_schedule(pd)]

    conflicts, references, notes = [], [], []
    regs = {}
    # 1) 位置合わせ（軸組図を先に処理してレベル体系を得る）
    for info, pd in zip(sheets, pages):
        prior = MM / info["scale_den"] if info.get("scale_den") else None
        if info["kind"] == "elev":
            regs[info["sheet_no"]] = register_elev(pd, prior)
        elif info["kind"] in ("plan", "fdn_plan"):
            regs[info["sheet_no"]] = register_plan(pd, prior)

    # 1b) シート間の合意で縮尺を再推定（寸法が欠けた/誤ったシートの救済）
    pages_by_sn = {i["sheet_no"]: pd for i, pd in zip(sheets, pages)}
    gl = defaultdict(list)
    for sn, r in regs.items():
        for ax in ("x", "y", "u", "z"):
            m = r.get(ax)
            if m and m.method == "dims":
                for l, c in m.coords.items():
                    gl[l].append(c)
    gmed = {l: statistics.median(v) for l, v in gl.items()}
    for sn, r in (regs.items() if global_refit else []):
        for ax in ("x", "y", "u", "z"):
            m = r.get(ax)
            # 階の高さは棟ごとに違う(平屋の棟の RFL と多層の棟の RFL)。同じ図の横方向と縮尺が合っている
            # 高さ方向は、他シートの階の高さに合わせ直さない
            if ax == "z" and m and r.get("u") and abs(r["u"].s / m.s - 1) < 0.02:
                continue
            if m:
                m2, note = refit_with_global(m, pages_by_sn[sn].spans, gmed,
                                             order_key=level_key if ax == "z" else natural_key)
                if note:
                    r[ax] = m2
                    r.setdefault("issues", []).append(note)
                    notes.append({"type": "scale_corrected", "sheet": sn, "detail": note})

    level_z = defaultdict(list)
    for info in sheets:
        if info["kind"] == "elev" and regs[info["sheet_no"]]["z"]:
            for n, z in regs[info["sheet_no"]]["z"].coords.items():
                level_z[n].append(z)
    level_names = set(level_z) | {i["level"] for i in sheets if i["kind"] == "plan"} | {"1FL"}
    levels_order = sorted(level_names, key=level_key)
    level_z = {n: statistics.median(v) for n, v in level_z.items()}

    # 2) 通り芯台帳（シート間で同じ通り芯の座標が一致しているか）
    # シートごとに原点(座標0の通り芯)が違うことがあるので、共通する通り芯で位置をそろえてから比べる
    grid_obs = defaultdict(list)   # label -> [(sheet, family, coord)]
    plan_axes = [(info["sheet_no"], fam, m) for info in sheets
                 if info["kind"] in ("plan", "fdn_plan") and regs.get(info["sheet_no"])
                 for fam, m in (("V", regs[info["sheet_no"]]["x"]), ("H", regs[info["sheet_no"]]["y"])) if m]
    for (sn, fam, m), off in zip(plan_axes, align_grid_axes([m.coords for _, _, m in plan_axes])):
        for l, c in m.coords.items():
            grid_obs[l].append((sn, fam, c + off))
    family = {l: Counter(f for _, f, _ in obs).most_common(1)[0][0] for l, obs in grid_obs.items()}
    grid_coord = {l: statistics.median(c for _, _, c in obs) for l, obs in grid_obs.items()}
    for info in sheets:
        r = regs.get(info["sheet_no"])
        if info["kind"] == "elev" and r and r["u"]:
            fam = "V" if family.get(info["frame"]) == "H" else "H"
            r["u_offset"] = align_grid_axes([r["u"].coords], ref=grid_coord)[0]
            for l, c in r["u"].coords.items():
                grid_obs[l].append((info["sheet_no"], fam, c + r["u_offset"]))
    for l, obs in grid_obs.items():
        cs = [c for _, _, c in obs]
        med = statistics.median(cs)
        for sh, _, c in obs:
            if abs(c - med) > 50:
                conflicts.append({"type": "grid_coord_mismatch", "sheet": sh,
                                  "detail": {"grid": l, "this_sheet_mm": round(c), "median_mm": round(med)}})

    # 3) 部材検出と符号の紐付け
    # 3a) リスト(部材タイプ)。表題に「柱リスト」「梁リスト」とないシート(「部材リスト」「片持ち梁・小梁」など)も、
    # 符号の表があればリストとして読む。梁幅は、伏図で梁の線を探すときに使う
    types = list(page_types)
    for info, pd in zip(sheets, pages):
        if info["kind"] in ("col_list", "beam_list", "unknown") and not info.get("split"):
            ts = parse_schedule(pd)
            if ts and info["kind"] == "unknown":
                info["kind"] = "list"
            types += [dict(t, sheet=info["sheet_no"]) for t in ts]
    beam_width = {(t["mark"], t["floor"]): t["B"] for t in types if t["kind"] == "beam" and t["B"]}

    apps = []
    for info, pd in zip(sheets, pages):
        sn = info["sheet_no"]
        r = regs.get(sn)
        members = []
        if info["kind"] == "plan" and r:
            li = levels_order.index(info["level"])
            story = levels_order[li - 1][:-1] if plan_column_story == "below" and li > 0 else info["level"][:-1]
            members = detect_plan_members(pd, r, info["level"], info.get("col_story") or story, beam_width)
        elif info["kind"] == "fdn_plan" and r:
            # 基礎伏図: 基礎と、符号が書かれていれば基礎梁(最も低い階の梁)。基礎の外形を梁と取り違えない
            # よう、梁は図形ではなく符号から置く
            members = detect_plan_footings(pd, r) + [
                m for m in detect_plan_by_marks(pd, r, levels_order[0], None, beam_width) if m.kind == "beam"]
        elif info["kind"] == "elev" and r:
            fam_axis = "X" if family.get(info["frame"], "H" if info["frame"].startswith("Y") else "V") == "H" else "Y"
            members = detect_elev_members(pd, r, info["frame"], fam_axis, levels_order)
        shaped = [m for m in members if m.kind in ("column", "beam")]
        if shaped and all(m.label is None for m in shaped):   # 図形から検出した部材に符号を割り当てる
            associate_labels(shaped, pd, method=assoc_method)
        for k, m in enumerate(members):
            g = _global_xy(m, info, grid_coord, family, (r or {}).get("u_offset", 0))
            apps.append({"id": f"{sn}#{k}", "sheet": sn, "page": info["page"], "kind": m.kind,
                         "key": m.key, "floor": m.floor, "bbox": [round(v, 2) for v in m.bbox],
                         "center": m.center_mm, "xy": g, "measured": m.measured, "label": m.label,
                         "label_bbox": m.label_bbox, "assoc_cost_mm": m.assoc_cost_mm})
        # 位置合わせで見つかった問題
        if r:
            for ax in ("x", "y", "u", "z"):
                m = r.get(ax)
                for iss in (m.issues if m else []):
                    if iss["type"] == "dim_text_inconsistent":
                        conflicts.append({"type": "dim_text_inconsistent", "sheet": sn, "detail": iss,
                                          "evidence": [{"sheet": sn, "bbox": iss["bbox"]}]})
            for c, top, bot in r["callouts"]:
                references.append({"sheet": sn, "bbox": [c.cx - c.r, c.cy - c.r, c.cx + c.r, c.cy + c.r],
                                   "detail": top, "target_raw": bot, "target": norm_sheet_no(bot)})

    # 4) ページ間マッチング（位置キーの結合 → キー無しは幾何でハンガリアン）
    # 3b) 注記(「柱符号は下階に倣う」など)に従い、軸組図で符号を省略した部材の符号を補う
    tindex = {(t["kind"], t["mark"], t["floor"]): t for t in types}
    apps += infer_omitted_marks(sheets, regs, apps, page_notes, tindex)

    instances = build_instances(apps)

    # 5) 符号の合議・リストとの結合・寸法照合
    # floor=None は階の行がないリスト(基礎梁・小梁など)の、全階共通の定義
    # リスト定義を読めた種別と符号の頭文字(C, G, FG…)。読めていないもの(鉄骨の SG など)は未定義を判定しない
    listed = {(t["kind"], mark_prefix(t["mark"])) for t in types}
    by_id = {a["id"]: a for a in apps}
    for inst in instances.values():
        labs = [(by_id[a]["label"], by_id[a]["sheet"]) for a in inst["apps"] if by_id[a]["label"]]
        cnt = Counter(l for l, _ in labs)
        n_drawn = sum(1 for a in inst["apps"] if by_id[a]["label"] and not by_id[a].get("inferred"))
        if not cnt:
            inst["mark"], inst["mark_state"] = None, "missing"
        elif len(cnt) == 1:
            inst["mark"] = next(iter(cnt))
            # 注記から補った符号との一致は、描かれた符号どうしの一致と分けて記録する
            inst["mark_state"] = ("verified" if n_drawn >= 2 else "verified_by_note" if len(labs) >= 2
                                  else "single_source")
        else:
            (top, n1), (_, n2) = cnt.most_common(2)
            inst["mark"] = top if n1 > n2 else None
            inst["mark_state"] = "conflict"
            conflicts.append({"type": "mark_mismatch", "instance": inst["id"],
                              "detail": {"labels": dict(cnt)},
                              "evidence": [{"sheet": by_id[a]["sheet"], "bbox": by_id[a]["bbox"], "label": by_id[a]["label"],
                                            "inferred": bool(by_id[a].get("inferred"))} for a in inst["apps"]]})
        t = (tindex.get((inst["kind"], inst["mark"], inst["floor"])) or tindex.get((inst["kind"], inst["mark"], None))
             if inst["mark"] else None)
        inst["type"] = {k: t[k] for k in ("mark", "floor", "B", "D", "sheet")} if t else None
        if inst["mark"] and not t and (inst["kind"], mark_prefix(inst["mark"])) in listed:
            conflicts.append({"type": "undefined_mark", "instance": inst["id"],
                              "detail": {"mark": inst["mark"], "floor": inst["floor"]},
                              "evidence": [{"sheet": by_id[a]["sheet"], "bbox": by_id[a]["bbox"]} for a in inst["apps"]]})
        if t:
            for a in inst["apps"]:
                ap = by_id[a]
                for dim, val in ap["measured"].items():
                    ref = t.get(dim)
                    if ref and abs(val - ref) > SIZE_TOL:
                        conflicts.append({"type": "size_mismatch", "instance": inst["id"], "sheet": ap["sheet"],
                                          "detail": {"dim": dim, "drawn_mm": val, "list_mm": ref, "list_sheet": t["sheet"]},
                                          "evidence": [{"sheet": ap["sheet"], "bbox": ap["bbox"]},
                                                       {"sheet": t["sheet"], "bbox": t["bbox"]}]})

    # 6) 図面参照の解決
    sheet_nos = {s["sheet_no"] for s in sheets}
    for ref in references:
        ref["state"] = "resolved" if ref["target"] in sheet_nos else "broken"
        if ref["state"] == "broken":
            conflicts.append({"type": "broken_reference", "sheet": ref["sheet"],
                              "detail": {"target": ref["target_raw"]},
                              "evidence": [{"sheet": ref["sheet"], "bbox": ref["bbox"]}]})

    result = {"sheets": sheets, "levels": levels_order, "level_z": level_z, "grids": grid_coord,
              "grid_family": family, "appearances": apps, "instances": instances, "types": types,
              "references": references, "conflicts": conflicts, "notes": notes,
              "registration": {sn: _reg_summary(r) for sn, r in regs.items()}}
    save_db(result, db_path)
    return result


def read_mark_notes(pd) -> dict:
    """符号の省略についての注記。「柱符号は下階に倣う」「梁符号は上階に倣う」(上下は逆も可)。"""
    out = {}
    for sp in pd.spans:
        for kind, word in (("column", "柱符号"), ("beam", "梁符号")):
            if m := re.search(word + r"は(上|下)階に(?:倣|ならう|準)", sp.text):
                out[kind] = "below" if m.group(1) == "下" else "above"
    return out


def infer_omitted_marks(sheets, regs, apps, page_notes, tindex) -> list[dict]:
    """軸組図で符号が省略された部材に、注記に従って符号を補った出現を作る。
    部材があること自体は、伏図など他のシートに同じ位置キーの出現があることで確かめる
    (軸組図では柱・梁の線が通り芯や階の線と重なり、線からは部材の有無を判断できないため)。
    符号は、同じ軸組図の同じ通り芯(柱)・同じスパン(梁)で、注記の方向(下階/上階)にある最も近い符号。
    その階にその符号のリスト定義がない(リストを読めた符号の場合)ときと、最も低い階の梁(基礎梁)は補わない。
    補った出現は inferred=True とし、符号の合議では描かれた符号と分けて扱う。"""
    from .detect import mark_prefix
    listed = {(k, mark_prefix(m)) for k, m, _ in tindex}
    by_key = defaultdict(list)
    for a in apps:
        if a["key"] and a["kind"] in ("column", "beam"):
            by_key[tuple(a["key"])].append(a)
    out = []
    for info in sheets:
        notes = page_notes.get(info["page"], {})
        r = regs.get(info["sheet_no"])
        if info["kind"] != "elev" or not notes or not r or not r["u"] or not r["z"]:
            continue
        sn, frame, mu, mz = info["sheet_no"], info["frame"], r["u"], r["z"]
        mine = [a for a in apps if a["sheet"] == sn and a["key"] and a["label"]]
        lv_sorted = sorted(mz.coords, key=level_key)
        for key, others in by_key.items():
            kind = key[0]
            if kind not in notes or any(a["sheet"] == sn for a in others):
                continue
            if kind == "column":
                story = key[1]
                if not story or frame not in key[2:4]:
                    continue
                g = key[3] if key[2] == frame else key[2]
                if g not in mu.coords or f"{story}L" not in mz.coords:
                    continue
                same = [a for a in mine if a["kind"] == "column" and (key[2:4] == tuple(a["key"][2:4]))]
                k0 = level_key(f"{story}L")
                if notes[kind] == "below":
                    src = [a for a in same if level_key(f"{a['floor']}L") < k0]
                    src = max(src, key=lambda a: level_key(f"{a['floor']}L"), default=None)
                else:
                    src = [a for a in same if level_key(f"{a['floor']}L") > k0]
                    src = min(src, key=lambda a: level_key(f"{a['floor']}L"), default=None)
                i = lv_sorted.index(f"{story}L")
                if src is None or i + 1 >= len(lv_sorted):
                    continue
                u, z0, z1 = mu.to_pt(mu.coords[g]), mz.to_pt(mz.coords[f"{story}L"]), mz.to_pt(mz.coords[lv_sorted[i + 1]])
                bbox = [u - 2, min(z0, z1), u + 2, max(z0, z1)]
            else:
                level = key[1]
                # 最も低い階の梁は基礎梁で、上の階の梁とは別の系統(FG, FB)なので補わない
                if key[2] != frame or level not in mz.coords or level == lv_sorted[0] or \
                        not all(g in mu.coords for g in key[3:5]):
                    continue
                same = [a for a in mine if a["kind"] == "beam" and tuple(a["key"][2:]) == key[2:]]
                k0 = level_key(level)
                if notes[kind] == "above":
                    src = min((a for a in same if level_key(a["floor"]) > k0), key=lambda a: level_key(a["floor"]),
                              default=None)
                else:
                    src = max((a for a in same if level_key(a["floor"]) < k0), key=lambda a: level_key(a["floor"]),
                              default=None)
                if src is None:
                    continue
                u0, u1, z = mu.to_pt(mu.coords[key[3]]), mu.to_pt(mu.coords[key[4]]), mz.to_pt(mz.coords[level])
                bbox = [min(u0, u1), z - 2, max(u0, u1), z + 2]
            mark, floor = src["label"], key[1]
            if (kind, mark_prefix(mark)) in listed and (kind, mark, floor) not in tindex and (kind, mark, None) not in tindex:
                continue
            out.append({"id": f"{sn}#n{len(out)}", "sheet": sn, "page": info["page"], "kind": kind, "key": key,
                        "floor": floor, "bbox": [round(v, 2) for v in bbox], "center": {}, "xy": None, "measured": {},
                        "label": mark, "label_bbox": src["label_bbox"], "assoc_cost_mm": None, "inferred": True,
                        "inferred_from": src["id"]})
    return out


def _reg_summary(r):
    out = {}
    for ax in ("x", "y", "u", "z"):
        m = r.get(ax)
        if m:
            out[ax] = {"method": m.method, "scale_den": round(MM / m.s, 1), "residual_mm": round(m.residual_mm, 1),
                       "coords": {k: round(v) for k, v in m.coords.items()}}
    return out


def _global_xy(m, info, grid_coord, family, u_offset=0):
    """出現を建物の平面座標(X,Y)に置く（キー無しの照合用）。u_offset は軸組図の横方向の原点のずれ。"""
    c = m.center_mm
    if "X" in c:
        return {"X": c["X"], "Y": c["Y"]}
    fc = grid_coord.get(info.get("frame"))
    if fc is None:
        return None
    if family.get(info["frame"]) == "H":
        return {"X": c["U"] + u_offset, "Y": fc}
    return {"X": fc, "Y": c["U"] + u_offset}


def align_grid_axes(axes: list[dict], ref: dict | None = None) -> list[float]:
    """通り芯座標({通り芯: mm})の組ごとに、原点のずれ(足す量)を求める。
    通り芯の多い組から順に台帳に加え、各組は先頭(座標0)の通り芯が台帳にあればそれに合わせ、
    なければ台帳と共通する通り芯のずれの中央値で合わせる。共通する通り芯がなければ 0。
    ref を渡すと、その台帳に合わせるだけで台帳は更新しない。"""
    glob = dict(ref or {})
    offs = [0.0] * len(axes)
    for i in sorted(range(len(axes)), key=lambda i: -len(axes[i])):
        coords = axes[i]
        first = min(coords, key=coords.get)
        if first in glob:
            off = glob[first] - coords[first]
        else:
            shared = [glob[l] - c for l, c in coords.items() if l in glob]
            off = statistics.median(shared) if shared else 0.0
        offs[i] = off
        if ref is None:
            for l, c in coords.items():
                glob.setdefault(l, c + off)
    return offs


def build_instances(apps):
    instances = {}
    unresolved = []
    for a in apps:
        if a["key"] and all(a["key"]):
            iid = "|".join(a["key"])
            inst = instances.setdefault(iid, {"id": iid, "kind": a["kind"], "floor": a["floor"],
                                              "key": list(a["key"]), "apps": [], "how": defaultdict(int)})
            inst["apps"].append(a["id"])
            inst["how"]["key"] += 1
        else:
            unresolved.append(a)
    # キーが作れなかった出現は、同じ種別・階の部材と平面距離でハンガリアン照合
    groups = defaultdict(list)
    for a in unresolved:
        groups[(a["kind"], a["floor"])].append(a)
    for (kind, floor), aps in groups.items():
        cands = [i for i in instances.values() if i["kind"] == kind and i["floor"] == floor]
        pos = {i["id"]: _inst_xy(i, apps) for i in cands}
        cands = [i for i in cands if pos[i["id"]]]
        if cands:
            C = np.full((len(aps), len(cands)), 1e6)
            for r, a in enumerate(aps):
                for c, i in enumerate(cands):
                    if a["xy"]:
                        d = ((a["xy"]["X"] - pos[i["id"]][0]) ** 2 + (a["xy"]["Y"] - pos[i["id"]][1]) ** 2) ** 0.5
                        if d < 500:
                            C[r, c] = d
            rows, cols = linear_sum_assignment(C)
            matched = set()
            for r, c in zip(rows, cols):
                if C[r, c] < 1e6:
                    cands[c]["apps"].append(aps[r]["id"])
                    cands[c]["how"]["geometry"] += 1
                    matched.add(r)
            aps = [a for k, a in enumerate(aps) if k not in matched]
        for a in aps:
            iid = f"{kind}|{floor}|?{a['id']}"
            instances[iid] = {"id": iid, "kind": kind, "floor": floor, "key": None, "apps": [a["id"]],
                              "how": defaultdict(int, {"unresolved": 1})}
    for i in instances.values():
        i["how"] = dict(i["how"])
    return instances


def _inst_xy(inst, apps):
    by = {a["id"]: a for a in apps}
    pts = [by[a]["xy"] for a in inst["apps"] if by[a]["xy"]]
    if not pts:
        return None
    return (statistics.mean(p["X"] for p in pts), statistics.mean(p["Y"] for p in pts))


# --------------------------------------------------------------------------- SQLite

SCHEMA = """
CREATE TABLE sheets(sheet_no TEXT PRIMARY KEY, page INT, title TEXT, kind TEXT, level TEXT, frame TEXT, scale_den INT);
CREATE TABLE grids(label TEXT PRIMARY KEY, family TEXT, coord_mm REAL);
CREATE TABLE instances(id TEXT PRIMARY KEY, kind TEXT, floor TEXT, key_json TEXT, mark TEXT, mark_state TEXT,
                       type_json TEXT, how_json TEXT);
CREATE TABLE appearances(id TEXT PRIMARY KEY, instance_id TEXT, sheet_no TEXT, page INT, kind TEXT, bbox_json TEXT,
                         label TEXT, label_bbox_json TEXT, assoc_cost_mm REAL, measured_json TEXT, center_json TEXT,
                         inferred_from TEXT);
CREATE TABLE types(id INTEGER PRIMARY KEY, kind TEXT, mark TEXT, floor TEXT, B INT, D INT, notes_json TEXT,
                   sheet_no TEXT, bbox_json TEXT);
CREATE TABLE refs(id INTEGER PRIMARY KEY, sheet_no TEXT, bbox_json TEXT, detail TEXT, target TEXT, state TEXT);
CREATE TABLE conflicts(id INTEGER PRIMARY KEY, type TEXT, instance_id TEXT, sheet_no TEXT, detail_json TEXT,
                       evidence_json TEXT);
CREATE INDEX ix_app_inst ON appearances(instance_id);
CREATE INDEX ix_app_sheet ON appearances(sheet_no);
CREATE INDEX ix_inst_mark ON instances(mark);
"""


def save_db(res, path):
    import os
    if os.path.exists(path):
        os.remove(path)
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    J = lambda o: json.dumps(o, ensure_ascii=False)
    for s in res["sheets"]:
        con.execute("INSERT OR REPLACE INTO sheets VALUES(?,?,?,?,?,?,?)",
                    (s["sheet_no"], s["page"], s["title"], s["kind"], s.get("level"), s.get("frame"), s.get("scale_den")))
    for l, c in res["grids"].items():
        con.execute("INSERT INTO grids VALUES(?,?,?)", (l, res["grid_family"].get(l), c))
    a2i = {}
    for inst in res["instances"].values():
        con.execute("INSERT INTO instances VALUES(?,?,?,?,?,?,?,?)",
                    (inst["id"], inst["kind"], inst["floor"], J(inst["key"]), inst.get("mark"), inst.get("mark_state"),
                     J(inst.get("type")), J(inst["how"])))
        for a in inst["apps"]:
            a2i[a] = inst["id"]
    for a in res["appearances"]:
        con.execute("INSERT INTO appearances VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                    (a["id"], a2i.get(a["id"]), a["sheet"], a["page"], a["kind"], J(a["bbox"]), a["label"],
                     J(a["label_bbox"]), a["assoc_cost_mm"], J(a["measured"]), J(a["center"]), a.get("inferred_from")))
    for t in res["types"]:
        con.execute("INSERT INTO types(kind,mark,floor,B,D,notes_json,sheet_no,bbox_json) VALUES(?,?,?,?,?,?,?,?)",
                    (t["kind"], t["mark"], t["floor"], t["B"], t["D"], J(t["notes"]), t["sheet"], J(t["bbox"])))
    for r in res["references"]:
        con.execute("INSERT INTO refs(sheet_no,bbox_json,detail,target,state) VALUES(?,?,?,?,?)",
                    (r["sheet"], J(r["bbox"]), r["detail"], r["target"], r["state"]))
    for c in res["conflicts"]:
        con.execute("INSERT INTO conflicts(type,instance_id,sheet_no,detail_json,evidence_json) VALUES(?,?,?,?,?)",
                    (c["type"], c.get("instance"), c.get("sheet"), J(c.get("detail")), J(c.get("evidence"))))
    con.commit()
    con.close()
