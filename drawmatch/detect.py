"""部材(柱・梁)の検出と、符号文字の紐付け。

柱: 塗りつぶし矩形(伏図・軸組図)
梁: 伏図では平行な実線2本の組、軸組図では横長の塗りつぶし矩形
符号の紐付け: 種別ごとに「符号→部材」の距離をコストとしたハンガリアン法(1対1)。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from .extract import MM, PageData

# 符号。梁は天端レベルを括弧書きで添えることがある: G22(+490), B50A(-10~-1210), G2 (±0)
# 基礎(F1)は基礎下端レベルやラップルコンクリートの厚さを添えることがある: F23 <+640>, F21(t=500)
# 鉄骨は SC/SP(柱)、SG(梁)
MARK_RE = re.compile(r"^((C|G|B|FG|FB|FCG|FCB|CG|CB|SC|SP|SG|S|F)\d+[A-Za-z]?)"
                     r"(?:\s?(?:\(([+\-±]?\d+(?:~[+\-±]?\d+)?)\)|<[^>]*>|\(t=\d+\)))?$")


def mark_kind(text: str):
    m = MARK_RE.match(text)
    if not m:
        return None
    p = m.group(2)
    if p in ("C", "SC", "SP"):
        return "column"
    if p in ("G", "B", "FG", "FB", "FCG", "FCB", "CG", "CB", "SG"):
        return "beam"
    return "slab"


def mark_prefix(mark: str) -> str:
    return re.match(r"^[A-Z]*", mark).group(0)


# 小梁の符号。大梁(G, FG…)は柱の間に架かり通り芯上にあるが、小梁は通り芯から外れることがある
SMALL_BEAM_PREFIX = ("B", "FB", "CB")


def mark_name(text: str) -> str:
    """括弧書きの天端レベルを除いた符号(G22(+490) → G22)。"""
    m = MARK_RE.match(text)
    return m.group(1) if m else text


@dataclass
class Member:
    kind: str
    bbox: list                 # 紙面座標
    center_mm: dict            # 建物座標
    measured: dict             # 図面から測った寸法(mm)
    key: tuple | None          # 位置キー
    floor: str | None          # 柱=階(story), 梁=レベル
    label: str | None = None
    label_bbox: list | None = None
    assoc_cost_mm: float | None = None
    orient: str | None = None   # 梁の向き 'h' / 'v'（紙面上）
    notes: list = field(default_factory=list)


def _pt_rect_dist(x, y, r):
    dx = max(r[0] - x, 0, x - r[2])
    dy = max(r[1] - y, 0, y - r[3])
    return (dx * dx + dy * dy) ** 0.5


def _label_cost(sp, m: Member, vertical_text_used: bool):
    """符号と部材の距離(紙面mm)。梁は端部15%を除いた中央部までの距離とし、
    縦書き符号を使うシートでは文字の向きと梁の向きが合わない組に罰則を足す。"""
    r = m.bbox
    if m.kind == "beam" and m.orient in ("h", "v"):
        if m.orient == "h":
            d = 0.15 * (r[2] - r[0]); r = [r[0] + d, r[1], r[2] - d, r[3]]
        else:
            d = 0.15 * (r[3] - r[1]); r = [r[0], r[1] + d, r[2], r[3] - d]
    c = _pt_rect_dist(sp.cx, sp.cy, r) / MM
    if m.kind == "beam" and m.key:
        # 符号の慣習: G=大梁(通り芯上), B=小梁(通り芯外)。慣習に合わない組に罰則
        on_grid = not any(ch in m.key[2] for ch in "~@")
        prefix = re.match(r"^[A-Z]+", sp.text).group(0)
        if (prefix == "G" and not on_grid) or (prefix == "B" and on_grid):
            c += 6.0
    if m.kind == "beam" and vertical_text_used and m.orient in ("h", "v"):
        if (m.orient == "v") != sp.vertical:
            c += 1.5   # 向きの不一致は弱い罰則(慣習が混在する図面もあるため)
    return c


def associate_labels(members: list[Member], pd: PageData, gate_mm=9.0, method="hungarian"):
    """符号文字を部材に割り当てる。gate_mm は紙面上の距離(mm)。"""
    labels = [sp for sp in pd.spans if mark_kind(sp.text) in ("column", "beam")]
    vertical_used = any(sp.vertical for sp in labels)
    for kind in ("column", "beam"):
        ms = [m for m in members if m.kind == kind]
        ls = [sp for sp in labels if mark_kind(sp.text) == kind]
        if not ms or not ls:
            continue
        C = np.array([[_label_cost(sp, m, vertical_used) for m in ms] for sp in ls])
        if method == "greedy":
            # 比較用: 各符号を最も近い部材へ。部材側の重複は近い方を残す
            best = {}
            for li, sp in enumerate(ls):
                mi = int(np.argmin(C[li]))
                if C[li, mi] <= gate_mm and (mi not in best or C[li, mi] < C[best[mi], mi]):
                    best[mi] = li
            pairs = [(li, mi) for mi, li in best.items()]
        else:
            big = 1e6
            Cg = np.where(C <= gate_mm, C, big)
            rows, cols = linear_sum_assignment(Cg)
            pairs = [(r, c) for r, c in zip(rows, cols) if Cg[r, c] < big]
        for li, mi in pairs:
            ms[mi].label = mark_name(ls[li].text)
            ms[mi].label_bbox = ls[li].bbox
            ms[mi].assoc_cost_mm = round(float(C[li, mi]), 2)


def _envelope(mx, my, margin_mm=700):
    xs = [mx.to_pt(c) for c in mx.coords.values()]
    ys = [my.to_pt(c) for c in my.coords.values()]
    mxm, mym = margin_mm * mx.s, margin_mm * my.s
    return (min(xs) - mxm, min(ys) - mym, max(xs) + mxm, max(ys) + mym)


def _inside(r, env):
    return r[0] >= env[0] and r[1] >= env[1] and r[2] <= env[2] and r[3] <= env[3]


def detect_plan(pd: PageData, reg, level: str, column_story: str | None, grid_tol=400):
    mx, my = reg["x"], reg["y"]
    if not mx or not my:
        return []
    env = _envelope(mx, my)
    out = []
    # 柱
    for b in pd.boxes:
        if not b.filled or not _inside(b.bbox, env):
            continue
        w, h = b.w / mx.s, b.h / my.s
        if not (200 <= w <= 1600 and 200 <= h <= 1600):
            continue
        X, Y = mx.to_mm(b.cx), my.to_mm(b.cy)
        gx, gy = mx.nearest(X, grid_tol), my.nearest(Y, grid_tol)
        key = ("column", column_story, gx, gy) if gx and gy else None
        out.append(Member("column", b.bbox, {"X": round(X), "Y": round(Y)},
                          {"B": round(w), "D": round(h)}, key, column_story))
    # 梁: 平行2本線
    segs = [s for s in pd.segs if not s.dashed and s.orient in "hv"
            and _inside([min(s.x0, s.x1), min(s.y0, s.y1), max(s.x0, s.x1), max(s.y0, s.y1)], env)]
    for orient in ("h", "v"):
        ss = [s for s in segs if s.orient == orient and s.length > 1000 * mx.s]
        if orient == "h":
            ss.sort(key=lambda s: s.y0)
            along = lambda s: (s.x0, s.x1)
            off = lambda s: s.y0
            amap, omap = mx, my
        else:
            ss.sort(key=lambda s: s.x0)
            along = lambda s: (s.y0, s.y1)
            off = lambda s: s.x0
            amap, omap = my, mx
        used = set()
        for i, s1 in enumerate(ss):
            if i in used:
                continue
            a0, a1 = along(s1)
            for j in range(i + 1, len(ss)):
                if j in used:
                    continue
                s2 = ss[j]
                gap_mm = abs(off(s2) - off(s1)) / omap.s
                if gap_mm > 900:
                    break
                b0, b1 = along(s2)
                ov = min(a1, b1) - max(a0, b0)
                if gap_mm >= 150 and ov > 0.8 * min(a1 - a0, b1 - b0):
                    used.update((i, j))
                    lo, hi = max(a0, b0), min(a1, b1)
                    oc = omap.to_mm((off(s1) + off(s2)) / 2)
                    c0, c1 = sorted((amap.to_mm(lo), amap.to_mm(hi)))
                    if orient == "h":
                        bbox = [lo, min(off(s1), off(s2)), hi, max(off(s1), off(s2))]
                        center = {"X": round((c0 + c1) / 2), "Y": round(oc)}
                    else:
                        bbox = [min(off(s1), off(s2)), lo, max(off(s1), off(s2)), hi]
                        center = {"X": round(oc), "Y": round((c0 + c1) / 2)}
                    line = omap.nearest(oc, 200)
                    ga = amap.nearest(c0, 1000) if amap.bay(c0 + 1) is None else amap.bay(c0 + 1)[0]
                    gb = amap.bay(c1 - 1)[1] if amap.bay(c1 - 1) else amap.nearest(c1, 1000)
                    if line:
                        key = ("beam", level, line, ga, gb)
                    else:
                        bay = omap.bay(oc)
                        key = ("beam", level, f"{bay[0]}~{bay[1]}" if bay else f"@{round(oc)}", ga, gb)
                    out.append(Member("beam", bbox, center, {"B": round(gap_mm)}, key, level, orient=orient))
                    break
    return out


def _series(label: str) -> str:
    return re.match(r"^[A-Z]*\d*(.*)$", label).group(1)


def _nearest(m, c, tol, series=None):
    """c に最も近い通り芯。series の通り芯を優先し、tol 以内になければ他の系列も見る。"""
    groups = [[l for l in m.labels if _series(l) == series], m.labels] if series is not None else [m.labels]
    for ls in groups:
        if ls:
            best = min(ls, key=lambda l: abs(m.coords[l] - c))
            if abs(m.coords[best] - c) <= tol:
                return best
    return None


def _bay(m, c, series=None):
    """c を挟む隣り合う通り芯。series の通り芯だけで挟めればそれを使う。"""
    groups = [[l for l in m.labels if _series(l) == series], m.labels] if series is not None else [m.labels]
    for ls in groups:
        ls = sorted(ls, key=lambda l: m.coords[l])
        for a, b in zip(ls, ls[1:]):
            if m.coords[a] <= c <= m.coords[b]:
                return a, b
    return None


def _between(m, c, labels):
    """labels(通り芯)のうち、c を挟む隣り合う2本。"""
    ls = sorted(labels, key=lambda l: m.coords[l])
    for a, b in zip(ls, ls[1:]):
        if m.coords[a] <= c <= m.coords[b]:
            return a, b
    return None


def _region_series(mx, my, X, Y, margin=1500):
    """点(X, Y)を含む建物の通り芯の系列。系列ごとの通り芯が囲む範囲(margin だけ広げる)に
    点が入る系列のうち、範囲が最も狭いもの。なければ None(全系列を使う)。"""
    best = None
    for sr in {_series(l) for l in mx.labels} & {_series(l) for l in my.labels}:
        xs = [mx.coords[l] for l in mx.labels if _series(l) == sr]
        ys = [my.coords[l] for l in my.labels if _series(l) == sr]
        if len(xs) < 2 or len(ys) < 2:
            continue
        if min(xs) - margin <= X <= max(xs) + margin and min(ys) - margin <= Y <= max(ys) + margin:
            area = (max(xs) - min(xs)) * (max(ys) - min(ys))
            if best is None or area < best[0]:
                best = (area, sr)
    return best[1] if best else None


def detect_plan_by_marks(pd: PageData, reg, level: str, column_story: str | None,
                         col_tol=1800, beam_tol=1200) -> list[Member]:
    """符号の文字と通り芯から柱・梁を決める。柱や梁が閉じた図形で描かれず、壁の線と重なる
    CAD図面向け。柱の符号は通り芯の交点の近く、梁の符号は梁が載る通り芯のすぐ脇
    (横書き=横方向の梁、縦書き=縦方向の梁)のスパン中ほどにある前提。
    建物ごとに通り芯の系列(X1a, X1b…)が分かれる図面では、同じ系列の通り芯を優先する。
    梁のスパンは、その通りに柱があれば柱のある通り芯で区切る(梁は柱と柱の間に架かるため)。"""
    mx, my = reg["x"], reg["y"]
    if not mx or not my:
        return []
    env = _envelope(mx, my, margin_mm=2000)   # 端の通り芯の柱の符号は、交点の右上で通り芯の外にはみ出す
    out = []
    cols_on = {}   # 通り芯 -> その通り上で柱がある、直交する通り芯
    marks = [sp for sp in pd.spans if mark_kind(sp.text) in ("column", "beam") and _inside(sp.bbox, env)]
    for sp in sorted(marks, key=lambda sp: mark_kind(sp.text) != "column"):   # 柱を先に決める
        kind = mark_kind(sp.text)
        X, Y = mx.to_mm(sp.cx), my.to_mm(sp.cy)
        mark = mark_name(sp.text)
        sr = _region_series(mx, my, X, Y)
        if kind == "column":
            if sp.vertical:
                continue
            gy = _nearest(my, Y, col_tol, sr)
            gx = _nearest(mx, X, col_tol, sr)
            if gx and gy:
                key = ("column", column_story, gx, gy)
                cx, cy = mx.coords[gx], my.coords[gy]
                cols_on.setdefault(gx, set()).add(gy)
                cols_on.setdefault(gy, set()).add(gx)
            else:
                key, cx, cy = None, X, Y
            px, py = mx.to_pt(cx), my.to_pt(cy)
            bbox = [min(px, sp.x0), min(py, sp.y0), max(px, sp.x1), max(py, sp.y1)]
            m = Member("column", bbox, {"X": round(cx), "Y": round(cy)}, {}, key, column_story)
        else:
            # 横書き: 横方向(X方向)の梁で、Y通りの脇に符号がある。縦書きはその逆
            amap, omap, a, o = (mx, my, X, Y) if not sp.vertical else (my, mx, Y, X)
            line = _nearest(omap, o, beam_tol, sr)
            span = _between(amap, a, cols_on.get(line, ())) or _bay(amap, a, sr)
            if span is None:
                continue
            if line:
                key = ("beam", level, line, *span)
                oc = omap.coords[line]
            else:
                bay = _bay(omap, o, sr)
                key = ("beam", level, f"{bay[0]}~{bay[1]}" if bay else f"@{round(o)}", *span)
                oc = o
            c0, c1 = amap.coords[span[0]], amap.coords[span[1]]
            p0, p1, po = amap.to_pt(c0), amap.to_pt(c1), omap.to_pt(oc)
            if not sp.vertical:
                bbox = [min(p0, p1), min(po, sp.y0), max(p0, p1), max(po, sp.y1)]
                center = {"X": round((c0 + c1) / 2), "Y": round(oc)}
            else:
                bbox = [min(po, sp.x0), min(p0, p1), max(po, sp.x1), max(p0, p1)]
                center = {"X": round(oc), "Y": round((c0 + c1) / 2)}
            m = Member("beam", bbox, center, {}, key, level, orient="v" if sp.vertical else "h")
        m.label, m.label_bbox = mark, sp.bbox
        m.assoc_cost_mm = round(_pt_rect_dist(sp.cx, sp.cy, m.bbox) / MM, 2)
        out.append(m)
    return out


def detect_plan_members(pd: PageData, reg, level: str, column_story: str | None) -> list[Member]:
    """伏図の部材。図形で柱が見つからない図面(柱の符号の半分未満、または柱がなく梁の符号だけある)
    では、符号の文字から決める。
    図形から検出したときは、符号の割り当て(associate_labels)が別に要る。"""
    members = detect_plan(pd, reg, level, column_story)
    n_marks = sum(mark_kind(sp.text) == "column" and not sp.vertical for sp in pd.spans)
    n_cols = sum(m.kind == "column" for m in members)
    # 柱を描かない基礎梁の伏図では、柱の符号も図形の柱もなく、梁の符号だけがある
    beams_only = n_marks == 0 and n_cols == 0 and any(mark_kind(sp.text) == "beam" for sp in pd.spans)
    if (n_marks and n_cols < 0.5 * n_marks) or beams_only:
        return detect_plan_by_marks(pd, reg, level, column_story)
    return members


def detect_elev_by_marks(pd: PageData, reg, frame: str, frame_axis: str, col_tol=1800, beam_tol=1200):
    """軸組図の柱・梁を符号の文字から決める。柱の符号は柱の脇の階の途中、梁の符号は梁が載る階の線の
    すぐ上(基礎梁は下)にある前提。梁のスパンは、この図で柱がある通り芯で区切る。"""
    mu, mz = reg["u"], reg["z"]
    if not mu or not mz:
        return []
    env = _envelope(mu, mz, margin_mm=2000)
    lvls = sorted(mz.coords.items(), key=lambda t: t[1])   # [(階, z)]
    sr = _series(frame)
    marks = [sp for sp in pd.spans if mark_kind(sp.text) in ("column", "beam") and not sp.vertical
             and _inside(sp.bbox, env)]
    out, col_grids = [], set()
    for sp in sorted(marks, key=lambda sp: mark_kind(sp.text) != "column"):   # 柱を先に決める
        U, Z = mu.to_mm(sp.cx), mz.to_mm(sp.cy)
        if mark_kind(sp.text) == "column":
            g = _nearest(mu, U, col_tol, sr)
            below = [(n, z) for n, z in lvls if z <= Z]
            story = below[-1][0][:-1] if below and len(below) < len(lvls) else None   # "2FL" -> "2F"
            if g:
                col_grids.add(g)
            key = ("column", story) + ((g, frame) if frame_axis == "X" else (frame, g)) if g and story else None
            uc = mu.coords[g] if g else U
            pu = mu.to_pt(uc)
            bbox = [min(pu, sp.x0), sp.y0, max(pu, sp.x1), sp.y1]
            m = Member("column", bbox, {"U": round(uc), "Z": round(Z)}, {}, key, story)
        else:
            lv = min(lvls, key=lambda t: abs(t[1] - Z))
            if abs(lv[1] - Z) > beam_tol:
                continue
            span = _between(mu, U, col_grids) or _bay(mu, U, sr)
            if span is None:
                continue
            key = ("beam", lv[0], frame, *span)
            p0, p1, pz = mu.to_pt(mu.coords[span[0]]), mu.to_pt(mu.coords[span[1]]), mz.to_pt(lv[1])
            bbox = [min(p0, p1), min(pz, sp.y0), max(p0, p1), max(pz, sp.y1)]
            m = Member("beam", bbox, {"U": round((mu.coords[span[0]] + mu.coords[span[1]]) / 2), "Z": round(lv[1])},
                       {}, key, lv[0], orient="h")
        m.label, m.label_bbox = mark_name(sp.text), sp.bbox
        m.assoc_cost_mm = round(_pt_rect_dist(sp.cx, sp.cy, m.bbox) / MM, 2)
        out.append(m)
    return out


def detect_elev_members(pd: PageData, reg, frame: str, frame_axis: str, levels_order: list) -> list[Member]:
    """軸組図の部材。図形で柱が見つからない図面では、符号の文字から決める(detect_plan_members と同じ基準)。"""
    members = detect_elev(pd, reg, frame, frame_axis, levels_order)
    n_marks = sum(mark_kind(sp.text) == "column" and not sp.vertical for sp in pd.spans)
    n_cols = sum(m.kind == "column" for m in members)
    beams_only = n_marks == 0 and n_cols == 0 and any(mark_kind(sp.text) == "beam" for sp in pd.spans)
    if (n_marks and n_cols < 0.5 * n_marks) or beams_only:
        return detect_elev_by_marks(pd, reg, frame, frame_axis)
    return members


def detect_elev(pd: PageData, reg, frame: str, frame_axis: str, levels_order: list, grid_tol=400):
    """frame_axis: 横方向に並ぶ通りの系統('X' or 'Y')。"""
    mu, mz = reg["u"], reg["z"]
    if not mu or not mz:
        return []
    env = _envelope(mu, mz)
    lvls = sorted(mz.coords.items(), key=lambda t: t[1])  # [(name, z)]
    out = []
    for b in pd.boxes:
        if not b.filled or not _inside(b.bbox, env):
            continue
        w, h = b.w / mu.s, b.h / mz.s
        u0, u1 = sorted((mu.to_mm(b.x0), mu.to_mm(b.x1)))
        z0, z1 = sorted((mz.to_mm(b.y0), mz.to_mm(b.y1)))
        if h > w:   # 柱
            g = mu.nearest((u0 + u1) / 2, grid_tol)
            story = None
            best = 0
            for (n0, za), (n1, zb) in zip(lvls, lvls[1:]):
                ov = min(z1, zb) - max(z0, za)
                if ov > best:
                    best, story = ov, n0[:-1]   # "2FL" -> "2F"
            if g is None or story is None:
                key = None
            else:
                key = ("column", story) + ((g, frame) if frame_axis == "X" else (frame, g))
            meas = {"B" if frame_axis == "X" else "D": round(w)}
            out.append(Member("column", b.bbox, {"U": round((u0 + u1) / 2), "Z": round((z0 + z1) / 2)},
                              meas, key, story))
        else:       # 梁
            lv = min(lvls, key=lambda t: abs(t[1] - z1))
            level = lv[0] if abs(lv[1] - z1) < 300 else None
            ga = mu.bay(u0 + 1)[0] if mu.bay(u0 + 1) else None
            gb = mu.bay(u1 - 1)[1] if mu.bay(u1 - 1) else None
            key = ("beam", level, frame, ga, gb) if level and ga and gb else None
            out.append(Member("beam", b.bbox, {"U": round((u0 + u1) / 2), "Z": round(z1)},
                              {"D": round(h)}, key, level, orient="h"))
    return out
