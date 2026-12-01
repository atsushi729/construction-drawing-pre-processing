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

# 符号。梁は天端レベルを括弧書きで添えることがある: G22(+490), B50A(-10~-1210)
MARK_RE = re.compile(r"^((C|G|B|FG|FB|FCG|FCB|CG|SC|S)\d+[A-Za-z]?)(?:\(([+\-]?\d+(?:~[+\-]?\d+)?)\))?$")


def mark_kind(text: str):
    m = MARK_RE.match(text)
    if not m:
        return None
    p = m.group(2)
    if p in ("C", "SC"):
        return "column"
    if p in ("G", "B", "FG", "FB", "FCG", "FCB", "CG"):
        return "beam"
    return "slab"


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
