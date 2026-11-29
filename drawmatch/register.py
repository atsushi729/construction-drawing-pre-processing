"""通り芯・レベル・寸法から、紙面座標→建物座標(mm)の変換を推定する。

方針
  1. 通り芯符号(円の中の文字)と、それに接する一点鎖線から通り芯の紙面位置を得る。
  2. 隣り合う通り芯の間にある寸法値の候補を集め、
     「紙面間隔 / 寸法値」がシート内で一定になる候補を採用する(縮尺の自己整合)。
  3. 寸法値と幾何が食い違う区間は矛盾として記録し、幾何側の値で座標を補う。
"""
from __future__ import annotations

import re
import statistics
from dataclasses import dataclass, field

from .extract import MM, PageData, Span

GRID_LABEL_RE = re.compile(r"^[A-Z]{1,2}\d{1,3}[a-z]?$|^[A-Z]$")
LEVEL_RE = re.compile(r"^(\d+|R|B\d+)FL$")
DIM_RE = re.compile(r"^\d{3,6}$")


def natural_key(label: str):
    m = re.match(r"^([A-Z]*)(\d*)", label)
    return (m.group(1), int(m.group(2)) if m.group(2) else 0, label)


def level_key(name: str):
    m = LEVEL_RE.match(name)
    v = m.group(1)
    if v == "R":
        return 10_000
    if v.startswith("B"):
        return -int(v[1:])
    return int(v)


@dataclass
class GridLine:
    label: str
    orient: str       # 'v'(紙面で縦線, x一定) / 'h'(横線, y一定)
    pos: float        # 紙面座標 (vならx, hならy)
    bubble: tuple


@dataclass
class AxisMap:
    """紙面座標 p と建物座標 c(mm) の関係: p = a + sign * s * c"""
    labels: list
    coords: dict          # label -> mm
    a: float
    s: float              # pt / mm
    sign: int
    method: str
    residual_mm: float
    issues: list = field(default_factory=list)
    lines: list = field(default_factory=list)   # 入力(label, 紙面位置)。再推定に使う
    axis: str = "x"

    def to_mm(self, p):
        return (p - self.a) / (self.sign * self.s)

    def to_pt(self, c):
        return self.a + self.sign * self.s * c

    def nearest(self, c, tol):
        best = min(self.labels, key=lambda l: abs(self.coords[l] - c))
        return best if abs(self.coords[best] - c) <= tol else None

    def bay(self, c):
        """c を挟む隣接通り芯の組を返す。"""
        ls = sorted(self.labels, key=lambda l: self.coords[l])
        for a, b in zip(ls, ls[1:]):
            if self.coords[a] <= c <= self.coords[b]:
                return a, b
        return None


def find_grid_lines(pd: PageData) -> tuple[list, list]:
    """(grids, callouts) を返す。callouts は [(circle, top_text, bottom_text)]。"""
    grids, callouts = [], []
    dashed = [s for s in pd.segs if s.dashed and s.orient in "hv"]
    for c in pd.circles:
        if not (2.5 * MM <= c.r <= 9 * MM):
            continue
        inside = [sp for sp in pd.spans if (sp.cx - c.cx) ** 2 + (sp.cy - c.cy) ** 2 < c.r ** 2]
        if len(inside) == 2:
            top, bot = sorted(inside, key=lambda s: s.cy)
            callouts.append((c, top.text, bot.text))
            continue
        if len(inside) != 1 or not GRID_LABEL_RE.match(inside[0].text):
            continue
        best, bestd = None, 1e9
        for sg in dashed:
            for (px, py) in ((sg.x0, sg.y0), (sg.x1, sg.y1)):
                d = ((px - c.cx) ** 2 + (py - c.cy) ** 2) ** 0.5
                if d < c.r * 1.8 and d < bestd:
                    best, bestd = sg, d
        if best is None:
            continue
        pos = best.x0 if best.orient == "v" else best.y0
        grids.append(GridLine(inside[0].text, best.orient, pos, (c.cx, c.cy)))
    return grids, callouts


def _dims_between(spans: list[Span], axis: str, p0: float, p1: float, cross_ref: float | None = None):
    lo, hi = min(p0, p1), max(p0, p1)
    margin = 0.05 * (hi - lo)
    out = []
    for sp in spans:
        if not DIM_RE.match(sp.text):
            continue
        c = sp.cx if axis == "x" else sp.cy
        if lo + margin < c < hi - margin:
            out.append(sp)
    return out


STD_DENS = (1, 2, 5, 10, 20, 25, 30, 50, 60, 100, 150, 200, 250, 300, 400, 500, 600, 1000)


def _std_err(s):
    den = MM / s
    return min(abs(den / d - 1) for d in STD_DENS)


def fit_axis(lines: list[tuple[str, float]], spans: list[Span], axis: str,
             prior_s: float | None, order_key=natural_key, tol=0.015) -> AxisMap | None:
    """lines: [(label, 紙面位置)]。axis: 寸法文字の位置を見る方向('x' or 'y')。"""
    if len(lines) < 2:
        return None
    lines = sorted(lines, key=lambda t: order_key(t[0]))
    labels = [l for l, _ in lines]
    ps = [p for _, p in lines]
    sign = 1 if ps[-1] > ps[0] else -1
    pair_cands = []
    for k in range(len(ps) - 1):
        gap = abs(ps[k + 1] - ps[k])
        cands = []
        for sp in _dims_between(spans, axis, ps[k], ps[k + 1]):
            v = int(sp.text)
            cands.append((gap / v, v, sp))
        pair_cands.append((gap, cands))
    ratios = [r for _, cs in pair_cands for r, _, _ in cs]
    issues = []
    # 縮尺の推定: 表題欄の縮尺があればそれを事前値に、なければ候補比の多数決
    if ratios:
        if prior_s:
            # 事前値(表題欄の縮尺や他シートとの合意)に合う寸法がなければ、事前値を信じる
            support = [r for r in ratios if abs(r / prior_s - 1) < 0.03]
            s_est = statistics.median(support) if support else prior_s
        else:
            s_est = None
        if s_est is None:
            # 多数決。同数なら標準的な縮尺(1/100, 1/150...)に近い方を優先
            best = max(ratios, key=lambda r: sum(abs(q / r - 1) < 0.02 for q in ratios) - (0 if _std_err(r) < 0.01 else 0.5))
            s_est = statistics.median([q for q in ratios if abs(q / best - 1) < 0.02])
    else:
        s_est = prior_s
    if not s_est:
        return None
    perp = (lambda sp: round(sp.y1, 1)) if axis == "x" else (lambda sp: round(sp.x1, 1))
    picks = []
    for gap, cands in pair_cands:
        pick = min(cands, key=lambda t: abs(t[0] / s_est - 1)) if cands else None
        picks.append(pick)
    # 寸法列(区間寸法が並ぶ行)の位置。整合した寸法の行だけを「この区間の寸法」とみなす
    rows = [perp(p[2]) for p in picks if p and abs(p[0] / s_est - 1) <= tol]
    values, consistent = [], []
    for k, (gap, cands) in enumerate(pair_cands):
        pick = picks[k]
        if pick and abs(pick[0] / s_est - 1) > tol:
            if rows:
                on_row = [c for c in cands if any(abs(perp(c[2]) - r) < 1.5 * MM for r in rows)]
                pick = min(on_row, key=lambda t: abs(t[0] / s_est - 1)) if on_row else None
            elif abs(pick[0] / s_est - 1) > 0.2:
                pick = None   # 寸法列が分からず値も大きく外れる文字は、この区間の寸法とみなさない
        if pick and abs(pick[0] / s_est - 1) <= tol:
            values.append(pick[1]); consistent.append((gap, pick[1]))
        else:
            geo = round(gap / s_est / 10) * 10
            values.append(geo)
            if pick:
                issues.append({"type": "dim_text_inconsistent", "between": [labels[k], labels[k + 1]],
                               "text": pick[1], "geometry_mm": geo, "bbox": pick[2].bbox})
            else:
                issues.append({"type": "dim_missing", "between": [labels[k], labels[k + 1]], "geometry_mm": geo})
    s = sum(g for g, _ in consistent) / sum(v for _, v in consistent) if consistent else s_est
    coords, c = {labels[0]: 0.0}, 0.0
    for k, v in enumerate(values):
        c += v
        coords[labels[k + 1]] = c
    a = statistics.mean(p - sign * s * coords[l] for l, p in lines)
    resid = max(abs(p - (a + sign * s * coords[l])) / s for l, p in lines)
    method = "dims" if consistent and not issues else ("dims+geometry" if consistent else "title_scale")
    return AxisMap(labels, coords, a, s, sign, method, resid, issues, lines, axis)


def refit_with_global(m: AxisMap, spans, global_coords: dict, order_key=natural_key, tol=0.01):
    """他シートと合意した通り芯座標から縮尺を求め直し、食い違う場合は再推定する。"""
    pts = [(global_coords[l], p) for l, p in m.lines if l in global_coords]
    if len(pts) < 2:
        return m, None
    cs = [c for c, _ in pts]
    ps = [p for _, p in pts]
    cm, pm = statistics.mean(cs), statistics.mean(ps)
    den = sum((c - cm) ** 2 for c in cs)
    if den == 0:
        return m, None
    s_g = abs(sum((c - cm) * (p - pm) for c, p in pts) / den)
    if abs(m.s / s_g - 1) <= tol:
        return m, None
    m2 = fit_axis(m.lines, spans, m.axis, s_g, order_key=order_key)
    return m2, {"type": "scale_corrected_by_other_sheets", "before_den": round(MM / m.s, 1),
                "after_den": round(MM / m2.s, 1)}


def register_plan(pd: PageData, prior_s):
    grids, callouts = find_grid_lines(pd)
    v = [(g.label, g.pos) for g in grids if g.orient == "v"]
    h = [(g.label, g.pos) for g in grids if g.orient == "h"]
    mx = fit_axis(v, pd.spans, "x", prior_s)
    my = fit_axis(h, pd.spans, "y", prior_s)
    # 片方の軸の寸法がすべて欠けていても、同じシートのもう一方の軸の縮尺を借りる
    if mx is None and my is not None:
        mx = fit_axis(v, pd.spans, "x", my.s)
    if my is None and mx is not None:
        my = fit_axis(h, pd.spans, "y", mx.s)
    return {"x": mx, "y": my, "grids": grids, "callouts": callouts}


def find_levels(pd: PageData):
    hs = [s for s in pd.segs if s.dashed and s.orient == "h"]
    out = []
    for sp in pd.spans:
        if not LEVEL_RE.match(sp.text):
            continue
        cands = [s for s in hs if s.x0 - 3 * MM <= sp.cx <= s.x1 + 3 * MM and -1.0 * MM <= s.y0 - sp.y1 <= 3 * MM]
        if cands:
            s = min(cands, key=lambda s: abs(s.y0 - sp.y1))
            out.append((sp.text, s.y0))
    return out


def register_elev(pd: PageData, prior_s):
    grids, callouts = find_grid_lines(pd)
    v = [(g.label, g.pos) for g in grids if g.orient == "v"]
    mu = fit_axis(v, pd.spans, "x", prior_s)
    levels = find_levels(pd)
    mz = fit_axis(levels, pd.spans, "y", prior_s, order_key=level_key)
    if mu is None and mz is not None:
        mu = fit_axis(v, pd.spans, "x", mz.s)
    if mz is None and mu is not None:
        mz = fit_axis(levels, pd.spans, "y", mu.s, order_key=level_key)
    issues = []
    if mu and mz and abs(mu.s / mz.s - 1) > 0.02:
        issues.append({"type": "scale_inconsistent", "u": mu.s, "z": mz.s})
    return {"u": mu, "z": mz, "grids": grids, "callouts": callouts, "issues": issues}
