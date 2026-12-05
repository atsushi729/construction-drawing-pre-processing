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
from collections import Counter
from dataclasses import dataclass, field

from .extract import MM, PageData, Span

GRID_LABEL_RE = re.compile(r"^[A-Z]{1,2}\d{1,3}[a-z]?$|^[A-Z]$")
LEVEL_RE = re.compile(r"^(\d+|R|B\d+)FL$")
OFFSET_LEVEL_RE = re.compile(r"^((?:\d+|R|B\d+)FL)([+\-]\d{3,5})$")   # 1FL+3050: 1FL から 3050mm 上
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
    extent: tuple = None   # 線の範囲 (vならy, hならxの (lo, hi))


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
    by_position: bool = False                   # 通り芯を紙面の並び順に並べたか
    ratios: list = field(default_factory=list)  # 寸法の候補から求めた縮尺(pt/mm)の候補。軸どうしの照合に使う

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


def _line_runs(segs, orient, gap=10 * MM, tol=0.1):
    """同じ位置にある縦(横)線を、隙間 gap 以下ならつないで1本の線(pos, lo, hi)にまとめる。
    一点鎖線を短い実線の繰り返しで出力したCAD図面でも、1本の通り芯として扱える。"""
    key = (lambda s: s.x0) if orient == "v" else (lambda s: s.y0)
    span = (lambda s: (s.y0, s.y1)) if orient == "v" else (lambda s: (s.x0, s.x1))
    groups = []   # 位置ごとのまとまり
    for s in sorted((s for s in segs if s.orient == orient), key=key):
        if groups and key(s) - groups[-1][-1][0] <= tol:
            groups[-1].append((key(s), *span(s)))
        else:
            groups.append([(key(s), *span(s))])
    runs = []
    for g in groups:
        pos = statistics.median(p for p, _, _ in g)
        cur = None
        for _, lo, hi in sorted(g, key=lambda t: t[1]):
            if cur and lo <= cur[2] + gap:
                cur[2] = max(cur[2], hi)
            else:
                cur = [pos, lo, hi]
                runs.append(cur)
    return [tuple(r) for r in runs]


def _solid_grid_candidates(c, runs_v, runs_h, reach=10 * MM, min_len=20 * MM):
    """丸の中心を通り、丸のすぐ外から伸びる長い実線の候補(通り芯を実線で描く図面向け)を近い順に返す。
    端点が寸法線などで丸から少し離れていてもよい。各候補は (距離, 向き, 位置, (lo, hi), 側)。
    側は線が丸より座標の大きい側(下・右)にあれば +1、小さい側なら -1。"""
    out = []
    for orient, runs in (("v", runs_v), ("h", runs_h)):
        for pos, lo, hi in runs:
            along = c.cy if orient == "v" else c.cx
            cross = c.cx if orient == "v" else c.cy
            if abs(pos - cross) > 0.12 * c.r or hi - lo < min_len:
                continue
            d = min(abs(lo - along), abs(hi - along))
            if (lo < along < hi) or d > c.r + reach:
                continue   # 丸を突き抜ける線や、遠く離れた線は除く
            out.append((d, orient, pos, (lo, hi), 1 if lo >= along else -1))
    return sorted(out, key=lambda t: t[0])


def find_grid_lines(pd: PageData) -> tuple[list, list]:
    """(grids, callouts) を返す。callouts は [(circle, top_text, bottom_text)]。"""
    grids, callouts = [], []
    dashed = [s for s in pd.segs if s.dashed and s.orient in "hv"]
    runs_v = runs_h = None
    pending = []   # 実線の候補から選ぶ丸: (丸, 符号, 候補)
    for c in pd.circles:
        if not (1.5 * MM <= c.r <= 9 * MM):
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
        if best is not None:
            pos = best.x0 if best.orient == "v" else best.y0
            ext = (best.y0, best.y1) if best.orient == "v" else (best.x0, best.x1)
            grids.append(GridLine(inside[0].text, best.orient, pos, (c.cx, c.cy), ext))
            continue
        if runs_v is None:
            solid = [s for s in pd.segs if not s.dashed]
            runs_v, runs_h = _line_runs(solid, "v"), _line_runs(solid, "h")
        if cands := _solid_grid_candidates(c, runs_v, runs_h):
            pending.append((c, inside[0].text, cands))
    # 丸の両側に候補の線がある場合(図を上下に並べ、丸のすぐ先から次の図の通り芯が始まる軸組図など)は、
    # 片側にしか候補がない丸で多かった向き(線が丸のどちら側に伸びるか)の線を選ぶ
    side_votes = Counter((cs[0][1], cs[0][4]) for _, _, cs in pending if len({(t[1], t[4]) for t in cs}) == 1)
    for c, label, cands in pending:
        pick = cands[0]
        if len({(t[1], t[4]) for t in cands}) > 1:
            o = pick[1]
            major = max((1, -1), key=lambda sd: side_votes[(o, sd)])
            if side_votes[(o, major)] > side_votes[(o, -major)]:
                pick = next((t for t in cands if t[1] == o and t[4] == major), pick)
        grids.append(GridLine(label, pick[1], pick[2], (c.cx, c.cy), pick[3]))
    return grids, callouts


def _dims_between(spans: list[Span], axis: str, p0: float, p1: float, cross_ref: float | None = None):
    lo, hi = min(p0, p1), max(p0, p1)
    margin = 0.05 * (hi - lo)
    out = []
    for sp in spans:
        if not DIM_RE.match(sp.text) or (axis == "x" and sp.vertical):
            continue   # 横方向の寸法は横書き。縦書きの数字(開口の寸法など)は除く
        c = sp.cx if axis == "x" else sp.cy
        if lo + margin < c < hi - margin:
            out.append(sp)
    return out


STD_DENS = (1, 2, 5, 10, 20, 25, 30, 50, 60, 100, 150, 200, 250, 300, 400, 500, 600, 1000)


def _std_err(s):
    den = MM / s
    return min(abs(den / d - 1) for d in STD_DENS)


def _series(label: str) -> str:
    """通り芯符号の系列(X1a → 'a', X1 → '')。"""
    m = re.match(r"^[A-Z]*\d*(.*)$", label)
    return m.group(1)


def _majority_scale(ratios):
    """縮尺の候補の多数決。同数なら標準的な縮尺(1/100, 1/150...)に近い方を優先。"""
    if not ratios:
        return None
    best = max(ratios, key=lambda r: sum(abs(q / r - 1) < 0.02 for q in ratios) - (0 if _std_err(r) < 0.01 else 0.5))
    return statistics.median([q for q in ratios if abs(q / best - 1) < 0.02])


def fit_axis(lines: list[tuple[str, float]], spans: list[Span], axis: str,
             prior_s: float | None, order_key=natural_key, tol=0.015, by_position=False,
             trust_prior=False) -> AxisMap | None:
    """lines: [(label, 紙面位置)]。axis: 寸法文字の位置を見る方向('x' or 'y')。
    trust_prior: 事前値の縮尺を、寸法の多数決で置き換えない(他の軸と合意した縮尺を渡すとき)。"""
    if len(lines) < 2:
        return None
    if by_position:
        # 紙面の並び順に並べ、符号の順(X1→X2…)に多く合う向きを正とする。
        # X1a, X1b のように系列の違う通り芯が混ざると、符号の順と紙面の並びが一致しないため
        lines = sorted(lines, key=lambda t: t[1])
        up = sum(order_key(a[0]) < order_key(b[0]) for a, b in zip(lines, lines[1:]))
        if up < len(lines) - 1 - up:
            lines.reverse()
    else:
        lines = sorted(lines, key=lambda t: order_key(t[0]))
    labels = [l for l, _ in lines]
    ps = [p for _, p in lines]
    sign = 1 if ps[-1] > ps[0] else -1
    # 寸法を探す通り芯の組。X1a, X1b… のように系列(末尾の英小文字)が複数あれば、系列ごとに隣り合う組を見る
    # (棟ごとに通り芯の系列があり、寸法列も系列ごとに別の行に書かれるため)
    series = [_series(l) for l in labels]
    if by_position and len(set(series)) > 1:
        pairs = []
        for sr in dict.fromkeys(series):
            idx = [k for k, x in enumerate(series) if x == sr]
            pairs += list(zip(idx, idx[1:]))
        pairs.sort(key=lambda t: t[1])
    else:
        pairs = [(k, k + 1) for k in range(len(ps) - 1)]
    pair_cands = []
    for i, j in pairs:
        gap = abs(ps[j] - ps[i])
        cands = []
        for sp in _dims_between(spans, axis, ps[i], ps[j]):
            v = int(sp.text)
            cands.append((gap / v, v, sp))
        pair_cands.append((gap, cands))
    # 縮尺の候補。同じ区間にある同じ縮尺の文字(窓ごとの開口寸法など)は1票にまとめる
    ratios = []
    for _, cs in pair_cands:
        uniq = []
        for r, _, _ in cs:
            if not any(abs(r / q - 1) < 0.02 for q in uniq):
                uniq.append(r)
        ratios += uniq
    issues = []
    # 縮尺の推定: 表題欄の縮尺があればそれを事前値に、なければ候補比の多数決
    if ratios:
        # 多数決。同数なら標準的な縮尺(1/100, 1/150...)に近い方を優先
        best = max(ratios, key=lambda r: sum(abs(q / r - 1) < 0.02 for q in ratios) - (0 if _std_err(r) < 0.01 else 0.5))
        majority = [q for q in ratios if abs(q / best - 1) < 0.02]
        if prior_s:
            # 事前値(表題欄の縮尺や他シートとの合意)に合う寸法がなければ、事前値を信じる。
            # ただし、事前値に合う寸法より多くの寸法が別の縮尺で一致するなら、そちらを採る
            # (A1の原図をA3に縮小して出力したPDFでは、表題欄の縮尺が実際の約2倍の細かさになる)
            support = [r for r in ratios if abs(r / prior_s - 1) < 0.03]
            if not trust_prior and len(majority) >= 2 and len(majority) > len(support):
                s_est = statistics.median(majority)
                issues.append({"type": "scale_differs_from_title", "title_den": round(MM / prior_s, 1),
                               "dims_den": round(MM / s_est, 1)})
            else:
                s_est = statistics.median(support) if support else prior_s
        else:
            s_est = statistics.median(majority)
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
        i, j = pairs[k]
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
                issues.append({"type": "dim_text_inconsistent", "between": [labels[i], labels[j]],
                               "text": pick[1], "geometry_mm": geo, "bbox": pick[2].bbox})
            else:
                issues.append({"type": "dim_missing", "between": [labels[i], labels[j]], "geometry_mm": geo})
    s = sum(g for g, _ in consistent) / sum(v for _, v in consistent) if consistent else s_est
    prev = {j: (i, v) for (i, j), v in zip(pairs, values)}
    coords = {labels[0]: 0.0}
    for j in range(1, len(labels)):
        if j in prev:
            i, v = prev[j]
            coords[labels[j]] = coords[labels[i]] + v
        else:   # 系列の最初の通り芯: 他の系列との位置関係は紙面の距離から求める
            coords[labels[j]] = round(sign * (ps[j] - ps[0]) / s / 10) * 10
    a = statistics.mean(p - sign * s * coords[l] for l, p in lines)
    resid = max(abs(p - (a + sign * s * coords[l])) / s for l, p in lines)
    dim_issues = [i for i in issues if i["type"].startswith("dim_")]
    method = "dims" if consistent and not dim_issues else ("dims+geometry" if consistent else "title_scale")
    return AxisMap(labels, coords, a, s, sign, method, resid, issues, lines, axis, by_position, ratios)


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
    m2 = fit_axis(m.lines, spans, m.axis, s_g, order_key=order_key, by_position=m.by_position)
    return m2, {"type": "scale_corrected_by_other_sheets", "before_den": round(MM / m.s, 1),
                "after_den": round(MM / m2.s, 1)}


def _grid_positions(grids, orient):
    """通り芯ごとの紙面位置。両端に符号がある通り芯は1本にまとめる。"""
    pos = {}
    for g in grids:
        if g.orient == orient:
            pos.setdefault(g.label, []).append(g.pos)
    return [(l, statistics.median(ps)) for l, ps in pos.items()]


def register_plan(pd: PageData, prior_s):
    grids, callouts = find_grid_lines(pd)
    v, h = _grid_positions(grids, "v"), _grid_positions(grids, "h")
    mx = fit_axis(v, pd.spans, "x", prior_s, by_position=True)
    my = fit_axis(h, pd.spans, "y", prior_s, by_position=True)
    # 片方の軸の寸法がすべて欠けていても、同じシートのもう一方の軸の縮尺を借りる
    if mx is None and my is not None:
        mx = fit_axis(v, pd.spans, "x", my.s, by_position=True)
    if my is None and mx is not None:
        my = fit_axis(h, pd.spans, "y", mx.s, by_position=True)
    return {"x": mx, "y": my, "grids": grids, "callouts": callouts}


def find_level_lines(pd: PageData, min_len=30 * MM):
    """階の文字(2FL など)と、その階を示す水平線。(階, 紙面のy, 線の左端, 右端) を返す。
    破線が文字のすぐ下にあればそれを使う。なければ、文字の下端に沿って伸びる長い実線を使う
    (CAD図面では階の線を実線で描き、文字を線の上に載せることが多い)。"""
    hs = [s for s in pd.segs if s.dashed and s.orient == "h"]
    runs = None
    out = []
    for sp in pd.spans:
        if not (LEVEL_RE.match(sp.text) or OFFSET_LEVEL_RE.match(sp.text)):
            continue
        cands = [s for s in hs if s.x0 - 3 * MM <= sp.cx <= s.x1 + 3 * MM and -1.0 * MM <= s.y0 - sp.y1 <= 3 * MM]
        if cands:
            s = min(cands, key=lambda s: abs(s.y0 - sp.y1))
            out.append((sp.text, s.y0, s.x0, s.x1))
            continue
        if runs is None:   # 階の線も一点鎖線の切れ端で描かれる。隣の図の線とつながらないよう、隙間は小さく見る
            runs = _line_runs([s for s in pd.segs if not s.dashed], "h", gap=4 * MM)
        # 線は文字の右で寸法線などに切られることがあるので、文字の右 15mm 以内で始まる線まで見る
        cands = [r for r in runs if -1.0 * MM <= r[0] - sp.y1 <= 3 * MM and r[2] - r[1] >= min_len
                 and r[1] <= sp.x1 + 15 * MM and r[2] >= sp.x0]
        if cands:
            pos, lo, hi = min(cands, key=lambda r: abs(r[0] - sp.y1))
            out.append((sp.text, pos, lo, hi))
    return out


def find_levels(pd: PageData, roof_min_mm=2000):
    """階の名前と紙面のy。基準階からの差で書いたレベル(1FL+3050)は、平屋などで最上階の床に名前が
    ない場合の屋根(RFL)とみなす。対象は、名前のある階より上で最も高いもの1つだけで、文字が基準階の
    文字と同じ列(横に 20mm 以内)にあり、差が階の高さ程度(roof_min_mm 以上)のもの。
    それ以外の差つきのレベル(梁天端の注記など)は使わない。"""
    raw = find_level_lines(pd)
    named = {n: p for n, p, _, _ in raw if LEVEL_RE.match(n)}
    out = list(named.items())
    if "RFL" in named:
        return out
    label_x = {sp.text: sp.cx for sp in pd.spans if LEVEL_RE.match(sp.text)}
    roof = []
    for n, p, _, _ in raw:
        m = OFFSET_LEVEL_RE.match(n)
        if not m or m.group(1) not in named or int(m.group(2)) < roof_min_mm:
            continue
        sp = next((s for s in pd.spans if s.text == n), None)
        if sp is None or abs(sp.cx - label_x[m.group(1)]) > 20 * MM:
            continue
        if all(level_key(m.group(1)) >= level_key(k) for k in named):   # 名前のある最上階より上
            roof.append((int(m.group(2)), p))
    if roof:
        out.append(("RFL", max(roof)[1]))
    return out


def register_elev(pd: PageData, prior_s):
    grids, callouts = find_grid_lines(pd)
    v = _grid_positions(grids, "v")
    mu = fit_axis(v, pd.spans, "x", prior_s, by_position=True)
    levels = find_levels(pd)
    mz = fit_axis(levels, pd.spans, "y", prior_s, order_key=level_key)
    if mu is None and mz is not None:
        mu = fit_axis(v, pd.spans, "x", mz.s, by_position=True)
    if mz is None and mu is not None:
        mz = fit_axis(levels, pd.spans, "y", mu.s, order_key=level_key)
    issues = []
    if mu and mz and abs(mu.s / mz.s - 1) > 0.02:
        # 1つの図の中では横と高さの縮尺は同じ。食い違えば、両方向の寸法の候補をまとめた多数決で決め直す
        # (軸組図には開口の寸法などの数字が多く、片方の軸だけでは誤った縮尺が多数になることがある)
        s_joint = _majority_scale(mu.ratios + mz.ratios)
        if s_joint:
            mu2 = fit_axis(v, pd.spans, "x", s_joint, by_position=True, trust_prior=True)
            mz2 = fit_axis(levels, pd.spans, "y", s_joint, order_key=level_key, trust_prior=True)
            if mu2 and mz2:
                mu, mz = mu2, mz2
    if mu and mz and abs(mu.s / mz.s - 1) > 0.02:
        issues.append({"type": "scale_inconsistent", "u": mu.s, "z": mz.s})
    return {"u": mu, "z": mz, "grids": grids, "callouts": callouts, "issues": issues}


# --------------------------------------------------------------------------- 1枚に複数の図

VIEW_TITLE_RE = re.compile(r"(伏図|軸組図)")


def split_views(pd: PageData, min_grids=2, tol=2 * MM, reach=20 * MM, title_reach=60 * MM) -> list[PageData]:
    """1ページに複数の図(伏図を左右に並べたもの、軸組図を縦横に並べたものなど)があれば、図ごとの
    PageData に分ける。交わる縦横の通り芯(軸組図では縦の通り芯と階の線)をつないだかたまりを
    1つの図とみなし、各要素をいちばん近い図に割り当てる。
    図が1つしかなければ [pd] を返す。"""
    grids, _ = find_grid_lines(pd)
    lines = []   # (orient, pos, lo, hi)
    for g in grids:
        if g.extent is None:
            continue
        along = g.bubble[1] if g.orient == "v" else g.bubble[0]
        lines.append((g.orient, g.pos, min(g.extent[0], along), max(g.extent[1], along)))
    # 軸組図では、縦の通り芯と交わる横線は階の線
    lines += [("h", pos, lo, hi) for _, pos, lo, hi in find_level_lines(pd)]
    parent = list(range(len(lines)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, (oi, pi, li, hi_) in enumerate(lines):
        for j, (oj, pj, lj, hj) in enumerate(lines):
            if oi == "v" and oj == "h" and lj - tol <= pi <= hj + tol and li - tol <= pj <= hi_ + tol:
                parent[find(i)] = find(j)
    comps = {}
    for i, ln in enumerate(lines):
        comps.setdefault(find(i), []).append(ln)
    views = []
    for ls in comps.values():
        if sum(o == "v" for o, *_ in ls) < min_grids or sum(o == "h" for o, *_ in ls) < min_grids:
            continue
        xs = [p for o, p, _, _ in ls if o == "v"] + [v for o, _, lo, hi in ls if o == "h" for v in (lo, hi)]
        ys = [p for o, p, _, _ in ls if o == "h"] + [v for o, _, lo, hi in ls if o == "v" for v in (lo, hi)]
        views.append((min(xs), min(ys), max(xs), max(ys)))
    if len(views) < 2:
        return [pd]
    views.sort(key=lambda b: (b[0], b[1]))

    def nearest(x0, y0, x1, y1, limit=reach):
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        ds = [max(b[0] - cx, 0, cx - b[2]) + max(b[1] - cy, 0, cy - b[3]) for b in views]
        k = min(range(len(views)), key=ds.__getitem__)
        return k if ds[k] <= limit else None

    out = [PageData(pd.index, pd.width, pd.height) for _ in views]
    for sp in pd.spans:
        # 図名は図の脇に離して書かれることがある(軸組図の左など)ので、遠くまで探す
        limit = title_reach if VIEW_TITLE_RE.search(sp.text) else reach
        if (k := nearest(*sp.bbox, limit=limit)) is not None:
            out[k].spans.append(sp)
    for s in pd.segs:
        if (k := nearest(min(s.x0, s.x1), min(s.y0, s.y1), max(s.x0, s.x1), max(s.y0, s.y1))) is not None:
            out[k].segs.append(s)
    for c in pd.circles:
        if (k := nearest(c.cx, c.cy, c.cx, c.cy)) is not None:
            out[k].circles.append(c)
    for b in pd.boxes:
        if (k := nearest(*b.bbox)) is not None:
            out[k].boxes.append(b)
    return out


def view_title(pd: PageData) -> str:
    """図に添えられた図名(…伏図、…軸組図)。複数あれば文字の大きいものを採る。"""
    cands = [sp for sp in pd.spans if VIEW_TITLE_RE.search(sp.text)]
    return max(cands, key=lambda sp: sp.h).text if cands else ""
