"""柱リスト・梁リストの表を、文字と罫線の位置関係から読み取る。

対応する様式
  - 「符号」の行に部材の符号(C1。G2,G16 や G12(A)=G12とG12A のように複数をまとめた欄も可)が並ぶ。
  - 「符号」の列に階の行見出し(「2階」、または「2」と「階」を縦に並べたもの)が並ぶ。
    階の行がなく「断面」の行だけの表(基礎梁・小梁のリストなど)は、全階共通の定義(floor=None)とする。
  - セルの寸法は「B×D」の文字、またはセルに描かれた断面図の寸法数字(横書き=B、縦書き=D)。
1ページに複数の表があってもよい(「符号」の見出しごとに1つの表として読む)。
"""
from __future__ import annotations

import re
from collections import Counter

from .detect import mark_kind
from .extract import PageData, Span
from .register import _line_runs

SIZE_RE = re.compile(r"(\d{3,4})\s*[×xX]\s*(\d{3,4})")
ROW_RE = re.compile(r"^(\d+|R)階$")
ROW_NUM_RE = re.compile(r"^(\d+|R)$")
DIM_NUM_RE = re.compile(r"^(\d{3,4})(?:\(\d{3,4}\))?$")   # 1250(700) のような併記は先頭の値


def header_marks(text: str) -> list[str]:
    """表の見出しの符号。「G2,G16」は2つ。「G12(A)」は G12 と G12A の2つ(枝符号を括弧で併記した欄)。"""
    out = []
    for t in re.split(r"[,、]", text):
        t = t.strip()
        if m := re.fullmatch(r"(.+)\(([A-Z])\)", t):
            cands = [m.group(1), m.group(1) + m.group(2)]
        else:
            cands = [t]
        out += [c for c in cands if mark_kind(c) in ("column", "beam")]
    return out


def _row_labels(pd: PageData, head: Span, bottom: float):
    """「符号」の列にある階の行見出し: [(階の数字, 上端, 下端)]。"""
    col = [s for s in pd.spans if not s.vertical and abs(s.cx - head.cx) < 3 * head.h and head.y1 < s.cy < bottom]
    out = []
    for s in col:
        if m := ROW_RE.match(s.text):
            out.append((m.group(1), s.y0, s.y1))
        elif ROW_NUM_RE.match(s.text):
            kai = next((t for t in col if t.text == "階" and 0 <= t.y0 - s.y1 < 4 * s.h), None)
            if kai:
                out.append((s.text, s.y0, kai.y1))
    return sorted(out, key=lambda t: t[1])


def _table_extent(pd: PageData, head: Span):
    """表の右端と下端。「符号」のすぐ上の罫線の右端と、すぐ左の罫線の下端。なければページの端。"""
    h_runs = _line_runs(pd.segs, "h", gap=1.0)
    v_runs = _line_runs(pd.segs, "v", gap=1.0)
    top = [r for r in h_runs if head.y0 - 3 * head.h <= r[0] <= head.y0 and r[1] <= head.cx <= r[2]]
    left = [r for r in v_runs if head.x0 - 4 * head.h <= r[0] <= head.x0 and r[1] <= head.cy <= r[2]]
    right = max(top, key=lambda r: r[0])[2] if top else pd.width
    bottom = max(left, key=lambda r: r[0])[2] if left else pd.height
    return right, bottom


def _pick(vals):
    """寸法の候補から1つ選ぶ。最も多い値、同数なら大きい値。"""
    if not vals:
        return None
    c = Counter(vals)
    return max(c, key=lambda v: (c[v], v))


def parse_schedule(pd: PageData, kind: str | None = None) -> list[dict]:
    """ページ内のすべての表から部材タイプを読む。種別は見出しの符号から決める(C=柱, G/B/FG…=梁)。
    柱の行は階(story, 例 2F)、梁の行はレベル(例 2FL)。kind は互換のための引数で使わない。"""
    out = []
    heads = [s for s in pd.spans if s.text == "符号" and not s.vertical]
    for head in heads:
        right, bottom = _table_extent(pd, head)
        # 同じ列で下にある別の表の「符号」までを、この表とする
        below = [h.y0 for h in heads if h is not head and abs(h.cx - head.cx) < 3 * head.h and h.cy > head.cy]
        bottom = min([bottom] + below)
        cols = sorted([s for s in pd.spans if s is not head and not s.vertical and abs(s.cy - head.cy) < 0.6 * head.h
                       and head.x1 < s.cx < right and header_marks(s.text)], key=lambda s: s.cx)
        if not cols:
            continue
        # 列の境界: 見出しの行を横切る縦の罫線。なければ見出しの中点
        vx = sorted({round(r[0], 1) for r in _line_runs(pd.segs, "v", gap=1.0)
                     if r[1] <= head.cy <= r[2] and head.x1 < r[0] <= right + 1})
        bounds = []
        for k, c in enumerate(cols):
            lo = max([x for x in vx if x < c.cx], default=None)
            hi = min([x for x in vx if x > c.cx], default=None)
            if lo is None:
                lo = (cols[k - 1].cx + c.cx) / 2 if k else head.x1
            if hi is None:
                hi = (cols[k + 1].cx + c.cx) / 2 if k + 1 < len(cols) else right
            bounds.append((lo, hi))
        # 行: 階の見出し。行の境界は、次の見出しの上にある最後の横罫線(なければ中点)
        rows = _row_labels(pd, head, bottom)
        hy = sorted(r[0] for r in _line_runs(pd.segs, "h", gap=1.0) if r[1] <= head.cx <= r[2])
        if rows:
            yb = [head.y1]
            for (_, _, y1), (_, y0n, _) in zip(rows, rows[1:]):
                ls = [y for y in hy if y1 < y < y0n]
                yb.append(max(ls) if ls else (y1 + y0n) / 2)
            yb.append(bottom)
            row_defs = [(n, yb[i], yb[i + 1]) for i, (n, _, _) in enumerate(rows)]
        else:
            row_defs = [(None, head.y1, bottom)]   # 階のない表(全階共通)
        for c, (xl, xr) in zip(cols, bounds):
            for n, yt, yb_ in row_defs:
                cell = [s for s in pd.spans if xl <= s.cx < xr and yt <= s.cy < yb_ and s is not c]
                B = D = None
                Bs, Ds, notes = [], [], []
                for s in sorted(cell, key=lambda s: (s.cy, s.cx)):
                    if (m := SIZE_RE.search(s.text)) and B is None:
                        B, D = int(m.group(1)), int(m.group(2))
                    elif m := DIM_NUM_RE.match(s.text):
                        (Ds if s.vertical else Bs).append(int(m.group(1)))
                    else:
                        notes.append(s.text)
                if B is None:
                    B, D = _pick(Bs), _pick(Ds)
                if B is None and D is None:
                    continue   # 部材のないセル(斜線のみ)
                bbox = [min(s.x0 for s in cell), min(s.y0 for s in cell), max(s.x1 for s in cell),
                        max(s.y1 for s in cell)]
                for mk in header_marks(c.text):
                    k = mark_kind(mk)
                    floor = None if n is None else (f"{n}F" if k == "column" else f"{n}FL")
                    out.append({"kind": k, "mark": mk, "floor": floor, "B": B, "D": D,
                                "notes": notes, "bbox": bbox})
    return out

