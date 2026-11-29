"""柱リスト・梁リストの表を、文字の位置関係から読み取る。"""
from __future__ import annotations

import re

from .extract import PageData

SIZE_RE = re.compile(r"(\d{3,4})\s*[×xX]\s*(\d{3,4})")
ROW_RE = re.compile(r"^(\d+|R)階$")


def parse_schedule(pd: PageData, kind: str) -> list[dict]:
    """kind: 'column' なら行=階(story)、'beam' なら行=レベル。"""
    head = next((s for s in pd.spans if s.text == "符号"), None)
    if head is None:
        return []
    cols = sorted([s for s in pd.spans if s is not head and abs(s.cy - head.cy) < 0.6 * head.h
                   and s.x0 > head.x1 and re.match(r"^[A-Z]+\d+[A-Za-z]?$", s.text)], key=lambda s: s.cx)
    rows = sorted([s for s in pd.spans if abs(s.cx - head.cx) < 3 * head.h and s.cy > head.cy
                   and ROW_RE.match(s.text)], key=lambda s: s.cy)
    if not cols or not rows:
        return []
    cx = [c.cx for c in cols]
    xb = [cx[0] - (cx[1] - cx[0]) / 2 if len(cx) > 1 else head.x1] + \
         [(a + b) / 2 for a, b in zip(cx, cx[1:])] + [cx[-1] + (cx[-1] - cx[-2]) / 2 if len(cx) > 1 else cx[0] * 2]
    ry = [r.cy for r in rows]
    step = (ry[1] - ry[0]) if len(ry) > 1 else 3 * head.h
    yb = [ry[0] - step / 2] + [(a + b) / 2 for a, b in zip(ry, ry[1:])] + [ry[-1] + step / 2]
    out = []
    for ci, c in enumerate(cols):
        for ri, r in enumerate(rows):
            cell = [s for s in pd.spans if xb[ci] <= s.cx < xb[ci + 1] and yb[ri] <= s.cy < yb[ri + 1]
                    and s is not c and s is not r]
            if not cell:
                continue
            B = D = None
            notes = []
            for s in sorted(cell, key=lambda s: s.cy):
                m = SIZE_RE.search(s.text)
                if m and B is None:
                    B, D = int(m.group(1)), int(m.group(2))
                else:
                    notes.append(s.text)
            n = ROW_RE.match(r.text).group(1)
            floor = f"{n}F" if kind == "column" else f"{n}FL"
            bbox = [min(s.x0 for s in cell), min(s.y0 for s in cell), max(s.x1 for s in cell), max(s.y1 for s in cell)]
            out.append({"kind": kind, "mark": c.text, "floor": floor, "B": B, "D": D,
                        "notes": notes, "bbox": bbox})
    return out
