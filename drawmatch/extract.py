"""PDFページからベクター要素と文字を取り出し、表題欄からシートを分類する。"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

import pymupdf

MM = 72.0 / 25.4


@dataclass
class Span:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    vertical: bool = False   # 縦書き(90度回転)の文字か

    @property
    def cx(self): return (self.x0 + self.x1) / 2

    @property
    def cy(self): return (self.y0 + self.y1) / 2

    @property
    def h(self): return (self.x1 - self.x0) if self.vertical else (self.y1 - self.y0)

    @property
    def bbox(self): return [self.x0, self.y0, self.x1, self.y1]


@dataclass
class Seg:
    x0: float
    y0: float
    x1: float
    y1: float
    width: float
    dashed: bool

    @property
    def orient(self):
        dx, dy = abs(self.x1 - self.x0), abs(self.y1 - self.y0)
        if dy < 0.3 and dx > 0.3:
            return "h"
        if dx < 0.3 and dy > 0.3:
            return "v"
        return "o"

    @property
    def length(self):
        return ((self.x1 - self.x0) ** 2 + (self.y1 - self.y0) ** 2) ** 0.5

    def norm(self):
        """h は x0<x1, v は y0<y1 に揃える。"""
        if (self.orient == "h" and self.x0 > self.x1) or (self.orient == "v" and self.y0 > self.y1):
            return Seg(self.x1, self.y1, self.x0, self.y0, self.width, self.dashed)
        return self


@dataclass
class Circle:
    cx: float
    cy: float
    r: float


@dataclass
class Box:
    x0: float
    y0: float
    x1: float
    y1: float
    filled: bool

    @property
    def w(self): return self.x1 - self.x0

    @property
    def h(self): return self.y1 - self.y0

    @property
    def cx(self): return (self.x0 + self.x1) / 2

    @property
    def cy(self): return (self.y0 + self.y1) / 2

    @property
    def bbox(self): return [self.x0, self.y0, self.x1, self.y1]


@dataclass
class PageData:
    index: int
    width: float
    height: float
    spans: list = field(default_factory=list)
    segs: list = field(default_factory=list)
    circles: list = field(default_factory=list)
    boxes: list = field(default_factory=list)


def normalize_text(t: str) -> str:
    """全角→半角(NFKC)と、CAD出力でよくある字間スペース('C 1'→'C1')の除去。"""
    t = unicodedata.normalize("NFKC", t).strip()
    if re.fullmatch(r"(\S\s)+\S", t):
        t = t.replace(" ", "")
    return t


def merge_spans(spans: list[Span], gap_ratio=0.3) -> list[Span]:
    """同じ行で、字間程度の隙間しかない文字片を1つにまとめる。"""
    spans = sorted(spans, key=lambda s: (round(s.cy / 2), s.x0))
    out = []
    for s in spans:
        if out and not s.vertical and not out[-1].vertical:
            p = out[-1]
            same_line = abs(p.y0 - s.y0) < 0.3 * p.h and abs(p.y1 - s.y1) < 0.3 * p.h
            if same_line and 0 <= s.x0 - p.x1 < gap_ratio * p.h and p.h < 2 * (p.x1 - p.x0 + 1):
                out[-1] = Span(normalize_text(p.text + s.text), p.x0, min(p.y0, s.y0), s.x1, max(p.y1, s.y1))
                continue
        out.append(s)
    return out


def load_page(page: pymupdf.Page, index: int) -> PageData:
    pd = PageData(index, page.rect.width, page.rect.height)
    raw = []
    for b in page.get_text("dict")["blocks"]:
        for line in b.get("lines", []):
            for s in line["spans"]:
                t = normalize_text(s["text"])
                if t:
                    vertical = abs(line["dir"][0]) < 0.5
                    raw.append(Span(t, *s["bbox"], vertical=vertical))
    pd.spans = merge_spans(raw)
    seen = set()
    for d in page.get_drawings():
        items = d["items"]
        dashes = d.get("dashes") or ""
        dashed = bool(re.search(r"\[\s*\d", dashes))
        kinds = [it[0] for it in items]
        if kinds and all(k == "c" for k in kinds) and len(kinds) >= 4:
            r = d["rect"]
            if abs(r.width - r.height) < 0.15 * max(r.width, r.height):
                pd.circles.append(Circle((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2, r.width / 2))
            continue
        for it in items:
            if it[0] == "l":
                p, q = it[1], it[2]
                key = tuple(sorted([(round(p.x, 2), round(p.y, 2)), (round(q.x, 2), round(q.y, 2))])) + (dashed,)
                if key in seen:
                    continue
                seen.add(key)
                pd.segs.append(Seg(p.x, p.y, q.x, q.y, d.get("width") or 0, dashed).norm())
            elif it[0] == "re":
                r = it[1]
                pd.boxes.append(Box(r.x0, r.y0, r.x1, r.y1, d.get("fill") is not None))
            elif it[0] == "qu":
                r = it[1].rect
                pd.boxes.append(Box(r.x0, r.y0, r.x1, r.y1, d.get("fill") is not None))
    return pd


# --------------------------------------------------------------------------- 表題欄

TB_LABELS = {"図面名称": "title", "図番": "sheet_no", "縮尺": "scale"}


TB_VALID = {
    "title": lambda t: bool(re.search(r"(伏図|軸組図|リスト|平面図|立面図|断面図|詳細図)", t)),
    "sheet_no": lambda t: bool(re.match(r"^[A-Z]{1,3}[\s\-\.]*\d{1,4}$", t)),
    "scale": lambda t: bool(re.match(r"^(1\s*/\s*\d+|なし|NTS|-)$", t)),
}


def read_title_block(pd: PageData) -> dict:
    """ラベル文字の右隣にある値を読む。近い順に見て、値の形式に合うものを採用する
    (図面が表題欄に食い込んで通り芯符号などが紛れ込む場合への対策)。"""
    out = {}
    for sp in pd.spans:
        key = TB_LABELS.get(sp.text.replace(" ", ""))
        if not key:
            continue
        cands = [t for t in pd.spans if t is not sp and t.x0 > sp.x1 and abs(t.cy - sp.cy) < 0.6 * max(sp.h, t.h)]
        for v in sorted(cands, key=lambda t: t.x0 - sp.x1):
            if TB_VALID[key](v.text.replace(" ", "")):
                out[key] = v.text
                break
    return out


def classify(tb: dict) -> dict:
    title = re.sub(r"\s+", "", tb.get("title", ""))
    info = {"title": title, "sheet_no": tb.get("sheet_no"), "kind": "unknown"}
    m = re.search(r"1/(\d+)", (tb.get("scale") or "").replace(" ", ""))
    info["scale_den"] = int(m.group(1)) if m else None
    if m := re.match(r"^(\d+|R)階伏図", title):
        info.update(kind="plan", level=f"{m.group(1)}FL")
    elif m := re.match(r"^([A-Z]+\d+)通り軸組図", title):
        info.update(kind="elev", frame=m.group(1))
    elif "柱リスト" in title:
        info["kind"] = "col_list"
    elif "梁リスト" in title:
        info["kind"] = "beam_list"
    return info


def norm_sheet_no(s: str | None) -> str | None:
    """図番の表記揺れ(S-03 / S03 / S.03 / S－03)を吸収する。"""
    if not s:
        return None
    s = s.upper().replace("－", "-").replace("‐", "-")
    m = re.match(r"^([A-Z]+)[\s\-\.]*0*(\d+)$", s.strip())
    return f"{m.group(1)}-{int(m.group(2)):02d}" if m else s.strip()
