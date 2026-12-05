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


def _is_closed(items, close_path: bool, tol=0.3) -> bool:
    if close_path:
        return True
    if any(it[0] not in ("l", "c") for it in items):
        return False
    a, b = items[0][1], items[-1][-1]
    return abs(a.x - b.x) <= tol and abs(a.y - b.y) <= tol


def _as_rect(items, closed: bool, tol=0.3):
    """直線だけで閉じた、縦横の辺の四角形なら外接矩形を返す。回転付きページやCAD出力では
    矩形が 're' ではなく4本の線で書かれることがある。"""
    if not (3 <= len(items) <= 4) or any(it[0] != "l" for it in items):
        return None
    pts = [it[1] for it in items] + [items[-1][2]]
    if any(abs(items[k][2].x - items[k + 1][1].x) > tol or abs(items[k][2].y - items[k + 1][1].y) > tol
           for k in range(len(items) - 1)):
        return None   # つながっていない
    if not closed and (abs(pts[0].x - pts[-1].x) > tol or abs(pts[0].y - pts[-1].y) > tol):
        return None
    if len(items) == 3 and not closed:
        return None
    r = pymupdf.Rect(min(p.x for p in pts), min(p.y for p in pts), max(p.x for p in pts), max(p.y for p in pts))
    if r.width < tol or r.height < tol:
        return None
    on_corner = all(min(abs(p.x - r.x0), abs(p.x - r.x1)) <= tol and min(abs(p.y - r.y0), abs(p.y - r.y1)) <= tol
                    for p in pts)
    return r if on_corner else None


def load_page(page: pymupdf.Page, index: int) -> PageData:
    """座標はすべて表示どおりの向き(page.rect)にそろえる。PyMuPDFは /Rotate 付きのページでも
    回転前の座標を返すので、rotation_matrix で変換する(CAD出力のPDFは縦長用紙+90度回転が多い)。"""
    pd = PageData(index, page.rect.width, page.rect.height)
    M = page.rotation_matrix
    raw = []
    for b in page.get_text("dict")["blocks"]:
        for line in b.get("lines", []):
            dx, dy = line["dir"]
            dir_x = dx * M.a + dy * M.c   # 平行移動を除いた回転だけを掛ける
            for s in line["spans"]:
                t = normalize_text(s["text"])
                if t:
                    r = pymupdf.Rect(s["bbox"]) * M
                    raw.append(Span(t, r.x0, r.y0, r.x1, r.y1, vertical=abs(dir_x) < 0.5))
    pd.spans = merge_spans(raw)
    seen = set()
    for d in page.get_drawings():
        items = d["items"]
        dashes = d.get("dashes") or ""
        dashed = bool(re.search(r"\[\s*\d", dashes))
        kinds = [it[0] for it in items]
        if kinds and all(k == "c" for k in kinds) and len(kinds) >= 4:
            r = d["rect"] * M
            if abs(r.width - r.height) < 0.15 * max(r.width, r.height):
                pd.circles.append(Circle((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2, r.width / 2))
            continue
        if "c" in kinds and _is_closed(items, bool(d.get("closePath"))):
            # 直線と円弧を組み合わせた角丸・楕円の記号(CAD出力の通り芯符号など)。円とみなす
            r = d["rect"] * M
            if r.width > 0 and r.height > 0 and 0.6 <= r.width / r.height <= 1 / 0.6:
                pd.circles.append(Circle((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2, max(r.width, r.height) / 2))
                continue
        if r := _as_rect(items, bool(d.get("closePath"))):
            r = r * M
            pd.boxes.append(Box(r.x0, r.y0, r.x1, r.y1, d.get("fill") is not None))
            continue
        for it in items:
            if it[0] == "l":
                p, q = it[1] * M, it[2] * M
                key = tuple(sorted([(round(p.x, 2), round(p.y, 2)), (round(q.x, 2), round(q.y, 2))])) + (dashed,)
                if key in seen:
                    continue
                seen.add(key)
                pd.segs.append(Seg(p.x, p.y, q.x, q.y, d.get("width") or 0, dashed).norm())
            elif it[0] == "re":
                r = it[1] * M
                pd.boxes.append(Box(r.x0, r.y0, r.x1, r.y1, d.get("fill") is not None))
            elif it[0] == "qu":
                r = (it[1] * M).rect
                pd.boxes.append(Box(r.x0, r.y0, r.x1, r.y1, d.get("fill") is not None))
    return pd


# --------------------------------------------------------------------------- 表題欄

TB_LABELS = {"図面名称": "title", "図番": "sheet_no", "縮尺": "scale"}


TB_VALID = {
    "title": lambda t: bool(re.search(r"(伏図|軸組図|リスト|平面図|立面図|断面図|詳細図)", t)),
    "sheet_no": lambda t: bool(re.match(r"^[A-Z]{1,3}[\s\-\.]*\d{1,4}$", t)),
    "scale": lambda t: bool(re.match(r"^(1\s*/\s*\d+|なし|NTS|-)$", t)),
}


def _cell_below(pd: PageData, sp: Span):
    """ラベルの下にあるセル(ラベルの下で最初に現れる、ラベルにかかる横線まで)を (x0, y0, x1, y1) で返す。"""
    below = [s for s in pd.segs if s.orient == "h" and s.y0 > sp.y1 and s.x0 <= sp.x0 and s.x1 >= sp.x1]
    if not below:
        return None
    bottom = min(below, key=lambda s: s.y0)
    return bottom.x0, sp.y1, bottom.x1, bottom.y0


def read_title_block(pd: PageData) -> dict:
    """ラベル文字の右隣にある値を読む。近い順に見て、値の形式に合うものを採用する
    (図面が表題欄に食い込んで通り芯符号などが紛れ込む場合への対策)。
    右隣に値がない表題欄は、図面名称をラベルの下のセルから、ラベルのない図番を表題欄の列から読む。"""
    out = {}
    labels = {}
    for sp in pd.spans:
        key = TB_LABELS.get(sp.text.replace(" ", ""))
        if not key:
            continue
        labels.setdefault(key, sp)
        cands = [t for t in pd.spans if t is not sp and t.x0 > sp.x1 and abs(t.cy - sp.cy) < 0.6 * max(sp.h, t.h)]
        for v in sorted(cands, key=lambda t: t.x0 - sp.x1):
            if TB_VALID[key](v.text.replace(" ", "")):
                out[key] = v.text
                break
    column = None   # 表題欄の列の左右端
    if (sp := labels.get("title")) and (cell := _cell_below(pd, sp)):
        x0, y0, x1, y1 = cell
        column = (x0, x1)
        if "title" not in out:
            lines = [t for t in pd.spans if not t.vertical and x0 <= t.cx <= x1 and y0 < t.cy < y1]
            if lines:
                out["title"] = " ".join(t.text for t in sorted(lines, key=lambda t: (t.y0, t.x0)))
    if "sheet_no" not in out and column and labels:
        top = min(sp.cy for sp in labels.values())
        cands = [t for t in pd.spans if not t.vertical and column[0] <= t.cx <= column[1] and t.cy > top
                 and TB_VALID["sheet_no"](t.text.replace(" ", ""))]
        if cands:
            out["sheet_no"] = max(cands, key=lambda t: t.h).text
    return out


def classify(tb: dict) -> dict:
    title = re.sub(r"\s+", "", tb.get("title", ""))
    info = {"title": title, "sheet_no": tb.get("sheet_no"), "kind": "unknown"}
    m = re.search(r"1/(\d+)", (tb.get("scale") or "").replace(" ", ""))
    info["scale_den"] = int(m.group(1)) if m else None
    # 「2階伏図」「2階床梁伏図」「1階柱壁2階床梁伏図」(=1階の柱・壁と2階の床・梁)。階は床の階
    # 「屋根床梁伏図」は R階。柱の階が書いてあれば(「1階柱壁」)、柱はその階とする
    if m := re.search(r"(?:(\d+|R)階|屋根)(?:床梁|床|梁)?伏図", title):
        info.update(kind="plan", level=f"{m.group(1) or 'R'}FL")
        if c := re.search(r"(\d+)階柱", title):
            info["col_story"] = f"{c.group(1)}F"
    elif "基礎伏図" in title:
        info["kind"] = "fdn_plan"
    elif "基礎リスト" in title:
        info["kind"] = "fdn_list"
    elif m := re.match(r"^([A-Z]+\d+[a-z]?)[\-‐]?通り軸組図", title):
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
