"""合成RC造構造図セット（ベクターPDF）と正解データの生成器。

生成するシート
  柱リスト / 梁リスト / 各階伏図 / 各通り軸組図
正解データ(gt.json)
  シート情報、各部材インスタンス、各図面上の出現位置(bbox)、描かれた符号、注入した矛盾

座標系
  建物座標: X(通り芯X方向, mm), Y(通り芯Y方向, mm), Z(高さ, mm)
  紙面座標: PDFのpt。y軸は下向き。
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field, asdict

import pymupdf

MM = 72.0 / 25.4          # 紙面1mm = MM pt
A3 = (420 * MM, 297 * MM)  # 横置きA3
FONT = "japan"
_font = pymupdf.Font(FONT)
_helv = pymupdf.Font("helv")


# --------------------------------------------------------------------------- 仕様

@dataclass
class NoiseConfig:
    p_missing_label: float = 0.0   # 図面上で符号を書き落とす確率
    jitter_mm: float = 0.8         # 符号位置のばらつき(紙面mm, 標準偏差)
    inject_conflicts: bool = True  # 矛盾を注入するか
    shuffle_pages: bool = True
    ecc_mm: float = 0.0            # 柱・梁の通り芯からの偏心(最大, mm)
    plan_scales: tuple = (100, 150)
    p_split_text: float = 0.0      # 符号を1文字ずつ別オブジェクトで書く確率(CAD出力でよくある)
    rotate_v_labels: bool = False  # Y方向の梁符号を90度回転して書く
    p_missing_dim: float = 0.0     # 区間寸法の文字を書き落とす確率
    p_no_scale: float = 0.0        # 表題欄の縮尺を空欄にする確率


PRESETS = {
    "clean": NoiseConfig(p_missing_label=0.0, jitter_mm=0.5),
    "realistic": NoiseConfig(p_missing_label=0.10, jitter_mm=1.0, ecc_mm=100, plan_scales=(100, 150, 200),
                             p_split_text=0.3, rotate_v_labels=True, p_missing_dim=0.10, p_no_scale=0.2),
    "hard": NoiseConfig(p_missing_label=0.25, jitter_mm=1.6, ecc_mm=250, plan_scales=(100, 150, 200),
                        p_split_text=0.5, rotate_v_labels=True, p_missing_dim=0.25, p_no_scale=0.4),
}


@dataclass
class Building:
    xs: list            # X通りの位置(mm)
    ys: list            # Y通りの位置(mm)
    levels: list        # [(name, z)] 例 ("2FL", 4000)
    col_types: dict     # (mark, story) -> (B, D)
    beam_types: dict    # (mark, level) -> (B, D)
    col_marks: dict     # (story, i, j) -> mark
    beam_marks: dict    # beam_id -> mark
    small_beams: list   # [(level, i, j)]  X(i)とX(i+1)の中間、Y(j)からY(j+1)へ

    @property
    def stories(self):
        return [f"{k + 1}F" for k in range(len(self.levels) - 1)]


def xlabel(i): return f"X{i + 1}"
def ylabel(j): return f"Y{j + 1}"


def story_jp(story):  # "2F" -> "2階"
    return story[:-1] + "階"


def level_jp(level):  # "2FL" -> "2階", "RFL" -> "R階"
    return level[:-2] + "階"


def plan_title(level):
    return f"{level[:-2]}階伏図"


def make_building(rng: random.Random) -> Building:
    nx, ny = rng.choice([4, 5]), rng.choice([3, 4])
    nst = rng.choice([3, 4])
    spans = [6000, 6400, 7200, 8000]
    xs, ys = [0], [0]
    for _ in range(nx - 1):
        xs.append(xs[-1] + rng.choice(spans))
    for _ in range(ny - 1):
        ys.append(ys[-1] + rng.choice(spans))
    levels, z = [("1FL", 0)], 0
    for k in range(nst):
        z += 4200 if k == 0 else rng.choice([3600, 3800])
        name = "RFL" if k == nst - 1 else f"{k + 2}FL"
        levels.append((name, z))
    stories = [f"{k + 1}F" for k in range(nst)]

    col_types = {}
    base = {"C1": 700, "C2": 750, "C3": 800}
    for k, st in enumerate(stories):
        red = 50 * (k // 2)
        for m, b in base.items():
            d = b + (100 if m == "C3" else 0)  # C3は長方形
            col_types[(m, st)] = (b - red, d - red)
    beam_types = {}
    for lv, _ in levels[1:]:
        for m, (b, d) in {"G1": (400, 800), "G2": (450, 850), "G3": (400, 750),
                          "G4": (450, 800), "B1": (300, 600)}.items():
            beam_types[(m, lv)] = (b, d)

    col_marks = {}
    for st in stories:
        for i in range(nx):
            for j in range(ny):
                edge_x, edge_y = i in (0, nx - 1), j in (0, ny - 1)
                col_marks[(st, i, j)] = "C1" if (edge_x and edge_y) else ("C2" if (edge_x or edge_y) else "C3")
    beam_marks = {}
    for lv, _ in levels[1:]:
        for j in range(ny):
            for i in range(nx - 1):
                beam_marks[beam_id_x(lv, j, i)] = "G1" if j in (0, ny - 1) else "G2"
        for i in range(nx):
            for j in range(ny - 1):
                beam_marks[beam_id_y(lv, i, j)] = "G3" if i in (0, nx - 1) else "G4"
    small = []
    for lv, _ in levels[1:]:
        for i in range(nx - 1):
            for j in range(ny - 1):
                if rng.random() < 0.4:
                    small.append((lv, i, j))
    return Building(xs, ys, levels, col_types, beam_types, col_marks, beam_marks, small)


def col_id(st, i, j): return f"COL|{st}|{xlabel(i)}|{ylabel(j)}"
def beam_id_x(lv, j, i): return f"BEAM|{lv}|{ylabel(j)}|{xlabel(i)}-{xlabel(i + 1)}"
def beam_id_y(lv, i, j): return f"BEAM|{lv}|{xlabel(i)}|{ylabel(j)}-{ylabel(j + 1)}"
def small_id(lv, i, j): return f"BEAM|{lv}|{xlabel(i)}~{xlabel(i + 1)}|{ylabel(j)}-{ylabel(j + 1)}"


# --------------------------------------------------------------------------- 描画補助

class Canvas:
    """図形を先に、文字を最後に書く（文字が図形に隠れないように）。"""

    def __init__(self, page: pymupdf.Page):
        self.page = page
        self.sh = page.new_shape()
        self.texts = []

    def line(self, p, q, width=0.35, dashes=None, color=(0, 0, 0)):
        self.sh.draw_line(p, q)
        self.sh.finish(color=color, width=width, dashes=dashes)

    def rect(self, r, fill=None, width=0.4):
        self.sh.draw_rect(pymupdf.Rect(*r))
        self.sh.finish(color=(0, 0, 0), fill=fill, width=width)

    def circle(self, c, r, width=0.4):
        self.sh.draw_circle(c, r)
        self.sh.finish(color=(0, 0, 0), width=width)

    def commit(self):
        self.sh.commit()
        self.sh = self.page.new_shape()

    def flush(self):
        self.commit()
        for (x0, base), t, font, size, rot, split in self.texts:
            if split and rot == 0:
                xx = x0
                for ch in t:
                    self.page.insert_text((xx, base), ch, fontname=font, fontsize=size)
                    xx += font_for(ch)[1].text_length(ch, fontsize=size) + 1.2  # CAD出力風の字間
            else:
                self.page.insert_text((x0, base), t, fontname=font, fontsize=size, rotate=rot)
        self.texts = []

    def text(self, x, y, s, size=7.0, anchor="lb", rotate=0, split=False):
        """anchor: 'lb'左下, 'c'中心, 'cb'下中央。戻り値は文字のbbox。"""
        fname, font = font_for(s)
        w = font.text_length(s, fontsize=size)
        if rotate == 90:   # 下から上へ読む縦書き。(x, y)を文字列の左下とみなす
            self.texts.append(((x, y), s, fname, size, 90, False))
            return [x - size * 0.75, y - w, x + size * 0.2, y]
        if anchor == "c":
            x0, base = x - w / 2, y + size * 0.35
        elif anchor == "cb":
            x0, base = x - w / 2, y
        else:
            x0, base = x, y
        self.texts.append(((x0, base), s, fname, size, 0, split))
        return [x0, base - size * 0.75, x0 + w, base + size * 0.2]


def font_for(s):
    return ("helv", _helv) if s.isascii() else (FONT, _font)


def text_w(s, size):
    return font_for(s)[1].text_length(s, fontsize=size)


DASH_GRID = "[8 2 1.5 2] 0"


def title_block(cv: Canvas, title, sheet_no, scale_den):
    W, H = A3
    x0, y0 = W - 130 * MM, H - 42 * MM
    cv.rect((x0, y0, W - 10 * MM, H - 10 * MM), width=0.8)
    rows = [("工事名称", "（仮称）サンプルビル新築工事"), ("図面名称", title),
            ("図番", sheet_no), ("縮尺", f"1/{scale_den}" if scale_den else "なし")]
    for k, (lab, val) in enumerate(rows):
        yy = y0 + (k + 1) * 8 * MM
        cv.line((x0, yy), (W - 10 * MM, yy), width=0.3)
        cv.text(x0 + 3 * MM, yy - 2.2 * MM, lab, size=7)
        cv.text(x0 + 30 * MM, yy - 2.2 * MM, val, size=8)
    cv.line((x0 + 27 * MM, y0), (x0 + 27 * MM, H - 10 * MM), width=0.3)


def bubble(cv: Canvas, c, label):
    r = 4 * MM
    cv.circle(c, r)
    cv.text(c[0], c[1], label, size=8, anchor="c")


def callout(cv: Canvas, c, detail_no, target_sheet):
    r = 4.5 * MM
    cv.circle(c, r)
    cv.line((c[0] - r, c[1]), (c[0] + r, c[1]), width=0.3)
    cv.text(c[0], c[1] - r * 0.45, detail_no, size=6.5, anchor="c")
    cv.text(c[0], c[1] + r * 0.45, target_sheet, size=6.5, anchor="c")


# --------------------------------------------------------------------------- 生成本体

@dataclass
class GT:
    sheets: list = field(default_factory=list)
    instances: dict = field(default_factory=dict)   # id -> {kind, mark, story/level, ...}
    appearances: list = field(default_factory=list)
    callouts: list = field(default_factory=list)
    conflicts: list = field(default_factory=list)
    grids: dict = field(default_factory=dict)


class Generator:
    def __init__(self, seed=0, noise: NoiseConfig | None = None):
        self.rng = random.Random(seed)
        self.noise = noise or NoiseConfig()
        self.b = make_building(self.rng)
        self.gt = GT()
        self.doc = pymupdf.open()
        self._plan_conflict = None
        e = self.noise.ecc_mm
        b = self.b
        self.col_off = {(st, i, j): (self.rng.uniform(-e, e), self.rng.uniform(-e, e))
                        for st in b.stories for i in range(len(b.xs)) for j in range(len(b.ys))}
        self.beam_off = {bid: self.rng.uniform(-e / 2, e / 2) for bid in b.beam_marks}
        self._prepare_conflicts()

    # ---- 矛盾の注入計画
    def _prepare_conflicts(self):
        b, rng = self.b, self.rng
        self.size_mismatch = None
        self.mark_mismatch = None
        self.undefined_beam = None
        self.broken_ref_level = None
        self.bad_dim_frame = None
        if not self.noise.inject_conflicts:
            return
        st = rng.choice(b.stories)
        self.size_mismatch = (st, rng.randrange(len(b.xs)), rng.randrange(len(b.ys)))
        st2 = rng.choice(b.stories)
        i, j = rng.randrange(len(b.xs)), rng.randrange(len(b.ys))
        true = b.col_marks[(st2, i, j)]
        wrong = rng.choice([m for m in ("C1", "C2", "C3") if m != true])
        frame = rng.choice([ylabel(j), xlabel(i)])
        self.mark_mismatch = ((st2, i, j), wrong, frame)
        bid = rng.choice(sorted(b.beam_marks))
        b.beam_marks[bid] = "G9"     # 梁リストに存在しない符号
        self.undefined_beam = bid
        self.broken_ref_level = rng.choice([lv for lv, _ in b.levels[1:]])
        self.bad_dim_frame = rng.choice([ylabel(j) for j in range(len(b.ys))])

    # ---- シート番号の割り当て
    def sheet_plan(self):
        b = self.b
        plan = [("S-01", "柱リスト", ("col_list",)), ("S-02", "梁リスト", ("beam_list",))]
        n = 3
        for lv, _ in b.levels[1:]:
            plan.append((f"S-{n:02d}", plan_title(lv), ("plan", lv))); n += 1
        for j in range(len(b.ys)):
            plan.append((f"S-{n:02d}", f"{ylabel(j)}通り軸組図", ("elev", "Y", j))); n += 1
        for i in range(len(b.xs)):
            plan.append((f"S-{n:02d}", f"{xlabel(i)}通り軸組図", ("elev", "X", i))); n += 1
        return plan

    def frame_sheet_no(self, axis, idx):
        for no, _, spec in self.sheets:
            if spec[0] == "elev" and spec[1] == axis and spec[2] == idx:
                return no
        raise KeyError

    def run(self, out_pdf, out_gt):
        b = self.b
        self.sheets = self.sheet_plan()
        order = list(range(len(self.sheets)))
        if self.noise.shuffle_pages:
            self.rng.shuffle(order)
        for page_idx, k in enumerate(order):
            no, title, spec = self.sheets[k]
            page = self.doc.new_page(width=A3[0], height=A3[1])
            cv = Canvas(page)
            if spec[0] == "col_list":
                self.draw_col_list(cv, no, title, page_idx)
            elif spec[0] == "beam_list":
                self.draw_beam_list(cv, no, title, page_idx)
            elif spec[0] == "plan":
                self.draw_plan(cv, no, title, page_idx, spec[1])
            else:
                self.draw_elev(cv, no, title, page_idx, spec[1], spec[2])
            cv.flush()
        # インスタンスの正解
        for (st, i, j), m in b.col_marks.items():
            self.gt.instances[col_id(st, i, j)] = {"kind": "column", "mark": m, "story": st}
        for bid, m in b.beam_marks.items():
            self.gt.instances[bid] = {"kind": "beam", "mark": m, "level": bid.split("|")[1]}
        for lv, i, j in b.small_beams:
            self.gt.instances[small_id(lv, i, j)] = {"kind": "beam", "mark": "B1", "level": lv}
        self.gt.grids = {"X": {xlabel(i): x for i, x in enumerate(b.xs)},
                         "Y": {ylabel(j): y for j, y in enumerate(b.ys)},
                         "levels": dict(b.levels)}
        if self.size_mismatch:
            st, i, j = self.size_mismatch
            self.gt.conflicts.append({"type": "size_mismatch", "instance": col_id(st, i, j)})
        if self.mark_mismatch:
            (st, i, j), wrong, frame = self.mark_mismatch
            self.gt.conflicts.append({"type": "mark_mismatch", "instance": col_id(st, i, j)})
        if self.undefined_beam:
            self.gt.conflicts.append({"type": "undefined_mark", "instance": self.undefined_beam})
        if self.broken_ref_level:
            self.gt.conflicts.append({"type": "broken_reference",
                                      "sheet": self._sheet_no_of(("plan", self.broken_ref_level))})
        if self.bad_dim_frame:
            ax, idx = self.bad_dim_frame[0], int(self.bad_dim_frame[1:]) - 1
            self.gt.conflicts.append({"type": "dim_text_inconsistent",
                                      "sheet": self.frame_sheet_no(ax, idx)})
        self.doc.save(out_pdf)
        with open(out_gt, "w", encoding="utf-8") as f:
            json.dump(asdict(self.gt), f, ensure_ascii=False, indent=1)
        return self.gt

    def _sheet_no_of(self, spec):
        for no, _, sp in self.sheets:
            if sp == spec:
                return no

    # ---- 共通: 符号の描画（欠落・ばらつき込み）
    def label(self, cv, x, y, text, force=False, rotate=0):
        if not force and self.rng.random() < self.noise.p_missing_label:
            return None, None
        jx = self.rng.gauss(0, self.noise.jitter_mm) * MM
        jy = self.rng.gauss(0, self.noise.jitter_mm) * MM
        split = self.rng.random() < self.noise.p_split_text
        bb = cv.text(x + jx, y + jy, text, size=7, rotate=rotate, split=split)
        return text, bb

    def add_app(self, sheet_no, page_idx, inst, kind, bbox, label, label_bb):
        self.gt.appearances.append({"sheet": sheet_no, "page": page_idx, "instance": inst,
                                    "kind": kind, "bbox": [round(v, 2) for v in bbox],
                                    "label": label, "label_bbox": label_bb})

    def _sheet_meta(self, no, title, page_idx, kind, scale, extra):
        d = {"sheet": no, "title": title, "page": page_idx, "kind": kind, "scale": scale}
        d.update(extra)
        self.gt.sheets.append(d)

    # ---- 伏図
    def draw_plan(self, cv, no, title, page_idx, level):
        b, rng = self.b, self.rng
        X, Y = b.xs[-1], b.ys[-1]
        W, H = A3
        # 図枠(表題欄の左側)に収まる縮尺を選ぶ
        dens = sorted(d for d in self.noise.plan_scales if d >= rng.choice(list(self.noise.plan_scales)))
        for den in dens + [200, 250, 300]:
            s = MM / den
            x_lo, x_hi = 15 * MM + 42 * MM, W - 135 * MM - 29 * MM - s * X
            y_lo, y_hi = 15 * MM + 32 * MM + s * Y, H - 25 * MM
            if x_hi > x_lo and y_hi > y_lo:
                break
        ox = rng.uniform(x_lo, x_hi)
        oy = rng.uniform(y_lo, y_hi)
        P = lambda x, y: (ox + s * x, oy - s * y)
        self._sheet_meta(no, title, page_idx, "plan", den, {"level": level, "ox": ox, "oy": oy, "s": s})
        ext_top, ext_left = 24 * MM, 34 * MM
        top, left = oy - s * Y, ox
        # 通り芯
        for i, x in enumerate(b.xs):
            px = ox + s * x
            cv.line((px, oy + 10 * MM), (px, top - ext_top), width=0.25, dashes=DASH_GRID)
            bubble(cv, (px, top - ext_top - 4 * MM), xlabel(i))
        for j, y in enumerate(b.ys):
            py = oy - s * y
            cv.line((ox + s * X + 10 * MM, py), (left - ext_left, py), width=0.25, dashes=DASH_GRID)
            bubble(cv, (left - ext_left - 4 * MM, py), ylabel(j))
        cv.commit()
        # 寸法（区間寸法 + 全体寸法）
        self._dim_chain_h(cv, [ox + s * x for x in b.xs], top - 10 * MM, [b.xs[k + 1] - b.xs[k] for k in range(len(b.xs) - 1)])
        self._dim_chain_h(cv, [ox, ox + s * X], top - 17 * MM, [X])
        self._dim_chain_v(cv, [oy - s * y for y in b.ys], left - 10 * MM, [b.ys[k + 1] - b.ys[k] for k in range(len(b.ys) - 1)])
        self._dim_chain_v(cv, [oy, oy - s * Y], left - 18 * MM, [Y])
        # 柱（下階の柱を表示する規約）
        lv_idx = [n for n, _ in b.levels].index(level)
        story = b.stories[lv_idx - 1]
        col_size = {}
        for i, x in enumerate(b.xs):
            for j, y in enumerate(b.ys):
                m = b.col_marks[(story, i, j)]
                B, D = b.col_types[(m, story)]
                if self.size_mismatch == (story, i, j):
                    B, D = B - 150, D - 150
                col_size[(i, j)] = (B, D)
                dx, dy = self.col_off[(story, i, j)]
                cx, cy = P(x + dx, y + dy)
                r = (cx - s * B / 2, cy - s * D / 2, cx + s * B / 2, cy + s * D / 2)
                cv.rect(r, fill=(0.55, 0.55, 0.55))
                lab, lbb = self.label(cv, r[2] + 1.0 * MM, r[1] - 1.0 * MM, m)
                self.add_app(no, page_idx, col_id(story, i, j), "column", r, lab, lbb)
        cv.commit()
        # 大梁（2本線）
        for j, y in enumerate(b.ys):
            for i in range(len(b.xs) - 1):
                bid = beam_id_x(level, j, i)
                m = b.beam_marks[bid]
                Bw, _ = b.beam_types.get((m, level), (400, 800))
                x0 = b.xs[i] + self.col_off[(story, i, j)][0] + col_size[(i, j)][0] / 2
                x1 = b.xs[i + 1] + self.col_off[(story, i + 1, j)][0] - col_size[(i + 1, j)][0] / 2
                yb = y + self.beam_off[bid]     # 偏心した梁芯
                for off in (-Bw / 2, Bw / 2):
                    cv.line(P(x0, yb + off), P(x1, yb + off), width=0.4)
                r = (P(x0, 0)[0], P(0, yb + Bw / 2)[1], P(x1, 0)[0], P(0, yb - Bw / 2)[1])
                t = rng.uniform(0.3, 0.7)
                lx = P(x0 + (x1 - x0) * t, 0)[0]
                if j == len(b.ys) - 1:   # 最上段の通りは内側(下)に書く
                    ly = P(0, yb)[1] + s * Bw / 2 + 3.2 * MM
                else:
                    ly = P(0, yb)[1] - s * Bw / 2 - 1.2 * MM
                lab, lbb = self.label(cv, lx, ly, m, force=(bid == self.undefined_beam))
                self.add_app(no, page_idx, bid, "beam", r, lab, lbb)
        for i, x in enumerate(b.xs):
            for j in range(len(b.ys) - 1):
                bid = beam_id_y(level, i, j)
                m = b.beam_marks[bid]
                Bw, _ = b.beam_types.get((m, level), (400, 800))
                y0 = b.ys[j] + self.col_off[(story, i, j)][1] + col_size[(i, j)][1] / 2
                y1 = b.ys[j + 1] + self.col_off[(story, i, j + 1)][1] - col_size[(i, j + 1)][1] / 2
                x = b.xs[i] + self.beam_off[bid]
                for off in (-Bw / 2, Bw / 2):
                    cv.line(P(x + off, y0), P(x + off, y1), width=0.4)
                r = (P(x - Bw / 2, 0)[0], P(0, y1)[1], P(x + Bw / 2, 0)[0], P(0, y0)[1])
                t = rng.uniform(0.3, 0.7)
                ly = P(0, y0 + (y1 - y0) * t)[1]
                rot = 90 if self.noise.rotate_v_labels else 0
                if rot:
                    ly += text_w(m, 7) / 2
                if i == len(b.xs) - 1:
                    lx = P(x - Bw / 2, 0)[0] - 1.2 * MM - (0.2 * 7 if rot else text_w(m, 7))
                else:
                    lx = P(x + Bw / 2, 0)[0] + 1.2 * MM + (0.8 * 7 if rot else 0)
                lab, lbb = self.label(cv, lx, ly, m, force=(bid == self.undefined_beam), rotate=rot)
                self.add_app(no, page_idx, bid, "beam", r, lab, lbb)
        # 小梁
        for (lv, i, j) in b.small_beams:
            if lv != level:
                continue
            xm = (b.xs[i] + b.xs[i + 1]) / 2
            Bw, _ = b.beam_types[("B1", level)]
            y0 = b.ys[j] + 200
            y1 = b.ys[j + 1] - 200
            for off in (-Bw / 2, Bw / 2):
                cv.line(P(xm + off, y0), P(xm + off, y1), width=0.35)
            r = (P(xm - Bw / 2, 0)[0], P(0, y1)[1], P(xm + Bw / 2, 0)[0], P(0, y0)[1])
            ly = P(0, y0 + (y1 - y0) * rng.uniform(0.3, 0.7))[1]
            lab, lbb = self.label(cv, P(xm + Bw / 2, 0)[0] + 1.2 * MM, ly, "B1")
            self.add_app(no, page_idx, small_id(level, i, j), "beam", r, lab, lbb)
        cv.commit()
        # スラブ符号（紛らわしい文字列として配置）
        for i in range(len(b.xs) - 1):
            for j in range(len(b.ys) - 1):
                xm = b.xs[i] + (b.xs[i + 1] - b.xs[i]) * 0.25
                ym = (b.ys[j] + b.ys[j + 1]) / 2
                cv.text(*P(xm, ym), "S1", size=7, anchor="c")
        # 図面参照（詳細呼出し）
        nfr = self.rng.sample(range(len(b.ys)), k=min(2, len(b.ys)))
        for k, j in enumerate(nfr):
            tgt = self.frame_sheet_no("Y", j)
            c = (ox + s * X + 24 * MM, oy - s * b.ys[j])
            callout(cv, c, str(k + 1), tgt)
            self.gt.callouts.append({"sheet": no, "target": tgt, "exists": True})
        if self.broken_ref_level == level:
            c = (ox + s * X / 2, oy + 18 * MM)
            callout(cv, c, "9", "S-99")
            self.gt.callouts.append({"sheet": no, "target": "S-99", "exists": False})
        title_block(cv, title, no, None if rng.random() < self.noise.p_no_scale else den)

    def _dim_chain_h(self, cv, pxs, py, values, wrong=None):
        cv.line((pxs[0], py), (pxs[-1], py), width=0.25)
        for px in pxs:
            cv.line((px - 1 * MM, py + 1 * MM), (px + 1 * MM, py - 1 * MM), width=0.25)
        for k, v in enumerate(values):
            vv = wrong.get(k, v) if wrong else v
            if len(values) > 1 and not (wrong and k in wrong) and self.rng.random() < self.noise.p_missing_dim:
                continue
            cv.text((pxs[k] + pxs[k + 1]) / 2, py - 1.0 * MM, f"{vv}", size=7, anchor="cb")

    def _dim_chain_v(self, cv, pys, px, values):
        cv.line((px, pys[0]), (px, pys[-1]), width=0.25)
        for py in pys:
            cv.line((px - 1 * MM, py + 1 * MM), (px + 1 * MM, py - 1 * MM), width=0.25)
        for k, v in enumerate(values):
            if len(values) > 1 and self.rng.random() < self.noise.p_missing_dim:
                continue
            t = f"{v}"
            w = text_w(t, 7)
            cv.text(px - 1.2 * MM - w, (pys[k] + pys[k + 1]) / 2 + 1.0 * MM, t, size=7)

    # ---- 軸組図
    def draw_elev(self, cv, no, title, page_idx, axis, idx):
        b, rng = self.b, self.rng
        us = b.xs if axis == "Y" else b.ys          # 横方向に並ぶ通り
        ulab = xlabel if axis == "Y" else ylabel
        U, Z = us[-1], b.levels[-1][1]
        W, H = A3
        for den in (100, 150, 200):
            s = MM / den
            x_lo, x_hi = 15 * MM + 30 * MM, W - 135 * MM - 10 * MM - s * U
            y_lo, y_hi = 15 * MM + 10 * MM + s * Z, H - 12 * MM - 34 * MM
            if x_hi > x_lo and y_hi > y_lo:
                break
        ox = rng.uniform(x_lo, x_hi)
        oy = rng.uniform(y_lo, y_hi)
        P = lambda u, z: (ox + s * u, oy - s * z)
        frame = ylabel(idx) if axis == "Y" else xlabel(idx)
        self._sheet_meta(no, title, page_idx, "elev", den, {"frame": frame, "ox": ox, "oy": oy, "s": s})
        bottom = oy
        for k, u in enumerate(us):
            px = ox + s * u
            cv.line((px, oy - s * Z - 8 * MM), (px, bottom + 26 * MM), width=0.25, dashes=DASH_GRID)
            bubble(cv, (px, bottom + 30 * MM), ulab(k))
        for name, z in b.levels:
            py = oy - s * z
            cv.line((ox - 22 * MM, py), (ox + s * U + 8 * MM, py), width=0.25, dashes=DASH_GRID)
            cv.text(ox - 22 * MM, py - 0.8 * MM, name, size=7)
        cv.commit()
        wrong = None
        if self.bad_dim_frame == frame:
            wrong = {0: (us[1] - us[0]) - 400}
        self._dim_chain_h(cv, [ox + s * u for u in us], bottom + 13 * MM,
                          [us[k + 1] - us[k] for k in range(len(us) - 1)], wrong=wrong)
        zs = [z for _, z in b.levels]
        self._dim_chain_v(cv, [oy - s * z for z in zs], ox - 10 * MM, [zs[k + 1] - zs[k] for k in range(len(zs) - 1)])

        def col_ij(k):
            return (k, idx) if axis == "Y" else (idx, k)

        for si, st in enumerate(b.stories):
            z0, z1 = b.levels[si][1], b.levels[si + 1][1]
            lv_above = b.levels[si + 1][0]
            for k, u in enumerate(us):
                i, j = col_ij(k)
                m = b.col_marks[(st, i, j)]
                B, D = b.col_types[(m, st)]
                w = B if axis == "Y" else D
                # 上の梁せい分を除いた柱を描く
                beam_d = max(d for (mm_, lv), (_, d) in b.beam_types.items() if lv == lv_above)
                du = self.col_off[(st, i, j)][0 if axis == "Y" else 1]
                r = (P(u + du - w / 2, 0)[0], P(0, z1 - beam_d)[1], P(u + du + w / 2, 0)[0], P(0, z0)[1])
                cv.rect(r, fill=(0.55, 0.55, 0.55))
                drawn = m
                if self.mark_mismatch and self.mark_mismatch[0] == (st, i, j) and self.mark_mismatch[2] == frame:
                    drawn = self.mark_mismatch[1]
                force = self.mark_mismatch is not None and self.mark_mismatch[0] == (st, i, j)
                lab, lbb = self.label(cv, r[2] + 1.0 * MM, (r[1] + r[3]) / 2, drawn, force=force)
                self.add_app(no, page_idx, col_id(st, i, j), "column", r, lab, lbb)
        cv.commit()
        for li in range(1, len(b.levels)):
            lv, z = b.levels[li]
            st_below = b.stories[li - 1]
            for k in range(len(us) - 1):
                if axis == "Y":
                    bid = beam_id_x(lv, idx, k)
                else:
                    bid = beam_id_y(lv, idx, k)
                m = b.beam_marks[bid]
                _, Dd = b.beam_types.get((m, lv), (400, 800))
                i0, j0 = col_ij(k)
                i1, j1 = col_ij(k + 1)
                w0 = b.col_types[(b.col_marks[(st_below, i0, j0)], st_below)][0 if axis == "Y" else 1]
                w1 = b.col_types[(b.col_marks[(st_below, i1, j1)], st_below)][0 if axis == "Y" else 1]
                c0 = self.col_off[(st_below, i0, j0)][0 if axis == "Y" else 1]
                c1 = self.col_off[(st_below, i1, j1)][0 if axis == "Y" else 1]
                u0, u1 = us[k] + c0 + w0 / 2, us[k + 1] + c1 - w1 / 2
                r = (P(u0, 0)[0], P(0, z)[1], P(u1, 0)[0], P(0, z - Dd)[1])
                cv.rect(r, fill=(0.8, 0.8, 0.8))
                t = rng.uniform(0.3, 0.7)
                lab, lbb = self.label(cv, r[0] + (r[2] - r[0]) * t, r[1] - 1.2 * MM, m,
                                      force=(bid == self.undefined_beam))
                self.add_app(no, page_idx, bid, "beam", r, lab, lbb)
        cv.commit()
        title_block(cv, title, no, None if rng.random() < self.noise.p_no_scale else den)

    # ---- リスト
    def _table(self, cv, x0, y0, header, rows, cell_w=42 * MM, cell_h=16 * MM, head_w=24 * MM):
        ncol = len(header)
        xs = [x0, x0 + head_w] + [x0 + head_w + cell_w * (k + 1) for k in range(ncol)]
        ys = [y0 + 9 * MM] + [y0 + 9 * MM + cell_h * (k + 1) for k in range(len(rows))]
        ys = [y0] + ys
        for y in ys:
            cv.line((xs[0], y), (xs[-1], y), width=0.3)
        for x in xs:
            cv.line((x, ys[0]), (x, ys[-1]), width=0.3)
        cv.text((xs[0] + xs[1]) / 2, y0 + 4.5 * MM, "符号", size=8, anchor="c")
        for k, h in enumerate(header):
            cv.text((xs[k + 1] + xs[k + 2]) / 2, y0 + 4.5 * MM, h, size=8, anchor="c")
        for r, (rowlab, cells) in enumerate(rows):
            yc = (ys[r + 1] + ys[r + 2]) / 2
            cv.text((xs[0] + xs[1]) / 2, yc, rowlab, size=8, anchor="c")
            for k, lines in enumerate(cells):
                if lines is None:
                    continue
                xc = (xs[k + 1] + xs[k + 2]) / 2
                for n, t in enumerate(lines):
                    cv.text(xc, yc + (n - (len(lines) - 1) / 2) * 4.2 * MM, t, size=7, anchor="c")
        cv.commit()

    def draw_col_list(self, cv, no, title, page_idx):
        b = self.b
        self._sheet_meta(no, title, page_idx, "col_list", None, {})
        marks = ["C1", "C2", "C3"]
        rows = []
        for st in reversed(b.stories):
            cells = []
            for m in marks:
                B, D = b.col_types[(m, st)]
                cells.append([f"{B}×{D}", "主筋 12-D25", "帯筋 D13@100"])
            rows.append((story_jp(st), cells))
        self._table(cv, 30 * MM, 30 * MM, marks, rows)
        title_block(cv, title, no, None)

    def draw_beam_list(self, cv, no, title, page_idx):
        b = self.b
        self._sheet_meta(no, title, page_idx, "beam_list", None, {})
        marks = ["G1", "G2", "G3", "G4", "B1"]
        rows = []
        for lv, _ in reversed(b.levels[1:]):
            cells = []
            for m in marks:
                B, D = b.beam_types[(m, lv)]
                cells.append([f"{B}×{D}", "上端 4-D25", "下端 4-D25"])
            rows.append((level_jp(lv), cells))
        self._table(cv, 30 * MM, 30 * MM, marks, rows)
        title_block(cv, title, no, None)


def generate(out_pdf, out_gt, seed=0, noise: NoiseConfig | None = None):
    return Generator(seed, noise).run(out_pdf, out_gt)


if __name__ == "__main__":
    import sys
    generate(sys.argv[1], sys.argv[2], seed=int(sys.argv[3]) if len(sys.argv) > 3 else 0)
