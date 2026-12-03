"""図面文字起こし手法の比較ベンチマーク。

比較する手法（すべてローカル実行）
  ocr        : Tesseract 5（jpn+eng, psm 11）をページ全体に1回かける
  det_ocr    : PP-OCRv6 の文字領域検出（DBNet）→ 向き分類 → 認識（RapidOCR / ONNX）
  vlm        : Qwen2.5-VL 7B（Ollama）にページ全体を渡して書き起こさせる
  vlm_tiled  : 同じVLMに2×2分割した画像を渡し、結果を連結する（解像度の影響を見る補助条件）
  textlayer  : ベクターPDFのテキスト層（文字起こしの上限＝正解）

評価軸は Xu (2026) "Index Light, Reason Deep" (arXiv:2602.14162) に合わせる。
  検索   : BM25(k1=1.5, b=0.75) で PageR@1, PageR@3, MRR
  QA     : 正答率（数値は±1%、文字列はキーワード一致）。E2E（検索top-3）と Oracle（正解ページ）
  内訳   : 質問タイプ別（dimension / value / identification / specification / count）
  文字品質: CAD出力のラスタ（cad）とスキャン相当の劣化画像（scan）の差
  コスト : 前処理（文字起こし）の秒数とVLM呼び出し回数
"""
from __future__ import annotations

import base64
import zlib
import hashlib
import io
import json
import math
import os
import random
import re
import subprocess
import time
import unicodedata
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image, ImageFilter

HERE = Path(__file__).resolve().parent
CACHE = HERE / ".cache"
RESULTS = HERE / "results"
TESSDATA = CACHE / "tessdata"
OLLAMA = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
VLM_MODEL = "qwen2.5vl:7b"
READER_MODEL = "qwen2.5:7b-instruct-q4_K_M"
VLM_SIDE = 1792          # VLMに渡す画像の長辺(px)
CAD_DPI = 200
SCAN_DPI = 150

APPROACHES = ["ocr", "det_ocr", "vlm", "vlm_tiled"]
COND_APPROACHES = {"cad": APPROACHES, "scan": ["ocr", "det_ocr", "vlm"]}  # タイルは補助条件なのでcadのみ
TILED_DOCS = {"syn1", "syn2"}  # タイルは計算時間の都合で合成2セットだけ（補助条件）
LABELS = {"ocr": "OCR (Tesseract)", "det_ocr": "Det+OCR (PP-OCRv6)", "vlm": "VLM (Qwen2.5-VL 7B)",
          "vlm_tiled": "VLM 2×2タイル", "textlayer": "テキスト層（上限）", "vlm_direct": "VLM直接QA"}


# =========================================================================== コーパス

@dataclass
class Page:
    doc: str        # 例 "syn1" / "real"
    page: int
    sheet: str      # 図番
    title: str
    pdf: str

    @property
    def key(self):
        return f"{self.doc}_p{self.page:02d}"


def synthetic_noise():
    """realistic プリセットから「1文字ずつ別オブジェクト」だけ外したもの。
    画像の見た目は同じで、テキスト層を正解として使えるようにするため。"""
    from drawmatch.generator import PRESETS
    from dataclasses import replace
    return replace(PRESETS["realistic"], p_split_text=0.0)


def build_synthetic(seeds=(1, 2, 3)) -> list[Page]:
    from drawmatch.generator import generate
    out = []
    d = CACHE / "corpus"
    d.mkdir(parents=True, exist_ok=True)
    for s in seeds:
        pdf, gtp = d / f"syn{s}.pdf", d / f"syn{s}.json"
        if not pdf.exists():
            generate(str(pdf), str(gtp), seed=s, noise=synthetic_noise())
        gt = json.loads(gtp.read_text())
        for sh in gt["sheets"]:
            out.append(Page(f"syn{s}", sh["page"], sh["sheet"], sh["title"], str(pdf)))
    return sorted(out, key=lambda p: p.key)


def build_real(pdf="test_pdfs/fuji.pdf", pages=(0, 2, 5, 8, 12, 16, 20, 26)) -> list[Page]:
    root = HERE.parents[1]
    path = root / pdf
    if not path.exists():
        return []
    return [Page("real", i, f"R-{i:02d}", "", str(path)) for i in pages]


def gt_text(p: Page) -> str:
    """テキスト層（正解）。実図面先頭のプロット情報行（ファイルパス）は画像に写らないので除く。"""
    page = pymupdf.open(p.pdf)[p.page]
    lines = [ln for ln in page.get_text().splitlines() if ln.strip() and not ln.startswith("c:\\")]
    return "\n".join(lines)


# =========================================================================== 画像化

def render(p: Page, cond: str) -> Image.Image:
    path = CACHE / "img" / cond / f"{p.key}.png"
    if path.exists():
        return Image.open(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    page = pymupdf.open(p.pdf)[p.page]
    if cond == "cad":
        pix = page.get_pixmap(dpi=CAD_DPI, colorspace=pymupdf.csGRAY)
        im = Image.frombytes("L", (pix.width, pix.height), pix.samples)
    elif cond == "scan":
        im = degrade(page, seed=zlib.crc32(p.key.encode()) % 10_000)  # 注: 本報告のscan画像は hash() 由来のシードで生成済み（.cache に保存）
    else:
        raise ValueError(cond)
    im.save(path)
    return im


def degrade(page, seed=0) -> Image.Image:
    """スキャン相当の劣化：低解像度、微小回転、紙色、ぼけ、ノイズ、JPEG圧縮。"""
    rng = np.random.default_rng(seed)
    pix = page.get_pixmap(dpi=SCAN_DPI, colorspace=pymupdf.csGRAY)
    im = Image.frombytes("L", (pix.width, pix.height), pix.samples)
    im = im.rotate(float(rng.uniform(-0.8, 0.8)), resample=Image.BILINEAR, fillcolor=255)
    im = im.filter(ImageFilter.GaussianBlur(0.9))
    a = np.asarray(im, dtype=np.float32)
    a = 25 + a * 0.85                                    # 紙の地色とコントラスト低下
    a += rng.normal(0, 14, a.shape)                      # センサノイズ
    specks = rng.random(a.shape) < 0.0008                # ごみ
    a[specks] = 40
    im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    b = io.BytesIO()
    im.save(b, "JPEG", quality=35)
    return Image.open(io.BytesIO(b.getvalue())).convert("L")


# =========================================================================== 文字起こし

@dataclass
class Item:
    text: str
    box: tuple | None = None   # (x0, y0, x1, y1) 画像px


def serialize(items: list[Item]) -> str:
    """箱付きの認識結果を、上から下・左から右の読み順で1行1項目に並べる。"""
    boxed = [it for it in items if it.box]
    if not boxed:
        return "\n".join(it.text for it in items)
    hs = [it.box[3] - it.box[1] for it in boxed]
    band = max(4.0, float(np.median(hs)) * 0.6)
    boxed.sort(key=lambda it: (round(((it.box[1] + it.box[3]) / 2) / band), it.box[0]))
    return "\n".join(it.text for it in boxed)


def run_tesseract(im: Image.Image) -> list[Item]:
    b = io.BytesIO()
    im.save(b, "PNG")
    env = dict(os.environ, TESSDATA_PREFIX=str(TESSDATA))
    out = subprocess.run(["tesseract", "stdin", "stdout", "-l", "jpn+eng", "--psm", "11", "-c", "tessedit_create_tsv=1"],
                         input=b.getvalue(), capture_output=True, env=env, check=True).stdout.decode()
    if not out.startswith("level"):
        raise RuntimeError("tesseract がTSVを出力しなかった: " + out[:200])
    words = {}
    for row in out.splitlines()[1:]:
        c = row.split("\t")
        if len(c) < 12 or not c[11].strip() or float(c[10]) < 0:
            continue
        key = (c[2], c[3], c[4])  # block, par, line
        x, y, w, h = map(int, c[6:10])
        words.setdefault(key, []).append((x, y, w, h, c[11]))
    items = []
    for ws in words.values():
        ws.sort()
        x0 = min(w[0] for w in ws); y0 = min(w[1] for w in ws)
        x1 = max(w[0] + w[2] for w in ws); y1 = max(w[1] + w[3] for w in ws)
        items.append(Item(" ".join(w[4] for w in ws), (x0, y0, x1, y1)))
    return items


_rapid = None


def run_det_ocr(im: Image.Image) -> list[Item]:
    global _rapid
    if _rapid is None:
        import logging
        from rapidocr import RapidOCR
        _rapid = RapidOCR(params={"Global.use_cls": True, "Global.log_level": "error"})
        logging.getLogger("RapidOCR").setLevel(logging.ERROR)
    r = _rapid(np.asarray(im.convert("RGB")))
    if r.txts is None:
        return []
    items = []
    for t, box in zip(r.txts, r.boxes):
        xs, ys = [p[0] for p in box], [p[1] for p in box]
        items.append(Item(t, (min(xs), min(ys), max(xs), max(ys))))
    return items


def explain_det_ocr(im: Image.Image) -> dict:
    """物体検出+OCRの中間結果を取り出す（図示用）。run_det_ocr と同じモデル・設定で、
    各段階（縮小 → DBNet確率マップ → 四角形 → 切り出し・回転 → 向き分類 → 認識）の出力を返す。"""
    from rapidocr.utils.process_img import get_rotate_crop_image
    run_det_ocr(Image.new("L", (64, 64), 255))           # エンジンを初期化
    eng = _rapid
    arr = np.asarray(im.convert("RGB"))[:, :, ::-1].copy()  # RapidOCR は BGR で処理する
    img, _ = eng.preprocess_img(arr)                       # 長辺 max_side_len(2000px) に縮小
    det = eng._load_det_model()
    x = det.get_preprocess()(img)
    prob = det.session(x)[0, 0]                            # 各画素が文字領域である確率
    boxes, box_scores = det.postprocess_op(det.session(x), img.shape[:2])
    boxes = det.sorted_boxes(boxes)
    raw_crops = [get_rotate_crop_image(img, b.copy()) for b in boxes]
    cls = eng._load_cls_model()(raw_crops)
    rec = eng._load_rec_model()
    from rapidocr.ch_ppocr_rec import TextRecInput
    r = rec(TextRecInput(img=cls.img_list, return_word_box=False))
    ph, pw = prob.shape
    return {"img": img[:, :, ::-1], "prob": prob, "prob_scale": (img.shape[1] / pw, img.shape[0] / ph),
            "boxes": boxes, "box_scores": box_scores, "raw_crops": raw_crops,
            "cls_crops": cls.img_list, "cls_labels": cls.cls_res, "texts": r.txts, "scores": r.scores,
            "params": {k: getattr(det.postprocess_op, k) for k in ("thresh", "box_thresh", "unclip_ratio")},
            "scale": img.shape[1] / im.size[0]}


VLM_PROMPT = """You are an OCR engine for engineering drawings. Transcribe ALL text visible in this drawing image.
Rules:
- Output one text item per line, reading top-to-bottom, left-to-right.
- If the same text appears several times (e.g. member marks like C1, G1, or dimension numbers), output it once for EACH occurrence.
- Include every number (dimensions, levels), grid labels, member marks, and all title-block text (Japanese as-is).
- Output only the transcribed text, no explanations."""


def find_loop(lines: list[str]) -> int | None:
    """末尾で同じ行の並び（周期p）が繰り返し続けていれば、残す行数を返す。
    図面上の正当な繰り返し（軸組図のG1が最大16個など）を消さないよう、
    周期1は24回、周期2以上は8回を超えたときだけ反復ループとみなし、そこまでを残す。"""
    n = len(lines)
    for p in range(1, 41):
        k = 24 if p == 1 else 8
        if n < p * (k + 1):
            continue
        cyc = lines[n - p:]
        if all(lines[n - p * (r + 1): n - p * r] == cyc for r in range(k + 1)):
            j = n - p * (k + 1)
            while j - p >= 0 and lines[j - p: j] == cyc:
                j -= p
            return j + p * k
    return None


def ollama_chat(model, prompt, images=(), num_predict=2048, num_ctx=16384, timeout=1800, guard=False) -> dict:
    """guard=True のときはストリーミングで受け取り、反復ループを検出したら生成を打ち切る。"""
    msg = {"role": "user", "content": prompt}
    if images:
        msg["images"] = [_b64(im) for im in images]
    body = {"model": model, "stream": guard, "messages": [msg], "keep_alive": "30m",
            "options": {"temperature": 0, "seed": 0, "num_ctx": num_ctx, "num_predict": num_predict,
                        "repeat_penalty": 1.0}}
    req = urllib.request.Request(f"{OLLAMA}/api/chat", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    if not guard:
        return json.load(urllib.request.urlopen(req, timeout=timeout))
    text, looped, checked = "", False, 0
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            chunk = json.loads(raw)
            text += chunk.get("message", {}).get("content", "")
            lines = [ln.strip() for ln in text.split("\n")[:-1] if ln.strip()]
            if len(lines) > checked:
                checked = len(lines)
                cut = find_loop(lines)
                if cut is not None:
                    text, looped = "\n".join(lines[:cut]), True
                    break
            if chunk.get("done"):
                break
    return {"message": {"content": text}, "looped": looped}


def unload(model):
    body = {"model": model, "keep_alive": 0}
    req = urllib.request.Request(f"{OLLAMA}/api/generate", json.dumps(body).encode(), {"Content-Type": "application/json"})
    urllib.request.urlopen(req, timeout=120).read()


def _b64(im: Image.Image) -> str:
    im = im.convert("RGB")
    im.thumbnail((VLM_SIDE, VLM_SIDE), Image.LANCZOS)
    b = io.BytesIO()
    im.save(b, "PNG")
    return base64.b64encode(b.getvalue()).decode()


def _vlm_lines(text: str) -> list[str]:
    lines = []
    for ln in text.splitlines():
        ln = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", ln).strip().strip("`")
        if ln:
            lines.append(ln)
    return lines


LOOPS = []   # 直近の文字起こしで反復ループを打ち切った回数（transcribe が記録する）


def run_vlm(im: Image.Image) -> list[Item]:
    r = ollama_chat(VLM_MODEL, VLM_PROMPT, [im], guard=True)
    LOOPS.append(r["looped"])
    return [Item(t) for t in _vlm_lines(r["message"]["content"])]


def run_vlm_tiled(im: Image.Image, overlap=0.06) -> list[Item]:
    W, H = im.size
    items = []
    for r in range(2):
        for c in range(2):
            x0 = max(0, int((c / 2 - overlap) * W)); x1 = min(W, int(((c + 1) / 2 + overlap) * W))
            y0 = max(0, int((r / 2 - overlap) * H)); y1 = min(H, int(((r + 1) / 2 + overlap) * H))
            res = ollama_chat(VLM_MODEL, VLM_PROMPT, [im.crop((x0, y0, x1, y1))], guard=True)
            LOOPS.append(res["looped"])
            items += [Item(t) for t in _vlm_lines(res["message"]["content"])]
    return items


# --------------------------------------------------------------------------- 水平補正（追加実験）

def estimate_skew(im: Image.Image, lo=-3.0, hi=3.0) -> float:
    """射影プロファイル法でページの傾きを推定する。図面は通り芯・寸法線などの長い水平線が多いので、
    回転させたときに行ごとの黒画素数の分布が最も尖る角度を探す。返り値は im.rotate() に渡す角度（度）。"""
    small = im.convert("L").copy()
    small.thumbnail((1400, 1400))
    a = (np.asarray(small) < 140).astype(np.uint8) * 255
    b = Image.fromarray(a)

    def sharpness(t):
        prof = np.asarray(b.rotate(t, resample=Image.BILINEAR, fillcolor=0), dtype=np.float32).sum(1)
        return float(np.sum(np.diff(prof) ** 2))
    coarse = np.arange(lo, hi + 1e-9, 0.1)
    best = max(coarse, key=sharpness)
    fine = np.arange(best - 0.1, best + 0.1 + 1e-9, 0.01)
    return float(max(fine, key=sharpness))


def deskew(im: Image.Image) -> tuple[Image.Image, float]:
    t = estimate_skew(im)
    if abs(t) < 0.05:
        return im, t
    return im.convert("L").rotate(t, resample=Image.BICUBIC, fillcolor=255), t


def run_ocr_deskew(im: Image.Image) -> list[Item]:
    return run_tesseract(deskew(im)[0])


def run_det_ocr_deskew(im: Image.Image) -> list[Item]:
    return run_det_ocr(deskew(im)[0])


def run_det_ocr_orient(im: Image.Image) -> list[Item]:
    """物体検出+OCR に向き補正を足したもの。検出・切り出しは同じで、向き分類器の代わりに
    0°/180°（ほぼ正方形か縦長なら 90°/270° も）で認識し、認識信頼度が最も高い向きを採る。"""
    from rapidocr.utils.process_img import get_rotate_crop_image
    from rapidocr.ch_ppocr_rec import TextRecInput
    run_det_ocr(Image.new("L", (64, 64), 255))
    eng = _rapid
    arr = np.asarray(im.convert("RGB"))[:, :, ::-1].copy()
    img, op = eng.preprocess_img(arr)
    det = eng._load_det_model()
    res = det(img)
    if res.boxes is None:
        return []
    crops = [get_rotate_crop_image(img, b.copy()) for b in res.boxes]
    cand, owner = [], []
    for i, c in enumerate(crops):
        vs = [c, np.rot90(c, 2)]
        if c.shape[0] / c.shape[1] >= 1.0:
            vs += [np.rot90(c, 1), np.rot90(c, 3)]
        cand += [np.ascontiguousarray(v) for v in vs]
        owner += [i] * len(vs)
    r = eng._load_rec_model()(TextRecInput(img=cand, return_word_box=False))
    best = {}
    for i, t, sc in zip(owner, r.txts, r.scores):
        if i not in best or sc > best[i][1]:
            best[i] = (t, sc)
    ratio_w, ratio_h = op["preprocess"]["ratio_w"], op["preprocess"]["ratio_h"]
    items = []
    for i, b in enumerate(res.boxes):
        t, sc = best[i]
        if sc < 0.5 or not t:
            continue
        xs, ys = b[:, 0] * ratio_w, b[:, 1] * ratio_h
        items.append(Item(t, (xs.min(), ys.min(), xs.max(), ys.max())))
    return items


ORIENT_LABELS = {0: "そのまま", 2: "180°回転", 1: "左に90°", 3: "右に90°"}


def orient_candidates(crop: np.ndarray) -> list[dict]:
    """向き補正で試す候補（run_det_ocr_orient と同じ規則）と、それぞれの認識結果。
    k は np.rot90 の回数（反時計回りに 90°×k）。"""
    from rapidocr.ch_ppocr_rec import TextRecInput
    run_det_ocr(Image.new("L", (64, 64), 255))
    ks = [0, 2] + ([1, 3] if crop.shape[0] / crop.shape[1] >= 1.0 else [])
    imgs = [np.ascontiguousarray(np.rot90(crop, k)) for k in ks]
    r = _rapid._load_rec_model()(TextRecInput(img=imgs, return_word_box=False))
    out = [{"k": k, "label": ORIENT_LABELS[k], "img": im, "text": t, "score": float(sc)}
           for k, im, t, sc in zip(ks, imgs, r.txts, r.scores)]
    best = max(out, key=lambda d: d["score"])
    for d in out:
        d["chosen"] = d is best
    return out


def run_det_ocr_deskew_orient(im: Image.Image) -> list[Item]:
    return run_det_ocr_orient(deskew(im)[0])


RUNNERS = {"ocr": run_tesseract, "det_ocr": run_det_ocr, "vlm": run_vlm, "vlm_tiled": run_vlm_tiled,
           "ocr_deskew": run_ocr_deskew, "det_ocr_deskew": run_det_ocr_deskew,
           "det_ocr_orient": run_det_ocr_orient, "det_ocr_deskew_orient": run_det_ocr_deskew_orient}
VLM_CALLS = {"ocr": 0, "det_ocr": 0, "vlm": 1, "vlm_tiled": 4, "textlayer": 0,
             "ocr_deskew": 0, "det_ocr_deskew": 0, "det_ocr_orient": 0, "det_ocr_deskew_orient": 0}


_CJK = r"\u3040-\u30ff\u4e00-\u9fff"


def clean(text: str) -> str:
    """全手法に共通の後処理。認識器が数値・配筋記号の途中や和文字の間に入れた空白を詰める
    （例 "7 0 0×7 0 0" → "700×700", "D 1 3 @10 0" → "D13@100", "サン プル" → "サンプル"）。
    別々の符号（"G1 G1"）の間の空白は残す。"""
    t = text
    for _ in range(3):
        t = re.sub(r"(?<=[0-9]) +(?=[0-9×@.\-])", "", t)
        t = re.sub(r"(?<=[×@\-]) +(?=[0-9A-Za-z])", "", t)
        t = re.sub(r"(?<=\bD) +(?=[0-9])", "", t)
        t = re.sub(rf"(?<=[{_CJK}]) +(?=[{_CJK}])", "", t)
    return t


def transcribe(p: Page, approach: str, cond: str) -> dict:
    """結果は .cache/transcripts にページ単位でキャッシュする（生の出力）。返す text には clean() をかける。"""
    rec = _transcribe_raw(p, approach, cond)
    if approach != "textlayer":
        rec = dict(rec, raw=rec["text"], text=clean(rec["text"]))
    return rec


def _transcribe_raw(p: Page, approach: str, cond: str) -> dict:
    path = CACHE / "transcripts" / cond / approach / f"{p.key}.json"
    if path.exists():
        return json.loads(path.read_text())
    if approach == "textlayer":
        rec = {"text": gt_text(p), "seconds": 0.0}
    else:
        im = render(p, cond)
        LOOPS.clear()
        t = time.time()
        items = RUNNERS[approach](im)
        rec = {"text": serialize(items), "seconds": time.time() - t, "loops": sum(LOOPS), "calls": len(LOOPS)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, ensure_ascii=False))
    return rec


# =========================================================================== 正規化・文字起こし忠実度

def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower()
    s = re.sub(r"(?<=\d)\s*[x×ｘ*]\s*(?=\d)", "×", s)
    s = s.replace("−", "-").replace("―", "-").replace("ー", "ー")
    return s


TOKEN_RE = re.compile(r"[a-z]+-?\d+(?:[-@/]\d+)*|\d+(?:[×/@.-]\d+)*|[a-z]+-?d\d+(?:@\d+)?")


def alnum_tokens(s: str) -> Counter:
    """符号・寸法・図番のような英数字トークン（C1, 6000, s-05, 12-d25, 750×850 …）。"""
    return Counter(TOKEN_RE.findall(norm(s)))


def char_bag(s: str) -> Counter:
    return Counter(ch for ch in norm(s) if not ch.isspace())


def prf(pred: Counter, gold: Counter) -> tuple[float, float, float]:
    tp = sum((pred & gold).values())
    p = tp / max(1, sum(pred.values()))
    r = tp / max(1, sum(gold.values()))
    f = 0.0 if p + r == 0 else 2 * p * r / (p + r)
    return p, r, f


def fidelity(pred: str, gold: str) -> dict:
    tp, tr, tf = prf(alnum_tokens(pred), alnum_tokens(gold))
    cp, cr, cf = prf(char_bag(pred), char_bag(gold))
    jp_gold = Counter({k: v for k, v in char_bag(gold).items() if ord(k) > 0x3000})
    jp_pred = Counter({k: v for k, v in char_bag(pred).items() if ord(k) > 0x3000})
    return {"tok_P": tp, "tok_R": tr, "tok_F1": tf, "chr_P": cp, "chr_R": cr, "chr_F1": cf,
            "jp_R": prf(jp_pred, jp_gold)[1] if jp_gold else float("nan")}


# =========================================================================== BM25

def bm25_tokens(s: str) -> list[str]:
    """英数字トークン＋日本語の文字bigram。"""
    s = norm(s)
    toks = TOKEN_RE.findall(s) + re.findall(r"[a-z0-9]+", s)
    jp = re.findall(r"[\u3040-\u30ff\u4e00-\u9fff]+", s)
    for w in jp:
        toks += [w[i:i + 2] for i in range(len(w) - 1)] or [w]
    return toks


class BM25:
    def __init__(self, docs: list[list[str]], k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.len = [len(d) for d in docs]
        self.avg = sum(self.len) / max(1, len(docs)) or 1.0
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log((n - v + 0.5) / (v + 0.5) + 1) for t, v in df.items()}

    def scores(self, q: list[str]) -> list[float]:
        out = []
        for tf, L in zip(self.tf, self.len):
            s = 0.0
            for t in q:
                f = tf.get(t, 0)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * L / self.avg))
            out.append(s)
        return out


def rank_pages(texts: dict[str, str], query: str) -> list[str]:
    keys = sorted(texts)
    bm = BM25([bm25_tokens(texts[k]) for k in keys])
    sc = bm.scores(bm25_tokens(query))
    return [k for _, k in sorted(zip(sc, keys), key=lambda x: (-x[0], x[1]))]


# =========================================================================== 質問生成

QTYPES = ["dimension", "value", "identification", "specification", "count"]
PER_DOC = {"dimension": 8, "value": 6, "identification": 7, "specification": 5, "count": 4}


def make_questions(doc: str, seed=0) -> list[dict]:
    """論文と同様、質問には図番・図面名称などの位置特定情報を必ず含める。
    正解は gt.json から作り、そのページのテキスト層に実際に描かれているものだけ採用する。"""
    gt = json.loads((CACHE / "corpus" / f"{doc}.json").read_text())
    pdf = pymupdf.open(CACHE / "corpus" / f"{doc}.pdf")
    rng = random.Random(f"{doc}-{seed}")
    sheets = {s["sheet"]: s for s in gt["sheets"]}
    words = {s["sheet"]: [norm(w[4]) for w in pdf[s["page"]].get_text("words")] for s in gt["sheets"]}
    texts = {s["sheet"]: norm(pdf[s["page"]].get_text()) for s in gt["sheets"]}
    key = lambda sh: f"{doc}_p{sheets[sh]['page']:02d}"
    pool = {t: [] for t in QTYPES}

    def add(t, sh, q, a, kind):
        if norm(a) in texts[sh] or kind == "count":
            pool[t].append({"doc": doc, "type": t, "sheet": sh, "page": key(sh), "q": q, "a": a, "kind": kind})

    col = next(s for s in gt["sheets"] if s["kind"] == "col_list")["sheet"]
    beam = next(s for s in gt["sheets"] if s["kind"] == "beam_list")["sheet"]
    pdfcol = pdf[sheets[col]["page"]].get_text()
    stories = sorted({m.group(0) for m in re.finditer(r"\d+階", pdfcol)})
    # --- dimension：部材リストの断面寸法
    from drawmatch.generator import Generator
    g = Generator(seed=int(doc[3:]), noise=synthetic_noise())
    for (m, st), (B, D) in g.b.col_types.items():
        add("dimension", col, f"図番{col}「柱リスト」で、{st[:-1]}階の柱{m}の断面寸法(B×D)は？", f"{B}×{D}", "text")
    for (m, lv), (B, D) in g.b.beam_types.items():
        add("dimension", beam, f"図番{beam}「梁リスト」で、{lv[:-2]}階の梁{m}の断面寸法(B×D)は？", f"{B}×{D}", "text")
    # --- value：伏図のスパン寸法、軸組図の階高
    X, Y, L = gt["grids"]["X"], gt["grids"]["Y"], gt["grids"]["levels"]
    xs, ys, lv = list(X.items()), list(Y.items()), list(L.items())
    for s in gt["sheets"]:
        sh = s["sheet"]
        if s["kind"] == "plan":
            for (a, xa), (b, xb) in zip(xs, xs[1:]):
                add("value", sh, f"図番{sh}「{s['title']}」で、{a}通りと{b}通りの間の寸法(mm)は？", str(xb - xa), "num")
            for (a, ya), (b, yb) in zip(ys, ys[1:]):
                add("value", sh, f"図番{sh}「{s['title']}」で、{a}通りと{b}通りの間の寸法(mm)は？", str(yb - ya), "num")
        if s["kind"] == "elev":
            for (a, za), (b, zb) in zip(lv, lv[1:]):
                add("value", sh, f"図番{sh}「{s['title']}」で、{a}から{b}までの階高(mm)は？", str(zb - za), "num")
    # --- identification：位置にある部材の符号、図番から図面名称
    for ap in gt["appearances"]:
        if ap["kind"] != "column" or not ap.get("label"):
            continue
        s = sheets[ap["sheet"]]
        if s["kind"] != "plan":
            continue
        _, st, xi, yj = ap["instance"].split("|")
        add("identification", s["sheet"], f"図番{s['sheet']}「{s['title']}」で、{xi}通りと{yj}通りの交点にある柱の符号は？",
            ap["label"], "text")
    for s in gt["sheets"]:
        add("identification", s["sheet"], f"図番{s['sheet']}の図面名称は？", s["title"], "text")
    # --- specification：配筋と縮尺
    for st in stories:
        for m in ("C1", "C2", "C3"):
            add("specification", col, f"図番{col}「柱リスト」で、{st}の柱{m}の主筋は？", "12-D25", "text")
            add("specification", col, f"図番{col}「柱リスト」で、{st}の柱{m}の帯筋は？", "D13@100", "text")
    for m in ("G1", "G2", "G3", "G4", "B1"):
        add("specification", beam, f"図番{beam}「梁リスト」で、梁{m}の上端筋は？", "4-D25", "text")
    for s in gt["sheets"]:
        if s.get("scale") and f"1/{s['scale']}" in texts[s["sheet"]]:
            add("specification", s["sheet"], f"図番{s['sheet']}「{s['title']}」の縮尺は？", f"1/{s['scale']}", "text")
    # --- count：シート上の符号の数（テキスト層で数える）
    for s in gt["sheets"]:
        if s["kind"] not in ("plan", "elev"):
            continue
        c = Counter(w for w in words[s["sheet"]] if re.fullmatch(r"[cgb]\d", w))
        for m, n in c.items():
            if n >= 2:
                add("count", s["sheet"], f"図番{s['sheet']}「{s['title']}」に記入されている符号{m.upper()}は何箇所？", str(n), "num")
    qs = []
    for t in QTYPES:
        rng.shuffle(pool[t])
        qs += pool[t][:PER_DOC[t]]
    for i, q in enumerate(qs):
        q["id"] = f"{doc}-q{i:02d}"
    return qs


# =========================================================================== 読み手（Reader）と採点

READER_PROMPT = """以下は構造図面のページから文字起こししたテキストです。この情報だけを使って質問に答えてください。
答えだけを短く出力してください（数値なら数値のみ、符号ならその符号のみ）。分からない場合は「不明」と答えてください。

{context}

質問: {q}
答え:"""


def reader_answer(pages: list[tuple[str, str]], q: str) -> str:
    ctx = "\n\n".join(f"=== ページ{i + 1} ===\n{t[:6000]}" for i, (_, t) in enumerate(pages))
    r = ollama_chat(READER_MODEL, READER_PROMPT.format(context=ctx, q=q), num_predict=40, num_ctx=12288)
    return r["message"]["content"].strip()


DIRECT_PROMPT = """この構造図面の画像を見て質問に答えてください。答えだけを短く出力してください（数値なら数値のみ、符号ならその符号のみ）。

質問: {q}
答え:"""


def vlm_direct_answer(im: Image.Image, q: str) -> str:
    r = ollama_chat(VLM_MODEL, DIRECT_PROMPT.format(q=q), [im], num_predict=40)
    return r["message"]["content"].strip()


def correct(pred: str, gold: str, kind: str) -> bool:
    """数値は±1%、文字列はキーワード一致（論文 4.1.4 に準拠）。"""
    p, g = norm(pred), norm(gold)
    if kind == "num":
        nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", p.replace(",", ""))]
        gv = float(g)
        return any(abs(x - gv) <= 0.01 * abs(gv) for x in nums[:3])
    p = re.sub(r"\s", "", p)
    g = re.sub(r"\s", "", g)
    return re.search(rf"(?<![0-9a-z]){re.escape(g)}(?![0-9a-z])", p) is not None


def answer_recall(text: str, q: dict) -> bool:
    """読み手に依存しない上限：正解ページの文字起こしに答えが書かれているか。
    count は、符号がちょうど正解の個数だけ書き起こされているかで判定する。"""
    toks = re.findall(r"[0-9a-z×/@.-]+|[\u3040-\u30ff\u4e00-\u9fff]+", re.sub(r"\s", " ", norm(text)))
    if q["type"] == "count":
        mark = norm(re.search(r"符号([A-Z]\d)", q["q"]).group(1))
        return sum(t == mark for t in toks) == int(q["a"])
    g = re.sub(r"\s", "", norm(q["a"]))
    flat = re.sub(r"\s", "", norm(text))
    if re.fullmatch(r"[0-9a-z×/@.-]+", g):
        return g in toks
    return g in flat


def bootstrap_diff(a: list[bool], b: list[bool], n=5000, seed=0) -> tuple[float, float, float]:
    """対応のある正誤列の差（a−b）と、その95%ブートストラップ信頼区間。"""
    rng = np.random.default_rng(seed)
    x = np.asarray(a, float) - np.asarray(b, float)
    idx = rng.integers(0, len(x), (n, len(x)))
    d = x[idx].mean(1)
    return float(x.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


# =========================================================================== 実験の実行

def evaluate(pages: list[Page], questions: list[dict], conds=("cad", "scan"),
             approaches=APPROACHES, log=print) -> dict:
    """結果は results/*.json に保存し、再実行時はキャッシュを使う。"""
    RESULTS.mkdir(exist_ok=True)
    qa_path = RESULTS / "qa_answers.json"
    answers = json.loads(qa_path.read_text()) if qa_path.exists() else {}
    configs = [("cad", "textlayer")] + [(c, a) for c in conds for a in approaches if a in COND_APPROACHES[c]]
    docs = sorted({p.doc for p in pages})
    retr, qa = [], []
    for cond, ap in configs:
        sub = [p for p in pages if ap != "vlm_tiled" or p.doc in TILED_DOCS]
        texts = {p.key: transcribe(p, ap, cond)["text"] for p in sub}
        for q in questions:
            if ap == "vlm_tiled" and q["doc"] not in TILED_DOCS:
                continue
            dtexts = {k: v for k, v in texts.items() if k.startswith(q["doc"] + "_")}
            ranked = rank_pages(dtexts, q["q"])
            rank = ranked.index(q["page"]) + 1
            retr.append({"cond": cond, "approach": ap, "id": q["id"], "type": q["type"], "rank": rank})
            for mode in ("e2e", "oracle"):
                ctx = [(r, dtexts[r]) for r in ranked[:3]] if mode == "e2e" else [(q["page"], dtexts[q["page"]])]
                h = hashlib.md5("\x00".join(t for _, t in ctx).encode()).hexdigest()[:10]
                k = f"{cond}|{ap}|{mode}|{q['id']}|{h}"
                if k not in answers:
                    answers[k] = reader_answer(ctx, q["q"])
                    qa_path.write_text(json.dumps(answers, ensure_ascii=False, indent=0))
                qa.append({"cond": cond, "approach": ap, "mode": mode, "id": q["id"], "type": q["type"],
                           "hit3": rank <= 3, "pred": answers[k], "gold": q["a"],
                           "ok": correct(answers[k], q["a"], q["kind"])})
        log(f"done {cond}/{ap}")
    (RESULTS / "retrieval.json").write_text(json.dumps(retr, ensure_ascii=False))
    (RESULTS / "qa.json").write_text(json.dumps(qa, ensure_ascii=False))
    return {"retrieval": retr, "qa": qa}


def run_vlm_direct(questions: list[dict], pages: list[Page], cond="cad") -> list[dict]:
    """論文の DVI と同じく「正解ページの画像＋質問」をVLMに渡す Oracle 条件。"""
    path = RESULTS / f"vlm_direct_{cond}.json"
    cache = json.loads(path.read_text()) if path.exists() else {}
    bykey = {p.key: p for p in pages}
    rows = []
    for q in questions:
        if q["id"] not in cache:
            cache[q["id"]] = vlm_direct_answer(render(bykey[q["page"]], cond), q["q"])
            path.write_text(json.dumps(cache, ensure_ascii=False, indent=0))
        rows.append({"cond": cond, "approach": "vlm_direct", "mode": "oracle", "id": q["id"], "type": q["type"],
                     "pred": cache[q["id"]], "gold": q["a"], "ok": correct(cache[q["id"]], q["a"], q["kind"])})
    return rows


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["transcribe", "qa", "direct", "all"])
    a = ap.parse_args()
    syn, real = build_synthetic(), build_real()
    qs = [q for d in sorted({p.doc for p in syn}) for q in make_questions(d)]
    (RESULTS).mkdir(exist_ok=True)
    (RESULTS / "questions.json").write_text(json.dumps(qs, ensure_ascii=False, indent=1))
    if a.stage in ("transcribe", "all"):
        jobs = [(p, "textlayer", "cad") for p in syn + real]
        jobs += [(p, x, c) for c in ("cad", "scan") for x in COND_APPROACHES[c] for p in syn
                 if x != "vlm_tiled" or p.doc in TILED_DOCS]
        jobs += [(p, x, "cad") for x in ("ocr", "det_ocr", "vlm") for p in real]
        for i, (p, x, c) in enumerate(jobs):
            r = transcribe(p, x, c)
            print(f"[{i + 1}/{len(jobs)}] {c}/{x}/{p.key} {r['seconds']:.1f}s", flush=True)
    if a.stage in ("qa", "all"):
        unload(VLM_MODEL)
        evaluate(syn, qs, log=lambda s: print(s, flush=True))
    if a.stage in ("direct", "all"):
        unload(READER_MODEL)
        run_vlm_direct(qs, syn)
        print("done vlm_direct", flush=True)


if __name__ == "__main__":
    main()
