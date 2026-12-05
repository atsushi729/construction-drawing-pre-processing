"""検証用HTMLレポート: 矛盾一覧と検索結果を、図面の切り抜き画像付きで出す。"""
from __future__ import annotations

import base64
import html
import io

import pymupdf
from PIL import Image, ImageDraw

from .search import query

CSS = """
body{font-family:-apple-system,'Hiragino Sans','Noto Sans JP',sans-serif;margin:24px;color:#1d1d1f;max-width:1200px}
h1{font-size:22px} h2{font-size:18px;margin-top:32px;border-bottom:1px solid #ddd;padding-bottom:4px}
h3{font-size:15px;margin:18px 0 6px}
table{border-collapse:collapse;font-size:13px;margin:8px 0}
td,th{border:1px solid #ddd;padding:4px 8px;text-align:left;vertical-align:top}
th{background:#f5f5f7}
.crops{display:flex;flex-wrap:wrap;gap:10px;margin:6px 0 14px}
.crop{border:1px solid #ccc;padding:4px;font-size:12px;background:#fafafa}
.crop img{display:block;max-height:220px}
.tag{display:inline-block;padding:1px 6px;border-radius:3px;font-size:12px;background:#eee;margin-right:4px}
.bad{background:#ffe5e5} .ok{background:#e5f6e8}
.mono{font-family:ui-monospace,Menlo,monospace;font-size:12px}
"""


class Cropper:
    def __init__(self, pdf_path, sheets):
        self.doc = pymupdf.open(pdf_path)
        self.page_of = {s["sheet_no"]: s["page"] for s in sheets}

    def crop(self, sheet, bbox, pad=40, dpi=130, color=(230, 40, 40)):
        page = self.doc[self.page_of[sheet]]
        r = pymupdf.Rect(bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad) & page.rect
        pix = page.get_pixmap(clip=r, dpi=dpi)
        img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
        k = dpi / 72
        d = ImageDraw.Draw(img)
        d.rectangle([(bbox[0] - r.x0) * k - 2, (bbox[1] - r.y0) * k - 2,
                     (bbox[2] - r.x0) * k + 2, (bbox[3] - r.y0) * k + 2], outline=color, width=3)
        buf = io.BytesIO()
        img.save(buf, "PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _crop_div(cr, sheet, title, bbox, caption, pad=40):
    return (f'<div class="crop"><img src="{cr.crop(sheet, bbox, pad=pad)}">'
            f'<b>{html.escape(sheet)}</b> {html.escape(title or "")}<br>{caption}</div>')


def _instance_block(cr, it, titles):
    t = it["type"]
    head = (f'<h3>{html.escape(it["id"])} <span class="tag">符号 {it["mark"]}</span>'
            f'<span class="tag {"bad" if it["mark_state"] == "conflict" else "ok"}">{it["mark_state"]}</span></h3>')
    crops = []
    for a in it["appearances"]:
        meas = ", ".join(f"{k}={v}" for k, v in a["measured"].items())
        how = "（注記から補完）" if a.get("inferred_from") else ""
        crops.append(_crop_div(cr, a["sheet"], a["title"], a["bbox"], f'符号: {a["label"] or "(なし)"}{how} / 実測 {meas}'))
    if t:
        crops.append(_crop_div(cr, t["sheet"], titles.get(t["sheet"]), t["bbox"],
                               f'リスト定義 {t["mark"]} {t["floor"]}: {t["B"]}×{t["D"]}', pad=25))
    conf = "".join(f'<div class="tag bad">⚠ {html.escape(c["type"])} {html.escape(str(c["detail"]))}</div>'
                   for c in it["conflicts"])
    return head + f'<div class="crops">{"".join(crops)}</div>' + conf


def build_report(pdf_path, db_path, res, out_html, metrics=None, queries=(), experiments=None):
    cr = Cropper(pdf_path, res["sheets"])
    titles = {s["sheet_no"]: s["title"] for s in res["sheets"]}
    H = [f"<html><head><meta charset='utf-8'><title>図面ページ間マッチング検証レポート</title><style>{CSS}</style></head><body>",
         "<h1>図面ページ間マッチング・部材検索 検証レポート</h1>",
         f"<p>入力: <span class='mono'>{html.escape(pdf_path)}</span> / シート {len(res['sheets'])} 枚 / "
         f"部材インスタンス {len(res['instances'])} / 出現 {len(res['appearances'])} / リスト定義 {len(res['types'])}</p>"]

    if experiments:
        H.append("<h2>複数条件での評価（各条件10シード）</h2>")
        H.append(experiments)

    if metrics:
        H.append("<h2>このデータでの評価（正解データとの照合）</h2><table>")
        rows = [
            ("シート分類 正解率", metrics["sheet_classification_acc"]),
            ("通り芯・レベル座標の最大誤差(mm)", metrics["registration_max_err_mm"]),
            ("柱の検出 F1", metrics["detection"]["column"]["f1"]),
            ("梁の検出 F1", metrics["detection"]["beam"]["f1"]),
            ("符号の紐付け 正解率", metrics["label_association"]["accuracy"]),
            ("ページ間リンク F1（同一部材の出現ペア）", metrics["cross_page_linking"]["f1"]),
            ("部材の符号 正解率（どこかに符号が書かれた部材）", metrics["instance_mark_acc_labeled"]),
            ("リスト定義との結合 正解率", metrics["type_link_acc"]),
            ("矛盾検出 適合率 / 再現率", f'{metrics["conflicts"]["overall"]["precision"]} / {metrics["conflicts"]["overall"]["recall"]}'),
            ("図面参照(呼出し記号) F1", metrics["references"]["f1"]),
            ("符号検索 F1", metrics["search_by_mark"]["f1"]),
        ]
        H += [f"<tr><td>{a}</td><td>{b}</td></tr>" for a, b in rows]
        H.append("</table>")

    H.append("<h2>シートと位置合わせ</h2><table><tr><th>図番</th><th>頁</th><th>図面名称</th><th>種別</th><th>位置合わせ</th></tr>")
    for s in sorted(res["sheets"], key=lambda s: s["sheet_no"]):
        reg = res["registration"].get(s["sheet_no"], {})
        rd = "; ".join(f'{ax}: {v["method"]} 1/{v["scale_den"]:g}' for ax, v in reg.items())
        H.append(f"<tr><td>{s['sheet_no']}</td><td>{s['page'] + 1}</td><td>{html.escape(s['title'])}</td>"
                 f"<td>{s['kind']}</td><td class='mono'>{rd}</td></tr>")
    H.append("</table>")
    if res.get("notes"):
        H.append("<p>補正メモ: " + "; ".join(html.escape(f'{n["sheet"]}: {n["detail"]}') for n in res["notes"]) + "</p>")

    H.append(f"<h2>検出した矛盾（{len(res['conflicts'])}件）</h2>")
    seen = set()
    for c in res["conflicts"]:
        k = (c["type"], c.get("instance"), c.get("sheet"))
        if k in seen:
            continue
        seen.add(k)
        H.append(f'<h3><span class="tag bad">{c["type"]}</span> {html.escape(c.get("instance") or "")} '
                 f'{html.escape(c.get("sheet") or "")}</h3><div class="mono">{html.escape(str(c.get("detail")))}</div>')
        crops = [_crop_div(cr, e["sheet"], titles.get(e["sheet"]), e["bbox"], html.escape(str(e.get("label", ""))))
                 for e in (c.get("evidence") or [])[:4]]
        H.append(f'<div class="crops">{"".join(crops)}</div>')

    H.append("<h2>検索の例</h2>")
    for q in queries:
        r = query(db_path, q)
        H.append(f"<h3>検索: <span class='mono'>{html.escape(q)}</span></h3>")
        if r["type"] == "sheet":
            x = r["result"]
            H.append("<table><tr><th>参照先</th><th>状態</th></tr>" +
                     "".join(f"<tr><td>{y['target']}</td><td>{y['state']}</td></tr>" for y in x["references_out"]) + "</table>")
            H.append("<p>このシートを参照しているシート: " + ", ".join(y["sheet_no"] for y in x["references_in"]) + "</p>")
            H.append("<p>部材を共有するシート(暗黙の参照): " +
                     ", ".join(f'{y["sheet_no"]} {html.escape(titles[y["sheet_no"]])}({y["n"]}部材)' for y in x["shares_members_with"]) + "</p>")
        else:
            H.append(f"<p>{len(r['result'])}件</p>")
            for it in r["result"][:3]:
                H.append(_instance_block(cr, it, titles))
            if len(r["result"]) > 3:
                H.append(f"<p>…ほか{len(r['result']) - 3}件</p>")
    H.append("</body></html>")
    with open(out_html, "w", encoding="utf-8") as f:
        f.write("\n".join(H))
