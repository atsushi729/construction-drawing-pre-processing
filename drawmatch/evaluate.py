"""解析結果を正解データ(gt.json)と照合して精度を測る。"""
from __future__ import annotations

import itertools
import json
from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

from .search import search_mark


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0


def _prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 1.0
    r = tp / (tp + fn) if tp + fn else 1.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4), "tp": tp, "fp": fp, "fn": fn}


def evaluate(res: dict, gt: dict, db_path: str) -> dict:
    out = {}
    # ---- シート分類
    gts = {s["sheet"]: s for s in gt["sheets"]}
    ok = 0
    for s in res["sheets"]:
        g = gts.get(s["sheet_no"])
        if g and g["kind"] == s["kind"] and g.get("level") == s.get("level") and g.get("frame") == s.get("frame"):
            ok += 1
    out["sheet_classification_acc"] = round(ok / len(gt["sheets"]), 4)

    # ---- 位置合わせ（通り芯・レベルの座標誤差）
    errs = []
    for sn, axes in res["registration"].items():
        for ax, m in axes.items():
            for lab, c in m["coords"].items():
                ref = gt["grids"]["X"].get(lab, gt["grids"]["Y"].get(lab, gt["grids"]["levels"].get(lab)))
                if ref is not None:
                    errs.append(abs(c - ref))
    out["registration_max_err_mm"] = max(errs) if errs else None
    out["registration_mean_err_mm"] = round(float(np.mean(errs)), 2) if errs else None

    # ---- 出現の対応付け（シート・種別ごとにハンガリアン）
    pa = defaultdict(list)
    for a in res["appearances"]:
        pa[(a["sheet"], a["kind"])].append(a)
    ga = defaultdict(list)
    for a in gt["appearances"]:
        ga[(a["sheet"], a["kind"])].append(a)
    p2g = {}   # pred app id -> gt app index
    gt_idx = {id(a): k for k, a in enumerate(gt["appearances"])}
    det = {"column": [0, 0, 0], "beam": [0, 0, 0]}
    for key in set(pa) | set(ga):
        P, G = pa.get(key, []), ga.get(key, [])
        if P and G:
            C = np.array([[1 - _iou(p["bbox"], g["bbox"]) for g in G] for p in P])
            rows, cols = linear_sum_assignment(C)
            m = [(r, c) for r, c in zip(rows, cols) if C[r, c] < 0.5]
        else:
            m = []
        for r, c in m:
            p2g[P[r]["id"]] = gt_idx[id(G[c])]
        det[key[1]][0] += len(m)
        det[key[1]][1] += len(P) - len(m)
        det[key[1]][2] += len(G) - len(m)
    out["detection"] = {k: _prf(*v) for k, v in det.items()}

    # ---- 符号の紐付け
    lab = Counter()
    for pid, gi in p2g.items():
        g = gt["appearances"][gi]
        p = next(a for a in res["appearances"] if a["id"] == pid)
        if g["label"] is None:
            lab["spurious" if p["label"] else "correct_none"] += 1
        elif p["label"] == g["label"]:
            lab["correct"] += 1
        elif p["label"] is None:
            lab["missed"] += 1
        else:
            lab["wrong"] += 1
    n_lab = lab["correct"] + lab["missed"] + lab["wrong"]
    out["label_association"] = {"accuracy": round(lab["correct"] / n_lab, 4) if n_lab else None, **dict(lab)}

    # ---- ページ間リンク（同一部材の出現ペア）
    a2i = {a: iid for iid, inst in res["instances"].items() for a in inst["apps"]}
    g_of_pred = {pid: gt["appearances"][gi]["instance"] for pid, gi in p2g.items()}
    gt_groups = defaultdict(list)
    for k, a in enumerate(gt["appearances"]):
        gt_groups[a["instance"]].append(k)
    gi2p = {gi: pid for pid, gi in p2g.items()}
    tp = fn = 0
    for inst, ks in gt_groups.items():
        for x, y in itertools.combinations(ks, 2):
            px, py = gi2p.get(x), gi2p.get(y)
            if px and py and a2i.get(px) == a2i.get(py):
                tp += 1
            else:
                fn += 1
    fp = 0
    for inst in res["instances"].values():
        for x, y in itertools.combinations(inst["apps"], 2):
            if x in g_of_pred and y in g_of_pred and g_of_pred[x] != g_of_pred[y]:
                fp += 1
    out["cross_page_linking"] = _prf(tp, fp, fn)

    # ---- 部材インスタンス: 符号の合議、リストとの結合
    pred_of_gt = {}
    for g_inst, ks in gt_groups.items():
        votes = Counter(a2i.get(gi2p.get(k)) for k in ks if gi2p.get(k))
        if votes:
            pred_of_gt[g_inst] = votes.most_common(1)[0][0]
    mark_ok = fill_ok = fill_n = type_ok = type_n = rec_ok = rec_n = 0
    for g_inst, info in gt["instances"].items():
        pi = res["instances"].get(pred_of_gt.get(g_inst))
        labels_drawn = [gt["appearances"][k]["label"] for k in gt_groups[g_inst]]
        has_missing = any(l is None for l in labels_drawn) and any(l for l in labels_drawn)
        good = pi is not None and pi.get("mark") == info["mark"]
        mark_ok += good
        if any(labels_drawn):           # どこかのシートに符号が書かれている部材だけ
            rec_n += 1; rec_ok += good
        if has_missing:
            fill_n += 1; fill_ok += good
        if info["mark"] != "G9":
            type_n += 1
            floor = info.get("story") or info.get("level")
            type_ok += bool(pi and pi.get("type") and pi["type"]["mark"] == info["mark"] and pi["type"]["floor"] == floor)
    out["instance_mark_acc"] = round(mark_ok / len(gt["instances"]), 4)
    out["instance_mark_acc_labeled"] = round(rec_ok / rec_n, 4) if rec_n else None
    out["instances_without_any_label"] = len(gt["instances"]) - rec_n
    out["matched_by"] = dict(Counter(k for i in res["instances"].values() for k in i["how"]))
    out["mark_fill_in"] = {"recovered": fill_ok, "of": fill_n}
    out["type_link_acc"] = round(type_ok / type_n, 4) if type_n else None
    out["n_instances"] = {"pred": len(res["instances"]), "gt": len(gt["instances"])}

    # ---- 矛盾検出
    inv = defaultdict(set)
    for g_inst, p in pred_of_gt.items():
        inv[p].add(g_inst)
    pred_c = set()
    for c in res["conflicts"]:
        if c["type"] in ("size_mismatch", "mark_mismatch", "undefined_mark"):
            for g_inst in inv.get(c.get("instance"), {None}):
                pred_c.add((c["type"], g_inst))
        else:
            pred_c.add((c["type"], c.get("sheet")))
    gt_c = {(c["type"], c.get("instance") or c.get("sheet")) for c in gt["conflicts"]}
    by_type = {}
    for t in sorted({t for t, _ in gt_c | pred_c}):
        P = {x for x in pred_c if x[0] == t}
        G = {x for x in gt_c if x[0] == t}
        by_type[t] = _prf(len(P & G), len(P - G), len(G - P))
    out["conflicts"] = {"overall": _prf(len(pred_c & gt_c), len(pred_c - gt_c), len(gt_c - pred_c)), "by_type": by_type}

    # ---- 図面参照
    ref_gt = Counter((c["sheet"], c["target"]) for c in gt["callouts"])
    ref_pr = Counter((r["sheet"], r["target"]) for r in res["references"])
    out["references"] = _prf(sum((ref_gt & ref_pr).values()), sum((ref_pr - ref_gt).values()), sum((ref_gt - ref_pr).values()))

    # ---- 符号検索
    tp = fp = fn = 0
    marks = sorted({i["mark"] for i in gt["instances"].values()})
    for m in marks:
        G = {(a["sheet"], a["instance"]) for a in gt["appearances"] if gt["instances"][a["instance"]]["mark"] == m}
        P = set()
        for it in search_mark(db_path, m):
            for ap in it["appearances"]:
                pid = next((a["id"] for a in res["appearances"]
                            if a["sheet"] == ap["sheet"] and a["bbox"] == ap["bbox"]), None)
                P.add((ap["sheet"], g_of_pred.get(pid, f"?{pid}")))
        tp += len(P & G); fp += len(P - G); fn += len(G - P)
    out["search_by_mark"] = _prf(tp, fp, fn)
    return out


def load_gt(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)
