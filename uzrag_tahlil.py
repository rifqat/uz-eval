#!/usr/bin/env python3
"""
UzRAG v2 natijalari tahlili (run_C.sh chiqishi: natija_uzrag_v2/uzrag_v2_<variant>_*.json). GPU/model kerak emas.

Hisoblanadi (har variant uchun):
  1) asosiy jadval: nDCG@10 (darajali, v2 qrels) 95% CI, R@10, MRR@10; v1 nDCG@10 (faqat manba hujjat relevant,
     saqlangan top-20 reytingdan qayta hisoblangan) va ikkala qrels bo'yicha o'rinlar;
     eng yaxshi modeldan farq (juftlangan) CI va p (Holm, variant ichida);
  2) kesimlar: soha (lex / wiki) va uslub (rasmiy / so'zlashuv) bo'yicha nDCG@10 CI;
  3) yozuv barqarorligi: har model uchun cyrQ / cyrD / cyr minus lat (juftlangan) CI va p (Holm);
  4) v1 va v2 model reytinglari o'rtasida Kendall tau-b;
  5) pool to'liqligi: Judged@10 (top-10 dagi baholangan hujjatlar ulushi; baholangan = pool'da bo'lgan, 0 baho ham)
     va "condensed" nDCG'@10 (baholanmagan hujjatlar reytingdan olib tashlanib hisoblanadi; Sakai 2007). Pool:
     1-tur - lat variantida 4 tizimning top-5 i + manba hujjat; 2-tur (bo'lsa) - har variantda nDCG@10 >= 0.75
     modellarning top-5 idan baholanmaganlar. Pool'ga kirmagan (kuchsizroq) modellar baholanmagan (= 0) hujjatlar
     tufayli pastroq baholanishi mumkin - Judged@10 va condensed shu uchun. Condensed ro'yxat saqlangan top-20 dan.
Statistika: klaster = manba hujjat (har manbadan 2 savol: rasmiy va so'zlashuv). CI - klaster bootstrap (persentil),
p - klaster darajasidagi ishora almashtirish (sign-flip) testi, ikki tomonlama.

    python uzrag_tahlil.py [--dir natija_uzrag_v2] [--out natija_uzrag_v2/tahlil]
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from compare_uz_retrieval import metrics_for_ranking  # noqa: E402

VARIANTS = ["lat", "cyrQ", "cyrD", "cyr"]
FILES = [("emb", "embedders"), ("emb_bs2", "embedders"), ("rr_fast", "rerankers"), ("rr_slow", "rerankers")]
KNOWN_SUFFIXES = {s for s, _ in FILES}
METRIC = "nDCG@10"
N_BOOT = 2000
N_PERM = 10000
SUBSETS = [("lex", lambda q: q["domain"] == "lex"), ("wiki", lambda q: q["domain"] == "wiki"),
           ("rasmiy", lambda q: q["style"] == "rasmiy"), ("sozlashuv", lambda q: q["style"] == "sozlashuv")]


# ---------------------------------------------------------------------------
# Statistika
# ---------------------------------------------------------------------------
def cluster_index(groups):
    """groups (har savol uchun klaster belgisi) -> klasterlar ro'yxati (savol indekslari massivlari)."""
    members = {}
    for i, g in enumerate(groups):
        members.setdefault(g, []).append(i)
    return [np.array(v) for v in members.values()]


def cluster_boot_ci(x, groups, n_boot=N_BOOT, seed=0, alpha=0.05):
    """O'rtacha uchun klaster bootstrap persentil CI. Klasterlar qaytarib tanlanadi, o'rtacha - savollar bo'yicha."""
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return [float("nan"), float("nan")]
    blocks = cluster_index(groups)
    sums = np.array([x[b].sum() for b in blocks])
    sizes = np.array([len(b) for b in blocks], dtype=float)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(blocks), size=(n_boot, len(blocks)))
    means = sums[pick].sum(1) / sizes[pick].sum(1)
    return [float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))]


def cluster_signflip_p(d, groups, n_perm=N_PERM, seed=0, chunk=2000):
    """Juftlangan farqlar d uchun klaster darajasidagi ishora almashtirish testi (ikki tomonlama): har klaster
    farqlari yig'indisining ishorasi birga almashtiriladi. p = (1 + #{|T*| >= |T|}) / (n_perm + 1)."""
    d = np.asarray(d, dtype=float)
    if len(d) == 0 or not np.any(d):
        return 1.0
    s = np.array([d[b].sum() for b in cluster_index(groups)])
    obs = abs(s.sum())
    rng = np.random.default_rng(seed)
    hits = 0
    for start in range(0, n_perm, chunk):
        n = min(chunk, n_perm - start)
        signs = rng.integers(0, 2, size=(n, len(s))).astype(float) * 2.0 - 1.0
        hits += int(np.count_nonzero(np.abs(signs @ s) >= obs - 1e-9))
    return (hits + 1) / (n_perm + 1)


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    adj = np.empty(len(p))
    run = 0.0
    for i, j in enumerate(np.argsort(p, kind="stable")):
        run = max(run, min(1.0, (len(p) - i) * p[j]))
        adj[j] = run
    return [float(v) for v in adj]


def kendall_tau(a, b):
    """Kendall tau-b: (C - D) / sqrt((n0 - n1) (n0 - n2)), n1/n2 - a/b dagi teng juftliklar."""
    n = len(a)
    conc = disc = ta = tb = 0
    for i in range(n):
        for j in range(i + 1, n):
            da, db = a[i] - a[j], b[i] - b[j]
            if da == 0 and db == 0:
                ta += 1
                tb += 1
            elif da == 0:
                ta += 1
            elif db == 0:
                tb += 1
            elif da * db > 0:
                conc += 1
            else:
                disc += 1
    n0 = n * (n - 1) / 2
    den = math.sqrt((n0 - ta) * (n0 - tb))
    return (conc - disc) / den if den else float("nan")


# ---------------------------------------------------------------------------
# Yuklash
# ---------------------------------------------------------------------------
def load_judged(qrels_path):
    """{qid: set(baholangan doc_id)} - qrels.json dagi barcha baholangan juftliklar (0 baho ham)."""
    with open(qrels_path, encoding="utf-8") as f:
        q = json.load(f)["qrels"]
    return {qid: set(d) for qid, d in q.items()}


def load_queries(data_dir, v):
    with open(os.path.join(data_dir, f"uzrag_v2_{v}.json"), encoding="utf-8") as f:
        d = json.load(f)
    out = {}
    for q in d["queries"]:
        out[q["id"]] = {"relevant": q["relevant"], "qrels": q["qrels"], "source": q["source"], "style": q["style"],
                        "domain": "lex" if q["source"].startswith("lex") else "wiki"}
    return out


def load_models(res_dir, v):
    """{model_nomi: {qid: per_query yozuvi}}. Rerankerlar 'arctic+<nom>'; rr fayllaridagi asos embedder tashlanadi."""
    models = {}
    pref = f"uzrag_v2_{v}_"
    extra = sorted(f[len(pref):-5] for f in os.listdir(res_dir)
                   if f.startswith(pref) and f.endswith(".json") and f[len(pref):-5] not in KNOWN_SUFFIXES)
    if extra:
        print(f"  OGOHLANTIRISH {v}: tahlilga kirmaydigan natija fayllari: {extra} (FILES ga qo'shing)")
    for suffix, section in FILES:
        p = os.path.join(res_dir, f"uzrag_v2_{v}_{suffix}.json")
        if not os.path.exists(p):
            continue
        with open(p, encoding="utf-8") as f:
            r = json.load(f)
        for name, e in r.get(section, {}).items():
            if "per_query" not in e:
                continue
            label = name if section == "embedders" else f"{e.get('base', 'arctic')}+{name}"
            if label in models:
                raise SystemExit(f"{v}: {label} ikki faylda bor")
            models[label] = e["per_query"]
    return models


def per_query_scores(pq, queries, qids, judged, model=""):
    """Har savol uchun metrikalar - hammasi saqlangan top-20 dan JORIY qrels bilan qayta hisoblanadi (@10 metrikalar
    uchun top-20 yetarli; saqlangan qiymatlardan farq qilsa ogohlantirish - natija fayli boshqa qrels bilan yozilgan).
    Qaytaradi: {nDCG@10, R@10, MRR@10, nDCG@10_v1, judged@10, nDCG@10_cond, R@10_cond} -> np.array."""
    keys = ("nDCG@10", "R@10", "MRR@10", "nDCG@10_v1", "judged@10", "nDCG@10_cond", "R@10_cond")
    out = {k: [] for k in keys}
    n_mismatch = 0
    for q in qids:
        e = pq[q]
        top = e.get("top20")
        if top is None:
            raise SystemExit("per_query'da top20 yo'q (eski natija fayli?)")
        qq = queries[q]
        m = metrics_for_ranking(top, qq["relevant"], grades=qq["qrels"])
        if abs(m["nDCG@10"] - e.get("nDCG@10", m["nDCG@10"])) > 1e-9:
            n_mismatch += 1
        for k in ("nDCG@10", "R@10", "MRR@10"):
            out[k].append(m[k])
        out["nDCG@10_v1"].append(metrics_for_ranking(top, [qq["source"]])["nDCG@10"])
        j = judged.get(q, set())
        out["judged@10"].append(sum(d in j for d in top[:10]) / 10)
        cond = [d for d in top if d in j]
        mc = metrics_for_ranking(cond, qq["relevant"], grades=qq["qrels"])
        out["nDCG@10_cond"].append(mc["nDCG@10"])
        out["R@10_cond"].append(mc["R@10"])
    if n_mismatch:
        print(f"  OGOHLANTIRISH {model}: {n_mismatch} savolda saqlangan nDCG@10 joriy qrels bilan mos emas "
              "(qayta hisoblangan qiymat ishlatiladi)")
    return {k: np.array(v) for k, v in out.items()}


def ranks_desc(vals):
    order = sorted(range(len(vals)), key=lambda i: -vals[i])
    r = [0] * len(vals)
    for pos, i in enumerate(order, 1):
        r[i] = pos
    return r


# ---------------------------------------------------------------------------
# Tahlil
# ---------------------------------------------------------------------------
def analyse_variant(queries, models, judged):
    qids = sorted(queries)
    groups = [queries[q]["source"] for q in qids]
    missing = {m: len(set(qids) - set(pq)) for m, pq in models.items()}
    bad = {m: n for m, n in missing.items() if n}
    if bad:
        raise SystemExit(f"savollari to'liq bo'lmagan modellar: {bad}")
    rows, cache, cache_cond = [], {}, {}
    for m, pq in models.items():
        x = per_query_scores(pq, queries, qids, judged, m)
        cache[m] = x[METRIC]
        cache_cond[m] = x["nDCG@10_cond"]
        rows.append({"model": m, "nDCG@10": float(x[METRIC].mean()),
                     "nDCG@10_ci": cluster_boot_ci(x[METRIC], groups),
                     "R@10": float(x["R@10"].mean()), "MRR@10": float(x["MRR@10"].mean()),
                     "nDCG@10_v1": float(x["nDCG@10_v1"].mean()),
                     "nDCG@10_v1_ci": cluster_boot_ci(x["nDCG@10_v1"], groups),
                     "judged@10": float(x["judged@10"].mean()),
                     "nDCG@10_cond": float(x["nDCG@10_cond"].mean()),
                     "nDCG@10_cond_ci": cluster_boot_ci(x["nDCG@10_cond"], groups),
                     "R@10_cond": float(x["R@10_cond"].mean())})
    rows.sort(key=lambda r: -r["nDCG@10"])
    r2 = ranks_desc([r["nDCG@10"] for r in rows])
    r1 = ranks_desc([r["nDCG@10_v1"] for r in rows])
    rc = ranks_desc([r["nDCG@10_cond"] for r in rows])
    for r, a, b, c in zip(rows, r2, r1, rc):
        r["rank_v2"], r["rank_v1"], r["rank_cond"] = a, b, c
    best = rows[0]["model"]
    ps = []
    for r in rows[1:]:
        d = cache[r["model"]] - cache[best]
        r["diff_vs_best"] = float(d.mean())
        r["diff_vs_best_ci"] = cluster_boot_ci(d, groups)
        r["p_vs_best"] = cluster_signflip_p(d, groups)
        ps.append(r["p_vs_best"])
    for r, p in zip(rows[1:], holm(ps)):
        r["p_vs_best_holm"] = p
    subsets = {}
    for r in rows:
        m = r["model"]
        subsets[m] = {}
        for name, f in SUBSETS:
            idx = [i for i, q in enumerate(qids) if f(queries[q])]
            x = cache[m][idx]
            subsets[m][name] = {"mean": float(x.mean()), "ci": cluster_boot_ci(x, [groups[i] for i in idx]),
                                "n": len(idx)}
    tau = kendall_tau([r["nDCG@10"] for r in rows], [r["nDCG@10_v1"] for r in rows])
    tau_c = kendall_tau([r["nDCG@10"] for r in rows], [r["nDCG@10_cond"] for r in rows])
    return {"n_queries": len(qids), "n_clusters": len(set(groups)), "best": best, "table": rows,
            "subsets": subsets, "kendall_tau_v1_v2": tau, "kendall_tau_v2_cond": tau_c}, \
        {"v2": cache, "cond": cache_cond}, groups


def script_robustness(caches, groups_lat):
    """Har model uchun variant minus lat (juftlangan, bir xil savollar). caches[v] = {"v2": {...}, "cond": {...}};
    farq ham oddiy, ham condensed nDCG@10 bo'yicha (pool asosan lat reytinglaridan - kirill farqining bir qismi
    artefakt bo'lishi mumkin; condensed farq shuni tekshiradi)."""
    out = []
    for v in VARIANTS[1:]:
        if v not in caches or "lat" not in caches:
            continue
        common = sorted(set(caches[v]["v2"]) & set(caches["lat"]["v2"]))
        for m in common:
            d = caches[v]["v2"][m] - caches["lat"]["v2"][m]
            dc = caches[v]["cond"][m] - caches["lat"]["cond"][m]
            out.append({"model": m, "variant": v, "lat": float(caches["lat"]["v2"][m].mean()),
                        "value": float(caches[v]["v2"][m].mean()), "diff": float(d.mean()),
                        "ci": cluster_boot_ci(d, groups_lat), "p": cluster_signflip_p(d, groups_lat),
                        "diff_cond": float(dc.mean()), "ci_cond": cluster_boot_ci(dc, groups_lat)})
    for r, p in zip(out, holm([r["p"] for r in out])):
        r["p_holm"] = p
    return out


def fmt_ci(m, ci):
    return f"{m:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"


def fmt_p(p):
    return "-" if p is None else (f"{p:.4f}" if p >= 1e-4 else "<0.0001")


def to_markdown(res):
    L = ["# UzRAG v2 natijalari", "",
         f"Metrika: darajali nDCG@10 (v2 qrels: 2 LLM izohlovchi + hakam). 95% CI: manba-klaster bootstrap "
         f"(n_boot={N_BOOT}); p: klaster sign-flip (n_perm={N_PERM}), Holm. v1 = faqat manba hujjat relevant "
         f"(saqlangan top-20 dan qayta hisoblangan). Pool: {res.get('pool_note') or '-'}", ""]
    for v, r in res["variants"].items():
        L += [f"## {v} ({r['n_queries']} savol, {r['n_clusters']} manba)", "",
              f"Kendall tau-b: v2 va v1 reytinglari {r['kendall_tau_v1_v2']:.3f}; v2 va condensed "
              f"{r['kendall_tau_v2_cond']:.3f}", "",
              "| # | model | nDCG@10 v2 [95% CI] | R@10 | MRR@10 | nDCG@10 v1 | o'rin v1 | Judged@10 | nDCG'@10 cond | o'rin cond | eng yaxshidan farq [CI] | p (Holm) |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for t in r["table"]:
            diff = fmt_ci(t["diff_vs_best"], t["diff_vs_best_ci"]) if "diff_vs_best" in t else "-"
            L.append(f"| {t['rank_v2']} | {t['model']} | {fmt_ci(t['nDCG@10'], t['nDCG@10_ci'])} | {t['R@10']:.3f} | "
                     f"{t['MRR@10']:.3f} | {t['nDCG@10_v1']:.3f} | {t['rank_v1']} | {t['judged@10']:.2f} | "
                     f"{t['nDCG@10_cond']:.3f} | {t['rank_cond']} | {diff} | {fmt_p(t.get('p_vs_best_holm'))} |")
        L += ["", f"### {v}: kesimlar (nDCG@10 v2 [95% CI])", "",
              "| model | " + " | ".join(f"{n} (n={r['subsets'][r['best']][n]['n']})" for n, _ in SUBSETS) + " |",
              "|---|" + "---|" * len(SUBSETS)]
        for t in r["table"]:
            s = r["subsets"][t["model"]]
            L.append(f"| {t['model']} | " + " | ".join(fmt_ci(s[n]["mean"], s[n]["ci"]) for n, _ in SUBSETS) + " |")
        L.append("")
    if res["script"]:
        L += ["## Yozuv barqarorligi: variant minus lat (nDCG@10 v2, juftlangan)", "",
              "| model | variant | lat | variant | farq [95% CI] | p (Holm) | condensed farq [95% CI] |",
              "|---|---|---|---|---|---|---|"]
        for s in sorted(res["script"], key=lambda x: (x["variant"], x["diff"])):
            L.append(f"| {s['model']} | {s['variant']} | {s['lat']:.3f} | {s['value']:.3f} | "
                     f"{fmt_ci(s['diff'], s['ci'])} | {fmt_p(s['p_holm'])} | {fmt_ci(s['diff_cond'], s['ci_cond'])} |")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(HERE, "natija_uzrag_v2"))
    ap.add_argument("--data", default=os.path.join(HERE, "data/uzrag"))
    ap.add_argument("--qrels", default=os.path.join(HERE, "data/uzrag/qrels.json"))
    ap.add_argument("--out", default=None, help="chiqish prefiksi (.json va .md); standart: <dir>/tahlil")
    args = ap.parse_args(argv)
    out = args.out or os.path.join(args.dir, "tahlil")
    res = {"variants": {}, "script": []}
    caches, groups_lat = {}, None
    judged = load_judged(args.qrels)
    with open(args.qrels, encoding="utf-8") as f:
        rounds = json.load(f).get("rounds")
    res["pool_note"] = (" + ".join(f"{r}: {x['pool']} ({x['n_pairs']} juftlik)" for r, x in rounds.items())
                        if rounds else "1 tur (pool.jsonl)")
    for v in VARIANTS:
        models = load_models(args.dir, v)
        if not models:
            print(f"{v}: natija yo'q")
            continue
        queries = load_queries(args.data, v)
        r, cache, groups = analyse_variant(queries, models, judged)
        res["variants"][v] = r
        caches[v] = cache
        if v == "lat":
            groups_lat = groups
        print(f"{v}: {len(models)} model, eng yaxshi {r['best']} nDCG@10={r['table'][0]['nDCG@10']:.3f}, "
              f"Kendall tau v1-v2 {r['kendall_tau_v1_v2']:.3f}, v2-cond {r['kendall_tau_v2_cond']:.3f}")
    if groups_lat is not None:
        res["script"] = script_robustness(caches, groups_lat)
    with open(out + ".json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, allow_nan=False if not _has_nan(res) else True)
    with open(out + ".md", "w", encoding="utf-8") as f:
        f.write(to_markdown(res))
    print(f"-> {out}.json, {out}.md")


def _has_nan(o):
    if isinstance(o, float):
        return math.isnan(o)
    if isinstance(o, dict):
        return any(_has_nan(v) for v in o.values())
    if isinstance(o, list):
        return any(_has_nan(v) for v in o)
    return False


if __name__ == "__main__":
    main()
