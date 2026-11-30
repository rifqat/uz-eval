#!/usr/bin/env python3
"""
Ikki tilli indeksatsiya tajribasi: o'zbekcha savol -> boshqa tildagi (masalan ruscha) bilimlar bazasi.

Solishtiriladigan usullar (bitta embedding modeli bilan, korpus id'lari hamma variantda bir xil):
  direct    E(savol_uz) . E(matn_ru)                      - to'g'ridan-to'g'ri tillararo qidiruv
  qmt       E(savol_ru_MT) . E(matn_ru)                   - savolni tarjima qilib qidirish
  dmt       E(savol_uz) . E(matn_uz_MT)                   - korpusni oldindan o'zbekchaga tarjima qilish
  bi_max    max(direct, dmt)                              - ikki tilli indeks: har bir matnning ikki nusxasi, eng yaxshisi
  bi_rrf    RRF(direct, dmt)
  qmt_dmt   RRF(qmt, dmt)                                 - ikkala tarjima birga
  all_rrf   RRF(direct, qmt, dmt)
Har bir usulning top-K nomzodlari reranker bilan qayta tartiblanishi mumkin (--reranker); reranker juftligi
--rr-pairs bilan tanlanadi: orig = (savol_uz, matn_ru), qmt = (savol_ru_MT, matn_ru), dmt = (savol_uz, matn_uz_MT).

Kirish (--qmt/--dmt --base bilan bir xil savol va hujjatlarga mos bo'lishi shart, skript check_aligned bilan
tekshiradi: id'lar tartibi, tarjima qilingan maydonning "orig" matni, ikkinchi maydon matni, 'relevant' ro'yxatlari):
  --base   tillararo to'plam (savol_uz, matn_ru), masalan data/belebele_cross_uzn_Latn__rus_Cyrl.json
  --qmt    savollari tarjima qilingan nusxa (nllb_tarjima.py --field queries yoki tarjima_qil_savollar.py)
  --dmt    korpusi tarjima qilingan nusxa (nllb_tarjima.py --field corpus --from rus_Cyrl --to uzn_Latn) yoki
           inson tarjimasi (yuqori chegara): data/belebele_cross_uzn_Latn__uzn_Latn.json - Belebele'ning o'zbekcha
           matnlari, link bo'yicha moslashtirilgan ("orig" maydoni yo'q, shuning uchun faqat id/savol/relevant tekshiriladi)
--model faqat dense embedding modellari (tfidf/bm25 leksik modellari bu skriptda qo'llab-quvvatlanmaydi).

    python ikki_tilli_indeks.py --base data/belebele_cross_uzn_Latn__rus_Cyrl.json \\
        --qmt data/belebele_mt_uzn2rus_nllb33b.json --dmt data/belebele_dmt_rus2uzn_nllb33b.json \\
        --model arctic --reranker bge --rr-pairs orig dmt --out natija_A/ikki_tilli_rus.json

Statistika (nDCG@10, savollar bo'yicha juftlangan):
  vs_direct      har bir usul "direct" ga nisbatan (reranklangan qatorlarda reranker va indeks foydasi aralash);
  vs_unreranked  "X + R(juft)" o'sha X ning reranksiz qatoriga nisbatan (faqat reranker foydasi);
  vs_direct_rr   "X + R(juft)" "direct + R(orig)" ga nisbatan (reranklangan tillararo baseline; tarjima/indeks foydasi).
  ci95 - juftlangan bootstrap percentile 95% CI (10000, seed 0), har bir taqqoslash uchun alohida, TUZATILMAGAN;
  p - juftlangan ishora almashtirish (randomization) testi, ikki tomonlama (10000, seed 0);
  p_holm - Holm tuzatishi, har bir taqqoslash turi (vs_direct / vs_unreranked / vs_direct_rr) ichida.
Vaqt: reranker ballari (juft, savol, hujjat) bo'yicha keshlanadi, shuning uchun usul bo'yicha vaqt usullar tartibiga
bog'liq va jadvalda 'nan' ko'rsatiladi; har bir usul uchun yangi juftliklar soni va qo'shimcha vaqt chiqariladi, real
narx esa meta.rr_timing da (juftlik boshiga sekund va keshsiz top-K baholash).
Ogohlantirish: Belebele matnlari FLORES-200 (dev/devtest) jumlalari; NLLB-200 aynan FLORES-200 da sozlangan va
baholangan, shuning uchun NLLB korpus tarjimasi (dmt, bi_*, qmt_dmt, all_rrf) foydasi eng yaxshi holat bahosi.
"""
import argparse
import json
import time

import numpy as np

import compare_uz_retrieval as cur

RRF_K = 60
N_BOOT = 10000   # bootstrap namunalari soni (CI)
N_PERM = 10000   # ishora almashtirish testi takrorlari (p qiymat)
LEXICAL_TYPES = ("tfidf", "bm25")
# Leksik modellar (tfidf/bm25) encode() interfeysiga ega emas (load_embedder ularni yuklay olmaydi) va
# positive_only baholashni talab qiladi -> CLI da rad etiladi.
DENSE_MODELS = [k for k, v in cur.EMBEDDERS.items() if v.get("type") not in LEXICAL_TYPES]


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def check_aligned(base, other, name, translated):
    """--qmt/--dmt to'plami --base bilan aynan bir xil savol va hujjatlarga mosligini tekshiradi.

    Belebele'dan olingan hamma fayllarda id'lar bir xil (p000.., b000..), lekin tartib va ma'no til/to'plamga qarab
    farq qiladi - faqat id'larni solishtirish noto'g'ri faylni ham o'tkazib yuboradi. Tekshiriladi:
      * ikkala maydonda (queries, corpus) id'lar bir xil tartibda;
      * tarjima qilingan maydon (translated): har bir elementning "orig" i --base matniga aynan teng
        (nllb_tarjima.py va tarjima_qil_savollar.py asl matnni "orig" ga yozadi). "orig" umuman bo'lmasa (inson
        tarjimasi, masalan link bo'yicha moslashtirilgan data/belebele_cross_uzn_Latn__uzn_Latn.json) bu tekshiruv
        o'tkazib yuboriladi va eslatma qaytariladi; faqat bir qismida bo'lsa - xato;
      * ikkinchi maydon matnlari --base bilan aynan bir xil;
      * savollarning 'relevant' ro'yxatlari aynan bir xil.
    Mos kelmasa SystemExit; aks holda eslatma matni (str) yoki None qaytaradi.
    """
    if translated not in ("queries", "corpus"):
        raise ValueError(f"translated 'queries' yoki 'corpus' bo'lishi kerak: {translated!r}")
    note = None
    for field in ("queries", "corpus"):
        a, b = base[field], other[field]
        if [x["id"] for x in a] != [x["id"] for x in b]:
            raise SystemExit(f"{name}: {field} id'lari --base bilan bir xil tartibda emas")
        if field == translated:
            n_orig = sum("orig" in y for y in b)
            if n_orig == 0:
                note = (f"{name}: {field} da 'orig' maydoni yo'q (inson tarjimasi?) - tarjima qilingan matnlar "
                        f"--base ga mosligi tekshirilmadi; faqat id'lar, ikkinchi maydon matni va 'relevant' "
                        f"ro'yxatlari tekshirildi")
                continue
            if n_orig != len(b):
                raise SystemExit(f"{name}: {field} da 'orig' faqat {n_orig}/{len(b)} elementda bor")
            for x, y in zip(a, b):
                if y["orig"] != x["text"]:
                    raise SystemExit(f"{name}: {field} {y['id']} 'orig' matni --base matniga mos emas")
        else:
            for x, y in zip(a, b):
                if x["text"] != y["text"]:
                    raise SystemExit(f"{name}: {field} {y['id']} matni --base bilan farq qiladi "
                                     f"(bu maydon tarjima qilinmagan bo'lishi kerak)")
    for x, y in zip(base["queries"], other["queries"]):
        if list(x["relevant"]) != list(y["relevant"]):
            raise SystemExit(f"{name}: savol {y['id']} 'relevant' ro'yxati --base bilan farq qiladi")
    return note


def rrf(*mats):
    """Reciprocal rank fusion: sum 1/(k + rank), rank 1 dan boshlanadi."""
    out = np.zeros_like(mats[0], dtype=np.float64)
    for m in mats:
        order = np.argsort(-m, axis=1, kind="stable")
        ranks = np.empty_like(order)
        rows = np.arange(m.shape[0])[:, None]
        ranks[rows, order] = np.arange(1, m.shape[1] + 1)[None, :]
        out += 1.0 / (RRF_K + ranks)
    return out.astype(np.float32)


def paired_ci(a, b, n_boot=N_BOOT, seed=0):
    """Juftlangan bootstrap: (o'rtacha farq a-b, 2.5-persentil, 97.5-persentil). Tuzatilmagan, bitta taqqoslash uchun."""
    d = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def paired_perm_p(a, b, n_perm=N_PERM, seed=0, chunk=2000):
    """Juftlangan ishora almashtirish (Fisher randomization) testi, ikki tomonlama.

    H0: har bir savoldagi farq (a-b) ishorasi tasodifiy. p = (1 + #{|mean(s*d)| >= |mean(d)|}) / (n_perm + 1).
    Hamma farqlar 0 bo'lsa p = 1.
    """
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if len(d) == 0 or not np.any(d):
        return 1.0
    obs = abs(d.mean())
    rng = np.random.default_rng(seed)
    hits = 0
    for start in range(0, n_perm, chunk):
        n = min(chunk, n_perm - start)
        signs = rng.integers(0, 2, size=(n, len(d))).astype(np.float64) * 2.0 - 1.0
        hits += int(np.count_nonzero(np.abs(signs @ d) / len(d) >= obs - 1e-12))
    return (hits + 1) / (n_perm + 1)


def holm(pvals):
    """Holm-Bonferroni bo'yicha tuzatilgan p qiymatlari (kirish tartibida qaytariladi)."""
    p = np.asarray(pvals, dtype=np.float64)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for i, j in enumerate(np.argsort(p, kind="stable")):
        run = max(run, min(1.0, (m - i) * p[j]))
        adj[j] = run
    return [float(x) for x in adj]


def compare(a, b):
    """Bitta juftlangan taqqoslash: farq, tuzatilmagan bootstrap 95% CI, ishora almashtirish p qiymati."""
    d, lo, hi = paired_ci(a, b)
    return {"diff": d, "ci95": [lo, hi], "p": paired_perm_p(a, b)}


COMPARISONS = ("vs_direct", "vs_unreranked", "vs_direct_rr")


def add_comparisons(results, perq_ndcg, rr_base, rr_ref):
    """results[nom][f"{tur}_nDCG@10"] = {ref, diff, ci95, p, p_holm} ni qo'shadi.

    rr_base: {reranklangan qator nomi: reranksiz usul nomi}; rr_ref: "direct + R(orig)" (yoki None).
    Holm tuzatishi har bir taqqoslash turi ichida alohida qo'llanadi.
    """
    families = {k: [] for k in COMPARISONS}
    for name in results:
        if name != "direct":
            families["vs_direct"].append((name, "direct"))
        if name in rr_base:
            families["vs_unreranked"].append((name, rr_base[name]))
            if rr_ref in results and name != rr_ref:
                families["vs_direct_rr"].append((name, rr_ref))
    for kind, pairs in families.items():
        stats = [compare(perq_ndcg[a], perq_ndcg[b]) for a, b in pairs]
        for (a, b), st, ph in zip(pairs, stats, holm([s["p"] for s in stats])):
            results[a][f"{kind}_nDCG@10"] = {"ref": b, **st, "p_holm": ph}
    return {k: len(v) for k, v in families.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--qmt", help="savollari tarjima qilingan to'plam")
    ap.add_argument("--dmt", help="korpusi tarjima qilingan to'plam")
    ap.add_argument("--model", default="arctic", choices=DENSE_MODELS,
                    help="dense embedding modeli (tfidf/bm25 leksik modellari qo'llab-quvvatlanmaydi)")
    ap.add_argument("--reranker", default=None, choices=list(cur.RERANKERS))
    ap.add_argument("--rr-pairs", nargs="+", default=["orig"], choices=["orig", "qmt", "dmt"])
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from qurilma import env_info, pick_device, set_fp32_policy
    device = pick_device(args.device)
    set_fp32_policy(device)  # CUDA da TF32 o'chiq (compare_uz_retrieval.main bilan bir xil siyosat)
    base = load(args.base)
    qmt = load(args.qmt) if args.qmt else None
    dmt = load(args.dmt) if args.dmt else None
    notes = []
    for other, name, translated in ((qmt, "--qmt", "queries"), (dmt, "--dmt", "corpus")):
        if other:
            note = check_aligned(base, other, name, translated)
            if note:
                print(f"  ESLATMA: {note}")
                notes.append(note)
    queries, corpus = base["queries"], base["corpus"]
    print(f"{len(queries)} savol, {len(corpus)} hujjat; model {args.model}; qurilma {device}")

    cfg = cur.EMBEDDERS[args.model]
    model = cur.load_embedder(cfg, device)
    t0 = time.time()
    E = {"q_uz": model.encode([q["text"] for q in queries], "query"),
         "d_ru": model.encode([d["text"] for d in corpus], "document")}
    if qmt:
        E["q_mt"] = model.encode([q["text"] for q in qmt["queries"]], "query")
    if dmt:
        E["d_mt"] = model.encode([d["text"] for d in dmt["corpus"]], "document")
    print(f"  kodlash: {time.time() - t0:.0f}s")
    del model
    cur.free_memory()

    with np.errstate(all="ignore"):
        S = {"direct": E["q_uz"] @ E["d_ru"].T}
        if qmt:
            S["qmt"] = E["q_mt"] @ E["d_ru"].T
        if dmt:
            S["dmt"] = E["q_uz"] @ E["d_mt"].T
    if dmt:
        S["bi_max"] = np.maximum(S["direct"], S["dmt"])
        S["bi_rrf"] = rrf(S["direct"], S["dmt"])
    if qmt and dmt:
        S["qmt_dmt"] = rrf(S["qmt"], S["dmt"])
        S["all_rrf"] = rrf(S["direct"], S["qmt"], S["dmt"])

    results, perq_ndcg, rows = {}, {}, []
    for name, sc in S.items():
        avg, per_q, rankings = cur.evaluate_scores(sc, queries, corpus)
        results[name] = {"metrics": avg, "per_query": cur.per_query_details(queries, per_q, rankings),
                         "recall@topk": float(np.mean([len(set(q["relevant"]) & set(r[:args.top_k])) > 0
                                                       for q, r in zip(queries, rankings)]))}
        perq_ndcg[name] = [m["nDCG@10"] for m in per_q]
        # vaqt(s) bu jadvalda usul bo'yicha o'lchanmaydi: kodlash hamma usullar uchun umumiy (yuqorida "kodlash")
        rows.append((name, avg, float("nan")))

    rr_base, rr_timing = {}, {}
    if args.reranker:
        rr = cur.load_reranker(cur.RERANKERS[args.reranker], device, batch_size=args.top_k)  # compare bilan bir xil
        # Isitish (warm-up), vaqtga va keshga kirmaydi: MPS birinchi chaqiruvda kernellarni kompilyatsiya qiladi
        # (compare_uz_retrieval.py dagi kabi); aks holda birinchi usul (direct) adolatsiz sekin chiqadi.
        rr.score(queries[0]["text"], [d["text"] for d in corpus[:2]])
        qtext = {"orig": [q["text"] for q in queries], "dmt": [q["text"] for q in queries],
                 "qmt": [q["text"] for q in qmt["queries"]] if qmt else None}
        dtext = {"orig": {d["id"]: d["text"] for d in corpus}, "qmt": {d["id"]: d["text"] for d in corpus},
                 "dmt": {d["id"]: d["text"] for d in dmt["corpus"]} if dmt else None}
        cache = {}
        k_eff = min(args.top_k, len(corpus))
        for pair in args.rr_pairs:
            if qtext[pair] is None or dtext[pair] is None:
                print(f"  {pair}: kerakli tarjima berilmagan, o'tkazib yuborildi")
                continue
            n_pair, t_pair = 0, 0.0  # shu juftlikda reranker baholagan juftliklar soni va faqat rr.score vaqti
            for mi, (name, sc) in enumerate(list(S.items())):
                t0 = time.time()
                n_new, t_sc = 0, 0.0
                _, _, base_rank = cur.evaluate_scores(sc, queries, corpus)
                per_q, rankings = [], []
                for qi, q in enumerate(queries):
                    cand = base_rank[qi][:args.top_k]
                    need = [c for c in cand if (pair, qi, c) not in cache]
                    if need:
                        ts = time.time()
                        new_scores = rr.score(qtext[pair][qi], [dtext[pair][c] for c in need])
                        t_sc += time.time() - ts
                        n_new += len(need)
                        for c, s in zip(need, new_scores):
                            cache[(pair, qi, c)] = s
                    s = [cache[(pair, qi, c)] for c in cand]
                    reranked = [c for _, c in sorted(zip(s, cand), key=lambda x: -x[0])] + base_rank[qi][args.top_k:]
                    rankings.append(reranked)
                    per_q.append(cur.metrics_for_ranking(reranked, q["relevant"]))
                key = f"{name} + {args.reranker}({pair})"
                avg = cur.average(per_q)
                t_inc = time.time() - t0
                n_pair += n_new
                t_pair += t_sc
                if mi == 0:
                    # kesh kaliti juftlikni o'z ichiga oladi -> juftlikning birinchi usulida hamma nomzodlar yangi:
                    # bu bitta usulni keshsiz reranklashning haqiqiy (o'lchangan) narxi
                    rr_timing[pair] = {"uncached_method": name, "uncached_pairs": n_new, "uncached_s": t_sc,
                                       "s_per_pair": t_sc / n_new if n_new else None}
                # rr_new_pairs/rr_incremental_s keshga, ya'ni usullar tartibiga bog'liq - usul narxi EMAS
                results[key] = {"metrics": avg, "per_query": cur.per_query_details(queries, per_q, rankings),
                                "rr_new_pairs": n_new, "rr_incremental_s": t_inc}
                perq_ndcg[key] = [m["nDCG@10"] for m in per_q]
                rr_base[key] = name
                rows.append((key, avg, float("nan")))
                print(f"  {key}: nDCG@10 {avg['nDCG@10']:.3f} ({n_new} yangi juftlik, {t_inc:.0f}s qo'shimcha)")
            rr_timing[pair].update({"pairs_scored_all_methods": n_pair, "rerank_s_all_methods": t_pair})
        del rr
        cur.free_memory()

    rr_ref = f"direct + {args.reranker}(orig)" if args.reranker else None
    n_comp = add_comparisons(results, perq_ndcg, rr_base, rr_ref)
    cur.print_table(rows, f"Ikki tilli indeksatsiya ({args.model})")
    print("  vaqt(s) = nan: bu jadvalda usul bo'yicha vaqt o'lchanmaydi (kodlash umumiy; reranker ballari keshlanadi, "
          "usul bo'yicha vaqt tartibga bog'liq)." + (" Reranker narxi pastda (keshsiz o'lchov)." if rr_timing else ""))
    if rr_timing:
        print(f"\nReranker vaqti ({args.reranker}, isitishdan keyin, faqat rr.score): bitta usulni keshsiz reranklash "
              f"(top-{k_eff} x {len(queries)} savol) | hamma usullar, kesh bilan:")
        for pair, t in rr_timing.items():
            per = f"{1000 * t['s_per_pair']:.2f} ms/juftlik" if t["s_per_pair"] is not None else "-"
            print(f"  {pair:5s} {t['uncached_method']}: {t['uncached_pairs']} juftlik, {t['uncached_s']:.1f}s ({per}) | "
                  f"{t['pairs_scored_all_methods']} juftlik, {t['rerank_s_all_methods']:.1f}s")
    titles = {"vs_direct": "'direct' ga nisbatan",
              "vs_unreranked": "o'sha usulning reranksiz qatoriga nisbatan (reranker foydasi)",
              "vs_direct_rr": f"'{rr_ref}' ga nisbatan (reranklangan tillararo baseline)"}
    for kind in COMPARISONS:
        if not n_comp[kind]:
            continue
        print(f"\nnDCG@10 farqi {titles[kind]}: farq [bootstrap 95% CI, tuzatilmagan], p (randomization), "
              f"p_holm ({n_comp[kind]} ta taqqoslash ichida):")
        for name, r in sorted(results.items(), key=lambda kv: -kv[1]["metrics"]["nDCG@10"]):
            v = r.get(f"{kind}_nDCG@10")
            if v:
                print(f"  {name:32s} {v['diff']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]  "
                      f"p={v['p']:.4f}  p_holm={v['p_holm']:.4f}")
    meta = {"base": args.base, "qmt": args.qmt, "dmt": args.dmt, "model": args.model,
            "reranker": args.reranker, "rr_pairs": args.rr_pairs, "top_k": args.top_k,
            "qmt_translation": (qmt or {}).get("translation"), "dmt_translation": (dmt or {}).get("translation"),
            "alignment_notes": notes, "env": env_info(device),
            "stats": {"metric": "nDCG@10 (savollar bo'yicha juftlangan)",
                      "ci95": f"juftlangan bootstrap percentile, {N_BOOT} namuna, seed 0; har bir taqqoslash "
                              f"uchun alohida, ko'p taqqoslash uchun TUZATILMAGAN (uncorrected)",
                      "p": f"juftlangan ishora almashtirish (randomization) testi, ikki tomonlama, {N_PERM}, seed 0",
                      "p_holm": "Holm-Bonferroni, har bir taqqoslash turi ichida alohida oila",
                      "comparisons": {"vs_direct": "usul - 'direct' (reranklangan qatorlarda reranker+indeks aralash)",
                                      "vs_unreranked": "'X + R(juft)' - 'X' (reranker foydasi)",
                                      "vs_direct_rr": f"'X + R(juft)' - '{rr_ref}' (tarjima/indeks foydasi "
                                                      f"reranker ustida)"},
                      "n_comparisons": n_comp},
            "rr_timing": rr_timing,
            "rr_timing_note": "isitishdan keyin, faqat rr.score vaqti. uncached_s: juftlikning birinchi usuli "
                              "(uncached_method) top-K sini keshsiz reranklash - bitta usulni reranklashning o'lchangan "
                              "narxi (usullar orasida faqat nomzod matnlar uzunligi bilan farq qiladi); "
                              "*_all_methods: shu juftlikdagi hamma usullar, kesh bilan. results[*].rr_new_pairs / "
                              "rr_incremental_s keshga (usullar tartibiga) bog'liq, usul narxi sifatida ishlatilmasin",
            "caveat": "Belebele matnlari FLORES-200 dev/devtest jumlalari; tarjima NLLB-200 bilan qilingan bo'lsa "
                      "(NLLB-200 FLORES-200 da sozlangan va baholangan), korpus tarjimasi (dmt, bi_*, qmt_dmt, all_rrf) "
                      "foydasi eng yaxshi holat bahosi - FLORES'dan tashqari matnlarga ko'chishi isbotlanmagan"}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "results": results}, f, ensure_ascii=False, indent=1)
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
