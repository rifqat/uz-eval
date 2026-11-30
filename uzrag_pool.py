#!/usr/bin/env python3
"""
Yangi o'zbekcha to'plam: (1) korpus + savollardan benchmark JSON fayllarini yasash, (2) izohlash uchun pool.

1) To'plam fayllari (compare_uz_retrieval.py formati), har bir yozuv varianti uchun:
     <prefix>_lat.json    savol lotin  -> korpus lotin
     <prefix>_cyrQ.json   savol kirill -> korpus lotin
     <prefix>_cyrD.json   savol lotin  -> korpus kirill (lex.uz dagi HAQIQIY kirill nusxa)
     <prefix>_cyr.json    savol kirill -> korpus kirill
   Savol uslubi "style" maydonida (rasmiy / sozlashuv); relevant = savol yaratilgan manba (izohdan oldin).
   Kirill savol: rasmiy - transliteratsiya, so'zlashuv - LLM'ning kirill klaviaturasidagi varianti (uzrag_savollar
   v3 "text_cyr_src"); qaysi biri ekani savoldagi "cyr_src" va meta.query_cyr_source da. Faqat ikkala uslubdagi
   savoli bor manbalar olinadi.

2) Pool: bir nechta qidiruv tizimining top-k natijalari birlashmasi + manba matn -> pool.jsonl
   (uzrag_annotatsiya.py html --pool ...). Qaysi tizim topgani "systems" maydonida (izohlovchiga ko'rsatilmaydi).

    python uzrag_pool.py build --corpus data/uzrag/lex_moddalar.jsonl data/uzrag/wiki_bolaklar.jsonl --queries data/uzrag/savollar_X.jsonl \\
        --prefix data/uzrag/uzrag_v0
    python uzrag_pool.py pool --data data/uzrag/uzrag_v0_lat.json --models bm25_stem bge_m3 e5_instruct arctic \\
        --k 5 --out data/uzrag/pool.jsonl
"""
import argparse
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def doc_text(r, script):
    """Sarlavha + matn. Kirill nusxasi bo'lmasa (masalan uz.wikipedia) - transliteratsiya (uz_translit.to_cyr)."""
    if script == "cyr" and not r.get("text_cyr"):
        from uz_translit import to_cyr
        r = {**r, "title_cyr": to_cyr(r.get("title_lat") or ""), "text_cyr": to_cyr(r["text_lat"])}
    t = r.get(f"title_{script}")
    return f"{t}\n{r[f'text_{script}']}" if t else r[f"text_{script}"]


def both_styles(qs, styles=("rasmiy", "sozlashuv")):
    """Faqat barcha uslubdagi savoli bor manbalar (uslublar taqqoslanganda manba matnlari bir xil bo'lsin)."""
    have = {}
    for q in qs:
        have.setdefault(q["src_id"], set()).add(q["style"])
    keep = {s for s, st in have.items() if st >= set(styles)}
    return [q for q in qs if q["src_id"] in keep]


def cyr_query(q):
    """Kirill savol va uning manbasi. v3+: text_cyr_src bor (rasmiy - transliteratsiya, so'zlashuv - LLM kirill
    varianti). Eski (v2) so'zlashuv savollarida text_cyr apostrofsiz lotinning transliteratsiyasi (ў/ғ o'rniga о/г)
    - bunday savol kirill savolli variantlarga kiritilmaydi (None)."""
    src = q.get("text_cyr_src")
    if src is None:
        return (q["text_cyr"], "translit") if q["style"] == "rasmiy" else (None, "v2_translit_apostrofsiz")
    return q["text_cyr"], src


def build(args):
    corpus = [json.loads(l) for path in args.corpus for l in open(path, encoding="utf-8") if l.strip()]
    qs = [json.loads(l) for l in open(args.queries, encoding="utf-8") if l.strip()]
    qs = [q for q in qs if "qid" in q and (not args.styles or q["style"] in args.styles)]
    ids = {r["id"] for r in corpus}
    qs = [q for q in qs if q["src_id"] in ids]
    n_before = len(qs)
    styles = tuple(args.styles) if args.styles else ("rasmiy", "sozlashuv")
    qs = both_styles(qs, styles)
    cyr_src = {}
    for q in qs:
        _, src = cyr_query(q)
        cyr_src.setdefault(q["style"], {}).setdefault(src, 0)
        cyr_src[q["style"]][src] += 1
    meta = {"source": "lex.uz (rasmiy qonun matnlari; lotin va kirill nusxalari element ID bo'yicha moslashtirilgan)"
                      " + uz.wikipedia (wikimedia/wikipedia 20231101.uz, CC BY-SA 4.0; kirill = transliteratsiya)",
            "corpus_files": [os.path.basename(c) for c in args.corpus],
            "real_cyrillic_docs": sum(1 for r in corpus if r.get("text_cyr")),
            "queries": os.path.basename(args.queries), "n_docs": len(corpus), "n_queries": len(qs),
            "n_queries_dropped_single_style": n_before - len(qs),
            "query_cyr_source": cyr_src,
            "query_cyr_note": "kirill savol (cyrQ/cyr): rasmiy - lotin savolning transliteratsiyasi (uz_translit.to_cyr);"
                              " so'zlashuv - LLM yozgan kirill varianti (prompt v3, 'sozlashuv_kirill', ў/қ/ғ/ҳ bilan);"
                              " eski v2 so'zlashuv savollari (apostrofsiz lotin transliteratsiyasi) kirill savolli"
                              " variantlarga kiritilmaydi",
            "note": "relevant = savol yaratilgan manba modda (izohdan oldingi dastlabki belgi); faqat har ikkala"
                    " uslubdagi savoli bor manbalar"}
    for name, qscript, dscript in [("lat", "lat", "lat"), ("cyrQ", "cyr", "lat"), ("cyrD", "lat", "cyr"),
                                   ("cyr", "cyr", "cyr")]:
        queries = []
        for q in qs:
            item = {"id": q["qid"], "relevant": [q["src_id"]], "style": q["style"]}
            if qscript == "lat":
                item["text"] = q["text"]
            else:
                item["text"], item["cyr_src"] = cyr_query(q)
                if item["text"] is None:
                    continue
            queries.append(item)
        label = os.path.basename(args.prefix).replace("uzrag_", "UzRAG ").replace("_", " ")  # uzrag_v1 -> "UzRAG v1"
        data = {"description": f"{label} ({name}): savol {qscript}, korpus {dscript}. " + meta["source"],
                "meta": meta,
                "corpus": [{"id": r["id"], "text": doc_text(r, dscript),
                            "domain": "lex" if r["id"].startswith("lex") else "wiki"} for r in corpus],
                "queries": queries}
        path = f"{args.prefix}_{name}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        print(f"-> {path}: {len(data['corpus'])} hujjat, {len(data['queries'])} savol")


def pair_id(qid, did, qtext):
    """Juftlik ID si savol MATNINI ham o'z ichiga oladi: savollar qayta yaratilib, eski qid yangi matn bilan kelsa,
    izohlovchi brauzerida saqlangan eski baho yangi juftlikka ko'chib o'tmaydi."""
    return hashlib.sha1(f"{qid}\x1f{did}\x1f{qtext}".encode()).hexdigest()[:12]


def pool(args):
    import numpy as np
    import compare_uz_retrieval as cur
    from qurilma import pick_device, set_fp32_policy
    device = pick_device(args.device)  # cuda > mps > cpu (oldin CUDA tarmog'i yo'q edi -> DGX da CPU da ishlardi)
    set_fp32_policy(device)
    data = json.load(open(args.data, encoding="utf-8"))
    queries, corpus = data["queries"], data["corpus"]
    text = {d["id"]: d["text"] for d in corpus}
    pairs = {}
    for q in queries:
        for d in q["relevant"]:
            pairs.setdefault((q["id"], d), set()).add("manba")
    for name in args.models:
        cfg = cur.get_embedder_cfg(name)
        print(f"> {name}", flush=True)
        if cfg.get("type") == "bm25":
            import bm25_uz
            scores = bm25_uz.bm25_rank(queries, corpus, stem=cfg.get("stem", False))
        elif cfg.get("type") == "tfidf":
            scores = cur.tfidf_rank(queries, corpus)
        elif cfg.get("type") == "api":
            scores, _ = cur._api.api_embed_rank(cfg["key"], queries, corpus)
        else:
            scores, _ = cur.embed_rank(name, cfg, queries, corpus, device)
        _, per_q, rankings = cur.evaluate_scores(scores, queries, corpus,
                                                 positive_only=cfg.get("type") in ("bm25", "tfidf"))
        hit = np.mean([m["R@10"] for m in per_q])
        print(f"  manba top-10 da: {hit:.3f}")
        for q, r in zip(queries, rankings):
            for d in r[:args.k]:
                pairs.setdefault((q["id"], d), set()).add(name)
    qtext = {q["id"]: q["text"] for q in queries}
    with open(args.out, "w", encoding="utf-8") as f:
        for (qid, did), systems in sorted(pairs.items()):
            pid = pair_id(qid, did, qtext[qid])
            title, _, body = text[did].partition("\n")
            f.write(json.dumps({"pair_id": pid, "qid": qid, "query": qtext[qid], "doc_id": did, "doc_title": title,
                                "doc_text": body or title, "systems": sorted(systems)}, ensure_ascii=False) + "\n")
    per_q = len(pairs) / max(1, len(queries))
    print(f"-> {args.out}: {len(pairs)} juftlik ({per_q:.1f} / savol)")


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--corpus", nargs="+", required=True, help="bir yoki bir nechta JSONL (lex, wiki)")
    b.add_argument("--queries", required=True)
    b.add_argument("--prefix", required=True)
    b.add_argument("--styles", nargs="*", default=None)
    p = sub.add_parser("pool")
    p.add_argument("--data", required=True)
    p.add_argument("--models", nargs="+", default=["bm25_stem", "bge_m3", "e5_instruct", "arctic"])
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--device", default=None)
    p.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    build(args) if args.cmd == "build" else pool(args)


if __name__ == "__main__":
    main()
