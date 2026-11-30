#!/usr/bin/env python3
"""
Kattaroq o'zbekcha test to'plamlarini compare_uz_retrieval.py formatiga o'giradi.

  1) Belebele (facebook/belebele, uzn_Latn): 900 savol, 488 FLORES matni. CC-BY-SA-4.0.
     Savol -> u tuzilgan matn (MTEB BelebeleRetrieval bilan bir xil yondashuv).
  2) WebFAQ (PaDaS-Lab/webfaq-retrieval, uzb): 1263 FAQ savoli (1136 train + 127 test), 1263 javob. CC-BY-4.0.
     Savol -> uning javobi. Har bir savolda "split" maydoni bor (MTEB faqat "test" qismini ishlatadi).

Ma'lumot Hugging Face repolaridagi JSONL fayllardan olinadi (qo'shimcha kutubxona kerak emas).

    python tayyorla_katta_testlar.py            # data/belebele_uzn.json, data/webfaq_uzb.json
    # boshqa tillardagi Belebele (bir xil 900 savol): data/belebele_<til>.json
    python tayyorla_katta_testlar.py --skip-webfaq --belebele eng_Latn rus_Cyrl kaz_Cyrl kir_Cyrl tgk_Cyrl tur_Latn
    # tillararo (savol tili : matn tili): data/belebele_cross_<savol>__<matn>.json
    python tayyorla_katta_testlar.py --skip-webfaq --belebele --cross uzn_Latn:rus_Cyrl rus_Cyrl:uzn_Latn
"""
import json
import os
import time
import urllib.request

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def belebele(lang="uzn_Latn"):
    # Repo'dagi JSONL to'g'ridan-to'g'ri (datasets-server API so'rovlarni cheklaydi: HTTP 429).
    # Belebele'da bir xil 900 savol 122 tilga tarjima qilingan -> tillarni to'g'ridan-to'g'ri solishtirish mumkin.
    rows = fetch_jsonl(f"https://huggingface.co/datasets/facebook/belebele/resolve/main/data/{lang}.jsonl")
    pid, corpus, queries = {}, [], []
    for i, r in enumerate(rows):
        p = r["flores_passage"].strip()
        if p not in pid:
            pid[p] = f"p{len(pid):03d}"
            corpus.append({"id": pid[p], "text": p})
        queries.append({"id": f"b{i:03d}", "text": r["question"].strip(), "relevant": [pid[p]]})
    return {"description": f"Belebele {lang} (facebook/belebele, CC-BY-SA-4.0): savol -> FLORES matni. "
                           f"{len(corpus)} hujjat, {len(queries)} savol.",
            "corpus": corpus, "queries": queries}


_BELEBELE_CACHE = {}


def belebele_rows(lang):
    if lang not in _BELEBELE_CACHE:
        _BELEBELE_CACHE[lang] = fetch_jsonl(
            f"https://huggingface.co/datasets/facebook/belebele/resolve/main/data/{lang}.jsonl")
    return _BELEBELE_CACHE[lang]


def belebele_cross(q_lang, d_lang):
    """Tillararo: savollar q_lang tilida, matnlar d_lang tilida.
    Tillar orasida qatorlar TARTIBI HAR XIL, shuning uchun moslashtirish `link` bo'yicha qilinadi
    (Belebele'da har bir link aynan bitta matnga mos keladi: 488 link = 488 matn)."""
    q_rows, d_rows = belebele_rows(q_lang), belebele_rows(d_lang)
    passage = {}
    for r in d_rows:
        p = r["flores_passage"].strip()
        assert passage.setdefault(r["link"], p) == p, "bitta linkda bir nechta matn"
    pid = {link: f"p{i:03d}" for i, link in enumerate(sorted(passage))}
    corpus = [{"id": pid[l], "text": passage[l]} for l in sorted(passage)]
    queries = [{"id": f"b{i:03d}", "text": r["question"].strip(), "relevant": [pid[r["link"]]]}
               for i, r in enumerate(q_rows)]
    assert all(r["link"] in pid for r in q_rows), "savol matni korpusda yo'q"
    return {"description": f"Belebele tillararo: savol {q_lang} -> matn {d_lang} (link bo'yicha moslashtirilgan). "
                           f"{len(corpus)} hujjat, {len(queries)} savol.",
            "corpus": corpus, "queries": queries}


def fetch_jsonl(url):
    """Repo'dagi JSONL faylni o'qish (datasets-server API'ning so'rov cheklovi bunga taalluqli emas)."""
    for attempt in range(6):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                rows = [json.loads(line) for line in r.read().decode("utf-8").splitlines() if line.strip()]
            print(f"  {url.rsplit('/', 2)[-2]}/{url.rsplit('/', 1)[-1]}: {len(rows)} qator")
            return rows
        except Exception as e:
            wait = 2 ** attempt
            print(f"  qayta urinish ({e}), {wait}s kutish")
            time.sleep(wait)
    raise RuntimeError(f"{url} olinmadi")


def webfaq():
    base = "https://huggingface.co/datasets/PaDaS-Lab/webfaq-retrieval/resolve/main/uzb"
    rid = lambda r: str(r.get("_id", r.get("id")))
    corpus = [{"id": rid(r), "text": ((r.get("title") or "").strip() + " " + r["text"].strip()).strip()}
              for r in fetch_jsonl(f"{base}/corpus.jsonl")]
    queries = []
    for split in ["test", "train"]:
        qtext = {rid(r): r["text"].strip() for r in fetch_jsonl(f"{base}/queries-{split}.jsonl")}
        rel = {}
        for r in fetch_jsonl(f"{base}/qrels-{split}.jsonl"):
            if float(r.get("score", 1)) > 0:
                rel.setdefault(str(r["query-id"]), []).append(str(r["corpus-id"]))
        for qid, t in qtext.items():
            if qid in rel:
                queries.append({"id": f"w{qid}", "text": t, "relevant": rel[qid], "split": split})
    return {"description": "WebFAQ uzb (PaDaS-Lab/webfaq-retrieval, CC-BY-4.0): FAQ savoli -> javob. "
                           f"{len(corpus)} hujjat, {len(queries)} savol (split maydoni: test = MTEB qismi).",
            "corpus": corpus, "queries": queries}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--belebele", nargs="*", default=["uzn_Latn"],
                    help="Belebele tillari, masalan: uzn_Latn eng_Latn rus_Cyrl kaz_Cyrl")
    ap.add_argument("--skip-webfaq", action="store_true")
    ap.add_argument("--cross", nargs="*", default=[],
                    help="Tillararo juftliklar SAVOL:MATN, masalan: uzn_Latn:rus_Cyrl rus_Cyrl:uzn_Latn")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    jobs = [("belebele_uzn" if lang == "uzn_Latn" else f"belebele_{lang}", lambda l=lang: belebele(l))
            for lang in args.belebele]
    for pair in args.cross:
        q, d = pair.split(":")
        jobs.append((f"belebele_cross_{q}__{d}", lambda q=q, d=d: belebele_cross(q, d)))
    if not args.skip_webfaq:
        jobs.append(("webfaq_uzb", webfaq))
    for name, fn in jobs:
        print(f"> {name}")
        data = fn()
        ids = {d["id"] for d in data["corpus"]}
        missing = sum(1 for q in data["queries"] for r in q["relevant"] if r not in ids)
        cyr = sum(1 for q in data["queries"] if any("Ѐ" <= c <= "ӿ" for c in q["text"]))
        path = os.path.join(OUT_DIR, f"{name}.json")
        json.dump(data, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"  -> {path}: {len(data['corpus'])} hujjat, {len(data['queries'])} savol, "
              f"korpusda yo'q relevant: {missing}, kirillcha savollar: {cyr}")


if __name__ == "__main__":
    main()
