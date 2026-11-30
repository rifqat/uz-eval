#!/usr/bin/env python3
"""
UzRAG v2 pool kengaytmasi (2-tur izohlash uchun): run_C natijalaridagi saqlangan top-20 reytinglardan kuchli
modellarning (shu variantda darajali nDCG@10 >= --min-ndcg) top-k hujjatlaridan HALI BAHOLANMAGAN juftliklarni
oladi va data/uzrag/pool2.jsonl ga yozadi (pool.jsonl bilan bir xil format; GPU kerak emas).

Hujjat va savol matni 1-turdagi kabi lotin to'plamidan (uzrag_v1_lat.json) olinadi: baho (savol, hujjat) juftligiga
tegishli, yozuvga emas - kirill variantlarida ham shu doc_id/qid ishlatiladi. pair_id = uzrag_pool.pair_id.

Foydalanuvchi qarori (2026-11-12): nDCG@10 >= 0.75 modellar, 4 variant, top-5 (~11 ming juftlik, ~$63).

    python uzrag_pool_kengaytir.py [--min-ndcg 0.75] [--k 5] [--out data/uzrag/pool2.jsonl]
"""
import argparse
import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import uzrag_pool as UP  # noqa: E402
import uzrag_tahlil as T  # noqa: E402

VARIANTS = ["lat", "cyrQ", "cyrD", "cyr"]


def select(models_by_v, scores_by_v, judged, min_ndcg, k):
    """-> {(qid, doc_id): set("variant:model")} faqat baholanmagan juftliklar; va tanlangan modellar ro'yxati."""
    pairs, chosen = {}, {}
    for v in VARIANTS:
        good = sorted(m for m, s in scores_by_v[v].items() if s >= min_ndcg)
        missing = [m for m in good if m not in models_by_v[v]]
        if missing:
            raise SystemExit(f"{v}: tahlil.json dagi modellar natija fayllarida yo'q: {missing}")
        chosen[v] = good
        for m in good:
            for qid, e in models_by_v[v][m].items():
                if qid not in judged:
                    raise SystemExit(f"{qid}: qrels'da yo'q savol")
                top = e["top20"][:k]
                if len(top) < k:
                    raise SystemExit(f"{v}/{m}/{qid}: top20 da {len(top)} hujjat")
                for d in top:
                    if d not in judged[qid]:
                        pairs.setdefault((qid, d), set()).add(f"{v}:{m}")
    return pairs, chosen


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-ndcg", type=float, default=0.75)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--qrels", default=os.path.join(HERE, "data/uzrag/qrels.json"))
    ap.add_argument("--tahlil", default=os.path.join(HERE, "natija_uzrag_v2/tahlil.json"))
    ap.add_argument("--res-dir", default=os.path.join(HERE, "natija_uzrag_v2"))
    ap.add_argument("--data", default=os.path.join(HERE, "data/uzrag/uzrag_v1_lat.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "data/uzrag/pool2.jsonl"))
    args = ap.parse_args(argv)

    judged = T.load_judged(args.qrels)
    tah = json.load(open(args.tahlil, encoding="utf-8"))
    scores_by_v = {v: {r["model"]: r["nDCG@10"] for r in tah["variants"][v]["table"]} for v in VARIANTS}
    models_by_v = {v: T.load_models(args.res_dir, v) for v in VARIANTS}
    pairs, chosen = select(models_by_v, scores_by_v, judged, args.min_ndcg, args.k)

    data = json.load(open(args.data, encoding="utf-8"))
    text = {d["id"]: d["text"] for d in data["corpus"]}
    qtext = {q["id"]: q["text"] for q in data["queries"]}
    seen = set()
    with open(args.out + ".tmp", "w", encoding="utf-8") as f:
        for (qid, did), systems in sorted(pairs.items()):
            pid = UP.pair_id(qid, did, qtext[qid])
            if pid in seen:
                raise SystemExit(f"takroriy pair_id {pid}")
            seen.add(pid)
            title, _, body = text[did].partition("\n")  # uzrag_pool.pool bilan bir xil
            f.write(json.dumps({"pair_id": pid, "qid": qid, "query": qtext[qid], "doc_id": did, "doc_title": title,
                                "doc_text": body or title, "systems": sorted(systems)}, ensure_ascii=False) + "\n")
    os.replace(args.out + ".tmp", args.out)
    # 1-tur pool bilan kesishmasin (pair_id bo'yicha ham)
    old = {json.loads(l)["pair_id"] for l in open(os.path.join(os.path.dirname(args.out), "pool.jsonl"), encoding="utf-8")}
    clash = seen & old
    if clash:
        raise SystemExit(f"1-tur pool bilan kesishuvchi pair_id: {len(clash)}")
    per_q = Counter(q for q, _ in pairs)
    print("tanlangan modellar:")
    for v in VARIANTS:
        print(f"  {v} ({len(chosen[v])}): {' '.join(chosen[v])}")
    print(f"-> {os.path.relpath(args.out, HERE)}: {len(pairs)} yangi juftlik, {len(per_q)} savolda "
          f"(o'rtacha {len(pairs) / max(1, len(per_q)):.1f}, ko'pi {max(per_q.values()) if per_q else 0})")


if __name__ == "__main__":
    main()
