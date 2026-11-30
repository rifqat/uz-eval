#!/usr/bin/env python3
"""
UzRAG v2: LLM izohlangan darajali qrels'ni (data/uzrag/qrels.json, uzrag_annotatsiya.py kappa natijasi) v1 to'plamlariga
qo'shib data/uzrag/uzrag_v2_<variant>.json yaratadi. v1 fayllari o'zgarmaydi.

Har savolda:
  qrels    {doc_id: 1|2} - faqat ijobiy baholar (0 va baholanmagan hujjatlar = 0); darajali nDCG@10 shu bilan;
  relevant baho >= 1 bo'lgan hujjatlar (avval 2, keyin 1; R@k va MRR@10 uchun);
  source   savol yaratilgan manba hujjat (v1 dagi yagona relevant) - v1 metrikalarini qayta hisoblash uchun.
Korpus, savol matnlari va uslub belgilari v1 bilan aynan bir xil.

    python uzrag_qrels.py [--qrels data/uzrag/qrels.json] [--variants lat cyrQ cyrD cyr]
"""
import argparse
import hashlib
import json
import os
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))


def file_sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def merge(v1, qrels, qrels_meta):
    """v1 to'plami (dict) + {qid: {doc_id: baho}} -> v2 to'plami (yangi dict). Tekshiruvlar xato bo'lsa SystemExit."""
    doc_ids = {d["id"] for d in v1["corpus"]}
    qids = [q["id"] for q in v1["queries"]]
    missing_q = [q for q in qids if q not in qrels]
    if missing_q:
        raise SystemExit(f"qrels'da yo'q savollar: {len(missing_q)} (masalan {missing_q[:3]})")
    extra_q = set(qrels) - set(qids)
    if extra_q:
        raise SystemExit(f"qrels'da to'plamda yo'q savollar: {len(extra_q)}")
    queries = []
    for q in v1["queries"]:
        g = qrels[q["id"]]
        bad = [d for d in g if d not in doc_ids]
        if bad:
            raise SystemExit(f"{q['id']}: korpusda yo'q hujjatlar {bad[:3]}")
        badg = {d: s for d, s in g.items() if s not in (0, 1, 2)}
        if badg:
            raise SystemExit(f"{q['id']}: noto'g'ri baho {badg}")
        pos = {d: s for d, s in g.items() if s >= 1}
        if not pos:
            raise SystemExit(f"{q['id']}: birorta relevant hujjat yo'q (hakam bosqichini tekshiring)")
        rel = sorted(pos, key=lambda d: (-pos[d], d))
        if len(q["relevant"]) != 1:
            raise SystemExit(f"{q['id']}: v1 da relevant 1 ta bo'lishi kutilgan")
        queries.append({**{k: v for k, v in q.items() if k != "relevant"},
                        "relevant": rel, "qrels": {d: pos[d] for d in rel}, "source": q["relevant"][0]})
    n_rel = [len(q["relevant"]) for q in queries]
    grades = Counter(s for q in queries for s in q["qrels"].values())
    src_grade = Counter(q["qrels"].get(q["source"], 0) for q in queries)
    meta = dict(v1.get("meta", {}))
    meta.update({"qrels": qrels_meta, "n_relevant_mean": sum(n_rel) / len(n_rel), "n_relevant_max": max(n_rel),
                 "grades": {str(k): v for k, v in sorted(grades.items())},
                 "source_doc_grade": {str(k): v for k, v in sorted(src_grade.items())},
                 "note": ("relevant = darajali qrels'da baho >= 1 bo'lgan hujjatlar (2 = to'liq javob, 1 = qisman); "
                          "baholanmagan hujjatlar 0; source = savol yaratilgan manba hujjat (v1 belgisi)")})
    desc = v1.get("description", "").replace("UzRAG v1", "UzRAG v2", 1)
    return {"description": desc + " | qrels: 2 LLM izohlovchi + hakam (darajali 0/1/2)", "meta": meta,
            "corpus": v1["corpus"], "queries": queries}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--qrels", default=os.path.join(HERE, "data/uzrag/qrels.json"))
    ap.add_argument("--dir", default=os.path.join(HERE, "data/uzrag"))
    ap.add_argument("--variants", nargs="+", default=["lat", "cyrQ", "cyrD", "cyr"])
    args = ap.parse_args(argv)
    with open(args.qrels, encoding="utf-8") as f:
        qj = json.load(f)
    qrels = qj["qrels"]
    ag = qj.get("agreement", {})
    qmeta = {"file": os.path.relpath(args.qrels, HERE), "sha256_16": file_sha(args.qrels),
             "annotators": "A = claude-opus-5, B = claude-sonnet-5-5 (juftlik, effort low); hakam = claude-fable-5 "
                           "(|A-B| = 2 bo'lgan juftliklar); qolgan kelishmovchilik = minimum",
             "kappa_3_linear": ag.get("kappa_3_linear"), "adjudicated": ag.get("adjudicated"),
             "unresolved_disagreements_min_rule": ag.get("unresolved_disagreements")}
    if "agreement_by_round" in qj:  # uzrag_qrels_birlashtir.py natijasi (1-tur + 2-tur pool)
        qmeta["pool"] = ("1-tur: pool.jsonl (bm25_stem, bge_m3, e5_instruct, arctic top-5, lat + manba hujjat); 2-tur: "
                         "pool2.jsonl (har variantda darajali nDCG@10 >= 0.75 bo'lgan modellar top-5 idan "
                         "baholanmaganlar; uzrag_pool_kengaytir.py)")
        qmeta["rounds"] = qj.get("rounds")
        qmeta["agreement_by_round"] = {r: {k: a.get(k) for k in ("n_common", "agreement", "kappa_3_linear",
                                                                 "kappa_binary", "adjudicated",
                                                                 "unresolved_disagreements")}
                                       for r, a in qj["agreement_by_round"].items()}
    for v in args.variants:
        src = os.path.join(args.dir, f"uzrag_v1_{v}.json")
        with open(src, encoding="utf-8") as f:
            v1 = json.load(f)
        v2 = merge(v1, qrels, qmeta)
        out = os.path.join(args.dir, f"uzrag_v2_{v}.json")
        tmp = out + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(v2, f, ensure_ascii=False)
        os.replace(tmp, out)
        m = v2["meta"]
        print(f"{v}: {len(v2['queries'])} savol, {len(v2['corpus'])} hujjat | relevant o'rtacha "
              f"{m['n_relevant_mean']:.2f} (ko'pi {m['n_relevant_max']}) | baholar {m['grades']} | "
              f"manba hujjat bahosi {m['source_doc_grade']} -> {os.path.relpath(out, HERE)}")


if __name__ == "__main__":
    main()
