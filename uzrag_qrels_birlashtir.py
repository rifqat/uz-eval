#!/usr/bin/env python3
"""
UzRAG qrels: 1-tur (pool.jsonl) va 2-tur (pool2.jsonl, uzrag_pool_kengaytir.py) LLM izohlarini birlashtirish.
API'siz. uzrag_annotatsiya.kappa ni uch marta chaqiradi: faqat 1-tur, faqat 2-tur va birlashgan (yakuniy qrels).
Kelishuv ko'rsatkichlari turlar bo'yicha alohida ham saqlanadi (agreement_by_round), chunki ikki pool turli
populyatsiya: 1-tur - 4 tizim top-5 + manba hujjat; 2-tur - kuchli modellar top-5 dan baholanmaganlar.

    python uzrag_qrels_birlashtir.py --out data/uzrag/qrels.json
Keyin: python uzrag_qrels.py && python uzrag_tahlil.py
"""
import argparse
import contextlib
import io
import json
import os
import sys
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import uzrag_annotatsiya as UA  # noqa: E402

R = os.path.join(HERE, "izoh_llm")
ROUNDS = {
    "r1": {"a": f"{R}/A_juftlik/izoh_A.json", "b": f"{R}/B_juftlik/izoh_B.json", "h": f"{R}/hakam/izoh_hakam.json",
           "pool": "data/uzrag/pool.jsonl"},
    "r2": {"a": f"{R}/A2_juftlik/izoh_A.json", "b": f"{R}/B2_juftlik/izoh_B.json", "h": f"{R}/hakam2/izoh_hakam.json",
           "pool": "data/uzrag/pool2.jsonl"},
}


def read(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def combine(files, annotator):
    """Izoh fayllarini qo'shish; pair_id va (qid, doc_id) takrorlanmasligini tekshiradi."""
    labels, llm = [], {}
    for rnd, p in files:
        j = read(p)
        labels += j["labels"]
        llm[rnd] = j.get("llm")
    pids = [x["pair_id"] for x in labels]
    if len(pids) != len(set(pids)):
        raise SystemExit(f"{annotator}: takroriy pair_id")
    qd = [(x["qid"], x["doc_id"]) for x in labels]
    if len(qd) != len(set(qd)):
        raise SystemExit(f"{annotator}: takroriy (qid, doc_id)")
    return {"annotator": annotator, "n": len(labels), "labels": labels, "llm_by_round": llm}


def run_kappa(a, b, h, out):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        UA.kappa(SimpleNamespace(a=a, b=b, adjudication=h, single="drop", out=out))
    return read(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default=os.path.join(R, "birlashgan"))
    args = ap.parse_args(argv)
    for rnd, f in ROUNDS.items():
        for k in ("a", "b", "h"):
            if not os.path.exists(f[k]):
                raise SystemExit(f"{rnd}: {f[k]} yo'q")
    os.makedirs(args.work, exist_ok=True)
    by_round = {}
    for rnd, f in ROUNDS.items():
        r = run_kappa(f["a"], f["b"], f["h"], os.path.join(args.work, f"qrels_{rnd}.json"))
        by_round[rnd] = r["agreement"]
    paths = {}
    for k, name in (("a", "A"), ("b", "B"), ("h", "hakam")):
        c = combine([(rnd, f[k]) for rnd, f in ROUNDS.items()], name)
        paths[k] = os.path.join(args.work, f"izoh_{name}.json")
        with open(paths[k], "w", encoding="utf-8") as fh:
            json.dump(c, fh, ensure_ascii=False)
    tmp = args.out + ".tmp"
    final = run_kappa(paths["a"], paths["b"], paths["h"], tmp)
    ag = final["agreement"]
    bad = {k: ag[k] for k in ("only_a", "only_b", "single_annotated_dropped") if ag.get(k)}
    if bad:
        os.remove(tmp)
        raise SystemExit(f"baholanmagan juftliklar bor {bad} - avval `yubor --only-failed` / hakam xatolarini tuzating")
    final["agreement_by_round"] = {**by_round, "pooled": ag}
    final["rounds"] = {rnd: {"pool": f["pool"], "n_pairs": by_round[rnd]["n_common"]} for rnd, f in ROUNDS.items()}
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(final, fh, ensure_ascii=False, indent=1, allow_nan=False)
    os.replace(tmp, args.out)
    n = sum(len(v) for v in final["qrels"].values())
    print(json.dumps({k: {m: v.get(m) for m in ("n_common", "agreement", "kappa_3_linear", "kappa_binary",
                                                 "adjudicated", "unresolved_disagreements")}
                      for k, v in final["agreement_by_round"].items()}, ensure_ascii=False, indent=1))
    print(f"-> {args.out}: {len(final['qrels'])} savol, {n} baholangan juftlik")


if __name__ == "__main__":
    main()
