#!/usr/bin/env python3
"""
UzRAG qrels: A va B izohlovchilar keskin kelishmagan (biri 0, ikkinchisi 2) juftliklarni uchinchi model (hakam)
bilan hal qilish. Hakam A/B baholarini KO'RMAYDI (ko'r baholash): xuddi shu juftlik yo'riqnomasi
(uzrag_llm_izoh.SYSTEM_PROMPT_PAIR) va sxema, effort low. Oddiy (batch'siz) API - so'rovlar soni kichik. PULLIK.

Foydalanuvchi qarori (2026-11-10): hakam = claude-fable-5; faqat |A - B| == 2 juftliklar; qolgan qo'shni
kelishmovchiliklar uchun uzrag_annotatsiya.py dagi minimum qoidasi saqlanadi.

    python uzrag_llm_hakam.py --a izoh_llm/A_juftlik/izoh_A.json --b izoh_llm/B_juftlik/izoh_B.json \
        --out-dir izoh_llm/hakam
    python uzrag_annotatsiya.py kappa izoh_llm/A_juftlik/izoh_A.json izoh_llm/B_juftlik/izoh_B.json \
        --adjudication izoh_llm/hakam/izoh_hakam.json --out data/uzrag/qrels.json
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import uzrag_llm_izoh as L  # noqa: E402


def select_pairs(a_labels, b_labels, min_gap=2):
    B = {x["pair_id"]: x for x in b_labels if x.get("score") is not None}
    out = []
    for x in a_labels:
        y = B.get(x["pair_id"])
        if x.get("score") is not None and y is not None and abs(x["score"] - y["score"]) >= min_gap:
            out.append({"pair_id": x["pair_id"], "qid": x["qid"], "doc_id": x["doc_id"], "a": x["score"],
                        "b": y["score"]})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="0<->2 kelishmovchiliklarni hakam LLM bilan hal qilish (PULLIK)")
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--pool", default="data/uzrag/pool.jsonl")
    ap.add_argument("--model", default="claude-fable-5", choices=sorted(L.PRICES))
    ap.add_argument("--effort", default="low")
    ap.add_argument("--max-tokens", type=int, default=8000)
    ap.add_argument("--min-gap", type=int, default=2)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dry-run", action="store_true", help="faqat ro'yxat, API'siz")
    args = ap.parse_args(argv)

    sel = select_pairs(L.read_json(args.a)["labels"], L.read_json(args.b)["labels"], args.min_gap)
    pool = {p["pair_id"]: p for p in L.read_jsonl(args.pool)}
    print(f"hal qilinadigan juftliklar (|A-B| >= {args.min_gap}): {len(sel)}")
    missing = [s["pair_id"] for s in sel if s["pair_id"] not in pool]
    if missing:
        raise SystemExit(f"--pool da yo'q juftliklar: {len(missing)} (masalan {missing[:3]}) - to'g'ri pool/izoh fayllarini bering")
    if args.dry_run or not sel:
        return
    for f in ("izoh_hakam.json", "natija_xom.jsonl"):
        if os.path.exists(os.path.join(args.out_dir, f)):
            raise SystemExit(f"{args.out_dir}/{f} bor (to'langan natijalar ustidan yozilmaydi) - yangi papka bering")
    os.makedirs(args.out_dir, exist_ok=True)
    import anthropic
    client = L.make_client()
    rows, usages = [], []
    rpath = os.path.join(args.out_dir, "natija_xom.jsonl")
    open(rpath, "w").close()
    for s in sel:
        p = pool[s["pair_id"]]
        params = L.build_params(args.model, args.effort, args.max_tokens, p["query"], p.get("doc_title"), p["doc_text"])
        try:
            msg = client.messages.create(**params)
        except anthropic.APIError as e:
            row = {**s, "score": None, "status": "api_error", "error": str(e)[:300]}
        else:
            score, st = L.parse_score(msg)
            u = L.usage_dict(msg.usage)
            usages.append(u)
            row = {**s, "score": score, "status": st, "usage": u, "model": msg.model,
                   "request_id": getattr(msg, "_request_id", None)}
        rows.append(row)
        with open(rpath, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"  {s['pair_id']} {s['qid']}: A={s['a']} B={s['b']} -> hakam={row['score']} ({row['status']})")
        time.sleep(0.2)
    cost, tot = L.cost_usd(args.model, usages, batch=False)
    labels = [{"pair_id": r["pair_id"], "qid": r["qid"], "doc_id": r["doc_id"], "score": r["score"],
               "note": f"hakam {args.model}; A={r['a']} B={r['b']}"} for r in rows]
    izoh = {"annotator": "hakam", "n": len(labels), "labels": labels,
            "llm": {"model": args.model, "mode": "juftlik", "effort": args.effort, "max_tokens": args.max_tokens,
                    "prompt_version": L.PROMPT_VERSION, "prompt_sha": L.prompt_sha("juftlik"),
                    "selection": f"|A-B| >= {args.min_gap}", "blind": True}}
    L.write_json(os.path.join(args.out_dir, "izoh_hakam.json"), izoh)
    agree = {"with_a": sum(r["score"] == r["a"] for r in rows), "with_b": sum(r["score"] == r["b"] for r in rows),
             "neither": sum(r["score"] not in (r["a"], r["b"]) for r in rows if r["score"] is not None),
             "failed": sum(r["score"] is None for r in rows)}
    rep = {"n": len(rows), "agreement": agree, "usage_total": tot, "cost_usd": round(cost, 4)}
    L.write_json(os.path.join(args.out_dir, "hisobot.json"), rep)
    print(json.dumps(rep, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
