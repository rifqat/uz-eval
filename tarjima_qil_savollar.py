#!/usr/bin/env python3
"""
Savollarni qidiruvdan oldin mahalliy LLM (Ollama) bilan tarjima qilish tajribasi.

Kirish: tillararo to'plam (masalan data/belebele_cross_uzn_Latn__rus_Cyrl.json: o'zbekcha savol -> ruscha matn).
Chiqish: xuddi shu to'plam, lekin savollar maqsad tiliga tarjima qilingan (asl matn "orig" maydonida).
Korpus va to'g'ri javoblar o'zgarmaydi, shuning uchun natijani to'g'ridan-to'g'ri tillararo qidiruv bilan solishtirish mumkin.

    python tarjima_qil_savollar.py --model gemma4:e4b \
        --src data/belebele_cross_uzn_Latn__rus_Cyrl.json --out data/belebele_mt_uzn2rus_gemma4-e4b.json
"""
import argparse
import json
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

LANG = {"rus": "Russian", "eng": "English", "uzn": "Uzbek"}


def translate(text, model, src, tgt, host, num_ctx=8192):
    # num_ctx aniq: aks holda yangi Ollama kontekstni GPU xotirasiga qarab tanlaydi (qurilmaga bog'liq sozlama)
    body = {"model": model, "stream": False, "think": False,
            "options": {"temperature": 0, "seed": 0, "num_ctx": num_ctx},
            "messages": [
                {"role": "system", "content": f"You are a professional translator. Translate the user's {LANG[src]} "
                                              f"text into {LANG[tgt]}. Output only the {LANG[tgt]} translation, nothing else."},
                {"role": "user", "content": text}]}
    req = urllib.request.Request(f"{host}/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    for attempt in range(4):
        try:
            out = json.load(urllib.request.urlopen(req, timeout=600))["message"]["content"].strip()
            return out.strip('"«»“”').strip()
        except Exception as e:
            print(f"  qayta urinish ({e})")
            time.sleep(2 ** attempt)
    raise RuntimeError(f"tarjima bo'lmadi: {text}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Ollama modeli, masalan gemma4:e4b")
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--from-lang", default="uzn")
    ap.add_argument("--to-lang", default="rus")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--host", default=os.environ.get("OLLAMA_URL", "http://localhost:11434"))
    ap.add_argument("--num-ctx", type=int, default=8192)
    args = ap.parse_args()

    data = json.load(open(args.src, encoding="utf-8"))
    texts = [q["text"] for q in data["queries"]]
    t0 = time.time()
    done = [0]

    def job(t):
        r = translate(t, args.model, args.from_lang, args.to_lang, args.host, args.num_ctx)
        done[0] += 1
        if done[0] % 100 == 0:
            print(f"  {done[0]}/{len(texts)} ({time.time() - t0:.0f}s)", flush=True)
        return r

    with ThreadPoolExecutor(args.workers) as ex:
        out = list(ex.map(job, texts))
    elapsed = time.time() - t0
    for q, tr in zip(data["queries"], out):
        q["orig"], q["text"] = q["text"], tr
    data["description"] = (f"{data.get('description', '')} | Savollar {args.model} bilan "
                           f"{args.from_lang}->{args.to_lang} tarjima qilingan ({elapsed:.0f}s).")
    data["translation"] = {"model": args.model, "from": args.from_lang, "to": args.to_lang, "seconds": elapsed,
                           "num_ctx": args.num_ctx, "host": args.host}
    json.dump(data, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"{args.model}: {len(out)} savol, {elapsed:.0f}s ({elapsed / len(out):.2f} s/savol) -> {args.out}")
    for q in data["queries"][:3]:
        print(f"  {q['orig']}  ->  {q['text']}")


if __name__ == "__main__":
    main()
