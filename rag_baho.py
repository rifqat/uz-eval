#!/usr/bin/env python3
"""
To'liq (end-to-end) RAG bahosi: Belebele ko'p tanlovli savollari + mahalliy Ollama LLM.

Qidiruv natijasidagi (natija_*.json) top-k matnlar LLM'ga beriladi, LLM to'g'ri variant raqamini (1-4) tanlaydi.
Shu bilan qidiruv sifati (nDCG@10, R@1) yakuniy javob to'g'riligiga qanday ta'sir qilishini o'lchaymiz.

Rejimlar (--mode):
  retrieval  natija faylidagi per_query[qid]["top3"] dan birinchi k ta matn (k = 1..3), reyting tartibida
  oracle     to'plamdagi to'g'ri ("relevant") matn - yuqori chegara (qidiruv mukammal bo'lsa)
  closed     matnsiz, faqat savol va variantlar - pastki chegara (modelning o'z bilimi)

Savol va variantlar --qlang tilidagi xom Belebele faylidan olinadi (data/raw_belebele/<til>.jsonl ga keshlanadi).
Bizning to'plamlardagi savol id'si b{i:03d} = SAVOL tilidagi faylning i-qatori. Agar retrieval to'plamidagi
savollar boshqa tilda bo'lsa (masalan, qidiruv ruscha savollar bilan, LLM'ga esa o'zbekcha savol), --id-lang
bilan to'plam savollarining tilini bering: qatorlar (link, question_number) bo'yicha moslashtiriladi.

Natija: --out JSONL kesh (har savolga bitta qator; qayta ishga tushirilganda tayyor savollar o'tkazib yuboriladi)
va --out-summary JSON (aniqlik, n, tahlil qilinmagan javoblar, 95% bootstrap CI va boshqalar). Keshdagi javob
hozirgi top-k dan boshqa matnlar bilan olingan bo'lsa (natija fayli qayta hisoblangan yoki korpus o'zgargan),
ogohlantirish chiqadi va u savol qayta so'raladi. Vaqt: mean_sec_per_q parallel so'rovlarda navbatni ham o'z
ichiga oladi; bitta savol uchun mean_server_sec_per_q (Ollama hisoblash vaqti) yoki throughput_sec_per_q ga qarang.

OpenRouter (--backend openrouter): --reasoning standarti "none" (fikrlash o'chiq, Ollama think=False kabi).
Bo'sh javob yoki provayder xatosi keshlanmaydi (XATO deb sanaladi, qayta ishga tushirishda qayta so'raladi);
yozuvlarda finish_reason, reasoning_tokens va served_by saqlanadi.

Misollar:
  python rag_baho.py --mode retrieval --dataset data/belebele_uzn.json \\
      --results natija_katta_belebele_uzn.json --entry rerankers/bge --k 3 \\
      --model gemma4:26b --out natija_rag/bge_k3.jsonl
  python rag_baho.py --mode oracle --dataset data/belebele_uzn.json --out natija_rag/oracle.jsonl
  python rag_baho.py --mode closed --out natija_rag/closed.jsonl
  # tutun sinovi (kichik model, 5 ta savol)
  python rag_baho.py --mode closed --model gemma4:e2b --limit 5 --out /tmp/c.jsonl

  # Ikki (yoki ko'proq) natijani juftlab solishtirish: aniqlik farqi (A - B), juftlangan bootstrap CI,
  # McNemar aniq p-qiymati. Bir nechta fayl berilsa, har biri birinchisi bilan solishtiriladi.
  python rag_baho.py taqqosla natija_rag/oracle.jsonl natija_rag/bge_k3.jsonl [--out taqqos.json]

  # Farqlar farqi: qidiruv foydasi ikki generatorda bir xilmi? DiD = (B1 - B0) - (A1 - A0) mutlaq punktlarda,
  # juftlangan CI, ishora almashtirish p, bo'sh joyga nisbatan foyda (shift effekti uchun) va o'tishlar
  # bir nechta --pair bitta oila: Holm shu juftliklar bo'yicha; --clusters - matn bo'yicha bootstrap CI
  python rag_baho.py farq --a0 natija_rag/g26_closed.jsonl --b0 natija_rag/ge4_closed.jsonl \\
      --pair natija_rag/g26_arctic_bge_k3.jsonl natija_rag/ge4_arctic_bge_k3.jsonl \\
      --clusters data/belebele_uzn.json [--out farq.json]
"""
import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
import unicodedata
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(HERE, "data", "raw_belebele")
BELEBELE_URL = "https://huggingface.co/datasets/facebook/belebele/resolve/main/data/{lang}.jsonl"

# Prompt matni o'zgarsa versiyani oshiring: eski kesh bilan aralashib ketmasligi uchun (kesh tekshiradi).
PROMPT_VERSION = "v1"
SYSTEM_CONTEXT = (
    "You answer multiple-choice reading comprehension questions. Read the passage(s) and use them to choose "
    "the correct answer. The passages may be written in a different language than the question. "
    "If the passages do not contain the answer, choose the most likely option. "
    "Reply with ONLY the number (1, 2, 3 or 4) of the correct answer option, nothing else.")
SYSTEM_CLOSED = (
    "You answer multiple-choice questions. Choose the correct answer; if you are not sure, choose the most "
    "likely option. Reply with ONLY the number (1, 2, 3 or 4) of the correct answer option, nothing else.")

N_BOOT = 10000


# ---------------------------------------------------------------------------
# Ma'lumot
# ---------------------------------------------------------------------------
def belebele_rows(lang):
    """Xom Belebele qatorlari (repo'dagi JSONL); birinchi marta yuklab olinib data/raw_belebele/ ga saqlanadi."""
    if not re.fullmatch(r"[a-z]{3}_[A-Z][a-z]{3}", lang):
        raise SystemExit(f"noto'g'ri til kodi: {lang!r} (masalan: uzn_Latn, rus_Cyrl)")
    os.makedirs(RAW_DIR, exist_ok=True)
    path = os.path.join(RAW_DIR, f"{lang}.jsonl")
    if not os.path.exists(path):
        url = BELEBELE_URL.format(lang=lang)
        for attempt in range(6):
            try:
                with urllib.request.urlopen(url, timeout=120) as r:
                    raw = r.read()
                break
            except Exception as e:
                wait = 2 ** attempt
                print(f"  qayta urinish ({e}), {wait}s kutish")
                time.sleep(wait)
        else:
            raise SystemExit(f"{url} olinmadi")
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            f.write(raw)
        os.replace(tmp, path)
        print(f"  yuklandi: {path}")
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if len(rows) != 900:
        print(f"  OGOHLANTIRISH: {lang} faylida {len(rows)} qator (900 kutilgan)")
    return rows


def row_key(r):
    return r["link"], str(r["question_number"])


def load_entry(results_path, entry):
    """--entry 'embedders/arctic' yoki 'rerankers/bge' -> per_query lug'ati."""
    with open(results_path, encoding="utf-8") as f:
        res = json.load(f)
    if "/" not in entry:
        raise SystemExit("--entry formati: embedders/<nom> yoki rerankers/<nom>")
    group, name = entry.split("/", 1)
    try:
        return res[group][name]["per_query"]
    except KeyError:
        have = [f"{g}/{n}" for g, v in res.items() if isinstance(v, dict) for n in v]
        raise SystemExit(f"{results_path} da {entry} yo'q. Mavjud: {', '.join(have)}")


def check_results_vs_dataset(per_query, ds_queries, corpus):
    """Natija fayli aynan shu to'plamda hisoblanganini tekshiradi: top3 id'lar korpusda bo'lishi va
    'rank' maydoni 'relevant' bilan mos kelishi kerak (masalan, rank == 1 <=> top3[0] to'g'ri matn)."""
    bad, n = 0, 0
    for qid, pq in per_query.items():
        q = ds_queries.get(qid)
        if q is None:
            continue
        n += 1
        top = pq["top3"]
        if any(p not in corpus for p in top):
            bad += 1
            continue
        if "rank" not in pq:  # eski formatda 'rank' bo'lmasligi mumkin
            continue
        rank = pq["rank"]  # None = to'g'ri matn reytingda umuman yo'q
        hit = next((j + 1 for j, p in enumerate(top) if p in q["relevant"]), None)
        if (hit if hit is not None else 99) != (rank if rank is not None and rank <= len(top) else 99):
            bad += 1
    if n == 0:
        raise SystemExit("natija faylidagi savol id'lari to'plamda topilmadi")
    if bad > 0.01 * n:
        raise SystemExit(f"natija fayli bu to'plamga mos emas ({bad}/{n} savolda top3/rank 'relevant' bilan "
                         f"to'g'ri kelmadi) - --dataset va --results juftligini tekshiring")
    return n, bad


def build_items(args):
    """Baholanadigan savollar ro'yxati (id_lang qator tartibida): savol, variantlar, to'g'ri javob, matnlar."""
    rows = belebele_rows(args.qlang)
    id_lang = args.id_lang or args.qlang
    id_rows = rows if id_lang == args.qlang else belebele_rows(id_lang)
    by_key = {row_key(r): r for r in rows}
    assert len(by_key) == len(rows), "(link, question_number) takrorlanmas emas"
    row_for = {}
    for i, r in enumerate(id_rows):
        if row_key(r) not in by_key:
            raise SystemExit(f"{id_lang} qatori {i} {args.qlang} faylida topilmadi")
        row_for[f"b{i:03d}"] = by_key[row_key(r)]

    ds = corpus = per_query = None
    ds_queries = {}
    if args.dataset:
        with open(args.dataset, encoding="utf-8") as f:
            ds = json.load(f)
        corpus = {d["id"]: d["text"] for d in ds["corpus"]}
        ds_queries = {q["id"]: q for q in ds["queries"]}
        # To'plam savollari id_lang tilidagi qatorlarga mosligini tekshirish (tarjima qilinganlarda 'orig' asl matn)
        same = total = 0
        for qid, q in ds_queries.items():
            m = re.fullmatch(r"b(\d+)", qid)
            if m and int(m.group(1)) < len(id_rows):
                total += 1
                same += q.get("orig", q["text"]).strip() == id_rows[int(m.group(1))]["question"].strip()
        if not args.no_check and (total == 0 or same < 0.95 * total):
            raise SystemExit(f"to'plam savollari {id_lang} Belebele qatorlariga mos emas ({same}/{total}). "
                             f"To'plam savollari boshqa tilda bo'lsa --id-lang <til> bering (yoki --no-check).")
        print(f"  to'plam tekshiruvi: {same}/{total} savol matni {id_lang} qatorlari bilan bir xil")
    elif args.mode != "closed":
        raise SystemExit(f"--mode {args.mode} uchun --dataset kerak")

    if args.mode == "retrieval":
        if not (args.results and args.entry):
            raise SystemExit("--mode retrieval uchun --results va --entry kerak")
        if not 1 <= args.k <= 3:
            raise SystemExit("--k 1..3 bo'lishi kerak (natija faylida faqat top3 saqlangan)")
        per_query = load_entry(args.results, args.entry)
        n, bad = check_results_vs_dataset(per_query, ds_queries, corpus)
        print(f"  natija tekshiruvi: {n} savol, {bad} ta nomuvofiqlik")

    items = []
    for qid, r in row_for.items():
        if ds is not None and qid not in ds_queries:
            continue
        if args.mode == "retrieval":
            if qid not in per_query:
                continue
            pids = per_query[qid]["top3"][:args.k]
        elif args.mode == "oracle":
            pids = list(ds_queries[qid]["relevant"])
        else:
            pids = []
        gold_pids = list(ds_queries[qid]["relevant"]) if ds is not None else []
        items.append({
            "qid": qid,
            "question": r["question"].strip(),
            "options": [r[f"mc_answer{j}"].strip() for j in range(1, 5)],
            "gold": int(r["correct_answer_num"]),
            "passages": [(p, corpus[p]) for p in pids],
            "gold_in_context": (any(p in gold_pids for p in pids) if args.mode != "closed" else None),
        })
    if args.mode == "retrieval":
        lost = sum(1 for qid in row_for if qid in ds_queries and qid not in per_query)
        if lost:
            print(f"  OGOHLANTIRISH: {lost} ta to'plam savoli natija faylida yo'q (baholanmaydi)")
    if args.limit:
        items = items[:args.limit]
    return items


# ---------------------------------------------------------------------------
# LLM
# ---------------------------------------------------------------------------
def build_messages(item):
    parts = [f"Passage {j}:\n{text.strip()}" for j, (_, text) in enumerate(item["passages"], 1)]
    opts = "\n".join(f"{j}) {o}" for j, o in enumerate(item["options"], 1))
    parts.append(f"Question: {item['question']}\n{opts}")
    system = SYSTEM_CONTEXT if item["passages"] else SYSTEM_CLOSED
    return [{"role": "system", "content": system},
            {"role": "user", "content": "\n\n".join(parts) + "\n\nAnswer (1-4):"}]


def ask_ollama(messages, model, host, num_ctx, num_predict):
    body = {"model": model, "stream": False, "think": False,
            "options": {"temperature": 0, "seed": 0, "num_ctx": num_ctx, "num_predict": num_predict},
            "messages": messages}
    req = urllib.request.Request(f"{host}/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    last = None
    for attempt in range(4):
        try:
            return json.load(urllib.request.urlopen(req, timeout=900))
        except Exception as e:
            last = e
            print(f"  qayta urinish ({e})", flush=True)
            time.sleep(2 ** attempt)
    raise RuntimeError(f"Ollama javob bermadi: {last}")


def effective_reasoning(args):
    """Haqiqatda qo'llanadigan fikrlash sozlamasi (cfg ga shu yoziladi, kesh kaliti uni aks ettiradi).
    openrouter: --reasoning berilmasa "none" (Ollama'dagi think=False bilan bir xil; aks holda model standarti -
    ko'pincha fikrlash yoqilgan - qo'llanib, 16 tokenlik byudjet fikrlashga ketib bo'sh javob qaytardi);
    "default" -> None (reasoning maydoni yuborilmaydi, model standarti). ollama: --reasoning qiymati o'zgarmaydi
    (ishlatilmaydi; eski keshlar bilan moslik uchun)."""
    r = getattr(args, "reasoning", None)
    if getattr(args, "backend", "ollama") != "openrouter":
        return r
    if r is None:
        return "none"
    return None if r == "default" else r


def ask_llm(messages, args):
    """--backend bo'yicha: mahalliy Ollama yoki OpenRouter (api_modellar.openrouter_chat; kalit .env dan).
    Javob Ollama formatiga keltiriladi; OpenRouter'da haqiqiy narx ("cost"), finish_reason, fikrlash tokenlari
    va xizmat qilgan provayder ham qaytadi. OpenRouter bo'sh javob yoki provayder xatosi (choices[0].error)
    qaytarsa openrouter_chat ApiXato beradi -> main() uni xato deb sanaydi, keshlamaydi, keyingi ishga
    tushirishda qayta so'raladi."""
    if getattr(args, "backend", "ollama") == "openrouter":
        import api_modellar as am
        r = am.openrouter_chat(messages, args.model, max_tokens=args.num_predict, temperature=0.0, seed=0,
                               reasoning_effort=effective_reasoning(args), log_op="rag")
        if not (r.get("text") or "").strip():  # openrouter_chat buni o'zi ham tekshiradi
            raise RuntimeError(f"bo'sh javob (finish_reason={r.get('finish_reason')}, "
                               f"reasoning_tokens={r.get('reasoning_tokens')}); --num-predict ni oshiring "
                               f"yoki --reasoning none")
        u = r.get("usage") or {}
        return {"message": {"content": r["text"]}, "prompt_eval_count": u.get("prompt_tokens"),
                "eval_count": u.get("completion_tokens"), "cost": r.get("cost"), "served_by": r.get("provider"),
                "served_model": r.get("model"), "resp_id": r.get("id"),
                "finish_reason": r.get("finish_reason"), "reasoning_tokens": r.get("reasoning_tokens")}
    return ask_ollama(messages, args.model, args.host, args.num_ctx, args.num_predict)


_STRICT = re.compile(r"[\W_]*([1-4])[\W_]*")
# "Passage 2", "matn 2", "2-matn", "текст 2" kabi matn raqamiga havolalar (javob raqami deb olinmasligi uchun)
_PASSAGE_REF = re.compile(r"(?:passages?|matn\w*|текст\w*|отрыв\w*|фрагмент\w*)\s*(?:no\.?|№|#)?\s*\d+"
                          r"|\d+[ \t]*[-–][ \t]*(?:matn\w*|passage\w*)", re.I)
# "answer is 3", "Javob: 2", "Ответ: 4", "option 3" - aniq ishora qilingan raqam
_CUE = re.compile(r"(?:answer|option|choice|javob|variant|ответ|вариант)[^\d\n]{0,20}?(?<!\d)([1-4])(?!\d)", re.I)


def _norm_digits(s):
    """NFKC (to'liq kenglikdagi raqamlar) va boshqa yozuvdagi o'nlik raqamlarni ASCII ga o'tkazish."""
    s = unicodedata.normalize("NFKC", s)
    return "".join(str(unicodedata.decimal(ch)) if ch.isdecimal() and not ch.isascii() else ch for ch in s)


def parse_answer(text, options):
    """Javobdan variant raqamini (1-4) ajratish. Qaytaradi: (raqam yoki None, strict).
    strict = javob faqat raqamdan iborat (tinish belgilari/markdown hisobga olinmaydi)."""
    t = _norm_digits((text or "").strip())
    t = re.sub(r"<think>.*?(</think>|$)", " ", t, flags=re.S).strip()  # fikrlash bloki (agar chiqsa)
    m = _STRICT.fullmatch(t)
    if m:
        return int(m.group(1)), True
    t2 = re.sub(r"1\s*[-–—]\s*4", " ", t)  # prompt'dagi "(1-4)" aks-sadosini olib tashlash
    t2 = _PASSAGE_REF.sub(" ", t2)
    m = re.match(r"[\s*_(\[\"'«“]*([1-4])(?!\d)", t2)  # boshidagi raqam
    if not m:
        m = _CUE.search(t2)  # "answer is 3" kabi aniq ishora
    if not m:
        m = re.search(r"(?<!\d)([1-4])(?!\d)", t2)  # birinchi alohida turgan 1-4 raqami
    if m:
        return int(m.group(1)), False
    norm = lambda s: re.sub(r"\W+", " ", s.lower()).strip()  # model raqam o'rniga variant matnini yozgan bo'lsa
    hits = [j for j, o in enumerate(options, 1) if norm(o) and norm(o) == norm(t)]
    if len(hits) == 1:
        return hits[0], False
    return None, False


def ctx_hash(item):
    """LLM'ga berilgan matnlar (id + matn) xeshi: bir xil nomli to'plamda korpus matni o'zgarsa ham keshdagi
    javob eskirganini aniqlash uchun."""
    return hashlib.sha1(json.dumps([[p, t] for p, t in item["passages"]], ensure_ascii=False)
                        .encode("utf-8")).hexdigest()


def _server_sec(resp):
    """Ollama'ning o'zi o'lchagan hisoblash vaqti (s): prompt_eval_duration + eval_duration (ns). total_duration
    ishlatilmaydi - u bo'sh slotni kutishni ham o'z ichiga olishi mumkin. Ma'lumot bo'lmasa (OpenRouter) None."""
    ns = (resp.get("prompt_eval_duration") or 0) + (resp.get("eval_duration") or 0)
    return round(ns / 1e9, 3) if ns else None


def run_one(item, args, cfg):
    t0 = time.time()
    resp = ask_llm(build_messages(item), args)
    msg = resp.get("message") or {}
    text = msg.get("content") or ""
    if args.backend == "ollama" and not text.strip():
        # think=False e'tiborsiz qoldirilsa gemma4 parseri matnni message.thinking ga ko'chiradi -> content bo'sh.
        # Buni "noto'g'ri javob" deb keshlamaymiz: XATO deb sanaladi va keyingi ishga tushirishda qayta so'raladi.
        raise RuntimeError(f"Ollama bo'sh javob (done_reason={resp.get('done_reason')}, "
                           f"thinking={len(msg.get('thinking') or '')} belgi) - keshlanmadi")
    pred, strict = parse_answer(text, item["options"])
    # sec = so'rov yuborilgandan javobgacha (--workers > 1 da server navbatida kutish ham kiradi)
    return {"qid": item["qid"], "pred": pred, "gold": item["gold"], "correct": pred == item["gold"],
            "strict": strict, "response": text, "passages": [p for p, _ in item["passages"]],
            "ctx_sha1": ctx_hash(item),
            "gold_in_context": item["gold_in_context"], "sec": round(time.time() - t0, 3),
            "server_sec": _server_sec(resp),
            "prompt_tokens": resp.get("prompt_eval_count"), "eval_tokens": resp.get("eval_count"),
            "finish_reason": resp.get("finish_reason", resp.get("done_reason")),
            "reasoning_tokens": resp.get("reasoning_tokens"),
            "thinking_chars": len(msg.get("thinking") or "") or None,
            "cost": resp.get("cost"), "served_by": resp.get("served_by"), "served_model": resp.get("served_model"),
            "resp_id": resp.get("resp_id"), "config": cfg}


# ---------------------------------------------------------------------------
# Statistika
# ---------------------------------------------------------------------------
def bootstrap_ci(x, n_boot=N_BOOT, seed=0, alpha=0.05):
    """O'rtacha uchun persentil bootstrap CI (x - har bir savol uchun 0/1 yoki farq)."""
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    means = np.concatenate([x[rng.integers(0, len(x), size=(min(1000, n_boot - s), len(x)))].mean(1)
                            for s in range(0, n_boot, 1000)])
    return [float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))]


def mcnemar_exact(n10, n01):
    """McNemar aniq testi (ikki tomonlama): kelishmagan juftliklarda binomial(n, 0.5)."""
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


N_PERM = 10000


def paired_signflip_p(d, n_perm=N_PERM, seed=0, chunk=2000):
    """Juftlangan ishora almashtirish (Fisher randomization) testi, ikki tomonlama, savol bo'yicha farqlar d ustida.
    p = (1 + #{|mean(s*d)| >= |mean(d)|}) / (n_perm + 1); hamma farq 0 bo'lsa p = 1 (ikki_tilli_indeks.paired_perm_p
    bilan bir xil)."""
    d = np.asarray(d, dtype=np.float64)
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
    """Holm-Bonferroni bo'yicha tuzatilgan p qiymatlari (kirish tartibida; ikki_tilli_indeks.holm bilan bir xil)."""
    p = np.asarray(pvals, dtype=np.float64)
    adj = np.empty(len(p))
    run = 0.0
    for i, j in enumerate(np.argsort(p, kind="stable")):
        run = max(run, min(1.0, (len(p) - i) * p[j]))
        adj[j] = run
    return [float(x) for x in adj]


def load_clusters(dataset_path):
    """{qid: oltin matn id'si} - klaster (matn) bo'yicha bootstrap uchun. Belebele'da ko'p matnga 2 savol bor
    (488 matn, 900 savol): bir matndagi savollar birga to'g'ri/xato bo'lishga moyil, savol bo'yicha i.i.d. CI tor chiqadi."""
    d = json.load(open(dataset_path, encoding="utf-8"))
    return {q["id"]: q["relevant"][0] for q in d["queries"] if q.get("relevant")}


def _boot_index_sets(n, groups=None, n_boot=N_BOOT, seed=0):
    """Bootstrap indekslari: groups=None - savollar bo'yicha; aks holda klasterlar qayta tanlanadi va tanlangan
    klasterlarning hamma savollari olinadi (har bir qayta tanlashda savollar soni o'zgarishi mumkin)."""
    rng = np.random.default_rng(seed)
    if groups is None:
        for _ in range(n_boot):
            yield rng.integers(0, n, size=n)
        return
    members = {}
    for i, g in enumerate(groups):
        members.setdefault(g, []).append(i)
    blocks = [np.array(v) for v in members.values()]
    for _ in range(n_boot):
        pick = rng.integers(0, len(blocks), size=len(blocks))
        yield np.concatenate([blocks[k] for k in pick])


def boot_ci(stat, n, groups=None, n_boot=N_BOOT, seed=0, alpha=0.05):
    """Ixtiyoriy statistika uchun persentil bootstrap CI: stat(idx) -> float (idx - savol indekslari massivi)."""
    if n == 0:
        return [float("nan"), float("nan")]
    vals = np.array([stat(idx) for idx in _boot_index_sets(n, groups, n_boot, seed)], dtype=float)
    vals = vals[np.isfinite(vals)]
    if not len(vals):
        return [float("nan"), float("nan")]
    return [float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))]


def load_cache(path):
    """JSONL kesh -> {qid: yozuv} (takrorlansa oxirgisi olinadi)."""
    recs = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for ln, line in enumerate(f, 1):
                if line.strip():
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        # jarayon yozish paytida to'xtatilgan bo'lsa oxirgi qator chala qoladi: o'tkazamiz,
                        # bu savol keyingi ishga tushirishda qayta so'raladi
                        print(f"  OGOHLANTIRISH: {path}:{ln} buzilgan qator o'tkazib yuborildi", flush=True)
                        continue
                    recs[r["qid"]] = r
    return recs


def _ensure_trailing_newline(path):
    """Chala oxirgi qatorga yangi yozuv yopishib qolmasligi uchun fayl '\\n' bilan tugashini ta'minlash."""
    if os.path.exists(path) and os.path.getsize(path) > 0:
        with open(path, "rb+") as f:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                f.write(b"\n")


# Keyinroq qo'shilgan sozlama kalitlari: eski keshda bo'lmasa standart qiymat deb hisoblanadi
CFG_DEFAULTS = {"num_ctx": 8192, "num_predict": 16, "backend": "ollama", "reasoning": None}


def stale_qids(cache, items):
    """Keshdagi javobi hozirgi kontekstdan boshqa matnlar bilan olingan savollar: matn id'lari (tartibi bilan)
    farq qilsa yoki yozuvda ctx_sha1 bo'lib, u hozirgi matnlar xeshiga teng bo'lmasa. Kesh kaliti natija
    faylining faqat basename'i bo'lgani uchun qayta hisoblangan natija fayli eski javoblar bilan aralashmasin."""
    cur = {it["qid"]: it for it in items}
    out = []
    for q, r in cache.items():
        it = cur.get(q)
        if it is None:
            continue
        if r.get("passages") != [p for p, _ in it["passages"]] or \
                (r.get("ctx_sha1") is not None and r["ctx_sha1"] != ctx_hash(it)):
            out.append(q)
    return out


def cfg_matches(cached, cfg):
    if not isinstance(cached, dict):
        return False
    return {**CFG_DEFAULTS, **cached} == {**CFG_DEFAULTS, **cfg}


SEC_NOTE = ("mean_sec_per_q - so'rov yuborilgandan javobgacha o'rtacha vaqt; --workers > 1 da server navbatida "
            "kutish ham kiradi, shuning uchun bitta savol kechikishi EMAS. mean_server_sec_per_q - Ollama'ning "
            "o'zi o'lchagan hisoblash vaqti (prompt_eval + eval); throughput_sec_per_q - shu ishga tushirishdagi "
            "devor vaqti / shu ishga tushirishda javob olingan savollar soni.")


def summarize(recs, cfg, n_target=None, wall=None, n_done=None):
    """n_done: shu ishga tushirishda javob olingan (keshlangan) savollar soni - throughput_sec_per_q uchun
    (keshdan davom ettirilganda n keshdagi yozuvlarni ham o'z ichiga oladi, shuning uchun wall / n noto'g'ri)."""
    rs = list(recs)
    c = np.array([bool(r["correct"]) for r in rs], dtype=float)
    out = {"config": cfg, "n": len(rs), "correct": int(c.sum()),
           "accuracy": float(c.mean()) if len(rs) else float("nan"),
           "ci95": bootstrap_ci(c),
           "ci_method": f"persentil bootstrap, {N_BOOT} qayta tanlash, seed 0",
           "unparseable": sum(r["pred"] is None for r in rs),
           "non_strict": sum(not r.get("strict", False) for r in rs),
           "pred_counts": {str(k): sum(r["pred"] == k for r in rs) for k in [1, 2, 3, 4, None]},
           "mean_sec_per_q": float(np.mean([r["sec"] for r in rs])) if rs else None,  # eski kalit (moslik uchun)
           "mean_sec_per_q_note": SEC_NOTE,
           "mean_server_sec_per_q": (float(np.mean([r["server_sec"] for r in rs if r.get("server_sec")]))
                                     if any(r.get("server_sec") for r in rs) else None),
           "mean_prompt_tokens": (float(np.mean([r["prompt_tokens"] for r in rs if r.get("prompt_tokens")]))
                                  if any(r.get("prompt_tokens") for r in rs) else None),
           "total_cost_usd": (float(sum(r["cost"] for r in rs if r.get("cost") is not None))
                              if any(r.get("cost") is not None for r in rs) else None)}
    if n_target is not None:
        out["n_target"] = n_target
        out["missing"] = n_target - len(rs)
    if wall is not None:
        out["wall_seconds_this_run"] = round(wall, 1)
    if n_done is not None:
        out["n_done_this_run"] = n_done
        out["throughput_sec_per_q"] = (wall / n_done) if (wall is not None and n_done > 0) else None
    if any("finish_reason" in r for r in rs):
        frs = [str(r.get("finish_reason")) for r in rs]
        out["finish_reason_counts"] = {k: frs.count(k) for k in sorted(set(frs))}
    gic = [r for r in rs if r.get("gold_in_context") is not None]
    if gic:
        yes = [r for r in gic if r["gold_in_context"]]
        no = [r for r in gic if not r["gold_in_context"]]
        out["gold_in_context_rate"] = len(yes) / len(gic)
        out["acc_gold_in_context"] = {"n": len(yes), "accuracy": (sum(r["correct"] for r in yes) / len(yes))
                                      if yes else None}
        out["acc_gold_not_in_context"] = {"n": len(no), "accuracy": (sum(r["correct"] for r in no) / len(no))
                                          if no else None}
    return out


def paired_compare(recs_a, recs_b, clusters=None):
    """Ikki natijani umumiy savollarda juftlab solishtirish.
    recs_*: {qid: yozuv} yoki yozuvlar ro'yxati. Farq = aniqlik(A) - aniqlik(B).
    clusters: {qid: klaster} berilsa, matn (klaster) bo'yicha bootstrap CI ham qo'shiladi (diff_ci95_cluster)."""
    if not isinstance(recs_a, dict):
        recs_a = {r["qid"]: r for r in recs_a}
    if not isinstance(recs_b, dict):
        recs_b = {r["qid"]: r for r in recs_b}
    qids = sorted(set(recs_a) & set(recs_b))
    a = np.array([bool(recs_a[q]["correct"]) for q in qids], dtype=bool)  # dtype: bo'sh ro'yxatda ham bool
    b = np.array([bool(recs_b[q]["correct"]) for q in qids], dtype=bool)
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    return {"n": len(qids), "only_in_a": len(set(recs_a) - set(recs_b)), "only_in_b": len(set(recs_b) - set(recs_a)),
            "acc_a": float(a.mean()) if len(qids) else float("nan"),
            "acc_b": float(b.mean()) if len(qids) else float("nan"),
            "diff_a_minus_b": float(a.mean() - b.mean()) if len(qids) else float("nan"),
            "diff_ci95": bootstrap_ci(a.astype(float) - b.astype(float)),
            "a_right_b_wrong": n10, "a_wrong_b_right": n01,
            "mcnemar_exact_p": mcnemar_exact(n10, n01),
            **({"diff_ci95_cluster": boot_ci(lambda i: float((a[i].astype(float) - b[i].astype(float)).mean()),
                                             len(qids), [clusters.get(q, q) for q in qids])}
               if clusters is not None else {})}


CI_NOTE = ("persentil bootstrap, {n} qayta tanlash, seed 0, savollar bo'yicha juftlangan (to'rtala natija bir xil "
           "savollar bilan qayta tanlanadi); TUZATILMAGAN - ko'p taqqoslash uchun Holm p ga qarang")


def diff_in_diff(a1, a0, b1, b0, clusters=None):
    """Farqlar farqi (difference-in-differences) to'rtta natijaning umumiy savollarida, juftlangan.
    foyda_A = aniqlik(a1) - aniqlik(a0), foyda_B = aniqlik(b1) - aniqlik(b0), DiD = foyda_B - foyda_A (MUTLAQ aniqlik
    punktlarida). Masalan a = gemma4:26b, b = gemma4:e4b, *1 = qidiruv bilan, *0 = closed.

    Ehtiyot: mutlaq DiD > 0 "qidiruv B ga ko'proq yordam beradi" degani emas - B ning closed aniqligi past bo'lsa,
    unda o'sish uchun joy ko'proq (shift effekti). Shuning uchun qo'shimcha: bo'sh joyga nisbatan foyda
    (acc1 - acc0) / (1 - acc0) va uning DiD'i, hamda o'tishlar (closed xato -> qidiruv bilan to'g'ri = "tuzatdi",
    closed to'g'ri -> qidiruv bilan xato = "buzdi"). p - d_i = (b1_i - b0_i) - (a1_i - a0_i) ustida ishora
    almashtirish testi. clusters ({qid: matn}) berilsa, matn bo'yicha bootstrap CI ham (did_ci95_cluster)."""
    rs = [r if isinstance(r, dict) else {x["qid"]: x for x in r} for r in (a1, a0, b1, b0)]
    qids = sorted(set(rs[0]) & set(rs[1]) & set(rs[2]) & set(rs[3]))
    allq = set().union(*rs)
    n = len(qids)
    v = [np.array([float(bool(r[q]["correct"])) for q in qids]) for r in rs]
    ga, gb = v[0] - v[1], v[2] - v[3]
    d = gb - ga
    mean = lambda x: float(x.mean()) if n else float("nan")

    def norm_gain(x1, x0):
        h = 1.0 - x0.mean() if len(x0) else float("nan")
        return float((x1.mean() - x0.mean()) / h) if len(x0) and h > 0 else float("nan")

    def trans(x1, x0):
        return {"fixed": int(((x0 == 0) & (x1 == 1)).sum()), "broken": int(((x0 == 1) & (x1 == 0)).sum()),
                "closed_wrong": int((x0 == 0).sum()), "closed_right": int((x0 == 1).sum())}

    groups = [clusters.get(q, q) for q in qids] if clusters is not None else None
    ndid = lambda i: norm_gain(v[2][i], v[3][i]) - norm_gain(v[0][i], v[1][i])
    out = {"n": n, "dropped_not_in_all": len(allq) - n, "n_per_file": [len(r) for r in rs],
           "acc": {"a1": mean(v[0]), "a0": mean(v[1]), "b1": mean(v[2]), "b0": mean(v[3])},
           "gain_a": mean(ga), "gain_a_ci95": bootstrap_ci(ga),
           "gain_b": mean(gb), "gain_b_ci95": bootstrap_ci(gb),
           "did_b_minus_a": mean(d), "did_ci95": bootstrap_ci(d),
           "did_p_signflip": paired_signflip_p(d),
           "norm_gain_a": norm_gain(v[0], v[1]), "norm_gain_b": norm_gain(v[2], v[3]),
           "norm_did_b_minus_a": (norm_gain(v[2], v[3]) - norm_gain(v[0], v[1])) if n else float("nan"),
           "norm_did_ci95": boot_ci(ndid, n),
           "transitions_a": trans(v[0], v[1]), "transitions_b": trans(v[2], v[3]),
           "ci_method": CI_NOTE.format(n=N_BOOT)}
    if groups is not None:
        out["did_ci95_cluster"] = boot_ci(lambda i: float(d[i].mean()), n, groups)
        out["n_clusters"] = len(set(groups))
    return out


DID_SAME_KEYS = ("mode", "qlang", "id_lang", "dataset", "results", "entry", "k", "prompt", "num_ctx", "num_predict",
                 "backend", "reasoning")


def did_design_problems(cfgs):
    """cfgs: {"a1","a0","b1","b0"} -> muammolar ro'yxati (bo'sh = DiD dizayni to'g'ri): A ichida va B ichida bir xil
    generator, A va B generatorlari har xil, a1/b1 va a0/b0 sozlamalari generatordan boshqa hamma narsada bir xil."""
    probs = []
    g = lambda k: (cfgs.get(k) or {})
    if g("a1").get("model") != g("a0").get("model"):
        probs.append(f"a1 va a0 modeli har xil: {g('a1').get('model')} / {g('a0').get('model')}")
    if g("b1").get("model") != g("b0").get("model"):
        probs.append(f"b1 va b0 modeli har xil: {g('b1').get('model')} / {g('b0').get('model')}")
    if g("a1").get("model") == g("b1").get("model"):
        probs.append(f"A va B bir xil model: {g('a1').get('model')}")
    for x, y in (("a1", "b1"), ("a0", "b0")):
        diff = [k for k in DID_SAME_KEYS if {**CFG_DEFAULTS, **g(x)}.get(k) != {**CFG_DEFAULTS, **g(y)}.get(k)]
        if diff:
            probs.append(f"{x} va {y} sozlamasi farq qiladi: " +
                         ", ".join(f"{k}={g(x).get(k)!r}/{g(y).get(k)!r}" for k in diff))
    if g("a0").get("mode") == g("a1").get("mode") and g("a0").get("entry") == g("a1").get("entry") \
            and g("a0").get("k") == g("a1").get("k"):
        probs.append("a1 va a0 bir xil sozlama (bazaviy va qidiruv almashib ketganmi?)")
    if g("a1").get("mode") == "closed" and g("a0").get("mode") != "closed":
        probs.append("a1 closed, bazaviy a0 esa closed emas (bazaviy va qidiruv almashib ketganmi?)")
    return probs


def did_main(argv):
    ap = argparse.ArgumentParser(
        prog="rag_baho.py farq",
        description="Farqlar farqi: (B1 - B0) - (A1 - A0) har bir --pair uchun, umumiy bazaviy A0/B0 bilan; "
                    "juftlangan bootstrap CI, ishora almashtirish p va juftliklar oilasi bo'yicha Holm")
    ap.add_argument("--a0", required=True, help="A modeli, bazaviy (masalan closed) JSONL")
    ap.add_argument("--b0", required=True, help="B modeli, bazaviy JSONL")
    ap.add_argument("--pair", nargs=2, action="append", required=True, metavar=("A1", "B1"),
                    help="A va B modellarining bir xil qidiruv sozlamasidagi natijalari (takrorlanadi)")
    ap.add_argument("--clusters", help="to'plam JSON (queries[].relevant[0]) - matn bo'yicha bootstrap CI uchun")
    ap.add_argument("--force", action="store_true", help="dizayn tekshiruvini (modellar/sozlamalar) o'tkazib yuborish")
    ap.add_argument("--out", help="natijani JSON faylga yozish")
    args = ap.parse_args(argv)
    paths = [args.a0, args.b0] + [p for pr in args.pair for p in pr]
    recs = {f: load_cache(f) for f in paths}
    empty = [f for f in paths if not recs[f]]
    if empty:
        raise SystemExit("bo'sh yoki yo'q fayl: " + ", ".join(empty))
    cfg_of = lambda f: next(iter(recs[f].values()), {}).get("config")
    clusters = load_clusters(args.clusters) if args.clusters else None
    results, problems = [], []
    for a1, b1 in args.pair:
        cfgs = {"a1": cfg_of(a1), "a0": cfg_of(args.a0), "b1": cfg_of(b1), "b0": cfg_of(args.b0)}
        pr = did_design_problems(cfgs)
        problems += [f"{os.path.basename(a1)} / {os.path.basename(b1)}: {x}" for x in pr]
        r = diff_in_diff(recs[a1], recs[args.a0], recs[b1], recs[args.b0], clusters)
        r["files"] = {"a1": a1, "a0": args.a0, "b1": b1, "b0": args.b0}
        r["configs"] = cfgs
        results.append(r)
    if problems and not args.force:
        raise SystemExit("DiD dizayni noto'g'ri (fayllar tartibi?):\n  " + "\n  ".join(problems) +
                         "\n--force bilan o'tkazib yuborish mumkin")
    for r, ph in zip(results, holm([r["did_p_signflip"] for r in results])):
        r["did_p_holm"] = ph
    ci = lambda c: f"[{c[0]:+.4f}, {c[1]:+.4f}]"
    a_model, b_model = (cfg_of(args.a0) or {}).get("model"), (cfg_of(args.b0) or {}).get("model")
    print(f"A = {a_model}, B = {b_model}; DiD = (B1 - B0) - (A1 - A0), mutlaq aniqlik punktlari")
    print(f"  bazaviy: A0 = {args.a0} [{cfg_label(cfg_of(args.a0))}]\n           B0 = {args.b0}")
    for r in results:
        acc = r["acc"]
        print(f"- {os.path.basename(r['files']['a1'])} | {os.path.basename(r['files']['b1'])}  n={r['n']}")
        print(f"    aniqlik A1={acc['a1']:.4f} A0={acc['a0']:.4f} B1={acc['b1']:.4f} B0={acc['b0']:.4f}")
        print(f"    foyda A={r['gain_a']:+.4f} {ci(r['gain_a_ci95'])}  B={r['gain_b']:+.4f} {ci(r['gain_b_ci95'])}")
        print(f"    DiD={r['did_b_minus_a']:+.4f} {ci(r['did_ci95'])}"
              + (f" klaster {ci(r['did_ci95_cluster'])}" if "did_ci95_cluster" in r else "")
              + f"  p={r['did_p_signflip']:.4g}  Holm p={r['did_p_holm']:.4g}")
        print(f"    bo'sh joyga nisbatan foyda A={r['norm_gain_a']:+.3f} B={r['norm_gain_b']:+.3f} "
              f"DiD={r['norm_did_b_minus_a']:+.3f} {ci(r['norm_did_ci95'])}")
        ta, tb = r["transitions_a"], r["transitions_b"]
        print(f"    o'tishlar: A tuzatdi {ta['fixed']}/{ta['closed_wrong']} buzdi {ta['broken']}/{ta['closed_right']}; "
              f"B tuzatdi {tb['fixed']}/{tb['closed_wrong']} buzdi {tb['broken']}/{tb['closed_right']}")
        if r["dropped_not_in_all"]:
            print(f"    OGOHLANTIRISH: {r['dropped_not_in_all']} savol to'rtala faylda yo'q (hisobga olinmadi), "
                  f"fayllardagi n: {r['n_per_file']}")
    if problems:
        print("OGOHLANTIRISH (--force): " + "; ".join(problems))
    if args.out:
        out = {"definition": "DiD = (B1 - B0) - (A1 - A0), mutlaq aniqlik punktlari; norm_* - (acc1-acc0)/(1-acc0)",
               "a_model": a_model, "b_model": b_model, "holm_family": f"{len(results)} ta --pair (did_p_signflip)",
               "ci_method": CI_NOTE.format(n=N_BOOT), "cluster_source": args.clusters, "n_perm": N_PERM,
               "design_problems_forced": problems, "pairs": results}
        with open(args.out, "w", encoding="utf-8") as fo:
            json.dump(out, fo, ensure_ascii=False, indent=1)
        print(f"-> {args.out}")


def cfg_label(cfg):
    if not cfg:
        return "?"
    s = f"{cfg.get('mode')} {cfg.get('model')} q={cfg.get('qlang')}"
    if cfg.get("mode") == "retrieval":
        s += f" {cfg.get('results')}:{cfg.get('entry')} k={cfg.get('k')}"
    if cfg.get("dataset"):
        s += f" ds={cfg.get('dataset')}"
    return s


def compare_main(argv):
    ap = argparse.ArgumentParser(prog="rag_baho.py taqqosla",
                                 description="JSONL natijalarni juftlab solishtirish: pozitsion fayllar - har biri "
                                             "birinchisi bilan; yoki --pair A B (takrorlanadi). McNemar p bo'yicha "
                                             "shu chaqiruvdagi taqqoslashlar oilasi uchun Holm.")
    ap.add_argument("files", nargs="*", help="kamida 2 ta --out JSONL fayl; birinchisi A (bazaviy)")
    ap.add_argument("--pair", nargs=2, action="append", metavar=("A", "B"), help="alohida juftlik (takrorlanadi)")
    ap.add_argument("--clusters", help="to'plam JSON (queries[].relevant[0]) - matn bo'yicha bootstrap CI uchun")
    ap.add_argument("--out", help="natijani JSON faylga yozish")
    args = ap.parse_args(argv)
    if args.pair and args.files:
        raise SystemExit("pozitsion fayllar yoki --pair - ikkalasi birga emas")
    pairs = args.pair or [(args.files[0], f) for f in args.files[1:]]
    if not pairs:
        raise SystemExit("kamida 2 ta fayl (yoki bitta --pair) kerak")
    paths = list(dict.fromkeys(p for pr in pairs for p in pr))
    caches = {f: load_cache(f) for f in paths}
    empty = [f for f in paths if not caches[f]]
    if empty:  # aks holda n=0 va NaN bilan "to'g'ri ko'ringan" fayl yozilardi
        raise SystemExit("bo'sh yoki yo'q fayl: " + ", ".join(empty))
    clusters = load_clusters(args.clusters) if args.clusters else None
    results = []
    for fa, fb in pairs:
        r = paired_compare(caches[fa], caches[fb], clusters)
        r.update({"a": fa, "b": fb,
                  "a_config": next(iter(caches[fa].values()), {}).get("config"),
                  "b_config": next(iter(caches[fb].values()), {}).get("config")})
        results.append(r)
    for r, ph in zip(results, holm([r["mcnemar_exact_p"] for r in results])):
        r["mcnemar_p_holm"] = ph
    for r in results:
        print(f"A = {r['a']}  [{cfg_label(r['a_config'])}]")
        print(f"B = {r['b']}  [{cfg_label(r['b_config'])}]")
        print(f"  n={r['n']}  aniqlik A={r['acc_a']:.4f}  B={r['acc_b']:.4f}  "
              f"A-B={r['diff_a_minus_b']:+.4f}  95% CI [{r['diff_ci95'][0]:+.4f}, {r['diff_ci95'][1]:+.4f}]"
              + (f"  klaster [{r['diff_ci95_cluster'][0]:+.4f}, {r['diff_ci95_cluster'][1]:+.4f}]"
                 if "diff_ci95_cluster" in r else ""))
        print(f"  A to'g'ri/B xato={r['a_right_b_wrong']}  A xato/B to'g'ri={r['a_wrong_b_right']}  "
              f"McNemar aniq p={r['mcnemar_exact_p']:.4g}  Holm p={r['mcnemar_p_holm']:.4g} (oila: {len(results)})")
        if r["only_in_a"] or r["only_in_b"]:
            print(f"  OGOHLANTIRISH: faqat A da {r['only_in_a']}, faqat B da {r['only_in_b']} savol (hisobga olinmadi)")
    if args.out:
        for r in results:
            r["ci_method"] = (f"persentil bootstrap, {N_BOOT} qayta tanlash, seed 0, savollar bo'yicha juftlangan; "
                              f"TUZATILMAGAN (Holm faqat McNemar p uchun, oila = shu chaqiruvdagi {len(results)} taqqoslash)")
        with open(args.out, "w", encoding="utf-8") as fo:
            json.dump(results if len(results) > 1 else results[0], fo, ensure_ascii=False, indent=1)
        print(f"-> {args.out}")


# ---------------------------------------------------------------------------
# Asosiy
# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="Belebele ko'p tanlovli savollarida to'liq RAG bahosi (Ollama LLM)")
    ap.add_argument("--qlang", default="uzn_Latn", help="savol va variantlar tili (Belebele kodi)")
    ap.add_argument("--id-lang", default=None,
                    help="to'plamdagi savollar tili (qid qator tartibi shu tildan); standart: --qlang")
    ap.add_argument("--dataset", help="qidiruvda ishlatilgan to'plam JSON (korpus matnlari va 'relevant')")
    ap.add_argument("--results", help="natija JSON (compare_uz_retrieval.py chiqishi)")
    ap.add_argument("--entry", help="embedders/<nom> yoki rerankers/<nom>, masalan rerankers/bge")
    ap.add_argument("--k", type=int, default=3, help="retrieval rejimida LLM'ga beriladigan matnlar soni (1..3)")
    ap.add_argument("--mode", choices=["retrieval", "oracle", "closed"], default="retrieval")
    ap.add_argument("--model", default="gemma4:26b", help="Ollama modeli yoki OpenRouter model id'si")
    ap.add_argument("--backend", choices=["ollama", "openrouter"], default="ollama",
                    help="openrouter: kalit OPENROUTER_API_KEY (.env); --num-predict = max_tokens")
    ap.add_argument("--reasoning", default=None,
                    help="openrouter: fikrlash darajasi none/low/medium/high; standart 'none' (Ollama think=False "
                         "bilan bir xil); 'default' - model standarti (reasoning maydoni yuborilmaydi). Fikrlash "
                         "tokenlari --num-predict ichiga kiradi: fikrlash yoqilsa --num-predict 1024+ bering. "
                         "Fikrlashi majburiy modellar 'none' ni rad etadi (HTTP 400) - ularga --reasoning low bering")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--host", default=os.environ.get("OLLAMA_URL", "http://localhost:11434"))
    ap.add_argument("--num-ctx", type=int, default=8192)
    ap.add_argument("--num-predict", type=int, default=16, help="javob uchun maksimal token")
    ap.add_argument("--out", required=True, help="JSONL kesh/natija (davom ettirish shu fayl bo'yicha)")
    ap.add_argument("--out-summary", help="xulosa JSON; standart: <out>_summary.json")
    ap.add_argument("--limit", type=int, default=0, help="faqat birinchi N savol (tutun sinovi)")
    ap.add_argument("--no-check", action="store_true", help="to'plam/Belebele savol matni tekshiruvini o'tkazib yuborish")
    args = ap.parse_args(argv)
    if args.limit < 0 or args.workers < 1:
        raise SystemExit("--limit >= 0 va --workers >= 1 bo'lishi kerak")

    cfg = {"qlang": args.qlang, "id_lang": args.id_lang or args.qlang, "mode": args.mode, "model": args.model,
           "prompt": PROMPT_VERSION,
           "dataset": os.path.basename(args.dataset) if args.dataset and args.mode != "closed" else None,
           "results": os.path.basename(args.results) if args.mode == "retrieval" and args.results else None,
           "entry": args.entry if args.mode == "retrieval" else None,
           "k": args.k if args.mode == "retrieval" else None,
           "num_ctx": args.num_ctx, "num_predict": args.num_predict,
           # openrouter: haqiqiy qiymat (standart "none"; "default" -> None = model standarti)
           "backend": args.backend, "reasoning": effective_reasoning(args)}
    if args.backend == "openrouter" and cfg["reasoning"] != "none" and args.num_predict < 1024:
        print(f"  OGOHLANTIRISH: fikrlash o'chirilmagan (reasoning={cfg['reasoning']}), --num-predict "
              f"{args.num_predict} esa kichik: fikrlash tokenlari max_tokens ichiga kiradi, byudjet tugasa "
              f"bo'sh javob keladi (XATO deb sanaladi, keshlanmaydi). --num-predict 1024+ bering.", flush=True)
    out_summary = args.out_summary or re.sub(r"\.jsonl$", "", args.out) + "_summary.json"

    items = build_items(args)
    cache = load_cache(args.out)
    for qid, r in cache.items():
        if not cfg_matches(r.get("config"), cfg):
            raise SystemExit(f"{args.out} boshqa sozlama bilan yaratilgan:\n  keshda: {r.get('config')}\n"
                             f"  hozir:  {cfg}\nBoshqa --out bering.")
    stale = stale_qids(cache, items)
    if stale:
        print(f"  OGOHLANTIRISH: {len(stale)} savolda keshdagi matnlar hozirgi top-k dan farq qiladi (natija fayli "
              f"yoki korpus o'zgargan) - ular qayta so'raladi (masalan: {', '.join(stale[:5])})", flush=True)
        for q in stale:
            del cache[q]
    todo = [it for it in items if it["qid"] not in cache]
    print(f"[{cfg_label(cfg)}] {len(items)} savol, keshda {len(items) - len(todo)}, so'raladi {len(todo)}",
          flush=True)

    t0 = time.time()
    errors = n_done = 0
    if todo:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        _ensure_trailing_newline(args.out)
        ex = ThreadPoolExecutor(args.workers)
        try:
            with open(args.out, "a", encoding="utf-8") as f:
                futs = [ex.submit(run_one, it, args, cfg) for it in todo]
                for done, fut in enumerate(as_completed(futs), 1):
                    try:
                        rec = fut.result()
                    except Exception as e:
                        errors += 1
                        print(f"  XATO: {e}", flush=True)
                        continue
                    cache[rec["qid"]] = rec
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    n_done += 1
                    if done % 50 == 0 or done == len(todo):
                        print(f"  {done}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)
        except KeyboardInterrupt:
            ex.shutdown(wait=False, cancel_futures=True)
            raise
        ex.shutdown()

    recs = [cache[it["qid"]] for it in items if it["qid"] in cache]
    summary = summarize(recs, cfg, n_target=len(items), wall=time.time() - t0, n_done=n_done)
    summary["errors_this_run"] = errors
    summary["stale_requeried_this_run"] = len(stale)
    summary["workers"] = args.workers
    if n_done == 0 and os.path.exists(out_summary):
        # hamma savol keshda - bu ishga tushirishda vaqt o'lchanmadi: oldingi xulosadagi vaqt maydonlari saqlanadi
        # (aks holda to'liq birinchi ishga tushirishning throughput qiymati 0/null bilan almashib ketardi)
        try:
            with open(out_summary, encoding="utf-8") as fi:
                old = json.load(fi)
        except (ValueError, OSError):
            old = {}
        if old.get("n_done_this_run"):
            for k in ("wall_seconds_this_run", "n_done_this_run", "throughput_sec_per_q"):
                summary[k] = old.get(k)
            summary["timing_note"] = "vaqt maydonlari oldingi ishga tushirishdan (bu safar yangi so'rov bo'lmadi)"
    with open(out_summary, "w", encoding="utf-8") as fo:
        json.dump(summary, fo, ensure_ascii=False, indent=1)
    lo, hi = summary["ci95"]
    print(f"aniqlik {summary['accuracy']:.4f}  95% CI [{lo:.4f}, {hi:.4f}]  n={summary['n']}/{len(items)}  "
          f"tahlil qilinmadi={summary['unparseable']}  qat'iy emas={summary['non_strict']}")
    if "gold_in_context_rate" in summary:
        y, n = summary["acc_gold_in_context"], summary["acc_gold_not_in_context"]
        fmt = lambda d: f"{d['accuracy']:.4f} (n={d['n']})" if d["accuracy"] is not None else f"- (n={d['n']})"
        print(f"  to'g'ri matn kontekstda: {summary['gold_in_context_rate']:.3f}; aniqlik: bor {fmt(y)}, yo'q {fmt(n)}")
    print(f"-> {args.out}, {out_summary}")
    if summary["n"] < len(items):
        print(f"OGOHLANTIRISH: {len(items) - summary['n']} savol javobsiz (qayta ishga tushiring)")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in ("taqqosla", "compare"):
        compare_main(sys.argv[2:])
    elif len(sys.argv) > 1 and sys.argv[1] in ("farq", "did"):
        did_main(sys.argv[2:])
    else:
        main()
