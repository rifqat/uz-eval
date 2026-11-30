#!/usr/bin/env python3
"""
Yangi o'zbekcha to'plam uchun savollar yaratish: har bir manba matn (masalan lex.uz moddasi) uchun LLM ikki savol yozadi -
rasmiy (adabiy) va so'zlashuv uslubida, bir xil axborot ehtiyoji bilan (prompt v4: faqat uslub farq qiladi). Keyin har bir savol odam tomonidan tekshiriladi (uzrag_annotatsiya.py).

Belebele'dagi muammo (savol matndan so'zma-so'z olingani uchun BM25 juda kuchli chiqadi) takrorlanmasligi uchun
LLM'ga matndagi o'ziga xos iboralarni ko'chirmaslik buyuriladi va har bir savolning INDEKSLANADIGAN hujjat
(sarlavha + matn, uzrag_pool.doc_text) bilan so'z kesishuvi (bm25_uz.tokenize(stem=True) tokenlari) yozib qo'yiladi:
  overlap        - indekslanadigan lotin hujjat bilan (BM25 ko'radigan satr; "parafraz darajasi" emas, BM25-token kesishuvi)
  overlap_body   - faqat matn bilan (sarlavhasiz, ma'lumot uchun)
  overlap_noapos - apostroflarsiz (so'zlashuvda tushib qolgan o'/g' apostrofi parafraz bo'lib hisoblanmasin)
  overlap_cyr    - kirill savol (text_cyr) bilan kirill hujjat orasida

Kirill savol (text_cyr): rasmiy uslubda - lotin savolning transliteratsiyasi (uz_translit.to_cyr); so'zlashuvda -
LLM'ning o'zi kirill klaviaturasida yozilgandek bergan varianti ("sozlashuv_kirill": ў/қ/ғ/ҳ bilan). Apostrofsiz
lotinni transliteratsiya qilish "о" (ў o'rniga), "г" (ғ o'rniga) kabi hech kim yozmaydigan shakllar berardi.
Qaysi usul ishlatilgani "text_cyr_src" maydonida ("translit" / "llm").

    # mahalliy (Ollama)
    python uzrag_savollar.py --src data/uzrag/lex_moddalar.jsonl --n 600 --backend ollama --model gemma4:26b \
        --out data/uzrag/savollar_gemma26b.jsonl
    # OpenRouter (kalit .env da)
    python uzrag_savollar.py --src data/uzrag/lex_moddalar.jsonl --n 600 --backend openrouter \
        --model google/gemini-3-flash-preview --out data/uzrag/savollar_gflash.jsonl

Natija (JSONL, davom ettirish mumkin - tayyor manbalar qayta so'ralmaydi; to'liq bo'lmagan/tahlil qilinmagan javob
"error" yozuvi bo'lib qoladi va keyingi ishga tushirishda boshqa seed bilan qayta so'raladi, --max-attempts gacha):
  {"qid", "src_id", "style": "rasmiy"|"sozlashuv", "text", "text_cyr", "text_cyr_src", "overlap", "overlap_body",
   "overlap_noapos", "overlap_cyr", "model", "backend", "prompt", "seed", ...}
"""
import argparse
import json
import os
import random
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

PROMPT_VERSION = "v4"  # v2: manba turi (lex/wiki) bo'yicha ko'rsatma; v3: + "sozlashuv_kirill" (kirill klaviaturasidagi so'zlashuv savol)
# v4: so'zlashuv savol rasmiy savol bilan AYNAN bir xil axborot ehtiyojini so'raydi (v3 sinovida modellar ko'pincha boshqa
#     faktni so'rardi - unda "uslub ta'siri" savol mazmuni farqi bilan aralashib ketadi; v4 da faqat uslub o'zgaradi)
SYSTEM = """You write realistic search questions in Uzbek (Latin script, official 1995 alphabet) for a retrieval benchmark.
You are given one passage from __SOURCE__. Write TWO questions that an ordinary person in Uzbekistan
might type into a search box or ask a chatbot, such that THIS passage contains the answer.

Rules:
- Question 1 ("rasmiy"): correct literary Uzbek, polite and clear, 6-20 words.
- Question 2 ("sozlashuv"): the SAME information need as Question 1 (it asks for the same fact, so the same
  answer satisfies both), but phrased the way a person types informal everyday spoken Uzbek in Telegram: simpler
  words, may drop apostrophes (o'/g' typed as o/g), may use common spoken forms (qanaqa, nima qilsa bo'ladi, -mi,
  -da, mumkinmi), may use widely used Russian loanwords. Rephrase it in your own words; it must not be Question 1
  with only apostrophes or endings changed. 4-16 words.
- Question 2 in Cyrillic ("sozlashuv_kirill"): the SAME informal question as Question 2, written the way a person
  using a Cyrillic keyboard would type it - natural Uzbek Cyrillic spelling with ў, қ, ғ, ҳ where they belong
  (not о/г/к/х in their place), same words and the same informal style. Do NOT transliterate the apostrophe-less
  Latin letter by letter.
- Ask about a concrete situation, fact or need, not about "the passage", "the article" or "the code"; do NOT
  mention article/chapter numbers or the document name.
- Do NOT copy distinctive phrases from the passage: paraphrase with everyday words, as a non-lawyer would.
- Each question must be answerable from this passage alone, and must not be a yes/no echo of one sentence.
- Output ONLY JSON: {"rasmiy": "...", "sozlashuv": "...", "sozlashuv_kirill": "..."}"""


SOURCES = {"lex": "an official Uzbek legal document (law or code)",
           "wiki": "an Uzbek Wikipedia article (the article title is given; a question may name the topic)"}


def system_for(rec):
    return SYSTEM.replace("__SOURCE__", SOURCES["wiki" if str(rec["id"]).startswith("wiki") else "lex"])


def build_user(rec, field="text_lat", title_field="title_lat"):
    # modda raqami berilmaydi ("121¹-modda." kabi ustki indeksli raqamlar ham; kirill sarlavhada "модда")
    title = re.sub(r"^\s*[\d⁰¹²³⁴⁵⁶⁷⁸⁹]+[-‐–]?\s*(?:modda|модда)\.?\s*", "", rec.get(title_field) or "").strip()
    text = rec[field]
    if len(text) > 4000:
        text = text[:4000] + " ..."
    return f"Passage title: {title}\n\nPassage:\n{text}"


def ask_ollama(system, user, model, host, timeout=600, seed=0):
    body = {"model": model, "stream": False, "think": False, "format": "json",
            "options": {"temperature": 0.7, "seed": seed, "num_ctx": 8192, "num_predict": 600},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    req = urllib.request.Request(f"{host}/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    for attempt in range(4):
        try:
            return json.load(urllib.request.urlopen(req, timeout=timeout))["message"]["content"], None
        except Exception as e:
            print(f"  qayta urinish ({e})", flush=True)
            time.sleep(2 ** attempt)
    raise RuntimeError("Ollama javob bermadi")


def ask_openrouter(system, user, model, reasoning, seed=0):
    """reasoning: "none" (standart - fikrlash o'chiriladi, Ollama'dagi think=False kabi) yoki low/medium/high.
    Fikrlash tokenlari max_tokens ichiga kiradi; bo'sh javob xato (yozilmaydi, keyingi safar qayta so'raladi)."""
    import api_modellar as am
    r = am.openrouter_chat([{"role": "system", "content": system}, {"role": "user", "content": user}], model,
                           max_tokens=600 if reasoning == "none" else 4000, temperature=0.7, seed=seed,
                           reasoning_effort=reasoning, response_format={"type": "json_object"}, log_op="savol")
    if not (r.get("text") or "").strip():
        raise RuntimeError(f"bo'sh javob (finish_reason={r.get('finish_reason')}, "
                           f"reasoning_tokens={r.get('reasoning_tokens')}); --reasoning none bering (majburiy fikrlaydigan "
                           f"modellar uchun: --reasoning low/default - byudjet 4000 token)")
    return r["text"], r.get("cost")


FIELDS = ("rasmiy", "sozlashuv", "sozlashuv_kirill")
QUOTE_PAIRS = {'"': '"', "«": "»", "“": "”", "„": "“"}


def strip_quotes(v):
    """Savolni o'rab turgan tirnoqlarni faqat ular butun satrni o'rab turgan JUFT bo'lsa olib tashlash
    ('"Mehnat" va "ta'til"...' yoki «Atama» bilan boshlangan savolning tirnog'i buzilmasin)."""
    v = v.strip()
    while len(v) >= 2 and v[0] in QUOTE_PAIRS and v[-1] == QUOTE_PAIRS[v[0]]:
        inner = v[1:-1]
        if v[0] in inner or v[-1] in inner:  # tirnoq ichkarida yopiladi/ochiladi - butun satrni o'ramaydi
            break
        v = inner.strip()
    return v


def cyr_share(t):
    letters = [c for c in t if c.isalpha()]
    return sum(1 for c in letters if "\u0400" <= c <= "\u04ff") / max(1, len(letters))


def parse_json(text):
    """LLM javobi -> {"rasmiy", "sozlashuv", "sozlashuv_kirill"} yoki None. Uchala maydon ham (2-30 so'z) bo'lishi
    shart: qisman javob xato hisoblanadi (aks holda manba "tayyor" bo'lib qolib, yetishmagan uslub hech qachon
    so'ralmasdi va uslublar turli manbalardan iborat bo'lib qolardi). sozlashuv_kirill kirillda bo'lishi kerak."""
    t = re.sub(r"^```(?:json)?|```$", "", (text or "").strip(), flags=re.M).strip()
    m = re.search(r"\{.*\}", t, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except ValueError:
        return None
    if not isinstance(d, dict):
        return None
    out = {}
    for k in FIELDS:
        v = d.get(k)
        if isinstance(v, str):
            v = strip_quotes(v)
            if 2 <= len(v.split()) <= 30:
                out[k] = v
    if len(out) != len(FIELDS) or cyr_share(out["sozlashuv_kirill"]) < 0.7:
        return None
    return out


def overlap(q, doc):
    """Savol tokenlarining (bm25_uz.tokenize(stem=True)) necha foizi hujjatda uchraydi (stop-so'zlar ham
    hisoblanadi; nisbiy taqqoslash uchun)."""
    import bm25_uz
    qt = set(bm25_uz.tokenize(q, stem=True))
    dt = set(bm25_uz.tokenize(doc, stem=True))
    return round(len(qt & dt) / len(qt), 3) if qt else 0.0


APOS = re.compile(r"[ʻʼ‘’'`]")


def overlaps(q_lat, q_cyr, rec):
    """Savol va INDEKSLANADIGAN hujjat (uzrag_pool.doc_text: sarlavha + matn) kesishuvi, bir necha ko'rinishda."""
    from uzrag_pool import doc_text
    d = doc_text(rec, "lat")
    return {"overlap": overlap(q_lat, d), "overlap_body": overlap(q_lat, rec["text_lat"]),
            "overlap_noapos": overlap(APOS.sub("", q_lat), APOS.sub("", d)),
            "overlap_cyr": overlap(q_cyr, doc_text(rec, "cyr"))}


def sample(recs, n, seed, min_words, max_words):
    """Hujjatlar bo'yicha teng taqsimlangan tasodifiy tanlov."""
    rnd = random.Random(seed)
    by_doc = {}
    for r in recs:
        if min_words <= r.get("n_words", 0) <= max_words:
            by_doc.setdefault(r["doc"], []).append(r)
    for v in by_doc.values():
        rnd.shuffle(v)
    # lex: doc - int, wiki: doc - str ("wiki123"); aralash bo'lsa ham saralash (lex raqamli tartibi o'zgarmaydi)
    out, docs = [], sorted(by_doc, key=lambda d: (isinstance(d, str), d))
    while len(out) < n and any(by_doc.values()):
        for d in docs:
            if by_doc[d] and len(out) < n:
                out.append(by_doc[d].pop())
    return out


def make_records(r, qs, meta):
    """Bitta manba uchun ikki savol yozuvi. text_cyr: rasmiy - to_cyr(lotin), so'zlashuv - LLM'ning kirill varianti."""
    from uz_translit import to_cyr
    out = []
    for style in ("rasmiy", "sozlashuv"):
        q = qs[style]
        if style == "rasmiy":
            q_cyr, src = to_cyr(q), "translit"
        else:
            q_cyr, src = qs["sozlashuv_kirill"], "llm"
        out.append({"qid": f"{r['id']}_{'r' if style == 'rasmiy' else 's'}", "src_id": r["id"], "doc": r["doc"],
                    "style": style, "text": q, "text_cyr": q_cyr, "text_cyr_src": src,
                    **overlaps(q, q_cyr, r), **meta})
    return out


def load_progress(path):
    """Mavjud chiqish fayli: tayyor manbalar, har bir manba uchun avvalgi xato urinishlar soni, prompt versiyalari."""
    done, errors, versions = set(), {}, set()
    if os.path.exists(path):
        for l in open(path, encoding="utf-8"):
            try:
                d = json.loads(l)
            except ValueError:
                continue
            if "qid" in d:
                done.add(d["src_id"])
                versions.add(d.get("prompt"))
            elif "error" in d and "src_id" in d:
                errors[d["src_id"]] = errors.get(d["src_id"], 0) + 1
    return done, errors, versions


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0, help="manbalarni tanlash seed'i")
    ap.add_argument("--min-words", type=int, default=25)
    ap.add_argument("--max-words", type=int, default=400)
    ap.add_argument("--backend", choices=["ollama", "openrouter"], default="ollama")
    ap.add_argument("--model", default="gemma4:26b")
    ap.add_argument("--reasoning", default="none",
                    help="openrouter: none (standart; fikrlash o'chiriladi) / low / medium / high / default (model "
                         "standarti; majburiy fikrlaydigan modellar 'none' ni qabul qilmaydi)")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-attempts", type=int, default=4,
                    help="manba shuncha marta tahlil qilinmagan javob bersa, boshqa so'ralmaydi")
    ap.add_argument("--out", required=True)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)

    recs = [json.loads(l) for l in open(args.src, encoding="utf-8") if l.strip()]
    chosen = sample(recs, args.n, args.seed, args.min_words, args.max_words)
    done, errors, versions = load_progress(args.out)
    if versions - {PROMPT_VERSION}:
        raise SystemExit(f"{args.out} da boshqa prompt versiyasidagi savollar bor ({sorted(map(str, versions))}), "
                         f"joriy {PROMPT_VERSION}: aralashtirmaslik uchun yangi --out bering")
    gave_up = [r["id"] for r in chosen if r["id"] not in done and errors.get(r["id"], 0) >= args.max_attempts]
    todo = [r for r in chosen if r["id"] not in done and errors.get(r["id"], 0) < args.max_attempts]
    print(f"{len(recs)} manba, tanlandi {len(chosen)}, tayyor {len(chosen) - len(todo) - len(gave_up)}, "
          f"so'raladi {len(todo)}, {args.max_attempts} urinishdan keyin tashlandi {len(gave_up)}")

    def job(r):
        user = build_user(r)
        system = system_for(r)
        seed = errors.get(r["id"], 0)  # qayta so'rash boshqa javob berishi uchun seed urinish raqamiga bog'liq
        if args.backend == "ollama":
            text, cost = ask_ollama(system, user, args.model, args.host, seed=seed)
        else:
            text, cost = ask_openrouter(system, user, args.model,
                                        None if args.reasoning == "default" else args.reasoning, seed=seed)
        return r, parse_json(text), text, cost, seed

    t0, bad, total_cost = time.time(), 0, 0.0
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "a", encoding="utf-8") as fo, ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(job, r) for r in todo]
        for k, fut in enumerate(as_completed(futs), 1):
            try:
                r, qs, raw, cost, seed = fut.result()
            except Exception as e:
                print(f"  XATO: {e}", flush=True)
                continue
            total_cost += cost or 0.0
            if not qs:
                bad += 1
                fo.write(json.dumps({"src_id": r["id"], "error": "parse", "seed": seed, "raw": (raw or "")[:500]},
                                    ensure_ascii=False) + "\n")
                continue
            meta = {"model": args.model, "backend": args.backend, "prompt": PROMPT_VERSION, "seed": seed}
            if args.backend == "openrouter":
                meta["reasoning"] = args.reasoning
            for rec in make_records(r, qs, meta):
                fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fo.flush()
            if k % 50 == 0 or k == len(todo):
                print(f"  {k}/{len(todo)} ({time.time() - t0:.0f}s, tahlil qilinmadi {bad}, narx ${total_cost:.3f})",
                      flush=True)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
