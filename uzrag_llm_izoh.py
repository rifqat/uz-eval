#!/usr/bin/env python3
"""
UzRAG pool'ini ikki LLM izohlovchi bilan baholash (Claude Message Batches API) va natijani
uzrag_annotatsiya.py formatidagi izoh fayliga (izoh_A.json / izoh_B.json) yozish. Keyingi qadam o'zgarmaydi:
    python uzrag_annotatsiya.py kappa izoh_llm/A/izoh_A.json izoh_llm/B/izoh_B.json --out data/uzrag/qrels.json

Izohlovchilar (foydalanuvchi qarori, 2026-11-10): A = claude-opus-5, B = claude-sonnet-5-5. Savollarni claude-opus-5-5
yaratgan, shuning uchun u izohlovchi emas; Fable 5 narx sababli Opus 5 bilan almashtirildi. Inson tekshiruvi yo'q;
sifat NAZORAT elementlari bilan o'lchanadi:
  - ijobiy nazorat: har savolning manba hujjati (savol shu hujjatdan yaratilgan) - pool'da bor, alohida so'rov yo'q;
    kutilgan baho 2 (kamida 1);
  - salbiy nazorat: --neg ta qo'shimcha juftlik (savol + shu sohadan tasodifiy, savol pool'ida bo'lmagan hujjat);
    kutilgan baho 0. Ular izoh fayliga va qrels'ga KIRMAYDI, faqat nazorat.json da.

Rejimlar (--mode):
  guruh    (standart) bitta so'rov = bitta savol + uning pool'idagi barcha hujjatlar (o'rtacha 11, ko'pi 20) va, agar
           shu savolga tushgan bo'lsa, yashirin salbiy nazorat hujjati. Hujjatlar tartibi (savol bo'yicha deterministik)
           aralashtiriladi, ular D1, D2, ... deb belgilanadi; javob {"D1": 0|1|2, ...} (har hujjat uchun majburiy).
           Takrorlanuvchi qism (yo'riqnoma, sxema) 13 708 marta emas 1 200 marta yuboriladi -> kirish ~40% kam.
  juftlik  bitta so'rov = bitta (savol, hujjat). Faqat guruh rejimini tekshirish uchun (sinov + solishtir).
Shkala inson izohlash vositasi (uzrag_annotatsiya.py) bilan bir xil: 2 = to'liq javob, 1 = qisman/bog'liq, 0 = javob yo'q.

Bosqichlar (har biri --dir izoh_llm/<izohlovchi> papkasida ishlaydi):
  tayyorla  so'rovlar faylini yaratadi (requests.jsonl + manifest.json). API ishlatilmaydi.
  tokenlar  count_tokens bilan kirish tokenlarini tanlanma bo'yicha o'lchaydi va kirish narxini hisoblaydi (bepul).
  sinov     --n ta tasodifiy SAVOLning so'rovlarini oddiy (batch'siz) API bilan yuboradi -> chiqish tokenlari va
            to'liq narx bahosi. PULLIK (kichik). sinov.jsonl ga yoziladi. Bir xil --seed bilan guruh va juftlik
            papkalarida bir xil savollar tanlanadi.
  solishtir ikki papkaning sinov natijalarini hujjat darajasida solishtiradi (kelishuv, kappa). API ishlatilmaydi.
  yubor     Message Batches API ga yuboradi (PULLIK). batch.json ga batch id'lari yoziladi.
  holat     batch holati.
  yig       natijalarni yuklab oladi: natija_xom.jsonl, izoh_<A>.json, nazorat.json (nazorat va haqiqiy narx).

Kalit: ANTHROPIC_API_KEY muhit o'zgaruvchisi yoki loyiha papkasidagi .env (api_modellar._dotenv_value). Kalit hech
qachon chop etilmaydi. Hujjatlar qisqartirilmaydi (eng uzuni ~21k token, kontekst 1M).
Ikkala model uchun fikrlash (thinking) doim yoqiq va o'chirib bo'lmaydi, temperature parametri yo'q; shuning uchun
natija to'liq deterministik emas - maqolada shunday qayd etiladi. Ikkala izohlovchi bir xil effort bilan ishlaydi.
"""
import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from collections import Counter

PROMPT_VERSION = "v2"

SYSTEM_PROMPT_PAIR = """You are an expert relevance assessor for an Uzbek-language retrieval benchmark. The documents come from Uzbek legal texts (lex.uz) and Uzbek Wikipedia. You will be shown one question and one document. Judge how well the DOCUMENT answers the QUESTION, using only the content of that document.

Scale (the same scale human assessors use; Uzbek original in brackets):
2 - the document fully answers the question: a reader could answer the question from this document alone. [2 = matn savolga to'liq javob beradi]
1 - partially relevant: the document is on the question's topic and contains part of the answer or closely related information, but does not fully answer it. [1 = qisman / bog'liq, lekin to'liq javob emas]
0 - the document does not answer the question: it is off-topic, or on a nearby topic but without the information the question asks for. [0 = javob bermaydi]

Rules:
- Judge this document only. Do not fill gaps with outside knowledge and do not assume other documents exist.
- Questions may be phrased formally or colloquially. Judge the information need, not the wording.
- Texts may be in Latin or Cyrillic script; the script does not matter.
- Document length does not matter: a long document that contains the full answer somewhere is a 2.
- Respond with the JSON object only."""

SYSTEM_PROMPT_GROUP = """You are an expert relevance assessor for an Uzbek-language retrieval benchmark. The documents come from Uzbek legal texts (lex.uz) and Uzbek Wikipedia. You will be shown one question and several documents, each with an id (D1, D2, ...). For EACH document separately, judge how well that document answers the QUESTION, using only the content of that document.

Scale (the same scale human assessors use; Uzbek original in brackets):
2 - the document fully answers the question: a reader could answer the question from this document alone. [2 = matn savolga to'liq javob beradi]
1 - partially relevant: the document is on the question's topic and contains part of the answer or closely related information, but does not fully answer it. [1 = qisman / bog'liq, lekin to'liq javob emas]
0 - the document does not answer the question: it is off-topic, or on a nearby topic but without the information the question asks for. [0 = javob bermaydi]

Rules:
- Judge every document on its own, as if it were the only document shown. Do not compare or rank the documents against each other: any number of them - none, some or all - may deserve a 2, a 1 or a 0.
- The order of the documents is random and carries no information.
- Do not fill gaps with outside knowledge.
- Questions may be phrased formally or colloquially. Judge the information need, not the wording.
- Texts may be in Latin or Cyrillic script; the script does not matter.
- Document length does not matter: a long document that contains the full answer somewhere is a 2.
- Give a score for every document id. Respond with the JSON object only."""

MODES = {"guruh": SYSTEM_PROMPT_GROUP, "juftlik": SYSTEM_PROMPT_PAIR}
SYSTEM_PROMPT = SYSTEM_PROMPT_GROUP  # standart rejim


def make_schema(keys):
    """Har kalit uchun majburiy 0/1/2 butun son. juftlik rejimi: keys=["score"]; guruh: ["D1", ..., "Dk"]."""
    return {"type": "object", "properties": {k: {"type": "integer", "enum": [0, 1, 2]} for k in keys},
            "required": list(keys), "additionalProperties": False}


SCORE_SCHEMA = make_schema(["score"])

# Narxlar: claude-api ko'nikmasidagi jadval (kesh sanasi 2026-10-06), $ / 1M token: (kirish, chiqish, kesh o'qish);
# Batch API 50% chegirma. Kesh ishlatilmaydi (yo'riqnoma+sxema ~650 token; savoldan keyin hujjatlar har xil),
# kesh ustunlari faqat usage'da kutilmagan qiymat chiqsa to'g'ri hisoblash uchun.
PRICES = {"claude-opus-5": (5.0, 25.0, 0.50), "claude-sonnet-5-5": (2.0, 10.0, 0.20),
          "claude-fable-5": (10.0, 50.0, 1.0), "claude-opus-5-5": (4.0, 20.0, 0.20)}
CACHE_WRITE_MULT = 1.25
PRICES_DATE = "2026-10-06"
BATCH_DISCOUNT = 0.5
MAX_BATCH_REQUESTS = 10000          # API chegarasi 100 000 / 256 MB; bo'laklar kichikroq - qayta urinish oson
MAX_BATCH_BYTES = 200 * 1024 * 1024
CUSTOM_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


# ---------------------------------------------------------------------------
# Yordamchilar
# ---------------------------------------------------------------------------
def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def domain_of(doc_id):
    return "lex" if doc_id.startswith("lex") else "wiki"


def doc_block(doc_title, doc_text, doc_key=None):
    title = (doc_title or "").strip().replace('"', "'")
    attrs = (f' id="{doc_key}"' if doc_key else "") + (f' title="{title}"' if title else "")
    return f"<document{attrs}>\n{doc_text}\n</document>"


def user_message(query, doc_title, doc_text):
    return f"<question>\n{query}\n</question>\n\n{doc_block(doc_title, doc_text)}"


def user_message_group(query, docs):
    """docs: [(key, title, text)] - allaqachon aralashtirilgan tartibda."""
    return f"<question>\n{query}\n</question>\n\n" + "\n\n".join(doc_block(t, x, k) for k, t, x in docs)


def _params(model, effort, max_tokens, system, keys, content):
    """cache_control qo'yilmagan: umumiy prefiks (yo'riqnoma) minimal keshlanadigan uzunlikdan qisqa."""
    return {"model": model, "max_tokens": max_tokens,
            "system": [{"type": "text", "text": system}],
            "output_config": {"effort": effort, "format": {"type": "json_schema", "schema": make_schema(keys)}},
            "messages": [{"role": "user", "content": content}]}


def build_params(model, effort, max_tokens, query, doc_title, doc_text):
    """juftlik rejimi: bitta (savol, hujjat)."""
    return _params(model, effort, max_tokens, SYSTEM_PROMPT_PAIR, ["score"], user_message(query, doc_title, doc_text))


def build_group_params(model, effort, max_tokens, query, docs):
    """guruh rejimi: bitta savol + hujjatlar [(key, title, text)]."""
    return _params(model, effort, max_tokens, SYSTEM_PROMPT_GROUP, [k for k, _, _ in docs],
                   user_message_group(query, docs))


def prompt_sha(mode="guruh"):
    schema = make_schema(["score"] if mode == "juftlik" else ["D1"])  # sxema shabloni
    return hashlib.sha1((PROMPT_VERSION + mode + MODES[mode] + json.dumps(schema, sort_keys=True)).encode()).hexdigest()[:12]


def make_client():
    import anthropic
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not key:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from api_modellar import _dotenv_value
        key = _dotenv_value("ANTHROPIC_API_KEY") or ""
    if not key:
        raise SystemExit("ANTHROPIC_API_KEY topilmadi (.env yoki muhit o'zgaruvchisi)")
    return anthropic.Anthropic(api_key=key, max_retries=4)


def parse_scores(message, keys):
    """Javobdan ({kalit: baho}, holat). holat: ok | refusal | max_tokens | no_text | bad_json | bad_score.
    Bitta kalit yetishmasa yoki noto'g'ri bo'lsa - butun so'rov bad_score (qisman natija ishlatilmaydi)."""
    stop = getattr(message, "stop_reason", None)
    if stop == "refusal":
        return None, "refusal"
    if stop == "max_tokens":
        return None, "max_tokens"
    text = next((b.text for b in message.content if getattr(b, "type", None) == "text"), None)
    if text is None:
        return None, "no_text"
    try:
        obj = json.loads(text)
        if not isinstance(obj, dict):
            raise TypeError
    except (ValueError, TypeError):
        return None, "bad_json"
    out = {}
    for k in keys:
        s = obj.get(k)
        if isinstance(s, bool) or s not in (0, 1, 2):
            return None, "bad_score"
        out[k] = int(s)
    if set(obj) - set(keys):
        return None, "bad_score"
    return out, "ok"


def parse_score(message):
    """juftlik rejimi: (score, holat)."""
    d, st = parse_scores(message, ["score"])
    return (d["score"] if d else None), st


def usage_dict(usage):
    if usage is None:
        return {}
    keys = ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
    return {k: (getattr(usage, k, None) or 0) for k in keys}


def cost_usd(model, usage_rows, batch=True):
    """usage yig'indisidan narx (fikrlash tokenlari output_tokens ichida). Kesh yozish 1.25x kirish narxi."""
    pin, pout, pcache = PRICES[model]
    tot = Counter()
    for u in usage_rows:
        tot.update(u)
    c = (tot["input_tokens"] * pin + tot["cache_creation_input_tokens"] * pin * CACHE_WRITE_MULT
         + tot["cache_read_input_tokens"] * pcache + tot["output_tokens"] * pout) / 1e6
    return c * (BATCH_DISCOUNT if batch else 1.0), dict(tot)


# ---------------------------------------------------------------------------
# tayyorla
# ---------------------------------------------------------------------------
def negative_controls(pool, data, n, seed, extra_banned=None):
    """Savol + shu sohadagi tasodifiy hujjat (savolning pool'ida ham, manbasi ham emas). Deterministik.
    extra_banned: {qid: set(doc_id)} - qo'shimcha taqiqlanganlar (masalan oldingi turda baholangan hujjatlar)."""
    if n <= 0:
        return []
    corpus = data["corpus"]
    by_dom = {}
    for d in corpus:
        by_dom.setdefault(domain_of(d["id"]), []).append(d)
    in_pool = {}
    qtext = {}
    for p in pool:
        in_pool.setdefault(p["qid"], set()).add(p["doc_id"])
        qtext[p["qid"]] = p["query"]
    src = {q["id"]: set(q["relevant"]) for q in data["queries"]}
    rnd = random.Random(seed)
    qids = sorted(in_pool)
    picks = rnd.sample(qids, min(n, len(qids)))
    out = []
    for i, qid in enumerate(picks):
        dom = domain_of(next(iter(src.get(qid) or in_pool[qid])))
        banned = in_pool[qid] | src.get(qid, set()) | (extra_banned or {}).get(qid, set())
        while True:
            d = rnd.choice(by_dom[dom])
            if d["id"] not in banned:
                break
        title, _, body = d["text"].partition("\n")  # uzrag_pool bilan bir xil: 1-qator sarlavha
        out.append({"control_id": f"n{i:04d}", "qid": qid, "query": qtext[qid], "doc_id": d["id"],
                    "doc_title": title, "doc_text": body or title})
    return out


def group_order(qid, seed, n):
    """Savol ichida hujjatlar tartibi: deterministik aralashtirish (seed + qid)."""
    idx = list(range(n))
    random.Random(f"{seed}:{qid}").shuffle(idx)
    return idx


def retest_controls(pool_path, qrels_path, labels_path, n_per_grade, seed):
    """Oldingi tur juftliklaridan qayta baholash nazorati (turlar orasidagi siljishni o'lchash): yakuniy qrels bahosi
    bo'yicha har darajadan (0/1/2) n_per_grade ta, deterministik. labels_path - shu izohlovchining oldingi tur izoh
    fayli (r1_score uchun; ixtiyoriy). Bu elementlar izoh faylining labels qismiga KIRMAYDI."""
    q = read_json(qrels_path)["qrels"]
    prev = {}
    if labels_path:
        prev = {x["pair_id"]: x.get("score") for x in read_json(labels_path)["labels"]}
    by_g = {0: [], 1: [], 2: []}
    for p in read_jsonl(pool_path):
        g = q.get(p["qid"], {}).get(p["doc_id"])
        if g is not None:
            by_g[g].append(p)
    rnd = random.Random(f"retest:{seed}")
    out = []
    for g in (0, 1, 2):
        rows = sorted(by_g[g], key=lambda r: r["pair_id"])
        for p in rnd.sample(rows, min(n_per_grade, len(rows))):
            out.append({**p, "r1_final": g, "r1_score": prev.get(p["pair_id"])})
    return out


def cmd_tayyorla(args):
    pool = read_jsonl(args.pool)
    data = read_json(args.data)
    src = {q["id"]: set(q["relevant"]) for q in data["queries"]}
    if os.path.exists(os.path.join(args.dir, "batch.json")) and not args.force:
        raise SystemExit(f"{args.dir}/batch.json bor (so'rovlar allaqachon yuborilgan): requests/manifest ustidan yozilsa "
                         "natijalar boshqa yo'riqnoma bilan aralashadi. Yangi papka bering yoki --force.")
    max_tokens = args.max_tokens or (16000 if args.mode == "guruh" else 8000)
    seen = set()
    for p in pool:
        if p["pair_id"] in seen:
            raise SystemExit(f"takroriy pair_id: {p['pair_id']}")
        seen.add(p["pair_id"])
    extra_banned = {}
    if args.exclude_qrels:  # oldingi turda baholangan hujjatlar salbiy nazoratga tushmasin
        extra_banned = {qid: set(d) for qid, d in read_json(args.exclude_qrels)["qrels"].items()}
    negs = negative_controls(pool, data, args.neg, args.seed, extra_banned)
    retest = []
    if args.retest_n:
        if not args.retest_pool or not args.exclude_qrels:
            raise SystemExit("--retest-n uchun --retest-pool va --exclude-qrels kerak")
        retest = retest_controls(args.retest_pool, args.exclude_qrels, args.retest_labels, args.retest_n, args.seed)
        clash = {r["pair_id"] for r in retest} & seen
        if clash:
            raise SystemExit(f"qayta baholash juftliklari joriy pool bilan kesishadi: {len(clash)}")
    # elementlar: (tur, yozuv) - "p" pool juftligi, "n" salbiy nazorat, "r" oldingi tur juftligini qayta baholash
    items = [("p", p) for p in pool] + [("n", n) for n in negs] + [("r", r) for r in retest]
    reqs, pairs, controls, retests, req_meta = [], [], [], [], {}

    def add_item(kind, x, cid, key):
        if kind == "p":
            pairs.append({"custom_id": cid, "key": key, "pair_id": x["pair_id"], "qid": x["qid"], "doc_id": x["doc_id"],
                          "is_source": x["doc_id"] in src.get(x["qid"], set())})
        elif kind == "n":
            controls.append({"custom_id": cid, "key": key, "control_id": x["control_id"], "qid": x["qid"],
                             "doc_id": x["doc_id"]})
        else:
            retests.append({"custom_id": cid, "key": key, "pair_id": x["pair_id"], "qid": x["qid"],
                            "doc_id": x["doc_id"], "r1_final": x["r1_final"], "r1_score": x["r1_score"]})

    if args.mode == "juftlik":
        for kind, x in items:
            cid = {"p": f"p_{x.get('pair_id')}", "n": f"n_{x.get('control_id')}", "r": f"r_{x.get('pair_id')}"}[kind]
            reqs.append({"custom_id": cid, "params": build_params(args.model, args.effort, max_tokens, x["query"],
                                                                    x.get("doc_title"), x["doc_text"])})
            req_meta[cid] = {"qid": x["qid"], "keys": ["score"]}
            add_item(kind, x, cid, "score")
    else:
        by_q = {}
        for kind, x in items:
            by_q.setdefault(x["qid"], []).append((kind, x))
        for qid in sorted(by_q):
            grp = by_q[qid]
            # asosiy tartib: pool tartibi, keyin nazorat; so'ng deterministik aralashtirish
            grp = [grp[i] for i in group_order(qid, args.seed, len(grp))]
            cid = f"q_{qid}"
            docs = []
            for j, (kind, x) in enumerate(grp, 1):
                key = f"D{j}"
                docs.append((key, x.get("doc_title"), x["doc_text"]))
                add_item(kind, x, cid, key)
            reqs.append({"custom_id": cid, "params": build_group_params(args.model, args.effort, max_tokens,
                                                                          grp[0][1]["query"], docs)})
            req_meta[cid] = {"qid": qid, "keys": [k for k, _, _ in docs]}
    bad = [r["custom_id"] for r in reqs if not CUSTOM_ID_RE.match(r["custom_id"])]
    if bad:
        raise SystemExit(f"custom_id API talabiga mos emas: {bad[:5]}")
    if len({r["custom_id"] for r in reqs}) != len(reqs):
        raise SystemExit("takroriy custom_id")
    os.makedirs(args.dir, exist_ok=True)
    write_jsonl(os.path.join(args.dir, "requests.jsonl"), reqs)
    manifest = {"annotator": args.annotator, "model": args.model, "mode": args.mode, "effort": args.effort,
                "max_tokens": max_tokens, "prompt_version": PROMPT_VERSION, "prompt_sha": prompt_sha(args.mode),
                "pool": args.pool, "data": args.data, "seed": args.seed, "n_requests": len(reqs),
                "n_pairs": len(pairs), "n_source_pairs": sum(p["is_source"] for p in pairs),
                "n_neg_controls": len(controls), "requests": req_meta, "pairs": pairs, "neg_controls": controls,
                "retest_controls": retests, "exclude_qrels": args.exclude_qrels, "retest_pool": args.retest_pool,
                "system_prompt": MODES[args.mode]}
    write_json(os.path.join(args.dir, "manifest.json"), manifest)
    size = os.path.getsize(os.path.join(args.dir, "requests.jsonl"))
    print(f"{args.annotator}: {len(reqs)} so'rov, rejim {args.mode} ({len(pairs)} juftlik, shundan manba "
          f"{manifest['n_source_pairs']}; salbiy nazorat {len(controls)}; qayta baholash {len(retests)}) | model {args.model}, effort {args.effort}, "
          f"max_tokens {max_tokens} | {size / 1e6:.1f} MB -> {args.dir}/requests.jsonl")
    ex = reqs[0]["params"]["messages"][0]["content"]
    print("namuna (1-so'rov, foydalanuvchi xabari, 600 belgigacha):\n" + ex[:600] + ("..." if len(ex) > 600 else ""))


def load_manifest(d):
    return read_json(os.path.join(d, "manifest.json"))


def load_requests(d):
    return read_jsonl(os.path.join(d, "requests.jsonl"))


# ---------------------------------------------------------------------------
# tokenlar (bepul)
# ---------------------------------------------------------------------------
def cmd_tokenlar(args):
    m = load_manifest(args.dir)
    reqs = load_requests(args.dir)
    rnd = random.Random(args.seed)
    sample = rnd.sample(reqs, min(args.sample, len(reqs)))
    client = make_client()
    counts = []
    for i, r in enumerate(sample, 1):
        p = r["params"]
        resp = client.messages.count_tokens(model=p["model"], system=p["system"], messages=p["messages"],
                                            output_config=p["output_config"])
        counts.append(resp.input_tokens)
        if i % 50 == 0:
            print(f"  {i}/{len(sample)}")
    # tokens = doimiy qism (tizim yo'riqnomasi, sxema) + nisbat * belgilar: chiziqli regressiya tanlanmada, keyin
    # to'liq to'plamning haqiqiy belgilar soniga qo'llanadi (uzun hujjatlar kam uchraydi - oddiy o'rtacha ularga sezgir)
    chars = lambda r: len(r["params"]["messages"][0]["content"])  # noqa: E731
    xs = [chars(r) for r in sample]
    mx, my = sum(xs) / len(xs), sum(counts) / len(counts)
    sxx = sum((x - mx) ** 2 for x in xs)
    ratio = sum((x - mx) * (y - my) for x, y in zip(xs, counts)) / sxx if sxx else my / mx
    fixed = my - ratio * mx
    total_chars = sum(chars(r) for r in reqs)
    est_total = fixed * len(reqs) + ratio * total_chars
    pin, pout, _ = PRICES[m["model"]]
    res = {"model": m["model"], "sample": len(sample), "mean_input_tokens_sample": sum(counts) / len(counts),
           "max_input_tokens_sample": max(counts), "tokens_per_char": ratio, "fixed_part_est": fixed,
           "est_total_input_tokens": int(est_total), "n_requests": len(reqs),
           "est_input_cost_batch_usd": est_total * pin / 1e6 * BATCH_DISCOUNT,
           "prices_per_mtok": {"input": pin, "output": pout, "date": PRICES_DATE, "batch_discount": BATCH_DISCOUNT}}
    write_json(os.path.join(args.dir, "tokenlar.json"), res)
    print(json.dumps(res, ensure_ascii=False, indent=1))


# ---------------------------------------------------------------------------
# sinov (pullik, kichik)
# ---------------------------------------------------------------------------
def sinov_pick(m, reqs, n, seed):
    """--n ta tasodifiy savol va ularning so'rovlari. Tanlov faqat savollar ro'yxati va seed'ga bog'liq -
    guruh va juftlik papkalarida bir xil savollar chiqadi."""
    qids = sorted({v["qid"] for v in m["requests"].values()})
    chosen = set(random.Random(seed).sample(qids, min(n, len(qids))))
    return chosen, [r for r in reqs if m["requests"][r["custom_id"]]["qid"] in chosen]


def cmd_sinov(args):
    m = load_manifest(args.dir)
    reqs = load_requests(args.dir)
    chosen, pick = sinov_pick(m, reqs, args.n, args.seed)
    import anthropic
    client = make_client()
    out, usages = [], []
    spath = os.path.join(args.dir, "sinov.jsonl")
    open(spath, "w").close()
    for r in pick:
        t0 = time.time()
        try:
            msg = client.messages.create(**r["params"])
        except anthropic.APIError as e:  # pullik javoblar yo'qolmasin: xato qayd etiladi, qolganlari davom etadi
            row = {"custom_id": r["custom_id"], "scores": None, "status": "api_error", "error": str(e)[:300]}
        else:
            scores, st = parse_scores(msg, m["requests"][r["custom_id"]]["keys"])
            u = usage_dict(msg.usage)
            usages.append(u)
            row = {"custom_id": r["custom_id"], "scores": scores, "status": st, "stop_reason": msg.stop_reason,
                   "usage": u, "sec": round(time.time() - t0, 2), "model": msg.model,
                   "request_id": getattr(msg, "_request_id", None)}
        out.append(row)
        with open(spath, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"  {r['custom_id']}: {row['status']} baholar={row['scores']} in={row.get('usage', {}).get('input_tokens')} "
              f"out={row.get('usage', {}).get('output_tokens')}")
    cost, tot = cost_usd(m["model"], usages, batch=False)
    mean_out = tot.get("output_tokens", 0) / max(1, len(usages))
    tk_path = os.path.join(args.dir, "tokenlar.json")
    pin, pout, _ = PRICES[m["model"]]
    est = None
    if os.path.exists(tk_path):
        tk = read_json(tk_path)
        est = (tk["est_total_input_tokens"] * pin + mean_out * len(reqs) * pout) / 1e6 * BATCH_DISCOUNT
    outs = sorted(u.get("output_tokens", 0) for u in usages)
    all_sc = [v for o in out if o["scores"] for v in o["scores"].values()]
    res = {"mode": m["mode"], "model": m["model"], "n_questions": len(chosen), "n_requests": len(pick),
           "status": dict(Counter(o["status"] for o in out)), "sinov_cost_usd": round(cost, 4),
           "mean_output_tokens_per_request": mean_out, "max_output_tokens": outs[-1] if outs else None,
           "scores": dict(Counter(str(v) for v in all_sc)),
           "est_full_batch_cost_usd": round(est, 2) if est is not None else None}
    write_json(os.path.join(args.dir, "sinov_xulosa.json"), res)
    print(json.dumps(res, ensure_ascii=False, indent=1))


# ---------------------------------------------------------------------------
# yubor / holat / yig
# ---------------------------------------------------------------------------
def chunks(reqs):
    cur, size = [], 0
    for r in reqs:
        b = len(json.dumps(r, ensure_ascii=False).encode())
        if cur and (len(cur) >= MAX_BATCH_REQUESTS or size + b > MAX_BATCH_BYTES):
            yield cur
            cur, size = [], 0
        cur.append(r)
        size += b
    if cur:
        yield cur


TRANSIENT = {"errored", "expired", "canceled", "natija_yoq"}  # pul olinmagan / natija yo'q - qayta yuborish xavfsiz


def cmd_yubor(args):
    bpath = os.path.join(args.dir, "batch.json")
    state = read_json(bpath) if os.path.exists(bpath) else {"batches": []}
    m = load_manifest(args.dir)
    reqs = load_requests(args.dir)
    if args.only_failed:
        rpath = os.path.join(args.dir, "natija_xom.jsonl")
        if not os.path.exists(rpath) or state.get("collected_batches") != len(state["batches"]):
            raise SystemExit("natija_xom.jsonl eskirgan yoki yo'q (oxirgi batch'lar yig'ilmagan) - avval `yig`")
        status = {r["custom_id"]: r["status"] for r in read_jsonl(rpath)}
        retry = lambda cid: (status.get(cid, "natija_yoq") in TRANSIENT  # noqa: E731
                             or (args.include_model_failures and status.get(cid) != "ok"))
        reqs = [r for r in reqs if retry(r["custom_id"])]
        if args.max_tokens:
            for r in reqs:
                r["params"]["max_tokens"] = args.max_tokens
        skipped = sum(1 for s in status.values() if s not in TRANSIENT and s != "ok") if not args.include_model_failures else 0
        print(f"qayta yuboriladi: {len(reqs)} so'rov" + (f"; model xatolari (max_tokens/refusal/...) {skipped} ta "
                                                           "o'tkazildi - kerak bo'lsa --include-model-failures" if skipped else ""))
    elif state["batches"] and not args.force:
        raise SystemExit(f"batch.json da allaqachon {len(state['batches'])} batch bor; qolganlarni yuborish uchun "
                         "avval `yig`, keyin --only-failed (--force hammasini qayta yuboradi va qayta to'lanadi)")
    if not reqs:
        print("yuboriladigan so'rov yo'q")
        return
    # batches.create avtomatik qayta urinmaydi: idempotentlik kaliti yo'q, tarmoq uzilsa server batch'ni yaratgan
    # bo'lishi mumkin - qayta urinish kuzatilmaydigan (va to'lanadigan) ikkinchi batch yaratardi
    client = make_client().with_options(max_retries=0)
    for ch in chunks(reqs):
        try:
            b = client.messages.batches.create(requests=ch)
        except Exception:
            print(f"XATO: batch yaratishda ({len(ch)} so'rov). Qayta yuborishdan oldin Console'da yoki `holat` bilan "
                  "yaratilmagan-ligini tekshiring; batch.json da faqat muvaffaqiyatli yaratilganlar bor.", file=sys.stderr)
            raise
        state["batches"].append({"id": b.id, "n": len(ch), "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                 "only_failed": bool(args.only_failed), "prompt_sha": m["prompt_sha"],
                                 "model": m["model"], "effort": m["effort"],
                                 "max_tokens": ch[0]["params"]["max_tokens"]})
        write_json(bpath, state)
        print(f"  batch {b.id}: {len(ch)} so'rov, holat {b.processing_status}")


def cmd_holat(args):
    state = read_json(os.path.join(args.dir, "batch.json"))
    client = make_client()
    ended = 0
    for b in state["batches"]:
        x = client.messages.batches.retrieve(b["id"])
        rc = x.request_counts
        ended += x.processing_status == "ended"
        print(f"  {b['id']}: {x.processing_status} | processing {rc.processing}, succeeded {rc.succeeded}, "
              f"errored {rc.errored}, canceled {rc.canceled}, expired {rc.expired}")
    print(f"tugagan: {ended}/{len(state['batches'])}")


def score_stats(scores):
    v = [s for s in scores if s is not None]
    n = len(v)
    return {"n": len(scores), "n_scored": n, "dist": {str(k): v.count(k) for k in (0, 1, 2)},
            "share_2": v.count(2) / n if n else None, "share_ge1": sum(s >= 1 for s in v) / n if n else None,
            "share_0": v.count(0) / n if n else None}


def retest_report(items, scores):
    """Oldingi tur juftliklarini qayta baholash: shu izohlovchining oldingi bahosi (r1_score) va yakuniy qrels
    (r1_final) bilan aynan mos kelish ulushi; siljish = o'rtacha (yangi - oldingi)."""
    if not items:
        return None
    def cmp(field):
        pairs = [(s, it[field]) for it, s in zip(items, scores) if s is not None and it.get(field) is not None]
        if not pairs:
            return None
        return {"n": len(pairs), "exact": sum(a == b for a, b in pairs) / len(pairs),
                "within_1": sum(abs(a - b) <= 1 for a, b in pairs) / len(pairs),
                "mean_shift": sum(a - b for a, b in pairs) / len(pairs)}
    by_final = {}
    for it, s in zip(items, scores):
        by_final.setdefault(str(it["r1_final"]), []).append(s)
    return {**score_stats(scores), "vs_own_previous": cmp("r1_score"), "vs_final_qrels": cmp("r1_final"),
            "by_final_grade": {g: score_stats(v) for g, v in sorted(by_final.items())}}


def collect(results, manifest):
    """results: [{custom_id, type, message|error}] (keyingi batch avvalgisini almashtiradi - qayta yuborish).
    Qaytaradi: (natija_xom qatorlari, izoh fayli, nazorat hisoboti)."""
    raw, all_usage, attempts = {}, [], Counter()
    for r in results:
        row = {"custom_id": r["custom_id"], "type": r["type"], "scores": None, "status": r["type"],
               "stop_reason": None, "usage": {}}
        if r["type"] == "succeeded":
            msg = r["message"]
            keys = manifest["requests"].get(r["custom_id"], {}).get("keys", ["score"])
            row["scores"], row["status"] = parse_scores(msg, keys)
            row["stop_reason"] = msg.stop_reason
            row["usage"] = usage_dict(msg.usage)
            row["model"] = msg.model
            all_usage.append(row["usage"])  # narx: HAR bir to'langan urinish (natija tanlovidan qat'i nazar)
        elif r.get("error") is not None:
            row["error"] = str(r["error"])[:300]
        attempts[r["custom_id"]] += 1
        prev = raw.get(r["custom_id"])
        # birinchi muvaffaqiyatli baho saqlanadi (keyingi --force natijasi uni almashtirmaydi); muvaffaqiyatsiz
        # oldingi urinish keyingisi bilan almashtiriladi
        if prev is None or prev["status"] != "ok":
            raw[r["custom_id"]] = row
    for cid, row in raw.items():
        row["attempts"] = attempts[cid]
    def item_score(it):
        row = raw.get(it["custom_id"])
        return row["scores"][it["key"]] if row and row["scores"] else None

    labels, pos_scores = [], []
    for p in manifest["pairs"]:
        row = raw.get(p["custom_id"])
        s = item_score(p)
        note = "" if s is not None else f"llm:{row['status'] if row else 'natija_yoq'}"
        labels.append({"pair_id": p["pair_id"], "qid": p["qid"], "doc_id": p["doc_id"], "score": s, "note": note})
        if p["is_source"]:
            pos_scores.append(s)
    neg_scores = [item_score(c) for c in manifest["neg_controls"]]
    rt = manifest.get("retest_controls", [])
    rt_scores = [item_score(c) for c in rt]
    izoh = {"annotator": manifest["annotator"], "n": len(labels), "labels": labels,
            "llm": {k: manifest.get(k) for k in ("model", "mode", "effort", "max_tokens", "prompt_version", "prompt_sha")}}
    cost, tot = cost_usd(manifest["model"], all_usage, batch=True)
    all_scores = [l["score"] for l in labels]
    report = {"annotator": manifest["annotator"], "model": manifest["model"], "mode": manifest.get("mode"),
              "status_requests": dict(Counter(r["status"] for r in raw.values())),
              "missing_requests": len(manifest["requests"]) - len(raw),
              "resubmitted_ids": sum(1 for a in attempts.values() if a > 1),
              "pairs": score_stats(all_scores),
              "positive_control_source_docs": {**score_stats(pos_scores), "expected": "2 (kamida 1)"},
              "negative_control_random_docs": {**score_stats(neg_scores), "expected": "0"},
              "retest_previous_round": retest_report(rt, rt_scores),
              "usage_total": tot, "cost_usd_batch": round(cost, 2), "prices_date": PRICES_DATE}
    return list(raw.values()), izoh, report


def cmd_yig(args):
    manifest = load_manifest(args.dir)
    state = read_json(os.path.join(args.dir, "batch.json"))
    client = make_client()
    results = []
    for b in state["batches"]:
        if b.get("prompt_sha", manifest["prompt_sha"]) != manifest["prompt_sha"] or b.get("model", manifest["model"]) != manifest["model"]:
            raise SystemExit(f"batch {b['id']} boshqa yo'riqnoma/model bilan yuborilgan - manifest bilan mos emas")
        x = client.messages.batches.retrieve(b["id"])
        if x.processing_status != "ended":
            raise SystemExit(f"batch {b['id']} hali tugamagan ({x.processing_status})")
        for r in client.messages.batches.results(b["id"]):
            res = r.result
            results.append({"custom_id": r.custom_id, "type": res.type,
                            "message": getattr(res, "message", None), "error": getattr(res, "error", None)})
    raw, izoh, report = collect(results, manifest)
    write_jsonl(os.path.join(args.dir, "natija_xom.jsonl"), raw)
    write_json(os.path.join(args.dir, f"izoh_{manifest['annotator']}.json"), izoh)
    write_json(os.path.join(args.dir, "nazorat.json"), report)
    state["collected_batches"] = len(state["batches"])
    write_json(os.path.join(args.dir, "batch.json"), state)
    print(json.dumps(report, ensure_ascii=False, indent=1))
    print(f"-> {args.dir}/izoh_{manifest['annotator']}.json, nazorat.json, natija_xom.jsonl")


# ---------------------------------------------------------------------------
# solishtir (API'siz): ikki papka sinov natijalari hujjat darajasida
# ---------------------------------------------------------------------------
def sinov_doc_scores(d):
    """{(qid, doc_id, tur): baho} - sinov.jsonl va manifest'dan (tur: p = pool, n = nazorat)."""
    m = load_manifest(d)
    rows = {r["custom_id"]: r for r in read_jsonl(os.path.join(d, "sinov.jsonl"))}
    out = {}
    for kind, items in (("p", m["pairs"]), ("n", m["neg_controls"])):
        for it in items:
            r = rows.get(it["custom_id"])
            if r and r.get("scores"):
                out[(it["qid"], it["doc_id"], kind)] = r["scores"][it["key"]]
    return out


def cmd_solishtir(args):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from uzrag_annotatsiya import cohen_kappa
    a, b = sinov_doc_scores(args.a), sinov_doc_scores(args.b)
    common = sorted(set(a) & set(b))
    if not common:
        raise SystemExit("umumiy baholangan hujjat yo'q (bir xil --seed va --n bilan sinov qiling)")
    x, y = [a[k] for k in common], [b[k] for k in common]
    nk = lambda v: None if v != v else round(v, 4)  # noqa: E731  NaN -> None
    res = {"a": args.a, "b": args.b, "n_common": len(common), "n_only_a": len(set(a) - set(b)),
           "n_only_b": len(set(b) - set(a)),
           "exact_agreement": round(sum(i == j for i, j in zip(x, y)) / len(x), 4),
           "kappa_3_linear": nk(cohen_kappa(x, y, [0, 1, 2], "linear")),
           "kappa_binary_ge1": nk(cohen_kappa([int(i >= 1) for i in x], [int(j >= 1) for j in y], [0, 1])),
           "dist_a": dict(Counter(str(i) for i in x)), "dist_b": dict(Counter(str(j) for j in y)),
           "confusion_a_rows_b_cols": [[sum(1 for i, j in zip(x, y) if i == r and j == c) for c in (0, 1, 2)]
                                       for r in (0, 1, 2)]}
    if args.out:
        write_json(args.out, res)
    print(json.dumps(res, ensure_ascii=False, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tayyorla")
    t.add_argument("--pool", default="data/uzrag/pool.jsonl")
    t.add_argument("--data", default="data/uzrag/uzrag_v1_lat.json")
    t.add_argument("--annotator", required=True)
    t.add_argument("--model", required=True, choices=sorted(PRICES))
    t.add_argument("--effort", default="low", choices=["low", "medium", "high", "xhigh", "max"])
    t.add_argument("--mode", default="guruh", choices=sorted(MODES))
    t.add_argument("--max-tokens", type=int, default=None,
                   help="fikrlash tokenlari ham shu chegaraga kiradi (standart: guruh 16000, juftlik 8000)")
    t.add_argument("--neg", type=int, default=300, help="salbiy nazorat juftliklari soni")
    t.add_argument("--exclude-qrels", default=None,
                   help="oldingi tur qrels.json: undagi baholangan hujjatlar salbiy nazoratga tushmaydi")
    t.add_argument("--retest-pool", default=None, help="oldingi tur pool.jsonl (qayta baholash nazorati uchun)")
    t.add_argument("--retest-labels", default=None, help="shu izohlovchining oldingi tur izoh fayli (ixtiyoriy)")
    t.add_argument("--retest-n", type=int, default=0, help="har darajadan (0/1/2) qayta baholanadigan juftliklar")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--dir", required=True)
    t.add_argument("--force", action="store_true", help="batch.json bo'lsa ham qayta yaratish")
    for name in ("tokenlar", "sinov", "yubor", "holat", "yig"):
        s = sub.add_parser(name)
        s.add_argument("--dir", required=True)
        if name == "tokenlar":
            s.add_argument("--sample", type=int, default=200)
            s.add_argument("--seed", type=int, default=0)
        if name == "sinov":
            s.add_argument("--n", type=int, default=20)
            s.add_argument("--seed", type=int, default=0)
        if name == "yubor":
            s.add_argument("--force", action="store_true")
            s.add_argument("--only-failed", action="store_true",
                           help="faqat natijasi yo'q / errored / expired / canceled (pul olinmagan) so'rovlar")
            s.add_argument("--include-model-failures", action="store_true",
                           help="--only-failed bilan: max_tokens / refusal / bad_json ham (qayta to'lanadi)")
            s.add_argument("--max-tokens", type=int, default=None, help="--only-failed bilan: yangi max_tokens")
    c = sub.add_parser("solishtir")
    c.add_argument("--a", required=True)
    c.add_argument("--b", required=True)
    c.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    {"tayyorla": cmd_tayyorla, "tokenlar": cmd_tokenlar, "sinov": cmd_sinov, "yubor": cmd_yubor,
     "holat": cmd_holat, "yig": cmd_yig, "solishtir": cmd_solishtir}[args.cmd](args)


if __name__ == "__main__":
    main()
