#!/usr/bin/env python3
"""
uz.wikipedia.org dan tasodifiy (lekin yetarlicha uzun) maqolalarni olib, paragraf bo'laklariga ajratish.
Litsenziya: CC BY-SA 4.0 (manba URL va sarlavha har bir yozuvda saqlanadi).

MediaWiki API (TextExtracts, explaintext): odobli foydalanish - aniq User-Agent, so'rovlar orasida --delay soniya,
maxlag=5. Ko'p uz.wikipedia maqolalari bot yaratgan qisqa "qishloq/aholi punkti" maqolalari, shuning uchun
--min-chars dan qisqa maqolalar tashlanadi.

    python uzrag_wiki.py --n-articles 300 --out data/uzrag/wiki_bolaklar.jsonl
    # tavsiya: API o'rniga HF'dagi qat'iy nusxa (API tez-tez HTTP 429 qaytaradi)
    python uzrag_wiki.py --parquet data/raw_wiki/uzwiki_20231101.parquet --n-articles 300 --out data/uzrag/wiki_bolaklar.jsonl

Chiqish qatori: {"id": "wiki<pageid>_<k>", "doc": "wiki<pageid>", "title_lat", "section", "text_lat", "url", "n_words"}
(title_cyr/text_cyr yo'q: uz.wikipedia faqat lotin yozuvida.)
--parquet rejimida bo'laklar sifat filtridan o'tadi (ro'yxatsimon, kirillcha, jadval/axlat belgili, bibliografik
bo'laklar va bitta maqola ichidagi deyarli takrorlar tashlanadi); rad etish sabablari soni <out>.meta.json da.
"""
import argparse
import json
from collections import Counter
import os
import re
import time
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
API = "https://uz.wikipedia.org/w/api.php"
UA = "uz-eval-research/0.1 (academic retrieval benchmark; Python urllib)"


def api(params, delay):
    params = {**params, "format": "json", "formatversion": "2", "maxlag": "5"}
    url = API + "?" + urllib.parse.urlencode(params)
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                d = json.loads(r.read().decode("utf-8"))
            if "error" in d and d["error"].get("code") == "maxlag":
                time.sleep(5 * (attempt + 1))
                continue
            time.sleep(delay)
            return d
        except Exception as e:
            print(f"  qayta urinish ({e})")
            time.sleep(delay * (2 ** attempt))
    raise RuntimeError("API javob bermadi")


def chunks(text, min_words, max_words):
    """Bo'limlar (== Sarlavha ==) va paragraflar bo'yicha; qisqa paragraflar qo'shni bilan birlashtiriladi."""
    section, buf, out = "", [], []

    def flush():
        if buf:
            t = "\n".join(buf).strip()
            if len(t.split()) >= min_words:
                out.append((section, t))
        buf.clear()

    for line in text.split("\n"):
        line = line.strip()
        m = re.fullmatch(r"(=+)\s*(.*?)\s*\1", line)
        if m:
            flush()
            section = m.group(2)
            if section.lower() in ("manbalar", "havolalar", "adabiyotlar", "izohlar", "yana qarang", "tashqi havolalar"):
                section = "__skip__"
            continue
        if not line or section == "__skip__":
            continue
        buf.append(line)
        if sum(len(x.split()) for x in buf) >= max_words:
            flush()
    flush()
    return out


SKIP_HEADINGS = {"manbalar", "havolalar", "adabiyotlar", "izohlar", "yana qarang", "tashqi havolalar", "manba",
                 "adabiyot", "foydalanilgan adabiyotlar"}


BIB = re.compile(r"\b(ISBN|OCLC|ISSN|doi)\b")
PUA = re.compile("[\ue000-\uf8ff]")  # Word'dan ko'chirilgan belgilar (masalan \uf02d ro'yxat nuqtasi)


def nonlatin_share(t):
    """Harflar orasida lotin bo'lmaganlarining ulushi (kirillcha/arabcha bo'laklarni ushlash uchun)."""
    letters = [c for c in t if c.isalpha()]
    return sum(1 for c in letters if not ("a" <= c.lower() <= "z" or c in "ʻʼ'")) / max(1, len(letters))


def chunk_problem(t, min_words):
    """Bo'lak sifat filtri: None (yaroqli) yoki rad etish sababi."""
    lines = t.split("\n")
    if len(t.split()) < min_words:
        return "short"
    if sum(1 for x in lines if len(x.split()) < 8) / len(lines) >= 0.5:
        return "listy"
    if nonlatin_share(t) > 0.2:
        return "nonlatin"
    if "\t" in t or PUA.search(t):
        return "table_or_junk"
    if len(BIB.findall(t)) >= 2:
        return "bibliography"
    return None


def shingles(t, n=5):
    w = re.findall(r"\w+", t.lower())
    return {tuple(w[i:i + n]) for i in range(max(1, len(w) - n + 1))}


def dedup_near(parts, thr=0.7, stats=None):
    """Bitta maqola ichidagi deyarli bir xil bo'laklarni olib tashlash: 5 so'zli shingle Jaccard >= thr bo'lsa
    keyingisi tashlanadi (aks holda relevant=[manba] bitta bo'lsa, ikkinchisi topilganda "xato" hisoblanardi)."""
    kept, sh = [], []
    for sec, t in parts:
        s = shingles(t)
        if any(len(s & o) / max(1, len(s | o)) >= thr for o in sh):
            if stats is not None:
                stats["near_duplicate"] += 1
            continue
        kept.append((sec, t))
        sh.append(s)
    return kept


def chunks_plain(text, min_words, max_words, stats=None):
    """wikimedia/wikipedia (HF) matni: bo'lim sarlavhasi alohida qisqa qator (oxirida tinish belgisi yo'q).
    Paragraflar birlashtiriladi; "Manbalar/Havolalar" kabi bo'limdan keyingi qism tashlanadi; ro'yxat qatorlari
    (sanalar, havolalar) ko'p bo'lgan, lotin bo'lmagan (kirillcha), jadval/axlat belgili va bibliografik bo'laklar
    tashlanadi; jadval qatorlari (tab bilan) sarlavha hisoblanmaydi va matnga kirmaydi; bitta maqola ichidagi
    deyarli takroriy bo'laklar olib tashlanadi. stats (Counter) berilsa, rad etish sabablari sanaladi."""
    out, buf, section = [], [], ""

    def flush():
        if buf:
            t = "\n".join(buf).strip()
            why = chunk_problem(t, min_words)
            if why is None:
                out.append((section, t))
            elif stats is not None:
                stats[why] += 1
        buf.clear()

    for line in text.split("\n"):
        line = line.strip()
        if not line or line.startswith("Yana qarang:"):
            continue
        if "\t" in line:  # jadval qatori/sarlavhasi: bo'lim sarlavhasi ham, nasr ham emas
            continue
        if len(line.split()) <= 5 and not re.search(r"[.!?:;,)»“”\"]$", line):
            flush()
            if line.lower() in SKIP_HEADINGS:
                break
            section = line
            continue
        buf.append(line)
        if sum(len(x.split()) for x in buf) >= max_words:
            flush()
    flush()
    return dedup_near(out, stats=stats)


def from_parquet(args):
    """HF wikimedia/wikipedia 20231101.uz parquet faylidan qat'iy seed bilan tasodifiy maqolalar."""
    import random
    import pyarrow.parquet as pq
    t = pq.read_table(args.parquet, columns=["id", "url", "title", "text"])
    n = t.num_rows
    lengths = [len(x) for x in t.column("text").to_pylist()]
    cand = [i for i in range(n) if lengths[i] >= args.min_chars]
    rnd = random.Random(args.seed)
    rnd.shuffle(cand)
    n_art = n_chunks = n_empty = 0
    stats = Counter()
    with open(args.out, "w", encoding="utf-8") as fo:
        for i in cand:
            if n_art >= args.n_articles:
                break
            r = t.slice(i, 1).to_pylist()[0]
            parts = chunks_plain(r["text"], args.min_words, args.max_words, stats=stats)
            if not parts:
                n_empty += 1
                continue
            for k, (sec, txt) in enumerate(parts):
                fo.write(json.dumps({"id": f"wiki{r['id']}_{k}", "doc": f"wiki{r['id']}",
                                     "title_lat": r["title"] + (f" — {sec}" if sec else ""), "section": sec,
                                     "text_lat": txt, "url": r["url"], "n_words": len(txt.split()),
                                     "license": "CC BY-SA 4.0", "source": "wikimedia/wikipedia 20231101.uz"},
                                    ensure_ascii=False) + "\n")
            n_art += 1
            n_chunks += len(parts)
    print(f"{n} maqola, {len(cand)} tasi >= {args.min_chars} belgi; tanlandi {n_art} maqola, {n_chunks} bo'lak -> {args.out}")
    print(f"  rad etilgan bo'laklar (tanlangan maqolalar + yaroqli bo'lagi chiqmay o'tkazib yuborilgan {n_empty} ta "
          f"maqola bo'yicha): {dict(stats)}")
    meta = {"source": "wikimedia/wikipedia 20231101.uz", "parquet": os.path.basename(args.parquet),
            "seed": args.seed, "n_articles": n_art, "n_chunks": n_chunks, "min_chars": args.min_chars,
            "min_words": args.min_words, "max_words": args.max_words, "articles_without_chunks_skipped": n_empty,
            "rejected_chunks": dict(stats)}
    with open(os.path.splitext(args.out)[0] + ".meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", help="HF wikimedia/wikipedia parquet (API o'rniga; versiyasi qat'iy - takrorlanuvchan)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-articles", type=int, default=300)
    ap.add_argument("--min-chars", type=int, default=3000)
    ap.add_argument("--min-words", type=int, default=40)
    ap.add_argument("--max-words", type=int, default=250)
    ap.add_argument("--delay", type=float, default=1.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    if args.parquet:
        return from_parquet(args)
    seen, n_art, n_chunks, n_req = set(), 0, 0, 0
    with open(args.out, "w", encoding="utf-8") as fo:
        while n_art < args.n_articles and n_req < 400:
            n_req += 1
            # 1) tasodifiy maqolalar va ularning uzunligi
            d = api({"action": "query", "generator": "random", "grnnamespace": "0", "grnlimit": "50",
                     "prop": "info"}, args.delay)
            cand = [p for p in d.get("query", {}).get("pages", [])
                    if p.get("length", 0) >= args.min_chars and p["pageid"] not in seen]
            for p in cand:
                seen.add(p["pageid"])
            # 2) uzunlarining to'liq matni (TextExtracts: to'liq matnda bir so'rovda 1 ta sahifa)
            for p in cand:
                if n_art >= args.n_articles:
                    break
                e = api({"action": "query", "pageids": str(p["pageid"]), "prop": "extracts", "explaintext": "1",
                         "exsectionformat": "wiki", "redirects": "1"}, args.delay)
                pages = e.get("query", {}).get("pages", [])
                if not pages or not pages[0].get("extract"):
                    continue
                pg = pages[0]
                parts = chunks(pg["extract"], args.min_words, args.max_words)
                if not parts:
                    continue
                url = "https://uz.wikipedia.org/wiki/" + urllib.parse.quote(pg["title"].replace(" ", "_"))
                for k, (sec, t) in enumerate(parts):
                    fo.write(json.dumps({"id": f"wiki{pg['pageid']}_{k}", "doc": f"wiki{pg['pageid']}",
                                         "title_lat": pg["title"] + (f" — {sec}" if sec else ""), "section": sec,
                                         "text_lat": t, "url": url, "n_words": len(t.split()),
                                         "license": "CC BY-SA 4.0"}, ensure_ascii=False) + "\n")
                n_art += 1
                n_chunks += len(parts)
            print(f"  so'rov {n_req}: maqolalar {n_art}/{args.n_articles}, bo'laklar {n_chunks}", flush=True)
    print(f"-> {args.out}: {n_art} maqola, {n_chunks} bo'lak")


if __name__ == "__main__":
    main()
