#!/usr/bin/env python3
"""
lex.uz dan asosiy qonun hujjatlarini (kodekslar, qonunlar) LOTIN va KIRILL nusxalarida yig'ib, moddalarga bo'lish.

Nima uchun lex.uz: rasmiy qonun matnlari mualliflik huquqi obyekti emas ("Mualliflik huquqi va turdosh huquqlar
to'g'risida"gi Qonun: davlat organlarining rasmiy hujjatlari muhofaza qilinmaydi), har bir hujjat ikki yozuvda
(kirill: /docs/ID, lotin: /docs/-ID) va elementlar ID orqali aynan moslashadi -> haqiqiy (transliteratsiya
emas) kirillcha matn bilan sinash mumkin.

Odob: lex.uz da robots.txt yo'q (404); baribir so'rovlar orasida --delay soniya (standart 3), xom HTML
data/raw_lex/ ga keshlanadi (qayta ishga tushirishda tarmoqqa chiqilmaydi).

Chiqish: data/uzrag/lex_moddalar.jsonl - har qatorda bitta modda:
  {"id": "lex<doc>_<elem>", "doc": <doc_id>, "doc_title_lat", "doc_title_cyr", "chapter_lat", "chapter_cyr",
   "title_lat", "title_cyr", "text_lat", "text_cyr", "url_lat", "url_cyr", "n_words"}
va yonida data/uzrag/lex_moddalar.meta.json - qaysi hujjatlar kirdi / qaysilari olinmadi (sarlavhalari bilan).
Biror hujjat olinmasa yoki yozuvi tekshiruvdan o'tmasa skript nolga teng bo'lmagan kod bilan tugaydi.

Modda matni: ACT_TEXT + BY_DEFAULT (jadvallar, masalan soliq stavkalari; katakchalar " | " bilan) + FOOTNOTE
(izohlar). Ustki indeksli raqamlar saqlanadi: 121<sup>1</sup> -> "121¹" (eski versiyada "1211" bo'lib ketardi).

    python uzrag_lex.py                 # standart hujjatlar ro'yxati
    python uzrag_lex.py --docs 6257288  # faqat bitta hujjat
"""
import argparse
import html
import json
import os
import re
import subprocess
import sys
import time
from html.parser import HTMLParser

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "data", "raw_lex")
OUT_DIR = os.path.join(HERE, "data", "uzrag")
UA = "uz-eval-research/0.1 (academic retrieval benchmark; contact via project page)"

# Asosiy hujjatlar (lex.uz ID; sarlavha yuklangandan keyin tekshiriladi va chop etiladi).
# Muhim: ID O'ZBEKCHA nashrniki bo'lishi kerak (kirill /docs/ID, lotin /docs/-ID). Ruscha nashr ID sida
# lotin sahifa (/docs/-ID) 404 qaytaradi - avvalgi 180550, 97661, 149947, 106134, 2876352 shunday edi.
DOCS = {
    6445145: "Konstitutsiya (2023)",
    6257288: "Mehnat kodeksi",
    4674902: "Soliq kodeksi",
    111189: "Fuqarolik kodeksi (1-qism)",
    180552: "Fuqarolik kodeksi (2-qism)",
    104720: "Oila kodeksi",
    111453: "Jinoyat kodeksi",
    97664: "Ma'muriy javobgarlik to'g'risidagi kodeks",
    152653: "Yer kodeksi",
    106136: "Uy-joy kodeksi",
    2876354: "Bojxona kodeksi",
    5013007: "Ta'lim to'g'risida",
}

# Modda matniga kiradigan elementlar: BY_DEFAULT - jadvallar (masalan soliq stavkalari) va bo'sh ajratgichlar,
# FOOTNOTE - jadval/modda izohlari ("* ..."). Ular ilgari tashlab yuborilardi (stavkasiz "...quyidagi
# miqdorlarda belgilanadi:" bilan tugaydigan moddalar).
KEEP = {"ACT_TITLE", "TEXT_HEADER_DEFAULT", "CLAUSE_DEFAULT", "ACT_TEXT", "BY_DEFAULT", "FOOTNOTE"}
BODY = ("ACT_TEXT", "BY_DEFAULT", "FOOTNOTE")
SKIP_CLASSES = {"lx_elem2", "lx_elem3", "INDEXES_ON_REF", "lx_no_select", "COMMENT", "COMMENT_DEFAULT",
                "PUBLICATION_ORIGIN"}  # PUBLICATION_ORIGIN: hujjat oxiridagi rasmiy nashr/o'zgartirishlar ro'yxati
VOID = ("br", "img", "input", "meta", "link", "hr", "wbr")
SUP = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")  # <sup>1</sup> -> ¹ (121¹-modda, 1211-modda emas)


def fetch(doc_id, script, delay):
    """script: 'cyr' (/docs/ID) yoki 'lat' (/docs/-ID). Xom HTML keshlanadi."""
    os.makedirs(RAW, exist_ok=True)
    path = os.path.join(RAW, f"{doc_id}_{script}.html")
    if os.path.exists(path) and os.path.getsize(path) > 10000:
        return open(path, encoding="utf-8").read()
    url = f"https://lex.uz/docs/{doc_id if script == 'cyr' else -doc_id}"
    # lex.uz oraliq (intermediate) sertifikatni yubormaydi -> Python'ning OpenSSL'i zanjirni tekshira olmaydi
    # (CERTIFICATE_VERIFY_FAILED). macOS curl tizim kalitlar zanjiri orqali to'liq tekshiradi, shuning uchun
    # yuklash curl bilan (tekshiruv O'CHIRILMAYDI).
    for attempt in range(4):
        r = subprocess.run(["curl", "-sSfL", "--max-time", "180", "-A", UA, url], capture_output=True)
        if r.returncode == 0 and len(r.stdout) > 10000:
            s = r.stdout.decode("utf-8", "replace")
            break
        print(f"  qayta urinish (curl {r.returncode}: {r.stderr.decode(errors='replace')[:200]})")
        time.sleep(delay * (2 ** attempt))
    else:
        raise RuntimeError(f"{url} olinmadi")
    with open(path, "w", encoding="utf-8") as f:
        f.write(s)
    time.sleep(delay)
    return s


class LexParser(HTMLParser):
    """lex.uz hujjat sahifasi -> [(kind, elem_id, text)]. Matn <div name=ID id=ID> ichida; UI tugmalari
    (lx_elem2/3), indeks havolalari, tahririy izohlar va nashr manbalari ro'yxati o'tkazib yuboriladi.
    Matn faqat BEVOSITA ota-elementi KEEP turidagi lx_elem bo'lgan div dan olinadi (avval oxirgi ko'rilgan
    lx_elem turi "yopishib qolardi" va lx_elem bo'lmagan PUBLICATION_ORIGIN bloki ACT_TEXT sifatida oxirgi
    moddaga qo'shilib ketardi). Jadval katakchalari " | " bilan, qatorlari yangi qator bilan ajratiladi."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack = []        # har bir ochiq teg: (tag, kind, skip)
        self.cap = None        # [elem_id, matn bo'laklari, stack chuqurligi, kind]
        self.out = []

    def _in_cell(self):
        return any(t in ("td", "th") for t, _, _ in self.stack[self.cap[2]:])

    def handle_starttag(self, tag, attrs):
        if tag in VOID:
            if tag == "br" and self.cap is not None:
                self.cap[1].append(" " if self._in_cell() else "\n")
            return
        a = dict(attrs)
        cls = (a.get("class") or "").split()
        skip = bool(SKIP_CLASSES & set(cls)) or tag in ("script", "style")
        kind = cls[0] if cls and "lx_elem" in cls else None
        self.stack.append((tag, kind, skip))
        nm, i = a.get("name"), a.get("id")
        if (tag == "div" and nm and nm == i and re.fullmatch(r"-?\d+", nm) and self.cap is None
                and len(self.stack) >= 2 and self.stack[-2][1] in KEEP
                and not any(s for _, _, s in self.stack[:-1])):
            self.cap = [int(nm), [], len(self.stack), self.stack[-2][1]]

    def handle_endtag(self, tag):
        if tag in VOID:
            return
        for k in range(len(self.stack) - 1, -1, -1):
            if self.stack[k][0] == tag:
                depth = k + 1
                del self.stack[k:]
                if self.cap is not None and depth <= self.cap[2]:
                    t = clean_text("".join(self.cap[1]))
                    if t:
                        self.out.append((self.cap[3], self.cap[0], t))
                    self.cap = None
                if self.cap is not None:
                    if tag in ("td", "th"):
                        self.cap[1].append(" | ")
                    elif tag == "tr":
                        self.cap[1].append("\n")
                    elif tag in ("p", "div", "li"):
                        self.cap[1].append(" " if self._in_cell() else "\n")
                break

    def handle_data(self, d):
        if self.cap is None:
            return
        open_tags = self.stack[self.cap[2]:]
        if any(s for _, _, s in open_tags):
            return
        if any(t == "sup" for t, _, _ in open_tags):
            d = d.translate(SUP)
        if any(t in ("table", "tbody", "thead", "tr", "td", "th") for t, _, _ in open_tags):
            d = re.sub(r"\s+", " ", d)  # HTML manbasidagi teglar orasidagi \n jadvalda qator ajratmaydi
        self.cap[1].append(d)


def clean_text(t):
    """Bo'shliqlarni normallashtirish; jadvaldagi bo'sh katakchalar va qator chetidagi " | " olib tashlanadi."""
    t = html.unescape(t)
    t = re.sub("[\u200b\u200e\u200f]", "", t)          # ko'rinmas belgilar (jadvallarda LRM uchraydi)
    t = re.sub("[ \t\u00a0]+", " ", t)
    t = re.sub(r"\s*\n\s*", "\n", t)
    t = re.sub(r"\|(?: *\|)+", "|", t)
    t = re.sub(r"(?m)^[ |]+|[ |]+$", "", t)
    return re.sub(r"\n+", "\n", t).strip()


def parse(s):
    p = LexParser()
    p.feed(s)
    return p.out


def header_level(text):
    """Sarlavha darajasi (kichik = yuqori): 0 QISM, 1 BOʻLIM, 2 kichik boʻlim, 3 BOB, 4 §, 5 boshqa.
    Faqat sarlavhaning boshidagi 3 so'z qaraladi ("6-§. ... qisman ..." yoki "N-bob. ... boʻlimlari" QISM/BOʻLIM
    emas); \\b - Unicode chegarasi, shuning uchun "қисман" "қисм" ga mos kelmaydi."""
    head = " ".join(text.lower().split()[:3])
    if re.search(r"\bkichik bo[ʻ'‘’]?lim\b|\bкичик бўлим\b", head):
        return 2
    if re.search(r"\bbo[ʻ'‘’]?lim\b|\bбўлим\b", head):
        return 1
    if re.search(r"\bqism\b|\bқисм\b", head):
        return 0
    if re.search(r"\bbob\b|\bбоб\b", head):
        return 3
    if "§" in head:
        return 4
    return 5


def articles(elems):
    """Elementlar -> moddalar: CLAUSE_DEFAULT ("N-modda. Sarlavha") + keyingi ACT_TEXT/BY_DEFAULT/FOOTNOTE lar.
    Qaytaradi: {abs(clause_id): {"title", "text", "chapter", "doc_title"}}.
    chapter: ierarxiya steki ("IV BOʻLIM / 15-bob / 1-§"): yangi sarlavha o'zidan quyi va teng darajalarni almashtiradi."""
    out, cur, chapter, doc_title = {}, None, [], None
    for kind, eid, text in elems:
        if kind == "ACT_TITLE":
            doc_title = doc_title or text
        elif kind == "TEXT_HEADER_DEFAULT":
            cur = None
            lvl = header_level(text)
            chapter = [(l, t) for l, t in chapter if l < lvl] + [(lvl, " ".join(text.split()))]
        elif kind == "CLAUSE_DEFAULT":
            cur = abs(eid)
            out[cur] = {"title": text, "paras": [], "chapter": " / ".join(t for _, t in chapter),
                        "doc_title": doc_title}
        elif kind in BODY and cur is not None:
            out[cur]["paras"].append(text)
    for a in out.values():
        a["text"] = "\n".join(a.pop("paras"))
    return out


def check_script(arts, script):
    """Nusxa haqiqatan kutilgan yozuvdami (ruscha nashr ID si adashib kiritilganini erta ushlash uchun):
    kirill nusxada o'zbekcha harflar (ў қ ғ ҳ) bo'lishi, lotin nusxada kirill harflari deyarli bo'lmasligi kerak."""
    if not arts:
        raise ValueError(f"{script}: birorta ham modda (CLAUSE_DEFAULT) topilmadi")
    txt = " ".join(a["title"] + " " + a["text"] for a in arts.values())
    letters = [c for c in txt if c.isalpha()]
    cyr = sum(1 for c in letters if "\u0400" <= c <= "\u04ff") / max(1, len(letters))
    uz = sum(1 for c in letters if c in "ўқғҳЎҚҒҲ") / max(1, len(letters))
    if script == "lat" and cyr > 0.05:
        raise ValueError(f"lotin nusxada kirill harflari {cyr:.0%} - lotin nashr emas")
    if script == "cyr" and (cyr < 0.8 or uz < 0.01):
        raise ValueError(f"kirill nusxa o'zbekcha emas (kirill {cyr:.0%}, ў/қ/ғ/ҳ {uz:.2%}) - ruscha nashr ID si?")
    return {"cyr_share": round(cyr, 3), "uz_cyr_letters_share": round(uz, 4)}


def page_title(doc, script):
    """Keshdagi sahifaning <title> i (sana bilan; ACT_TITLE bir xil bo'lgan hujjatlarni ajratadi, masalan
    Fuqarolik kodeksining 1- va 2-qismi)."""
    path = os.path.join(RAW, f"{doc}_{script}.html")
    if not os.path.exists(path):
        return None
    m = re.search(r"<title>(.*?)</title>", open(path, encoding="utf-8").read(200000), re.S)
    return " ".join(html.unescape(m.group(1)).split()) if m else None


def cached_at(doc, script):
    path = os.path.join(RAW, f"{doc}_{script}.html")
    if not os.path.exists(path):
        return None
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(os.path.getmtime(path)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", nargs="*", type=int, default=list(DOCS))
    ap.add_argument("--delay", type=float, default=3.0, help="so'rovlar orasidagi kutish (soniya)")
    ap.add_argument("--min-words", type=int, default=12, help="bundan qisqa (masalan 'Chiqarib tashlangan') moddalar tashlanadi")
    ap.add_argument("--out", default=os.path.join(OUT_DIR, "lex_moddalar.jsonl"))
    args = ap.parse_args(argv)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    meta_path = os.path.splitext(args.out)[0] + ".meta.json"
    n_total, included, failed = 0, [], []
    with open(args.out, "w", encoding="utf-8") as fo:
        for doc in args.docs:
            try:
                lat = articles(parse(fetch(doc, "lat", args.delay)))
                cyr = articles(parse(fetch(doc, "cyr", args.delay)))
                chk = {"lat": check_script(lat, "lat"), "cyr": check_script(cyr, "cyr")}
            except Exception as e:
                print(f"[{doc}] XATO: {e}", flush=True)
                failed.append({"doc": doc, "name": DOCS.get(doc), "error": str(e),
                               "url_lat": f"https://lex.uz/docs/-{doc}", "url_cyr": f"https://lex.uz/docs/{doc}"})
                continue
            common = [k for k in lat if k in cyr]
            kept = 0
            title_lat = next((a["doc_title"] for a in lat.values() if a["doc_title"]), None)
            title_cyr = next((a["doc_title"] for a in cyr.values() if a["doc_title"]), None)
            for k in common:
                a, b = lat[k], cyr[k]
                nw = len([w for w in a["text"].split() if w != "|"])  # jadval ajratgichlari so'z emas
                if nw < args.min_words:
                    continue
                rec = {"id": f"lex{doc}_{k}", "doc": doc, "doc_title_lat": title_lat, "doc_title_cyr": title_cyr,
                       "chapter_lat": a["chapter"], "chapter_cyr": b["chapter"],
                       "title_lat": a["title"], "title_cyr": b["title"], "text_lat": a["text"], "text_cyr": b["text"],
                       "url_lat": f"https://lex.uz/docs/-{doc}#-{k}", "url_cyr": f"https://lex.uz/docs/{doc}#{k}",
                       "n_words": nw}
                fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
                kept += 1
            n_total += kept
            included.append({"doc": doc, "name": DOCS.get(doc), "title_lat": title_lat, "title_cyr": title_cyr,
                             "url_lat": f"https://lex.uz/docs/-{doc}", "url_cyr": f"https://lex.uz/docs/{doc}",
                             "articles_lat": len(lat), "articles_cyr": len(cyr), "articles_common": len(common),
                             "kept": kept, "page_title_lat": page_title(doc, "lat"),
                             "page_title_cyr": page_title(doc, "cyr"), "script_check": chk,
                             "html_cached_at": {"lat": cached_at(doc, "lat"), "cyr": cached_at(doc, "cyr")}})
            print(f"[{doc}] {DOCS.get(doc, '?')}: lex.uz sarlavhasi = {title_lat!r}; moddalar lat {len(lat)}, "
                  f"cyr {len(cyr)}, umumiy {len(common)}, saqlandi {kept}", flush=True)
    meta = {"source": "lex.uz", "out": os.path.basename(args.out), "min_words": args.min_words,
            "n_records": n_total, "n_docs": len(included), "docs": included, "failed": failed}
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(f"Jami {n_total} modda, {len(included)} hujjat -> {args.out} (meta: {meta_path})")
    if failed:
        print(f"XATO: {len(failed)} ta hujjat kirmadi: " + ", ".join(f"{x['doc']} ({x['name']})" for x in failed),
              file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
