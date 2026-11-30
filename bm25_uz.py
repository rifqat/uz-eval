#!/usr/bin/env python3
"""
O'zbekcha Okapi BM25 (faqat numpy, tashqi kutubxonasiz) — leksik baseline.

Tarkibi:
  1. Normalizatsiya: NFC, kichik harf, apostrof turlarini (ʻ ʼ ‘ ’ ` ´ ′ ‛) bitta "'" ga
     keltirish, 1993-yilgi lotin harflari (ş ç ğ ö) ni joriy yozuvga o'tkazish, o'zbek
     kirill yozuvini lotinga transliteratsiya qilish (rasmiy qoidalarga mos ichki jadval).
  2. Tokenizatsiya: harf/raqam ketma-ketliklari, so'z ichidagi apostrof saqlanadi
     (ma'no, o'zbek, tog'); so'z boshidagi va (o'/g' dan boshqa) oxiridagi apostrof tashlanadi;
     ' bilan ochilgan tirnoq ichida o/g dan keyingi yopuvchi tirnoq ham tashlanadi ('metro').
     Yumshoq defis, ZWNJ/ZWJ, BOM kabi ko'rinmas belgilar olib tashlanadi.
  3. Ixtiyoriy yengil o'zbekcha suffiks stemmeri (qoidaga asoslangan, ochko'z "eng uzun
     suffiks" usuli, ko'pi bilan 3 marta takrorlanadi, o'zak kamida 3 harf).
  4. Okapi BM25 (Lucene uslubidagi musbat IDF).

Ommaviy API (compare_uz_retrieval.tfidf_rank bilan bir xil uslubda):
    bm25_rank(queries, corpus, k1=1.5, b=0.75, stem=False) -> np.ndarray [n_savol, n_hujjat]
    queries / corpus: loyiha formatidagi lug'atlar ro'yxati (q["text"], d["text"]).

Qo'shimcha: normalize_text(), tokenize(), stem_token(), BM25Index (bitta savol uchun ball).

CLI:
    python bm25_uz.py --data data/belebele_uzn.json            # stemmersiz
    python bm25_uz.py --data data/belebele_uzn.json --stem     # stemmer bilan
    python bm25_uz.py --data uz_eval_sample.json --both        # ikkalasi yonma-yon
    python bm25_uz.py --data ... --out natija.json             # compare_uz_retrieval formatida JSON

Metrikalar compare_uz_retrieval.py dagi bilan aynan bir xil ta'rifda: R@k, nDCG@10
(ikkilik relevantlik), MRR@10; saralash ham o'sha kabi np.argsort(-ball) bilan.
"""
import argparse
import json
import math
import re
import time
import unicodedata
from collections import Counter
from functools import lru_cache

import numpy as np

# ---------------------------------------------------------------------------
# 1. Normalizatsiya
# ---------------------------------------------------------------------------
# Apostrofning barcha uchraydigan ko'rinishlari -> oddiy "'" (U+0027).
#   ʻ U+02BB (o'/g' uchun rasmiy belgi), ʼ U+02BC (tutuq belgisi), ‘ U+2018, ’ U+2019,
#   ` U+0060, ´ U+00B4, ′ U+2032, ‛ U+201B, ʹ U+02B9, ʽ U+02BD, ＇ U+FF07
APOSTROPHES = "ʻʼ‘’`´′‛ʹʽ＇"
_APOS_TABLE = str.maketrans({c: "'" for c in APOSTROPHES})

# So'z ichida uchraydigan ko'rinmas belgilar (veb matnlar, lex.uz): yumshoq defis, ZWNJ, ZWJ,
# word joiner, BOM. Ular so'zni ikkiga bo'lib yubormasligi uchun butunlay olib tashlanadi.
# (ZWSP U+200B esa so'zlar orasida bo'sh joy vazifasida keladi -> ajratuvchi bo'lib qoladi.)
_INVISIBLE_TABLE = str.maketrans({c: None for c in "­‌‍⁠﻿"})

# 1993-1995 yillardagi lotin alifbosi harflari (ba'zi eski matnlarda uchraydi) va o'/g' ning
# boshqa uchraydigan diakritik yozilishlari (ŏ, ǧ)
OLD_LATIN = {"ş": "sh", "ç": "ch", "ğ": "g'", "ö": "o'", "ŏ": "o'", "ǧ": "g'"}
_OLD_LATIN_TABLE = str.maketrans(OLD_LATIN)

# O'zbek kirill -> lotin (rasmiy imlo qoidalariga mos). е, ъ, ь kontekstga bog'liq,
# ular quyida _translit_cyrillic() da alohida ishlanadi.
CYR2LAT = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "yo", "ж": "j",
    "з": "z", "и": "i", "й": "y", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o",
    "п": "p", "р": "r", "с": "s", "т": "t", "у": "u", "ф": "f", "х": "x", "ц": "ts",
    "ч": "ch", "ш": "sh", "щ": "sh", "ъ": "'", "ы": "i", "ь": "", "э": "e", "ю": "yu",
    "я": "ya", "ў": "o'", "қ": "q", "ғ": "g'", "ҳ": "h",
}
CYR_VOWELS = set("аеёиоуўэюяы")
_HAS_CYR = re.compile(r"[Ѐ-ӿ]")


def _is_latin_letter(ch):
    return ch == "'" or "a" <= ch <= "z"


def _translit_cyrillic(t):
    """Kichik harfli matndagi o'zbek kirill harflarini lotinga o'giradi.

    Kontekst qoidalari (1995-yilgi imlo qoidalari bo'yicha):
      е -> ye : so'z boshida, unlidan keyin va ъ/ь dan keyin (ер -> yer, поезд -> poyezd,
               объект -> obyekt); boshqa joyda -> e (мен -> men).
               Istisno: so'z boshidagi е dan keyin lotin harfi kelsa (aralash yozuvdagi
               "omoglif" xato, masalan lotin so'zdagi kirill е) -> e.
      ъ  -> '  : (маъно -> ma'no); lekin е/ё/ю/я oldidan tushib qoladi (объект -> obyekt).
      ь  -> '' : tushib qoladi; faqat о oldidan y (бульон -> bulyon).
    """
    if not _HAS_CYR.search(t):
        return t
    out = []
    n = len(t)
    for i, c in enumerate(t):
        lat = CYR2LAT.get(c)
        if lat is None:
            out.append(c)
            continue
        # Chegara uchun bo'sh joy (bo'sh satr "x in 'ab'" tekshiruvida doim True beradi)
        prev = t[i - 1] if i > 0 else " "
        nxt = t[i + 1] if i + 1 < n else " "
        if c == "е":
            word_start = not prev.isalpha()
            if (word_start and not _is_latin_letter(nxt)) or prev in CYR_VOWELS or prev in ("ъ", "ь"):
                out.append("ye")
            else:
                out.append("e")
        elif c == "ъ":
            out.append("" if nxt in ("е", "ё", "ю", "я") else "'")
        elif c == "ь":
            out.append("y" if nxt == "о" else "")
        else:
            out.append(lat)
    return "".join(out)


def normalize_text(text):
    """Matnni yagona ko'rinishga keltiradi: NFC, kichik harf, apostroflar, eski lotin,
    kirill -> lotin. Natija: lotin yozuvidagi kichik harfli satr."""
    t = unicodedata.normalize("NFC", text).lower()
    t = t.replace("̇", "")  # "İ".lower() qoldiradigan qo'shiluvchi nuqta
    t = t.translate(_INVISIBLE_TABLE).translate(_APOS_TABLE).translate(_OLD_LATIN_TABLE)
    return _translit_cyrillic(t)


# ---------------------------------------------------------------------------
# 2. Tokenizatsiya
# ---------------------------------------------------------------------------
# Harf/raqam bo'laklari, ular orasidagi apostrof(lar) bilan; oxirida bitta apostrof bo'lishi mumkin.
_TOKEN_RE = re.compile(r"[^\W_]+(?:'+[^\W_]+)*'?")


def _clean_token(tok):
    """Oxiridagi apostrofni faqat o'/g' bo'lsa qoldiradi (tog', bog'), aks holda u tirnoq
    hisoblanib tashlanadi. Ketma-ket apostroflar bittaga qisqaradi."""
    if tok.endswith("'"):
        if not (len(tok) >= 2 and tok[-2] in "og"):
            tok = tok[:-1]
    if "''" in tok:
        tok = re.sub(r"'{2,}", "'", tok)
    return tok


# Ochiq turgan bitta tirnoqni "yopadigan" chegara: gap oxiri yoki boshqa tirnoq turlari.
_QUOTE_RESET_RE = re.compile(r"[.!?\n\"«»“”„]")


def _tokens_with_quotes(t):
    """Normalizatsiya qilingan matndan tokenlar. Bitta tirnoq (') bilan o'ralgan iboralarda
    yopuvchi tirnoq o/g bilan tugaydigan so'zga yopishib qolsa ('metro' -> metro', 'tog' ->
    tog'), u o'/g' harfining bir qismi deb hisoblanmaydi: so'z boshida ochuvchi tirnoq bo'lib,
    hali yopilmagan bo'lsa (tirnoqlar juft deb faraz qilinadi), oxirgi apostrof tirnoq deb
    tashlanadi. 'tog'' (ikkita apostrof) -> tog' saqlanadi."""
    toks = []
    quote_open = False
    prev_end = 0
    for m in _TOKEN_RE.finditer(t):
        s, e = m.start(), m.end()
        if quote_open and _QUOTE_RESET_RE.search(t, prev_end, s):
            quote_open = False
        # So'z oldidagi apostrof, undan oldin harf/raqam bo'lmasa -> ochuvchi tirnoq
        if s > 0 and t[s - 1] == "'" and (s == 1 or not t[s - 2].isalnum()):
            quote_open = True
        tok = m.group(0)
        if tok.endswith("'"):
            if e < len(t) and t[e] == "'":
                quote_open = False          # keyingi apostrof tirnoqni yopadi
            elif tok[-2] in "og" and quote_open:
                tok = tok[:-1]              # o'/g' emas, yopuvchi tirnoq
                quote_open = False
            elif tok[-2] not in "og":
                quote_open = False          # _clean_token tirnoqni tashlaydi
        toks.append(_clean_token(tok))
        prev_end = e
    return toks


def tokenize(text, stem=False):
    """Matn -> tokenlar ro'yxati (normalizatsiyadan keyin). stem=True bo'lsa har bir token
    stem_token() dan o'tkaziladi."""
    toks = [t for t in _tokens_with_quotes(normalize_text(text)) if t]
    if stem:
        toks = [stem_token(t) for t in toks]
    return toks


# ---------------------------------------------------------------------------
# 3. Yengil o'zbekcha stemmer (konservativ)
# ---------------------------------------------------------------------------
# Usul: ochko'z "eng uzun suffiks" — har qadamda token oxiriga mos keladigan va shartlardan
# o'tadigan ENG UZUN suffiks olib tashlanadi; bu ko'pi bilan MAX_STRIP_ITERS marta takrorlanadi
# (kitob+lar+imiz+dan -> 3 qadam). Har bir qadamdan keyin o'zak kamida MIN_STEM_LEN harf
# (apostrofsiz hisoblanadi: yo'l = 3 harf) bo'lishi shart. Faqat ot (substantiv) qo'shimchalari
# olinadi; fe'l shakllari (-moq, -di, -gan, -yapti, ...) ATAYLAB olinmaydi.
#
# Shartlar (o'zbek morfofonologiyasiga ko'ra; noto'g'ri kesishlarni kamaytiradi):
#   "C"  — o'zak undosh bilan tugashi kerak  (-i, -im, -ing, -imiz, -ingiz: kitob-i, kitob-imiz)
#   "V"  — o'zak unli bilan tugashi kerak    (-si, -miz, -ngiz: masala-si, ona-miz, ona-ngiz)
#   "K"  — o'zak k bilan tugashi kerak       (-ka: tok-ka); shuning uchun Amerika, texnika butun qoladi
#   "Q"  — o'zak q bilan tugashi kerak       (-qa: qishloq-qa); boshqa, orqa butun qoladi
#   "VL" — o'zak jarangsiz undosh (p t k q s f h x; sh/ch) bilan tugashi kerak
#          (-ta, -tan: so'zlashuvdagi -da/-dan ning jarangsizlashgan shakli, sanoq -ta: besh-ta)
#   None — shartsiz
# Unlilar: a e i o u va o'. "g'" va tutuq belgisi (ma'-) undosh hisoblanadi.
#
# -lik + egalik (unli bilan boshlanuvchi) da k -> g almashinadi: mustaqillik -> mustaqilligi,
# shuning uchun "lig" + egalik birikmalari alohida suffiks sifatida qo'shilgan.
# Boshqa o'zaklardagi k/q -> g/g' almashinuvi (yurak -> yuragi) ATAYLAB tiklanmaydi.
_POSS_CONS = ["i", "im", "ing", "imiz", "ingiz"]
SUFFIXES = [
    # ko'plik
    ("lar", None), ("lari", None),
    # egalik
    ("i", "C"), ("im", "C"), ("ing", "C"), ("imiz", "C"), ("ingiz", "C"),
    ("si", "V"), ("miz", "V"), ("ngiz", "V"),
    # kelishiklar
    ("ning", None), ("ni", None), ("ga", None), ("ka", "K"), ("qa", "Q"),
    ("da", None), ("ta", "VL"), ("dan", None), ("tan", "VL"), ("gacha", None),
    # boshqa yasovchi/shakl yasovchilar
    ("dagi", None),   # -da + -gi (uydagi, Toshkentdagi)
    ("lik", None),    # do'stlik, mustaqillik
    ("chi", None),    # ishchi, o'qituvchi
    ("inchi", None),  # tartib son: birinchi -> bir, uchinchi -> uch
    ("dir", None),    # kesim/tasdiq: mushuklardir
] + [("lig" + p, None) for p in _POSS_CONS]  # ligi, ligim, liging, ligimiz, ligingiz

# Uzunlik bo'yicha kamayish tartibida (ochko'z eng uzun moslik)
SUFFIXES.sort(key=lambda s: -len(s[0]))

MIN_STEM_LEN = 3
MAX_STRIP_ITERS = 3

# Himoyalangan o'zaklar: suffiksga o'xshab tugaydigan, lekin tez-tez uchraydigan so'zlar.
# Token shu o'zaklardan biri bilan boshlansa, kesish uni o'zakdan qisqartira olmaydi
# (kishilar -> kishi, lekin "kish" emas; dollari -> dollar).
PROTECTED_STEMS = {
    "katta", "albatta", "kishi", "dollar", "pochta", "chipta", "foyda", "chakka",
    "bilim", "ta'lim", "tizim", "muhim", "iqlim", "kiyim", "o'lim", "rejim", "taqdir",
    # Ko'rib chiqishda topilgan noto'g'ri birlashishlar (Belebele + WebFAQ lug'ati):
    # bitim/bitta -> "bit", tanga/tan, modda/mod(lar), polis(i)/pol, qo'shni/qo'shin/qo'sh,
    # hali/hal, taxta/taxi; -ta/-im bilan tugaydigan boshqa tez-tez uchraydigan o'zaklar.
    "bitim", "yechim", "bosim", "xodim", "tanga", "modda", "polis", "qo'shni", "hali",
    "hafta", "paxta", "nuqta", "taxta",
}

_VOWELS = set("aeiou")
_VOICELESS = set("ptkqsfhx")  # sh, ch -> 'h' bilan tugaydi


def _letters(s):
    return len(s) - s.count("'")


def _ends_with_vowel(s):
    if not s:
        return False
    if s[-1] == "'":
        return len(s) >= 2 and s[-2] == "o"  # o' — unli; g' va tutuq — undosh
    return s[-1] in _VOWELS


def _condition_ok(stem, cond):
    if cond is None:
        return True
    if cond == "C":
        return not _ends_with_vowel(stem)
    if cond == "V":
        return _ends_with_vowel(stem)
    if cond == "K":
        return stem.endswith("k")
    if cond == "Q":
        return stem.endswith("q")
    if cond == "VL":
        return stem[-1] in _VOICELESS
    raise ValueError(cond)


@lru_cache(maxsize=200_000)
def stem_token(tok):
    """Bitta (normalizatsiya qilingan) tokenni o'zakka keltiradi. Raqamli yoki harfsiz
    tokenlar o'zgarishsiz qaytadi. Misol: kitoblarimizdan -> kitob, masalasining -> masala."""
    if not tok.replace("'", "").isalpha():
        return tok
    floor = max((len(p) for p in PROTECTED_STEMS if tok.startswith(p)), default=0)
    stem = tok
    for _ in range(MAX_STRIP_ITERS):
        for suf, cond in SUFFIXES:
            if not stem.endswith(suf):
                continue
            cand = stem[: -len(suf)]
            if (_letters(cand) < MIN_STEM_LEN or len(cand) < floor
                    or (cand.endswith("'") and cand[-2:] not in ("o'", "g'"))):
                continue
            if _condition_ok(cand, cond):
                stem = cand
                break
        else:
            break  # hech qaysi suffiks mos kelmadi
    return stem


# ---------------------------------------------------------------------------
# 4. Okapi BM25
# ---------------------------------------------------------------------------
class BM25Index:
    """Tokenlangan hujjatlar ustida Okapi BM25.

    ball(q, d) = sum_{t in q} IDF(t) * tf(t,d) * (k1 + 1) / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))
    IDF(t)     = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))      (Lucene varianti, doim > 0)
    Savoldagi takrorlangan token har safar qo'shiladi (rank_bm25 / Lucene kabi, qtf chiziqli).
    """

    def __init__(self, docs_tokens, k1=1.5, b=0.75):
        self.k1, self.b = float(k1), float(b)
        if not (self.k1 >= 0.0 and 0.0 <= self.b <= 1.0):  # NaN ham shu yerda ushlanadi
            raise ValueError(f"BM25 parametrlari noto'g'ri: k1={k1} (>= 0), b={b} ([0, 1])")
        self.n_docs = len(docs_tokens)
        dl = np.array([len(t) for t in docs_tokens], dtype=np.float64)
        avgdl = float(dl.mean()) if self.n_docs and dl.sum() > 0 else 1.0
        self.avgdl = avgdl
        norm = self.k1 * (1.0 - self.b + self.b * dl / avgdl)

        post_docs, post_tf = {}, {}
        for di, toks in enumerate(docs_tokens):
            for t, c in Counter(toks).items():
                post_docs.setdefault(t, []).append(di)
                post_tf.setdefault(t, []).append(c)

        self.idf = {}
        self.postings = {}  # term -> (hujjat indekslari, oldindan hisoblangan og'irliklar)
        for t, docs in post_docs.items():
            docs = np.asarray(docs, dtype=np.int64)
            tf = np.asarray(post_tf[t], dtype=np.float64)
            df = len(docs)
            idf = math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))
            self.idf[t] = idf
            self.postings[t] = (docs, idf * tf * (self.k1 + 1.0) / (tf + norm[docs]))

    def get_scores(self, query_tokens):
        """Bitta tokenlangan savol uchun barcha hujjatlarning BM25 ballari (float64, [N])."""
        s = np.zeros(self.n_docs, dtype=np.float64)
        for t in query_tokens:
            p = self.postings.get(t)
            if p is not None:
                s[p[0]] += p[1]  # bitta term ichida hujjat indekslari takrorlanmaydi
        return s


def bm25_rank(queries, corpus, k1=1.5, b=0.75, stem=False):
    """compare_uz_retrieval.tfidf_rank bilan bir xil uslub: [n_savol, n_hujjat] ballar
    matritsasi (float32, kattaroq = relevantroq)."""
    index = BM25Index([tokenize(d["text"], stem=stem) for d in corpus], k1=k1, b=b)
    scores = np.zeros((len(queries), len(corpus)), dtype=np.float32)
    for qi, q in enumerate(queries):
        scores[qi] = index.get_scores(tokenize(q["text"], stem=stem))
    return scores


# ---------------------------------------------------------------------------
# Metrikalar (compare_uz_retrieval.py dagi bilan aynan bir xil ta'rif)
# ---------------------------------------------------------------------------
def metrics_for_ranking(ranked_ids, relevant, ks=(1, 5, 10), grades=None):
    """grades: ixtiyoriy {doc_id: baho} - darajali nDCG@10 (chiziqli foyda), compare_uz_retrieval bilan bir xil."""
    rel = set(relevant)
    out = {}
    for k in ks:
        out[f"R@{k}"] = len(rel & set(ranked_ids[:k])) / len(rel)
    if grades is None:
        dcg = sum(1.0 / math.log2(i + 2) for i, d in enumerate(ranked_ids[:10]) if d in rel)
        idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(rel), 10)))
    else:
        dcg = sum(grades.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked_ids[:10]))
        ideal = sorted((g for g in grades.values() if g > 0), reverse=True)[:10]
        idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    out["nDCG@10"] = dcg / idcg if idcg else 0.0
    rr = 0.0
    for i, d in enumerate(ranked_ids[:10]):
        if d in rel:
            rr = 1.0 / (i + 1)
            break
    out["MRR@10"] = rr
    return out


def evaluate_scores(scores, queries, corpus, positive_only=False):
    """Ballar matritsasi -> (o'rtacha metrikalar, har bir savol metrikasi, tartiblar).
    compare_uz_retrieval.evaluate_scores bilan bir xil: barqaror saralash (teng ballarda korpus tartibi) va
    positive_only=True da ball <= 0 hujjatlar ro'yxatga kirmaydi (umumiy so'zi yo'q = topilmagan)."""
    ids = [d["id"] for d in corpus]
    per_q, rankings = [], []
    for qi, q in enumerate(queries):
        order = np.argsort(-scores[qi], kind="stable")
        if positive_only:
            order = [j for j in order if scores[qi][j] > 0]
        ranked = [ids[j] for j in order]
        rankings.append(ranked)
        per_q.append(metrics_for_ranking(ranked, q["relevant"], grades=q.get("qrels")))
    avg = {k: float(np.mean([m[k] for m in per_q])) for k in per_q[0]} if per_q else {}
    return avg, per_q, rankings


def per_query_details(queries, per_q, rankings, top_save=20):
    """compare_uz_retrieval formatida: rank (1 = birinchi relevant), top3, top20 va barcha metrikalar."""
    out = {}
    for q, m, r in zip(queries, per_q, rankings):
        pos = {d: i + 1 for i, d in enumerate(r)}
        ranks = [pos[d] for d in q["relevant"] if d in pos]
        out[q["id"]] = {"rank": min(ranks) if ranks else None, "top3": r[:3], f"top{top_save}": r[:top_save], **m}
    return out


def main():
    ap = argparse.ArgumentParser(description="O'zbekcha BM25 baseline")
    ap.add_argument("--data", default="uz_eval_sample.json")
    ap.add_argument("--stem", action="store_true", help="Yengil o'zbekcha stemmerni yoqish")
    ap.add_argument("--both", action="store_true", help="Stemmersiz va stemmerli variantlarni yonma-yon")
    ap.add_argument("--k1", type=float, default=1.5)
    ap.add_argument("--b", type=float, default=0.75)
    ap.add_argument("--split", default=None, help="Faqat shu 'split' dagi savollar (masalan test)")
    ap.add_argument("--out", default=None, help="Natijani compare_uz_retrieval formatida JSON ga yozish")
    args = ap.parse_args()

    data = json.load(open(args.data, encoding="utf-8"))
    corpus, queries = data["corpus"], data["queries"]
    if args.split:
        queries = [q for q in queries if q.get("split") == args.split]
    print(f"Hujjatlar: {len(corpus)}, savollar: {len(queries)}, k1={args.k1}, b={args.b}")
    if not queries or not corpus:
        raise SystemExit(f"Baholash uchun savol/hujjat yo'q (split={args.split!r}).")

    variants = [False, True] if args.both else [args.stem]
    cols = ["R@1", "R@5", "R@10", "nDCG@10", "MRR@10"]
    print("Model".ljust(12) + "".join(c.rjust(10) for c in cols) + "vaqt(s)".rjust(10))
    print("-" * (12 + 10 * (len(cols) + 1)))
    results = {"embedders": {}, "rerankers": {}}
    for stem in variants:
        name = "bm25_stem" if stem else "bm25"
        t0 = time.time()
        scores = bm25_rank(queries, corpus, k1=args.k1, b=args.b, stem=stem)
        elapsed = time.time() - t0
        avg, per_q, rankings = evaluate_scores(scores, queries, corpus, positive_only=True)
        print(name.ljust(12) + "".join(f"{avg[c]:10.3f}" for c in cols) + f"{elapsed:10.2f}")
        results["embedders"][name] = {
            "hf": None, "params": {"k1": args.k1, "b": args.b, "stem": stem},
            "metrics": avg, "seconds": elapsed,
            "per_query": per_query_details(queries, per_q, rankings)}

    if args.out:
        json.dump(results, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print(f"Natijalar saqlandi: {args.out}")


if __name__ == "__main__":
    main()
