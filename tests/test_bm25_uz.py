"""bm25_uz.py uchun testlar (faqat standart unittest; pytest bilan ham ishlaydi).

Ishga tushirish (loyiha papkasidan):
    .venv/bin/python -m unittest discover -s tests -v
    # yoki: .venv/bin/python tests/test_bm25_uz.py
"""
import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bm25_uz import (  # noqa: E402
    BM25Index, bm25_rank, evaluate_scores, metrics_for_ranking, normalize_text, stem_token, tokenize,
)


class TestNormalizatsiya(unittest.TestCase):
    def test_apostrof_turlari_birlashadi(self):
        variants = ["O‘zbekiston", "Oʻzbekiston", "O`zbekiston", "O’zbekiston", "O'zbekiston", "Oʼzbekiston"]
        for v in variants:
            self.assertEqual(tokenize(v), ["o'zbekiston"], v)

    def test_kichik_harf_va_nfc(self):
        # й ikki kod nuqtasi ko'rinishida (и + U+0306) ham bir xil chiqishi kerak
        self.assertEqual(normalize_text("Ҳайит"), normalize_text("Ҳайит"))
        self.assertEqual(tokenize("SALOM Dunyo"), ["salom", "dunyo"])

    def test_kirill_lotin(self):
        pairs = {
            "Ўзбекистон": "o'zbekiston", "ғалаба": "g'alaba", "қишлоқ": "qishloq", "ҳаёт": "hayot",
            "хабар": "xabar", "шаҳар": "shahar", "чой": "choy", "ёзув": "yozuv", "юлдуз": "yulduz",
            "яхши": "yaxshi", "цирк": "tsirk", "маъно": "ma'no", "мен": "men", "дарё": "daryo",
        }
        for cyr, lat in pairs.items():
            self.assertEqual(tokenize(cyr), [lat], cyr)

    def test_kirill_e_konteksti(self):
        self.assertEqual(tokenize("Ер"), ["yer"])            # so'z boshida -> ye
        self.assertEqual(tokenize("поезд"), ["poyezd"])      # unlidan keyin -> ye
        self.assertEqual(tokenize("объект"), ["obyekt"])     # ъ + е -> ye, ъ tushadi
        self.assertEqual(tokenize("кема"), ["kema"])         # undoshdan keyin -> e
        self.assertEqual(tokenize("премьера"), ["premyera"])  # ь tushadi, е -> ye
        self.assertEqual(tokenize("Еrkin"), ["erkin"])       # lotin so'zdagi kirill omoglif

    def test_kirill_va_lotin_matn_bir_xil(self):
        self.assertEqual(tokenize("Тошкент шаҳридаги катта қишлоқлар"),
                         tokenize("Toshkent shahridagi katta qishloqlar"))

    def test_eski_lotin_harflari(self):
        self.assertEqual(tokenize("şahar çoy toğ"), ["shahar", "choy", "tog'"])


class TestTokenizatsiya(unittest.TestCase):
    def test_asosiy(self):
        self.assertEqual(tokenize("Salom, dunyo! 2024-yil 'test' (misol)."),
                         ["salom", "dunyo", "2024", "yil", "test", "misol"])

    def test_apostrof_so_z_ichida_va_oxirida(self):
        self.assertEqual(tokenize("ma'no san'at o'g'il"), ["ma'no", "san'at", "o'g'il"])
        self.assertEqual(tokenize("tog' bog'"), ["tog'", "bog'"])  # g' oxirida saqlanadi
        self.assertEqual(tokenize("'kitob'"), ["kitob"])           # tirnoqlar tashlanadi

    def test_pastki_chiziq_ajratadi(self):
        self.assertEqual(tokenize("o'zbek_tili"), ["o'zbek", "tili"])

    def test_stem_faqat_bayroq_bilan(self):
        self.assertEqual(tokenize("kitoblarimizdan"), ["kitoblarimizdan"])
        self.assertEqual(tokenize("kitoblarimizdan", stem=True), ["kitob"])


class TestStemmer(unittest.TestCase):
    def check(self, cases):
        for word, expected in cases.items():
            self.assertEqual(stem_token(tokenize(word)[0]), expected, word)

    def test_qoshimchalar_zanjiri(self):
        self.check({
            "kitoblarimizdan": "kitob", "kitoblari": "kitob", "kitobning": "kitob",
            "kitobini": "kitob", "kitoblarini": "kitob", "kitobimiz": "kitob",
            "kitobingiz": "kitob", "masalasining": "masala", "bolalari": "bola",
            "Toshkentdagi": "toshkent", "Toshkentgacha": "toshkent", "sherlar": "sher",
            "yo'llarda": "yo'l", "mushuklardir": "mushuk",
        })

    def test_fonologik_shartlar(self):
        self.check({
            "qishloqqa": "qishloq",      # -qa faqat q dan keyin
            "tokka": "tok",              # -ka faqat k dan keyin
            "Amerika": "amerika",        # o'zak k bilan tugamaydi -> -ka olinmaydi
            "boshqa": "boshqa",          # o'zak q bilan tugamaydi -> -qa olinmaydi
            "respublikasi": "respublika",
            "onamiz": "ona", "onangiz": "ona",  # -miz/-ngiz unlidan keyin
            "beshta": "besh",            # -ta jarangsiz undoshdan keyin
            "karta": "karta",            # r jarangli -> -ta olinmaydi
        })

    def test_yasovchilar(self):
        self.check({
            "do'stlik": "do'st", "mustaqilligi": "mustaqil", "mustaqilligimiz": "mustaqil",
            "ishchilar": "ish", "birinchi": "bir", "uchinchi": "uch",
        })

    def test_konservativlik(self):
        self.check({
            "uylar": "uylar",      # o'zak 3 harfdan qisqa bo'lib qolardi
            "o'nda": "o'nda",      # apostrof harf hisoblanmaydi: o'n = 2 harf
            "katta": "katta",      # himoyalangan o'zak
            "kishilar": "kishi",   # himoyalangan o'zakdan qisqarmaydi
            "dollari": "dollar",
            "bilimlar": "bilim",
            "2020": "2020",        # raqamlar o'zgarmaydi
            "salom": "salom",
        })

    def test_uch_martadan_ortiq_kesilmaydi(self):
        # kitob+lar+imiz+dagi+lar: 3 qadamdan keyin to'xtaydi
        s = stem_token("kitoblarimizdagilar")
        self.assertEqual(s, "kitoblar")


class TestBM25(unittest.TestCase):
    CORPUS = [
        {"id": "d1", "text": "Kitobning narxi juda qimmat."},
        {"id": "d2", "text": "Toshkent shahrida yangi metro bekati ochildi."},
        {"id": "d3", "text": "Qishloqlarda bug'doy hosili yaxshi bo'ldi, qishloq xo'jaligi o'smoqda."},
        {"id": "d4", "text": "Metro metro metro."},
    ]

    def test_shakl_va_tur(self):
        q = [{"text": "metro"}, {"text": "kitob"}]
        s = bm25_rank(q, self.CORPUS)
        self.assertEqual(s.shape, (2, 4))
        self.assertEqual(s.dtype, np.float32)

    def test_oyinchoq_tartib(self):
        q = [{"id": "q1", "text": "Toshkentda yangi metro bekati qachon ochildi?", "relevant": ["d2"]},
             {"id": "q2", "text": "Kitobning narxi qancha?", "relevant": ["d1"]},
             {"id": "q3", "text": "qishloq xo'jaligi hosili", "relevant": ["d3"]}]
        s = bm25_rank(q, self.CORPUS)
        self.assertEqual([int(np.argmax(r)) for r in s], [1, 0, 2])
        avg, _, _ = evaluate_scores(s, q, self.CORPUS)
        self.assertEqual(avg["R@1"], 1.0)

    def test_stem_shaklni_moslaydi(self):
        q = [{"text": "kitoblar"}]
        self.assertEqual(float(bm25_rank(q, self.CORPUS)[0, 0]), 0.0)
        self.assertGreater(float(bm25_rank(q, self.CORPUS, stem=True)[0, 0]), 0.0)

    def test_kirill_savol_lotin_hujjat(self):
        q = [{"text": "Тошкент шаҳрида метро"}]
        s = bm25_rank(q, self.CORPUS)
        self.assertEqual(int(np.argmax(s[0])), 1)

    def test_moslik_yoq_nol(self):
        s = bm25_rank([{"text": "olma anor uzum"}], self.CORPUS)
        self.assertTrue(np.all(s == 0))

    def test_formula_bilan_solishtirish(self):
        """Indeks natijasi to'g'ridan-to'g'ri yozilgan Okapi BM25 formulasiga teng bo'lishi kerak."""
        docs = [["a", "b", "a"], ["b", "c"], ["a", "c", "c", "d", "e"]]
        k1, b = 1.2, 0.75
        idx = BM25Index(docs, k1=k1, b=b)
        query = ["a", "c", "c", "z"]
        n, avgdl = len(docs), sum(map(len, docs)) / len(docs)
        expected = []
        for d in docs:
            tot = 0.0
            for t in query:
                df = sum(1 for x in docs if t in x)
                if df == 0:
                    continue
                idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
                tf = d.count(t)
                tot += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(d) / avgdl))
            expected.append(tot)
        np.testing.assert_allclose(idx.get_scores(query), expected, rtol=1e-12)

    def test_kam_uchraydigan_term_ogirroq(self):
        idx = BM25Index([["x", "y"], ["x", "z"], ["x", "w"]])
        self.assertGreater(idx.idf["y"], idx.idf["x"])
        self.assertGreater(idx.idf["x"], 0.0)

    def test_uzunlik_normalizatsiyasi(self):
        docs = [["a", "b"], ["a"] + ["c"] * 20]
        s1 = BM25Index(docs, b=1.0).get_scores(["a"])
        s0 = BM25Index(docs, b=0.0).get_scores(["a"])
        self.assertGreater(s1[0], s1[1])          # b=1: uzun hujjat jazolanadi
        self.assertAlmostEqual(s0[0], s0[1])      # b=0: uzunlik ta'sir qilmaydi


class TestMetrikalar(unittest.TestCase):
    def test_metrikalar(self):
        m = metrics_for_ranking(["a", "b", "c"], ["b"])
        self.assertEqual(m["R@1"], 0.0)
        self.assertEqual(m["R@5"], 1.0)
        self.assertAlmostEqual(m["MRR@10"], 0.5)
        self.assertAlmostEqual(m["nDCG@10"], 1 / math.log2(3))

    def test_topilmasa_nol(self):
        m = metrics_for_ranking([str(i) for i in range(20)], ["15"])
        self.assertEqual((m["R@10"], m["nDCG@10"], m["MRR@10"]), (0.0, 0.0, 0.0))


# ---------------------------------------------------------------------------
# Ko'rib chiquvchi (reviewer) qo'shgan adversarial testlar
# ---------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TestReviewNormalizatsiya(unittest.TestCase):
    def test_korinmas_belgilar_sozni_bolmaydi(self):
        # yumshoq defis, ZWNJ, ZWJ, word joiner, BOM so'z ichida -> olib tashlanadi
        for ch in "­‌‍⁠﻿":
            self.assertEqual(tokenize(f"kitob{ch}lar"), ["kitoblar"], repr(ch))
        # ZWSP esa ajratuvchi bo'lib qoladi
        self.assertEqual(tokenize("Speed​and"), ["speed", "and"])

    def test_qoshimcha_apostrof_va_diakritiklar(self):
        for v in ["Oʽzbek", "O＇zbek", "Ŏzbek", "ŏzbek", "Ŏzbek"]:
            self.assertEqual(tokenize(v), ["o'zbek"], v)
        self.assertEqual(tokenize("toǧ"), ["tog'"])

    def test_nfd_kirill(self):
        import unicodedata
        for w in ["Ўзбекистон", "йўл", "Ҳайит", "дарё"]:
            self.assertEqual(tokenize(unicodedata.normalize("NFD", w)), tokenize(w), w)

    def test_rasmiy_matn_kirill_lotin(self):
        pairs = [
            ("Ўзбекистон Республикаси Конституцияси", "O'zbekiston Respublikasi Konstitutsiyasi"),
            ("Вазирлар Маҳкамасининг қарори", "Vazirlar Mahkamasining qarori"),
            ("Эълон қилинган", "E'lon qilingan"), ("мўъжиза", "mo'jiza"), ("съезд", "syezd"),
            ("июнь", "iyun"), ("павильон", "pavilyon"), ("пьеса", "pyesa"), ("ЕВРОПА", "Yevropa"),
            ("поэзия", "poeziya"), ("ҚОРАҚАЛПОҒИСТОН", "QORAQALPOG'ISTON"), ("шеър", "she'r"),
            ("иқтисодиёт", "iqtisodiyot"), ("оила", "oila"), ("келди", "keldi"),
        ]
        for cyr, lat in pairs:
            self.assertEqual(tokenize(cyr), tokenize(lat), cyr)

    def test_lotin_matndagi_kirill_omogliflar(self):
        self.assertEqual(tokenize("Тоshkеnt mеn"), ["toshkent", "men"])


class TestReviewTirnoqlar(unittest.TestCase):
    def test_yopuvchi_tirnoq_o_g_dan_keyin(self):
        self.assertEqual(tokenize("‘metro’ bekati"), ["metro", "bekati"])
        self.assertEqual(tokenize("'Toshkent metro' bekati"), ["toshkent", "metro", "bekati"])
        self.assertEqual(tokenize("«‘Daryo’» nashri"), ["daryo", "nashri"])

    def test_haqiqiy_o_g_saqlanadi(self):
        self.assertEqual(tokenize("u tog' ko'rdi"), ["u", "tog'", "ko'rdi"])
        self.assertEqual(tokenize("obro' va ro'baro'"), ["obro'", "va", "ro'baro'"])
        self.assertEqual(tokenize("katta 'tog'' bor"), ["katta", "tog'", "bor"])  # ikki apostrof
        self.assertEqual(tokenize("o' harfi"), ["o'", "harfi"])

    def test_tirnoq_gap_oxirida_yopiladi(self):
        # yopilgan tirnoq keyingi gapdagi tog' ga ta'sir qilmasligi kerak
        self.assertEqual(tokenize("U 'salom' dedi. Keyin tog' ko'rindi"),
                         ["u", "salom", "dedi", "keyin", "tog'", "ko'rindi"])
        self.assertEqual(tokenize("U 'katta. Keyin tog' ko'rindi")[-2], "tog'")


class TestReviewStemmer(unittest.TestCase):
    def test_notogri_birlashishlar_yoq(self):
        st = lambda w: stem_token(tokenize(w)[0])  # noqa: E731
        self.assertNotEqual(st("bitimlar"), st("bitta"))
        self.assertNotEqual(st("tangalar"), st("tan"))
        self.assertNotEqual(st("qo'shnilari"), st("qo'shing"))
        self.assertNotEqual(st("polisi"), st("pol"))
        self.assertEqual(st("polisga"), st("polisi"))
        self.assertEqual(st("moddalari"), "modda")
        self.assertEqual(st("haligacha"), "hali")

    def test_idempotent_va_bosh_token(self):
        for w in ["kitoblarimizdan", "masalasining", "mustaqilligi", "o'yinchilarga", "a", "o'", "123"]:
            s = stem_token(w)
            self.assertTrue(len(s) > 0)
            self.assertTrue(w.startswith(s), w)  # stemmer faqat oxiridan kesadi

    def test_belebele_lugati_minimal_uzunlik(self):
        path = os.path.join(ROOT, "data", "belebele_uzn.json")
        if not os.path.exists(path):
            self.skipTest("data/belebele_uzn.json yo'q")
        import json
        from bm25_uz import MIN_STEM_LEN
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        vocab = {t for x in d["corpus"] for t in tokenize(x["text"])}
        for w in vocab:
            s = stem_token(w)
            self.assertTrue(w.startswith(s), w)
            if s != w:
                self.assertGreaterEqual(len(s) - s.count("'"), MIN_STEM_LEN, w)
                self.assertFalse(s.endswith("'") and s[-2:] not in ("o'", "g'"), w)


class TestReviewBM25(unittest.TestCase):
    def test_parametr_tekshiruvi(self):
        for k1, b in [(-0.1, 0.75), (1.2, -0.1), (1.2, 1.01), (float("nan"), 0.75)]:
            with self.assertRaises(ValueError):
                BM25Index([["a"]], k1=k1, b=b)

    def test_bosh_kirishlar(self):
        self.assertEqual(bm25_rank([{"text": "a"}], []).shape, (1, 0))
        self.assertEqual(bm25_rank([], [{"text": "a"}]).shape, (0, 1))
        s = bm25_rank([{"text": ""}, {"text": "!!!"}], [{"text": "..."}, {"text": "salom"}])
        self.assertTrue(np.all(s == 0))
        np.testing.assert_array_equal(BM25Index([[], []]).get_scores(["a"]), [0.0, 0.0])

    def test_savoldagi_takror_chiziqli(self):
        idx = BM25Index([["a", "b"], ["b", "c"]])
        np.testing.assert_allclose(idx.get_scores(["a", "a"]), 2 * idx.get_scores(["a"]))

    def test_hujjatlar_tartibiga_ekvivariant_va_deterministik(self):
        docs = [{"text": t} for t in ["olma anor", "anor uzum uzum", "olma", "behi anor olma olma"]]
        q = [{"text": "olma anor"}, {"text": "uzum"}]
        s1 = bm25_rank(q, docs, stem=True)
        perm = [2, 0, 3, 1]
        s2 = bm25_rank(q, [docs[i] for i in perm], stem=True)
        np.testing.assert_array_equal(s1[:, perm], s2)
        np.testing.assert_array_equal(s1, bm25_rank(q, docs, stem=True))

    def test_haqiqiy_matnda_brute_force(self):
        path = os.path.join(ROOT, "data", "belebele_uzn.json")
        if not os.path.exists(path):
            self.skipTest("data/belebele_uzn.json yo'q")
        import json
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        docs = [tokenize(x["text"], stem=True) for x in d["corpus"][:30]]
        query = tokenize(d["queries"][0]["text"], stem=True)
        k1, b = 1.5, 0.75
        n, avgdl = len(docs), sum(map(len, docs)) / len(docs)
        exp = []
        for dt in docs:
            tot = 0.0
            for t in query:
                df = sum(1 for x in docs if t in x)
                if df:
                    tf = dt.count(t)
                    tot += math.log(1 + (n - df + 0.5) / (df + 0.5)) * tf * (k1 + 1) / (
                        tf + k1 * (1 - b + b * len(dt) / avgdl))
            exp.append(tot)
        np.testing.assert_allclose(BM25Index(docs, k1, b).get_scores(query), exp, rtol=1e-12)


class TestReviewMetrikaParitet(unittest.TestCase):
    """Lokal metrikalar compare_uz_retrieval.py dagilar bilan aynan bir xil natija berishi kerak."""

    def setUp(self):
        try:
            import compare_uz_retrieval as cur
        except Exception as e:  # pragma: no cover
            self.skipTest(f"compare_uz_retrieval import qilinmadi: {e}")
        self.cur = cur

    def test_metrics_for_ranking_paritet(self):
        rng = np.random.default_rng(0)
        ids = [f"d{i}" for i in range(25)]
        for _ in range(200):
            ranked = list(rng.permutation(ids))
            rel = list(rng.choice(ids, size=int(rng.integers(1, 13)), replace=False))
            self.assertEqual(metrics_for_ranking(ranked, rel), self.cur.metrics_for_ranking(ranked, rel))

    def test_evaluate_va_per_query_paritet(self):
        from bm25_uz import per_query_details
        rng = np.random.default_rng(1)
        corpus = [{"id": f"d{i}"} for i in range(40)]
        queries = [{"id": f"q{i}", "relevant": [f"d{int(j)}" for j in rng.choice(40, 2, replace=False)]}
                   for i in range(15)]
        scores = rng.integers(0, 4, size=(15, 40)).astype(np.float32)  # ataylab ko'p teng ball
        a1, p1, r1 = evaluate_scores(scores, queries, corpus)
        a2, p2, r2 = self.cur.evaluate_scores(scores, queries, corpus)
        self.assertEqual((a1, p1, r1), (a2, p2, r2))
        self.assertEqual(per_query_details(queries, p1, r1), self.cur.per_query_details(queries, p2, r2))

    def test_metrika_qiymatlari_qolda(self):
        # 2 ta relevant, 2- va 4- o'rinda
        m = metrics_for_ranking(["x", "a", "y", "b"] + [f"z{i}" for i in range(10)], ["a", "b"])
        self.assertEqual((m["R@1"], m["R@5"]), (0.0, 1.0))
        idcg = 1 + 1 / math.log2(3)
        self.assertAlmostEqual(m["nDCG@10"], (1 / math.log2(3) + 1 / math.log2(5)) / idcg)
        self.assertAlmostEqual(m["MRR@10"], 0.5)
        # 11- o'rindagi relevant MRR@10 ga kirmaydi
        m = metrics_for_ranking([f"z{i}" for i in range(10)] + ["a"], ["a"])
        self.assertEqual(m["MRR@10"], 0.0)
        self.assertEqual(m["R@10"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
