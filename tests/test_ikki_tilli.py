"""ikki_tilli_indeks.py uchun testlar (CPU, kichik sun'iy to'plamlar; model yuklanmaydi).

Embedder va reranker soxta: compare_uz_retrieval.load_embedder / load_reranker monkeypatch qilinadi.
    .venv/bin/python -m unittest tests.test_ikki_tilli -v
"""
import contextlib
import copy
import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import compare_uz_retrieval as cur  # noqa: E402
import ikki_tilli_indeks as iti  # noqa: E402

DATA = os.path.join(ROOT, "data")


# ---------------------------------------------------------------------------
# Sun'iy to'plam: 5 savol (uz), 6 hujjat (ru), ularning tarjimalari
# ---------------------------------------------------------------------------
UZ_DOCS = ["olma qizil meva", "it vafodor hayvon", "quyosh issiq yulduz", "daryo uzun suv",
           "kitob bilim manbai", "tog baland chuqqi"]
RU_DOCS = ["яблоко красный фрукт", "собака верный зверь", "солнце горячая звезда", "река длинная вода",
           "книга источник знаний", "гора высокая вершина"]
UZ_Q = ["qizil meva nima", "vafodor hayvon qaysi", "issiq yulduz", "uzun suv", "baland chuqqi"]
RU_Q = ["что такое красный фрукт", "какой верный зверь", "горячая звезда", "длинная вода", "высокая вершина"]
REL = ["p0", "p1", "p2", "p3", "p5"]


def make_sets():
    """-> (base, qmt, dmt, dmt_human): nllb_tarjima.py formatidagidek ("orig" tarjima qilingan maydonda)."""
    corpus = [{"id": f"p{i}", "text": t} for i, t in enumerate(RU_DOCS)]
    queries = [{"id": f"b{i}", "text": t, "relevant": [r]} for i, (t, r) in enumerate(zip(UZ_Q, REL))]
    base = {"description": "toy", "corpus": corpus, "queries": queries}
    qmt = copy.deepcopy(base)
    for q, t in zip(qmt["queries"], RU_Q):
        q["orig"], q["text"] = q["text"], t
    qmt["translation"] = {"model": "soxta", "field": "queries"}
    dmt = copy.deepcopy(base)
    for d, t in zip(dmt["corpus"], UZ_DOCS):
        d["orig"], d["text"] = d["text"], t
    dmt["translation"] = {"model": "soxta", "field": "corpus"}
    human = copy.deepcopy(base)  # inson tarjimasi: "orig" maydoni yo'q (belebele_cross_uzn_Latn__uzn_Latn kabi)
    for d, t in zip(human["corpus"], UZ_DOCS):
        d["text"] = t
    return base, qmt, dmt, human


class FakeEncoder:
    """So'zlar xeshlari bo'yicha bag-of-words vektor (normallangan): umumiy so'z = o'xshashlik."""
    DIM = 256

    def encode(self, texts, kind):
        out = np.zeros((len(texts), self.DIM), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in t.lower().split():
                out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % self.DIM] += 1.0
            n = np.linalg.norm(out[i])
            if n:
                out[i] /= n
        return out


class FakeReranker:
    """Ball = umumiy so'zlar soni + hujjat uzunligiga bog'liq kichik qo'shimcha (tenglik bo'lmasin)."""

    def __init__(self):
        self.calls = []

    def score(self, query, docs):
        self.calls.append((query, list(docs)))
        qw = set(query.lower().split())
        return [len(qw & set(d.lower().split())) + 1e-3 * (len(d) % 7) for d in docs]


def write_json(dirname, name, obj):
    path = os.path.join(dirname, name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
    return path


def run_main(argv):
    """ikki_tilli_indeks.main() ni soxta embedder bilan ishga tushiradi -> (chiqish JSON, stdout)."""
    buf = io.StringIO()
    with mock.patch.object(cur, "load_embedder", lambda cfg, device: FakeEncoder()), \
            mock.patch.object(cur, "free_memory", lambda: None), \
            mock.patch.object(sys, "argv", ["ikki_tilli_indeks.py"] + argv), \
            contextlib.redirect_stdout(buf):
        iti.main()
    out = argv[argv.index("--out") + 1]
    with open(out, encoding="utf-8") as f:
        return json.load(f), buf.getvalue()


# ---------------------------------------------------------------------------
# check_aligned
# ---------------------------------------------------------------------------
class TestCheckAligned(unittest.TestCase):
    def setUp(self):
        self.base, self.qmt, self.dmt, self.human = make_sets()

    def test_mos_fayllar_otadi(self):
        self.assertIsNone(iti.check_aligned(self.base, self.qmt, "--qmt", "queries"))
        self.assertIsNone(iti.check_aligned(self.base, self.dmt, "--dmt", "corpus"))

    def test_orig_siz_inson_tarjimasi_eslatma_bilan_otadi(self):
        note = iti.check_aligned(self.base, self.human, "--dmt", "corpus")
        self.assertIsInstance(note, str)
        self.assertIn("orig", note)

    def test_id_tartibi_farq_qilsa_rad(self):
        bad = copy.deepcopy(self.dmt)
        bad["corpus"][0], bad["corpus"][1] = bad["corpus"][1], bad["corpus"][0]
        with self.assertRaises(SystemExit):
            iti.check_aligned(self.base, bad, "--dmt", "corpus")

    def test_relevant_farq_qilsa_rad(self):
        # id'lar bir xil, lekin savollar boshqa tartibda (Belebele'ning boshqa tildagi fayli kabi)
        bad = copy.deepcopy(self.human)
        bad["queries"][0]["relevant"] = ["p4"]
        with self.assertRaises(SystemExit) as cm:
            iti.check_aligned(self.base, bad, "--dmt", "corpus")
        self.assertIn("relevant", str(cm.exception))

    def test_orig_mos_kelmasa_rad(self):
        bad = copy.deepcopy(self.dmt)
        bad["corpus"][2]["orig"] = "boshqa matn"
        with self.assertRaises(SystemExit) as cm:
            iti.check_aligned(self.base, bad, "--dmt", "corpus")
        self.assertIn("p2", str(cm.exception))

    def test_tarjima_qilinmagan_maydon_farq_qilsa_rad(self):
        bad = copy.deepcopy(self.qmt)
        bad["corpus"][3]["text"] = "boshqa hujjat"
        with self.assertRaises(SystemExit):
            iti.check_aligned(self.base, bad, "--qmt", "queries")
        # savollar maydoni tarjima qilingan fayl --dmt sifatida berilsa ham rad etiladi
        with self.assertRaises(SystemExit):
            iti.check_aligned(self.base, self.qmt, "--dmt", "corpus")
        with self.assertRaises(SystemExit):
            iti.check_aligned(self.base, self.dmt, "--qmt", "queries")

    def test_orig_qisman_bolsa_rad(self):
        bad = copy.deepcopy(self.dmt)
        del bad["corpus"][0]["orig"]
        with self.assertRaises(SystemExit):
            iti.check_aligned(self.base, bad, "--dmt", "corpus")

    def test_nllb_tarjima_chiqishi_otadi(self):
        """nllb_tarjima.py main() yozgan fayl (soxta tarjimon bilan) check_aligned dan o'tadi."""
        import nllb_tarjima

        class FakeTr:
            model_id, load_seconds, num_beams, split, max_src_tokens = "soxta/nllb", 0.0, 4, "always", 512
            device, dtype = "cpu", "torch.float32"

            def __init__(self, model, src, tgt, **kw):
                self.src_in, self.tgt_out = src, tgt

            def translate(self, texts):
                st = dict(seconds=0.0, texts=len(texts), segments=len(texts), unique_segments=len(texts),
                          texts_per_s=0.0, segments_per_s=0.0, transliterated=0, apostrophes_normalized=0,
                          passthrough_segments=0)
                return [t[::-1] + " (tr)" for t in texts], st

        base_path = os.path.join(DATA, "belebele_cross_uzn_Latn__rus_Cyrl.json")
        with tempfile.TemporaryDirectory() as tmp:
            if not os.path.exists(base_path):
                base_path = write_json(tmp, "base.json", self.base)
            base = iti.load(base_path)
            for field, src, tgt, translated, name in (("queries", "uzn_Latn", "rus_Cyrl", "queries", "--qmt"),
                                                      ("corpus", "rus_Cyrl", "uzn_Latn", "corpus", "--dmt")):
                out = os.path.join(tmp, f"{field}.json")
                argv = ["nllb_tarjima.py", "--model", "600M", "--field", field, "--from", src, "--to", tgt,
                        "--src", base_path, "--out", out]
                with mock.patch.object(nllb_tarjima, "NllbTranslator", FakeTr), mock.patch.object(sys, "argv", argv), \
                        contextlib.redirect_stdout(io.StringIO()):
                    nllb_tarjima.main()
                self.assertIsNone(iti.check_aligned(base, iti.load(out), name, translated))


@unittest.skipUnless(os.path.exists(os.path.join(DATA, "belebele_cross_uzn_Latn__rus_Cyrl.json")),
                     "data/ dagi Belebele fayllari yo'q")
class TestCheckAlignedRealData(unittest.TestCase):
    """run_B.sh ga beriladigan mavjud fayllar o'tadi, noto'g'ri (lekin id'lari bir xil) fayllar rad etiladi."""

    @classmethod
    def setUpClass(cls):
        cls.ru = iti.load(os.path.join(DATA, "belebele_cross_uzn_Latn__rus_Cyrl.json"))
        cls.en = iti.load(os.path.join(DATA, "belebele_cross_uzn_Latn__eng_Latn.json"))

    def path(self, name):
        p = os.path.join(DATA, name)
        if not os.path.exists(p):
            self.skipTest(f"{name} yo'q")
        return p

    def test_gemma_qmt_otadi(self):
        qmt = iti.load(self.path("belebele_mt_uzn2rus_gemma4-26b.json"))
        self.assertIsNone(iti.check_aligned(self.ru, qmt, "--qmt", "queries"))

    def test_inson_dmt_ru_va_en_uchun_otadi(self):
        human = iti.load(self.path("belebele_cross_uzn_Latn__uzn_Latn.json"))
        self.assertIsNotNone(iti.check_aligned(self.ru, human, "--dmt", "corpus"))
        self.assertIsNotNone(iti.check_aligned(self.en, human, "--dmt", "corpus"))

    def test_moslashtirilmagan_fayllar_rad(self):
        for name, field in (("belebele_uzn.json", "corpus"), ("belebele_rus_Cyrl.json", "queries"),
                            ("belebele_cross_rus_Cyrl__uzn_Latn.json", "corpus"),
                            ("belebele_cross_rus_Cyrl__uzn_Latn.json", "queries")):
            other = iti.load(self.path(name))
            with self.subTest(name=name, field=field), self.assertRaises(SystemExit):
                iti.check_aligned(self.ru, other, "--x", field)


# ---------------------------------------------------------------------------
# RRF va statistika
# ---------------------------------------------------------------------------
class TestRRFAndStats(unittest.TestCase):
    def test_rrf_qolda_hisoblanganga_teng(self):
        rng = np.random.default_rng(1)
        a, b = rng.normal(size=(3, 7)), rng.normal(size=(3, 7))
        got = iti.rrf(a, b)
        for qi in range(3):
            exp = np.zeros(7)
            for m in (a, b):
                order = sorted(range(7), key=lambda j: -m[qi, j])
                for r, j in enumerate(order, start=1):
                    exp[j] += 1.0 / (iti.RRF_K + r)
            np.testing.assert_allclose(got[qi], exp, rtol=1e-6)
        self.assertEqual(got.dtype, np.float32)

    def test_rrf_tenglikda_barqaror(self):
        r = iti.rrf(np.array([[0.5, 0.5, 0.1]]))
        self.assertAlmostEqual(float(r[0, 0]), 1 / 61, places=7)
        self.assertAlmostEqual(float(r[0, 1]), 1 / 62, places=7)

    def test_holm(self):
        adj = iti.holm([0.01, 0.04, 0.03, 0.005])
        np.testing.assert_allclose(adj, [0.03, 0.06, 0.06, 0.02])
        self.assertEqual(iti.holm([]), [])
        self.assertEqual(iti.holm([0.6, 0.7]), [1.0, 1.0])

    def test_perm_p(self):
        self.assertEqual(iti.paired_perm_p([0.3, 0.5], [0.3, 0.5]), 1.0)
        p = iti.paired_perm_p(np.ones(30), np.zeros(30), n_perm=2000)
        self.assertLess(p, 0.002)
        # tasodifiy farqlar: p katta bo'lishi kerak
        rng = np.random.default_rng(0)
        x = rng.normal(size=200)
        self.assertGreater(iti.paired_perm_p(x, x[::-1], n_perm=2000), 0.05)

    def test_add_comparisons_maydonlari(self):
        n = 40
        rng = np.random.default_rng(0)
        perq = {"direct": rng.random(n).tolist(), "dmt": rng.random(n).tolist()}
        perq["direct + R(orig)"] = (np.array(perq["direct"]) + 0.1).tolist()
        perq["dmt + R(orig)"] = (np.array(perq["dmt"]) + 0.2).tolist()
        results = {k: {"metrics": {"nDCG@10": float(np.mean(v))}} for k, v in perq.items()}
        rr_base = {"direct + R(orig)": "direct", "dmt + R(orig)": "dmt"}
        n_comp = iti.add_comparisons(results, perq, rr_base, "direct + R(orig)")
        self.assertEqual(n_comp, {"vs_direct": 3, "vs_unreranked": 2, "vs_direct_rr": 1})
        self.assertNotIn("vs_direct_nDCG@10", results["direct"])
        v = results["dmt + R(orig)"]
        self.assertEqual(v["vs_direct_nDCG@10"]["ref"], "direct")
        self.assertEqual(v["vs_unreranked_nDCG@10"]["ref"], "dmt")
        self.assertAlmostEqual(v["vs_unreranked_nDCG@10"]["diff"], 0.2)
        self.assertEqual(v["vs_direct_rr_nDCG@10"]["ref"], "direct + R(orig)")
        self.assertNotIn("vs_direct_rr_nDCG@10", results["direct + R(orig)"])
        self.assertNotIn("vs_unreranked_nDCG@10", results["dmt"])
        for r in results.values():
            for kind in iti.COMPARISONS:
                c = r.get(f"{kind}_nDCG@10")
                if c:
                    self.assertEqual(set(c), {"ref", "diff", "ci95", "p", "p_holm"})
                    self.assertLessEqual(c["ci95"][0], c["diff"] + 1e-12)
                    self.assertGreaterEqual(c["ci95"][1], c["diff"] - 1e-12)
                    self.assertGreaterEqual(c["p_holm"], c["p"])
        d, lo, hi = iti.paired_ci(perq["dmt + R(orig)"], perq["dmt"])
        self.assertEqual(results["dmt + R(orig)"]["vs_unreranked_nDCG@10"]["ci95"], [lo, hi])


# ---------------------------------------------------------------------------
# CLI va to'liq ishga tushirish
# ---------------------------------------------------------------------------
class TestCLI(unittest.TestCase):
    def test_leksik_modellar_rad_etiladi(self):
        for m in ("tfidf", "bm25", "bm25_stem"):
            self.assertNotIn(m, iti.DENSE_MODELS)
        self.assertIn("arctic", iti.DENSE_MODELS)
        with tempfile.TemporaryDirectory() as tmp:
            base = write_json(tmp, "base.json", make_sets()[0])
            with mock.patch.object(sys, "argv", ["x", "--base", base, "--model", "tfidf", "--out",
                                                 os.path.join(tmp, "o.json")]), \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
                iti.main()
            self.assertEqual(cm.exception.code, 2)

    def test_toliq_ishga_tushish_rerankersiz(self):
        base, qmt, dmt, _ = make_sets()
        with tempfile.TemporaryDirectory() as tmp:
            argv = ["--base", write_json(tmp, "b.json", base), "--qmt", write_json(tmp, "q.json", qmt),
                    "--dmt", write_json(tmp, "d.json", dmt), "--model", "arctic", "--device", "cpu",
                    "--out", os.path.join(tmp, "o.json")]
            out, stdout = run_main(argv)
        res = out["results"]
        self.assertEqual(list(res), ["direct", "qmt", "dmt", "bi_max", "bi_rrf", "qmt_dmt", "all_rrf"])
        self.assertAlmostEqual(res["qmt"]["metrics"]["nDCG@10"], 1.0)
        self.assertAlmostEqual(res["dmt"]["metrics"]["nDCG@10"], 1.0)
        self.assertEqual(len(res["direct"]["per_query"]), 5)
        self.assertNotIn("vs_direct_nDCG@10", res["direct"])
        for name in list(res)[1:]:
            self.assertEqual(set(res[name]["vs_direct_nDCG@10"]), {"ref", "diff", "ci95", "p", "p_holm"})
            self.assertNotIn("vs_unreranked_nDCG@10", res[name])
        meta = out["meta"]
        self.assertIn("TUZATILMAGAN", meta["stats"]["ci95"])
        self.assertEqual(meta["stats"]["n_comparisons"], {"vs_direct": 6, "vs_unreranked": 0, "vs_direct_rr": 0})
        self.assertEqual(meta["alignment_notes"], [])
        self.assertEqual(meta["rr_timing"], {})
        self.assertEqual(meta["dmt_translation"], {"model": "soxta", "field": "corpus"})
        self.assertIn("Ikki tilli indeksatsiya", stdout)

    def test_inson_dmt_eslatma_bilan_ishlaydi(self):
        base, qmt, _, human = make_sets()
        with tempfile.TemporaryDirectory() as tmp:
            argv = ["--base", write_json(tmp, "b.json", base), "--dmt", write_json(tmp, "h.json", human),
                    "--device", "cpu", "--out", os.path.join(tmp, "o.json")]
            out, stdout = run_main(argv)
        self.assertEqual(list(out["results"]), ["direct", "dmt", "bi_max", "bi_rrf"])
        self.assertEqual(len(out["meta"]["alignment_notes"]), 1)
        self.assertIn("ESLATMA", stdout)

    def test_moslashtirilmagan_dmt_rad(self):
        base, _, dmt, _ = make_sets()
        dmt["queries"][1]["relevant"] = ["p4"]
        with tempfile.TemporaryDirectory() as tmp:
            argv = ["--base", write_json(tmp, "b.json", base), "--dmt", write_json(tmp, "d.json", dmt),
                    "--device", "cpu", "--out", os.path.join(tmp, "o.json")]
            with self.assertRaises(SystemExit):
                run_main(argv)
            self.assertFalse(os.path.exists(os.path.join(tmp, "o.json")))

    def test_reranker_bilan(self):
        base, qmt, dmt, _ = make_sets()
        fake = FakeReranker()
        with tempfile.TemporaryDirectory() as tmp:
            argv = ["--base", write_json(tmp, "b.json", base), "--qmt", write_json(tmp, "q.json", qmt),
                    "--dmt", write_json(tmp, "d.json", dmt), "--reranker", "bge", "--rr-pairs", "orig", "dmt",
                    "--top-k", "3", "--device", "cpu", "--out", os.path.join(tmp, "o.json")]
            with mock.patch.object(cur, "load_reranker", lambda cfg, device, batch_size=None: fake):
                out, stdout = run_main(argv)
        res, meta = out["results"], out["meta"]
        # 1-chaqiruv - isitish: birinchi savol va birinchi ikki hujjat
        self.assertEqual(fake.calls[0], (UZ_Q[0], RU_DOCS[:2]))
        n_scored = sum(len(d) for _, d in fake.calls[1:])
        self.assertEqual(n_scored, sum(t["pairs_scored_all_methods"] for t in meta["rr_timing"].values()))
        methods = ["direct", "qmt", "dmt", "bi_max", "bi_rrf", "qmt_dmt", "all_rrf"]
        for pair in ("orig", "dmt"):
            keys = [f"{m} + bge({pair})" for m in methods]
            t = meta["rr_timing"][pair]
            self.assertEqual(sum(res[k]["rr_new_pairs"] for k in keys), t["pairs_scored_all_methods"])
            self.assertLessEqual(t["pairs_scored_all_methods"], 5 * 3 * len(methods))
            self.assertEqual(res[keys[0]]["rr_new_pairs"], 5 * 3)  # birinchi usul: hammasi yangi (keshsiz)
            self.assertEqual((t["uncached_method"], t["uncached_pairs"]), ("direct", 5 * 3))
            self.assertGreaterEqual(t["rerank_s_all_methods"], t["uncached_s"])
            for m, k in zip(methods, keys):
                self.assertEqual(res[k]["vs_unreranked_nDCG@10"]["ref"], m)
                if k != "direct + bge(orig)":
                    self.assertEqual(res[k]["vs_direct_rr_nDCG@10"]["ref"], "direct + bge(orig)")
                self.assertIn("vs_direct_nDCG@10", res[k])
        self.assertNotIn("vs_direct_rr_nDCG@10", res["direct + bge(orig)"])
        self.assertEqual(meta["stats"]["n_comparisons"], {"vs_direct": 20, "vs_unreranked": 14, "vs_direct_rr": 13})
        # dmt usuli top-3 ida to'g'ri hujjat bor, dmt juftligi (savol_uz, matn_uz) uni birinchiga chiqaradi
        self.assertAlmostEqual(res["dmt + bge(dmt)"]["metrics"]["nDCG@10"], 1.0)
        # keshsiz qayta hisoblash bilan bir xil natija (kesh metrikani o'zgartirmaydi)
        sc = FakeEncoder()
        E_q, E_d = sc.encode(UZ_Q, "query"), sc.encode(RU_DOCS, "document")
        _, _, base_rank = cur.evaluate_scores(E_q @ E_d.T, base["queries"], base["corpus"])
        rr = FakeReranker()
        ids = [d["id"] for d in base["corpus"]]
        uz_by_id = dict(zip(ids, UZ_DOCS))
        ndcg = []
        for qi, q in enumerate(base["queries"]):
            cand = base_rank[qi][:3]
            s = rr.score(UZ_Q[qi], [uz_by_id[c] for c in cand])
            ranked = [c for _, c in sorted(zip(s, cand), key=lambda x: -x[0])] + base_rank[qi][3:]
            ndcg.append(cur.metrics_for_ranking(ranked, q["relevant"])["nDCG@10"])
        self.assertAlmostEqual(res["direct + bge(dmt)"]["metrics"]["nDCG@10"], float(np.mean(ndcg)), places=9)
        # jadvalda reranker vaqti nan, yangi juftliklar soni chiqariladi
        self.assertIn("yangi juftlik", stdout)
        self.assertIn("nan", stdout)
        self.assertIn("ms/juftlik", stdout)


if __name__ == "__main__":
    unittest.main()
