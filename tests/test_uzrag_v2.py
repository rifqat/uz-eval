"""UzRAG v2: darajali nDCG (compare_uz_retrieval.metrics_for_ranking grades=...), per_query'da top-20 va
uzrag_qrels.merge uchun testlar. CPU, model yuklanmaydi.

    .venv/bin/python -m unittest discover -s tests -p test_uzrag_v2.py -v
"""
import math
import os
import sys
import unittest
import unittest.mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import compare_uz_retrieval as cur  # noqa: E402
import uzrag_qrels as UQ  # noqa: E402


def dcg(gains):
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


class TestGradedMetrics(unittest.TestCase):
    def test_grades_none_eski_ikkilik_bilan_bir_xil(self):
        r = ["a", "b", "c", "d"]
        old = cur.metrics_for_ranking(r, ["c"])
        self.assertAlmostEqual(old["nDCG@10"], 1 / math.log2(4))
        self.assertEqual(old["R@1"], 0.0)
        self.assertAlmostEqual(old["MRR@10"], 1 / 3)

    def test_bitta_relevant_baho_2_ikkilik_bilan_bir_xil(self):
        r = ["a", "b", "c"]
        self.assertAlmostEqual(cur.metrics_for_ranking(r, ["b"], grades={"b": 2})["nDCG@10"],
                               cur.metrics_for_ranking(r, ["b"])["nDCG@10"])

    def test_darajali_qiymat(self):
        g = {"x": 2, "y": 1}
        m = cur.metrics_for_ranking(["y", "a", "x"], ["x", "y"], grades=g)
        self.assertAlmostEqual(m["nDCG@10"], dcg([1, 0, 2]) / dcg([2, 1]))
        self.assertAlmostEqual(m["R@1"], 0.5)
        self.assertAlmostEqual(m["R@5"], 1.0)
        self.assertAlmostEqual(m["MRR@10"], 1.0)  # baho 1 ham relevant
        ideal = cur.metrics_for_ranking(["x", "y"], ["x", "y"], grades=g)
        self.assertAlmostEqual(ideal["nDCG@10"], 1.0)
        swapped = cur.metrics_for_ranking(["y", "x"], ["x", "y"], grades=g)
        self.assertLess(swapped["nDCG@10"], 1.0)  # tartib muhim: 2 oldin bo'lishi kerak

    def test_nol_baho_va_baholanmagan_hujjat_foyda_bermaydi(self):
        m = cur.metrics_for_ranking(["z", "x"], ["x"], grades={"x": 2, "z": 0})
        self.assertAlmostEqual(m["nDCG@10"], dcg([0, 2]) / dcg([2]))

    def test_ideal_faqat_top10(self):
        g = {f"d{i}": 2 for i in range(15)}
        m = cur.metrics_for_ranking([f"d{i}" for i in range(10)], list(g), grades=g)
        self.assertAlmostEqual(m["nDCG@10"], 1.0)

    def test_query_metrics_qrels_bolsa_darajali(self):
        q = {"relevant": ["x", "y"], "qrels": {"x": 2, "y": 1}}
        self.assertAlmostEqual(cur.query_metrics(["y", "x"], q)["nDCG@10"],
                               cur.metrics_for_ranking(["y", "x"], ["x", "y"], grades=q["qrels"])["nDCG@10"])
        self.assertAlmostEqual(cur.query_metrics(["y", "x"], {"relevant": ["x", "y"]})["nDCG@10"], 1.0)

    def test_evaluate_scores_qrels_ishlatadi_va_per_query_top20(self):
        corpus = [{"id": f"d{i}", "text": "t"} for i in range(30)]
        queries = [{"id": "q1", "text": "a", "relevant": ["d1", "d0"], "qrels": {"d1": 2, "d0": 1}}]
        scores = np.array([[30 - i for i in range(30)]], dtype=float)  # d0, d1, d2, ...
        avg, per_q, rankings = cur.evaluate_scores(scores, queries, corpus)
        self.assertAlmostEqual(avg["nDCG@10"], dcg([1, 2]) / dcg([2, 1]))
        d = cur.per_query_details(queries, per_q, rankings)["q1"]
        self.assertEqual(d["rank"], 1)
        self.assertEqual(d["top20"], [f"d{i}" for i in range(20)])
        self.assertEqual(d["top3"], ["d0", "d1", "d2"])
        for k in ("nDCG@10", "R@1", "R@5", "R@10", "MRR@10"):
            self.assertIn(k, d)


def v1_fixture():
    corpus = [{"id": f"lex{i}", "text": f"t{i}", "domain": "lex"} for i in range(5)]
    queries = [{"id": "lex0_r", "relevant": ["lex0"], "style": "rasmiy", "text": "s0"},
               {"id": "lex0_s", "relevant": ["lex0"], "style": "sozlashuv", "text": "s1"}]
    return {"description": "UzRAG v1 (lat): x", "meta": {"n_docs": 5}, "corpus": corpus, "queries": queries}


class TestMerge(unittest.TestCase):
    def test_merge(self):
        q = {"lex0_r": {"lex0": 2, "lex1": 1, "lex2": 0}, "lex0_s": {"lex0": 1, "lex3": 2}}
        v2 = UQ.merge(v1_fixture(), q, {"file": "q.json"})
        a, b = v2["queries"]
        self.assertEqual(a["relevant"], ["lex0", "lex1"])
        self.assertEqual(a["qrels"], {"lex0": 2, "lex1": 1})
        self.assertEqual(a["source"], "lex0")
        self.assertEqual((a["style"], a["text"]), ("rasmiy", "s0"))
        self.assertEqual(b["relevant"], ["lex3", "lex0"])  # avval 2, keyin 1
        self.assertEqual(v2["corpus"], v1_fixture()["corpus"])
        self.assertTrue(v2["description"].startswith("UzRAG v2"))
        self.assertEqual(v2["meta"]["source_doc_grade"], {"1": 1, "2": 1})

    def test_xatolar(self):
        with self.assertRaises(SystemExit):  # savol yetishmaydi
            UQ.merge(v1_fixture(), {"lex0_r": {"lex0": 2}}, {})
        with self.assertRaises(SystemExit):  # korpusda yo'q hujjat
            UQ.merge(v1_fixture(), {"lex0_r": {"lexX": 2}, "lex0_s": {"lex0": 2}}, {})
        with self.assertRaises(SystemExit):  # relevant hujjatsiz savol
            UQ.merge(v1_fixture(), {"lex0_r": {"lex0": 0}, "lex0_s": {"lex0": 2}}, {})
        with self.assertRaises(SystemExit):  # qo'shimcha savol
            UQ.merge(v1_fixture(), {"lex0_r": {"lex0": 2}, "lex0_s": {"lex0": 2}, "x": {"lex1": 1}}, {})


class TestOomSplit(unittest.TestCase):
    class FakeRR:
        def __init__(self, limit):
            self.limit, self.calls = limit, []

        def score(self, query, docs):
            self.calls.append(len(docs))
            if len(docs) > self.limit:
                raise RuntimeError("CUDA out of memory. Tried to allocate 4.00 GiB")
            return [float(len(d)) for d in docs]

    def test_bolib_hisoblaydi_va_tartibni_saqlaydi(self):
        docs = [f"d{'x' * i}" for i in range(20)]
        rr, st = self.FakeRR(limit=6), {}
        with unittest.mock.patch.object(cur, "free_memory"):
            out = cur.score_oom_safe(rr, "q", docs, st)
        self.assertEqual(out, [float(len(d)) for d in docs])
        self.assertGreater(st["oom_splits"], 0)
        self.assertTrue(all(c <= 20 for c in rr.calls))

    def test_oom_bolmasa_bitta_chaqiriq(self):
        rr, st = self.FakeRR(limit=100), {}
        self.assertEqual(cur.score_oom_safe(rr, "q", ["a", "bb"], st), [1.0, 2.0])
        self.assertEqual((rr.calls, st), ([2], {}))

    def test_boshqa_xato_va_bitta_hujjat_oom_otkaziladi(self):
        class Bad:
            def score(self, q, d):
                raise ValueError("boshqa")
        with self.assertRaises(ValueError):
            cur.score_oom_safe(Bad(), "q", ["a", "b"])
        with unittest.mock.patch.object(cur, "free_memory"), self.assertRaises(RuntimeError):
            cur.score_oom_safe(self.FakeRR(limit=0), "q", ["a", "b"])


if __name__ == "__main__":
    unittest.main()
