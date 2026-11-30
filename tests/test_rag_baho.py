"""rag_baho.py uchun testlar (LLM chaqirilmaydi: ask_ollama soxta funksiya bilan almashtiriladi).

Ishga tushirish:  .venv/bin/python -m unittest tests/test_rag_baho.py -v
Ma'lumotga bog'liq testlar data/raw_belebele/uzn_Latn.jsonl va data/belebele_*.json bo'lmasa o'tkazib yuboriladi.
"""
import argparse
import io
import json
import math
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest import mock

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import rag_baho as R  # noqa: E402

DATA = os.path.join(HERE, "data")
RAW_UZ = os.path.join(DATA, "raw_belebele", "uzn_Latn.jsonl")
RAW_RU = os.path.join(DATA, "raw_belebele", "rus_Cyrl.jsonl")
DS_UZ = os.path.join(DATA, "belebele_uzn.json")
RES_UZ = os.path.join(HERE, "natija_katta_belebele_uzn.json")
HAVE_UZ = os.path.exists(RAW_UZ) and os.path.exists(DS_UZ)
HAVE_RU = HAVE_UZ and os.path.exists(RAW_RU)

OPTS = ["Paris", "London", "Berlin", "Rome"]


def make_args(**kw):
    d = dict(qlang="uzn_Latn", id_lang=None, dataset=None, results=None, entry=None, k=3, mode="closed",
             limit=0, no_check=False)
    d.update(kw)
    return argparse.Namespace(**d)


def quiet(fn, *a, **kw):
    with redirect_stdout(io.StringIO()):
        return fn(*a, **kw)


def raw_rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class TestParseAnswer(unittest.TestCase):
    def check(self, text, pred, strict=None):
        p, s = R.parse_answer(text, OPTS)
        self.assertEqual(p, pred, f"{text!r} -> {p}")
        if strict is not None:
            self.assertEqual(s, strict, f"{text!r} strict")

    def test_strict(self):
        for t, p in [("3", 3), ("**3**", 3), ("3.", 3), ("(2)", 2), (" 1 \n", 1), ("2️⃣", 2), ("`4`", 4)]:
            self.check(t, p, True)

    def test_non_strict(self):
        for t, p in [("Answer: 4", 4), ("The answer is 2", 2), ("Option 3", 3), ("Answer (1-4): 2", 2),
                     ("Javob: 2-variant", 2), ("Ответ: 4", 4), ("3) Berlin", 3), ("The correct answer is **3**", 3),
                     ("Option 3. In passage 1 ...", 3), ("Answer: 2\nPassage 1", 2), ("3\n\nExplanation: x", 3)]:
            self.check(t, p, False)

    def test_passage_numbers_not_taken_as_answer(self):
        self.check("Passage 1 says that the answer is 3", 3)
        self.check("Based on passage 2, option 4 is correct.", 4)
        self.check("1-matnda aytilishicha, javob 3", 3)
        self.check("Согласно тексту 2, ответ 1", 1)

    def test_unicode_digits(self):
        self.check("３", 3, True)          # to'liq kenglik
        self.check("٣", 3, True)           # arab-hind raqami
        self.check("Answer: ２", 2, False)

    def test_think_block_ignored(self):
        self.check("<think>maybe 1</think>3", 3, True)

    def test_option_text(self):
        self.check("berlin", 3, False)
        self.check("Berlin.", 3, False)
        self.assertEqual(R.parse_answer("x", ["A", "A", "B", "C"])[0], None)  # takroriy variant matni
        self.assertEqual(R.parse_answer("a", ["A", "A", "B", "C"])[0], None)

    def test_unparseable(self):
        for t in ["", None, "12", "1-4", "B", "5", "0", "I don't know", "1990"]:
            self.check(t, None, False)


class TestStats(unittest.TestCase):
    def test_mcnemar_known(self):
        # (10, 2): 2 * (C(12,0)+C(12,1)+C(12,2)) / 2^12 = 158/4096
        self.assertAlmostEqual(R.mcnemar_exact(10, 2), 158 / 4096, places=12)
        self.assertAlmostEqual(R.mcnemar_exact(2, 10), 158 / 4096, places=12)
        self.assertEqual(R.mcnemar_exact(0, 0), 1.0)
        self.assertEqual(R.mcnemar_exact(5, 5), 1.0)
        self.assertEqual(R.mcnemar_exact(0, 1), 1.0)
        self.assertAlmostEqual(R.mcnemar_exact(0, 6), 2 / 64)
        self.assertAlmostEqual(R.mcnemar_exact(3, 7), 0.34375)
        p = R.mcnemar_exact(1500, 1400)  # katta n: float to'lib ketmasligi
        self.assertTrue(0 < p < 1 and math.isfinite(p))

    def test_mcnemar_vs_scipy(self):
        try:
            from scipy.stats import binomtest
        except ImportError:
            self.skipTest("scipy yo'q")
        for a, b in [(10, 2), (3, 7), (50, 30), (400, 350), (0, 6), (17, 17), (1, 40)]:
            self.assertAlmostEqual(R.mcnemar_exact(a, b), binomtest(a, a + b, 0.5).pvalue, places=10)

    def test_bootstrap(self):
        self.assertTrue(all(math.isnan(v) for v in R.bootstrap_ci([])))
        self.assertEqual(R.bootstrap_ci([1, 1, 1]), [1.0, 1.0])
        x = np.r_[np.ones(70), np.zeros(30)]
        lo, hi = R.bootstrap_ci(x)
        self.assertLess(lo, 0.7)
        self.assertGreater(hi, 0.7)
        se = math.sqrt(0.7 * 0.3 / 100)  # normal yaqinlashuv bilan taqqoslash
        self.assertAlmostEqual(lo, 0.7 - 1.96 * se, delta=0.02)
        self.assertAlmostEqual(hi, 0.7 + 1.96 * se, delta=0.02)
        self.assertEqual(R.bootstrap_ci(x), R.bootstrap_ci(x))  # deterministik
        # n_boot 1000 ga karrali bo'lmasa ham ishlaydi
        lo2, hi2 = R.bootstrap_ci(x, n_boot=2500)
        self.assertTrue(lo2 < 0.7 < hi2)

    def test_paired_compare(self):
        a = [{"qid": f"q{i}", "correct": c} for i, c in enumerate([1, 1, 1, 0, 0, 1])]
        b = {f"q{i}": {"qid": f"q{i}", "correct": c} for i, c in enumerate([1, 0, 0, 0, 1])}
        b["z"] = {"qid": "z", "correct": True}
        r = R.paired_compare(a, b)
        self.assertEqual(r["n"], 5)
        self.assertEqual((r["only_in_a"], r["only_in_b"]), (1, 1))
        self.assertEqual((r["a_right_b_wrong"], r["a_wrong_b_right"]), (2, 1))
        self.assertAlmostEqual(r["acc_a"], 3 / 5)
        self.assertAlmostEqual(r["acc_b"], 2 / 5)
        self.assertAlmostEqual(r["diff_a_minus_b"], 1 / 5)
        self.assertEqual(r["mcnemar_exact_p"], R.mcnemar_exact(2, 1))

    def test_diff_in_diff(self):
        # a1/a0/b1/b0: 4 umumiy savol; xa faqat a1 da, xb faqat b0 da, x3 to'rttadan uchtasida -> 3 savol tashlanadi
        mk = lambda vals, extra=(): {**{f"q{i}": {"qid": f"q{i}", "correct": bool(c)} for i, c in enumerate(vals)},
                                     **{e: {"qid": e, "correct": True} for e in extra}}
        a1, a0 = mk([1, 1, 0, 1], ["xa", "x3"]), mk([1, 0, 0, 1], ["x3"])
        b1, b0 = mk([1, 1, 1, 0], ["x3"]), list(mk([0, 0, 0, 0], ["xb"]).values())  # ro'yxat ham qabul qilinadi
        r = R.diff_in_diff(a1, a0, b1, b0)
        self.assertEqual(r["n"], 4)
        self.assertEqual(r["dropped_not_in_all"], 3)  # birlashma - kesishma (fayl bo'yicha yig'indi emas)
        self.assertEqual(r["n_per_file"], [6, 5, 5, 5])
        self.assertAlmostEqual(r["gain_a"], 3 / 4 - 2 / 4)
        self.assertAlmostEqual(r["gain_b"], 3 / 4 - 0)
        self.assertAlmostEqual(r["did_b_minus_a"], 3 / 4 - 1 / 4)
        self.assertEqual(r["acc"], {"a1": 0.75, "a0": 0.5, "b1": 0.75, "b0": 0.0})
        ga = np.array([0, 1, 0, 0], float)
        gb = np.array([1, 1, 1, 0], float)
        self.assertEqual(r["gain_a_ci95"], R.bootstrap_ci(ga))
        self.assertEqual(r["gain_b_ci95"], R.bootstrap_ci(gb))
        self.assertEqual(r["did_ci95"], R.bootstrap_ci(gb - ga))  # d_i bo'yicha bootstrap
        self.assertEqual(r["did_p_signflip"], R.paired_signflip_p(gb - ga))
        # bo'sh joyga nisbatan: A (0.75-0.5)/0.5 = 0.5, B 0.75/1 = 0.75
        self.assertAlmostEqual(r["norm_gain_a"], 0.5)
        self.assertAlmostEqual(r["norm_gain_b"], 0.75)
        self.assertAlmostEqual(r["norm_did_b_minus_a"], 0.25)
        self.assertEqual(r["transitions_a"], {"fixed": 1, "broken": 0, "closed_wrong": 2, "closed_right": 2})
        self.assertEqual(r["transitions_b"], {"fixed": 3, "broken": 0, "closed_wrong": 4, "closed_right": 0})
        self.assertIn("TUZATILMAGAN", r["ci_method"])
        self.assertNotIn("did_ci95_cluster", r)

    def test_diff_in_diff_ceiling_effect(self):
        # ikkala model closed xatolarining bir xil 60% ini tuzatadi: mutlaq DiD katta, normallashgan DiD ~0
        n = 1000
        rng = np.random.default_rng(1)
        a0 = (rng.random(n) < 0.85).astype(int)
        b0 = (rng.random(n) < 0.55).astype(int)
        fix = rng.random(n) < 0.6
        a1, b1 = np.where(fix, 1, a0), np.where(fix, 1, b0)
        rec = lambda x: {f"q{i}": {"qid": f"q{i}", "correct": bool(c)} for i, c in enumerate(x)}
        r = R.diff_in_diff(rec(a1), rec(a0), rec(b1), rec(b0))
        self.assertGreater(r["did_b_minus_a"], 0.1)
        self.assertLess(r["did_p_signflip"], 0.01)
        self.assertLess(abs(r["norm_did_b_minus_a"]), 0.08)
        lo, hi = r["norm_did_ci95"]
        self.assertTrue(lo < 0 < hi)

    def test_diff_in_diff_cluster_ci(self):
        # har bir klasterda 2 ta bir xil savol: klaster CI savol bo'yicha CI dan kengroq
        vals = np.random.default_rng(0).integers(0, 2, 200)
        d_vals = np.repeat(vals, 2)
        rec = lambda x: {f"q{i}": {"qid": f"q{i}", "correct": bool(c)} for i, c in enumerate(x)}
        zeros = rec(np.zeros(400, int))
        clusters = {f"q{i}": f"p{i // 2}" for i in range(400)}
        r = R.diff_in_diff(zeros, zeros, rec(d_vals), zeros, clusters)
        self.assertEqual(r["n_clusters"], 200)
        w = lambda c: c[1] - c[0]
        self.assertGreater(w(r["did_ci95_cluster"]), w(r["did_ci95"]) * 1.2)

    def test_diff_in_diff_identical_and_empty(self):
        x = {f"q{i}": {"qid": f"q{i}", "correct": bool(i % 2)} for i in range(10)}
        r = R.diff_in_diff(x, x, x, x)
        self.assertEqual((r["gain_a"], r["gain_b"], r["did_b_minus_a"]), (0.0, 0.0, 0.0))
        self.assertEqual(r["did_ci95"], [0.0, 0.0])
        self.assertEqual(r["did_p_signflip"], 1.0)
        r = R.diff_in_diff({}, x, x, x)
        self.assertEqual(r["n"], 0)
        self.assertTrue(math.isnan(r["did_b_minus_a"]))

    def test_holm_and_signflip(self):
        self.assertEqual(R.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
        self.assertEqual(R.paired_signflip_p(np.zeros(5)), 1.0)
        self.assertLess(R.paired_signflip_p(np.ones(30)), 0.001)

    def _write_jsonl(self, d, name, vals, model, mode="closed", entry=None, k=None):
        fp = os.path.join(d, name + ".jsonl")
        cfg = {"model": model, "mode": mode, "entry": entry, "k": k, "qlang": "uzn_Latn"}
        with open(fp, "w", encoding="utf-8") as f:
            for i, c in enumerate(vals):
                f.write(json.dumps({"qid": f"b{i:03d}", "correct": bool(c), "config": cfg}) + "\n")
        return fp

    def test_did_main_cli(self):
        with tempfile.TemporaryDirectory() as d:
            ret = dict(mode="retrieval", entry="rerankers/bge", k=3)
            a1 = self._write_jsonl(d, "a1", [1, 1, 0, 1], "big", **ret)
            a0 = self._write_jsonl(d, "a0", [1, 0, 0, 1], "big")
            b1 = self._write_jsonl(d, "b1", [1, 1, 1, 0], "small", **ret)
            b0 = self._write_jsonl(d, "b0", [0, 0, 0, 0], "small")
            a1o = self._write_jsonl(d, "a1o", [1, 1, 1, 1], "big", mode="oracle")
            b1o = self._write_jsonl(d, "b1o", [1, 1, 1, 1], "small", mode="oracle")
            ds = os.path.join(d, "ds.json")
            with open(ds, "w") as f:
                json.dump({"queries": [{"id": f"b{i:03d}", "relevant": [f"p{i // 2}"]} for i in range(4)]}, f)
            out = os.path.join(d, "farq.json")
            buf = io.StringIO()
            with redirect_stdout(buf):
                R.did_main(["--a0", a0, "--b0", b0, "--pair", a1, b1, "--pair", a1o, b1o, "--clusters", ds,
                            "--out", out])
            j = json.load(open(out, encoding="utf-8"))
            self.assertEqual((j["a_model"], j["b_model"]), ("big", "small"))
            r1, r2 = j["pairs"]
            self.assertAlmostEqual(r1["did_b_minus_a"], 0.5)
            self.assertAlmostEqual(r2["did_b_minus_a"], 1.0 - 0.5)
            self.assertEqual([r1["did_p_holm"], r2["did_p_holm"]],
                             R.holm([r1["did_p_signflip"], r2["did_p_signflip"]]))
            self.assertEqual(r1["n_clusters"], 2)
            self.assertEqual(r1["configs"]["b0"]["model"], "small")
            self.assertIn("DiD=+0.5000", buf.getvalue())
            self.assertIn("A0=0.5000", buf.getvalue())
            # fayllar tartibi noto'g'ri (A va B almashgan) -> dizayn xatosi; --force bilan o'tadi
            with self.assertRaises(SystemExit):
                quiet(R.did_main, ["--a0", a0, "--b0", b0, "--pair", b1, a1])
            with self.assertRaises(SystemExit):  # bazaviy va qidiruv almashgan
                quiet(R.did_main, ["--a0", a1, "--b0", b1, "--pair", a0, b0])
            quiet(R.did_main, ["--a0", a0, "--b0", b0, "--pair", b1, a1, "--force"])
            with self.assertRaises(SystemExit):  # bo'sh/yo'q fayl
                quiet(R.did_main, ["--a0", a0, "--b0", os.path.join(d, "yoq.jsonl"), "--pair", a1, b1])

    def test_compare_main_pairs_holm_and_empty(self):
        with tempfile.TemporaryDirectory() as d:
            a = self._write_jsonl(d, "a", [1, 1, 1, 1, 0, 1], "big")
            b = self._write_jsonl(d, "b", [0, 0, 1, 1, 0, 0], "small")
            c = self._write_jsonl(d, "c", [1, 0, 1, 0, 0, 1], "small")
            out = os.path.join(d, "t.json")
            quiet(R.compare_main, ["--pair", a, b, "--pair", a, c, "--out", out])
            j = json.load(open(out, encoding="utf-8"))
            self.assertEqual(len(j), 2)
            self.assertEqual([x["mcnemar_p_holm"] for x in j], R.holm([x["mcnemar_exact_p"] for x in j]))
            self.assertIn("TUZATILMAGAN", j[0]["ci_method"])
            quiet(R.compare_main, [a, b, c, "--out", out])  # pozitsion rejim: har biri birinchisi bilan
            self.assertEqual([x["b"] for x in json.load(open(out))], [b, c])
            with self.assertRaises(SystemExit):  # bo'sh/yo'q fayl: NaN li natija yozilmaydi
                quiet(R.compare_main, [a, os.path.join(d, "yoq.jsonl")])
            with self.assertRaises(SystemExit):
                quiet(R.compare_main, [a, b, "--pair", a, c])

    def test_paired_compare_empty(self):
        r = R.paired_compare({}, {})
        self.assertEqual(r["n"], 0)
        self.assertEqual(r["mcnemar_exact_p"], 1.0)
        r = R.paired_compare([{"qid": "a", "correct": True}], [{"qid": "b", "correct": True}])
        self.assertEqual((r["n"], r["only_in_a"], r["only_in_b"]), (0, 1, 1))

    def test_summarize(self):
        recs = [{"qid": "a", "pred": 1, "correct": True, "strict": True, "sec": 1.0, "prompt_tokens": 10,
                 "gold_in_context": True},
                {"qid": "b", "pred": None, "correct": False, "strict": False, "sec": 3.0, "prompt_tokens": None,
                 "gold_in_context": False},
                {"qid": "c", "pred": 2, "correct": False, "strict": False, "sec": 2.0, "prompt_tokens": 30,
                 "gold_in_context": True}]
        s = R.summarize(recs, {}, n_target=5)
        self.assertEqual((s["n"], s["correct"], s["missing"]), (3, 1, 2))
        self.assertAlmostEqual(s["accuracy"], 1 / 3)
        self.assertEqual((s["unparseable"], s["non_strict"]), (1, 2))
        self.assertEqual(s["pred_counts"], {"1": 1, "2": 1, "3": 0, "4": 0, "None": 1})
        self.assertAlmostEqual(s["mean_prompt_tokens"], 20.0)
        self.assertAlmostEqual(s["gold_in_context_rate"], 2 / 3)
        self.assertEqual(s["acc_gold_in_context"], {"n": 2, "accuracy": 0.5})
        self.assertEqual(s["acc_gold_not_in_context"], {"n": 1, "accuracy": 0.0})
        self.assertEqual(R.summarize([], {})["n"], 0)
        # eski kalit saqlanadi; yangi vaqt kalitlari
        self.assertAlmostEqual(s["mean_sec_per_q"], 2.0)
        self.assertIn("navbat", s["mean_sec_per_q_note"])
        self.assertIsNone(s["mean_server_sec_per_q"])
        self.assertNotIn("throughput_sec_per_q", s)
        self.assertNotIn("finish_reason_counts", s)

    def test_summarize_server_sec_va_throughput(self):
        recs = [{"qid": "a", "pred": 1, "correct": True, "sec": 4.0, "server_sec": 1.0, "finish_reason": "stop"},
                {"qid": "b", "pred": 2, "correct": False, "sec": 8.0, "server_sec": 2.0, "finish_reason": "length"},
                {"qid": "c", "pred": 2, "correct": False, "sec": 6.0, "server_sec": None, "finish_reason": "stop"}]
        s = R.summarize(recs, {}, wall=9.0, n_done=2)  # c keshdan: wall / n_done, wall / n emas
        self.assertAlmostEqual(s["mean_sec_per_q"], 6.0)
        self.assertAlmostEqual(s["mean_server_sec_per_q"], 1.5)
        self.assertAlmostEqual(s["throughput_sec_per_q"], 4.5)
        self.assertEqual(s["n_done_this_run"], 2)
        self.assertEqual(s["finish_reason_counts"], {"length": 1, "stop": 2})
        self.assertIsNone(R.summarize(recs, {}, wall=1.0, n_done=0)["throughput_sec_per_q"])

    def test_server_sec(self):
        self.assertEqual(R._server_sec({"prompt_eval_duration": 1_500_000_000, "eval_duration": 250_000_000,
                                        "total_duration": 9_000_000_000}), 1.75)  # total_duration (navbat) emas
        self.assertIsNone(R._server_sec({}))
        self.assertIsNone(R._server_sec({"cost": 0.1}))


class TestCacheAndConfig(unittest.TestCase):
    def test_load_cache_partial_last_line(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "c.jsonl")
            with open(p, "w") as f:
                f.write(json.dumps({"qid": "b000", "x": 1}) + "\n" + json.dumps({"qid": "b001", "x": 1})
                        + "\n" + json.dumps({"qid": "b000", "x": 2}) + "\n" + '{"qid": "b002", "pr')
            recs = quiet(R.load_cache, p)
            self.assertEqual(sorted(recs), ["b000", "b001"])
            self.assertEqual(recs["b000"]["x"], 2)  # takrorlansa oxirgisi
            R._ensure_trailing_newline(p)
            with open(p, "a") as f:
                f.write(json.dumps({"qid": "b003"}) + "\n")
            self.assertEqual(sorted(quiet(R.load_cache, p)), ["b000", "b001", "b003"])
        self.assertEqual(R.load_cache("/nonexistent/x.jsonl"), {})

    def test_cfg_matches_backward_compat(self):
        new = {"mode": "closed", "num_ctx": 8192, "num_predict": 16}
        self.assertTrue(R.cfg_matches({"mode": "closed"}, new))  # eski kesh (yangi kalitlarsiz)
        self.assertFalse(R.cfg_matches({"mode": "closed"}, {**new, "num_predict": 4}))
        self.assertFalse(R.cfg_matches(None, new))
        self.assertFalse(R.cfg_matches({"mode": "oracle"}, new))


class TestStale(unittest.TestCase):
    def test_stale_qids(self):
        items = [{"qid": "b000", "passages": [("p1", "a"), ("p2", "b")]},
                 {"qid": "b001", "passages": [("p3", "c")]},
                 {"qid": "b002", "passages": []},
                 {"qid": "b003", "passages": [("p4", "d")]}]
        cache = {"b000": {"passages": ["p1", "p2"], "ctx_sha1": R.ctx_hash(items[0])},  # mos
                 "b001": {"passages": ["p9"]},                                         # boshqa matn
                 "b002": {"passages": []},                                             # closed, ctx_sha1 siz: mos
                 "b003": {"passages": ["p4"], "ctx_sha1": "eski"},                     # id bir xil, matn o'zgargan
                 "b999": {"passages": ["p1"]}}                                         # hozirgi ro'yxatda yo'q
        self.assertEqual(R.stale_qids(cache, items), ["b001", "b003"])
        # tartib ham muhim (reyting o'zgargan)
        self.assertEqual(R.stale_qids({"b000": {"passages": ["p2", "p1"]}}, items), ["b000"])

    def test_ctx_hash(self):
        a = {"passages": [("p1", "matn")]}
        self.assertEqual(R.ctx_hash(a), R.ctx_hash({"passages": [("p1", "matn")]}))
        self.assertNotEqual(R.ctx_hash(a), R.ctx_hash({"passages": [("p1", "matn!")]}))
        self.assertNotEqual(R.ctx_hash(a), R.ctx_hash({"passages": [("p2", "matn")]}))


class TestReasoning(unittest.TestCase):
    def test_effective_reasoning(self):
        ns = argparse.Namespace
        self.assertEqual(R.effective_reasoning(ns(backend="openrouter", reasoning=None)), "none")
        self.assertIsNone(R.effective_reasoning(ns(backend="openrouter", reasoning="default")))
        self.assertEqual(R.effective_reasoning(ns(backend="openrouter", reasoning="low")), "low")
        # ollama: o'zgarmaydi (eski keshlar bilan moslik)
        self.assertIsNone(R.effective_reasoning(ns(backend="ollama", reasoning=None)))
        self.assertEqual(R.effective_reasoning(ns(backend="ollama", reasoning="low")), "low")
        self.assertIsNone(R.effective_reasoning(ns()))

    def test_ask_llm_openrouter(self):
        import api_modellar as am
        fake = mock.MagicMock(return_value={"text": "3", "finish_reason": "stop", "reasoning_tokens": 0,
                                            "usage": {"prompt_tokens": 50, "completion_tokens": 1},
                                            "cost": 0.0001, "model": "m-served", "provider": "Prov", "id": "gen-1"})
        args = argparse.Namespace(backend="openrouter", reasoning=None, model="m", num_predict=16)
        item = {"qid": "b000", "question": "Q?", "options": OPTS, "gold": 3, "passages": [("p1", "t")],
                "gold_in_context": True}
        with mock.patch.object(am, "openrouter_chat", fake):
            rec = R.run_one(item, args, {"x": 1})
        self.assertEqual(fake.call_args.kwargs["reasoning_effort"], "none")
        self.assertEqual(fake.call_args.kwargs["max_tokens"], 16)
        self.assertTrue(rec["correct"])
        self.assertEqual((rec["finish_reason"], rec["reasoning_tokens"], rec["served_by"]), ("stop", 0, "Prov"))
        self.assertEqual((rec["served_model"], rec["resp_id"], rec["cost"]), ("m-served", "gen-1", 0.0001))
        self.assertIsNone(rec["server_sec"])
        self.assertEqual(rec["ctx_sha1"], R.ctx_hash(item))
        # bo'sh matn (masalan soxta funksiyadan) keshlanmasligi uchun xato
        fake.return_value = {"text": "", "finish_reason": "length", "reasoning_tokens": 16}
        with mock.patch.object(am, "openrouter_chat", fake), self.assertRaises(RuntimeError):
            R.run_one(item, args, {})


class TestResultsCheck(unittest.TestCase):
    def test_check_results_vs_dataset(self):
        corpus = {"p1": "a", "p2": "b", "p3": "c", "p4": "d"}
        qs = {"b000": {"relevant": ["p2"]}, "b001": {"relevant": ["p4"]}}
        good = {"b000": {"top3": ["p1", "p2", "p3"], "rank": 2},
                "b001": {"top3": ["p1", "p2", "p3"], "rank": None}}
        self.assertEqual(R.check_results_vs_dataset(good, qs, corpus), (2, 0))
        good2 = {"b001": {"top3": ["p1", "p2", "p3"], "rank": 7}}
        self.assertEqual(R.check_results_vs_dataset(good2, qs, corpus), (1, 0))
        for bad in [{"b000": {"top3": ["p1", "p2", "p3"], "rank": 1}},
                    {"b000": {"top3": ["p1", "pX", "p3"], "rank": 2}},
                    {"b001": {"top3": ["p4", "p2", "p3"], "rank": None}}]:
            with self.assertRaises(SystemExit):
                R.check_results_vs_dataset(bad, qs, corpus)
        with self.assertRaises(SystemExit):
            R.check_results_vs_dataset({"zzz": good["b000"]}, qs, corpus)


class TestMessages(unittest.TestCase):
    def test_prompt_contains_everything(self):
        item = {"question": "Q?", "options": ["o1", "o2", "o3", "o4"],
                "passages": [("p9", " first \n"), ("p3", "second")]}
        sysm, user = R.build_messages(item)
        self.assertEqual(sysm["content"], R.SYSTEM_CONTEXT)
        u = user["content"]
        for j, o in enumerate(item["options"], 1):
            self.assertIn(f"\n{j}) {o}", u)
        self.assertTrue(u.index("Passage 1:\nfirst") < u.index("Passage 2:\nsecond") < u.index("Question: Q?"))
        self.assertTrue(u.endswith("Answer (1-4):"))
        sysm, user = R.build_messages({**item, "passages": []})
        self.assertEqual(sysm["content"], R.SYSTEM_CLOSED)
        self.assertNotIn("Passage", user["content"])


@unittest.skipUnless(HAVE_UZ, "Belebele ma'lumoti yo'q")
class TestBuildItems(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = raw_rows(RAW_UZ)
        cls.ds = json.load(open(DS_UZ, encoding="utf-8"))
        cls.corpus = {d["id"]: d["text"] for d in cls.ds["corpus"]}

    def test_qid_is_row_index_gold_passage(self):
        # b{i} = savol tilidagi xom faylning i-qatori: to'plamdagi to'g'ri matn = qatorning flores_passage
        for q in self.ds["queries"]:
            r = self.rows[int(q["id"][1:])]
            self.assertEqual(self.corpus[q["relevant"][0]].strip(), r["flores_passage"].strip(), q["id"])
            self.assertEqual(q["text"].strip(), r["question"].strip(), q["id"])

    def test_oracle(self):
        items = quiet(R.build_items, make_args(mode="oracle", dataset=DS_UZ))
        self.assertEqual(len(items), 900)
        self.assertEqual([it["qid"] for it in items[:3]], ["b000", "b001", "b002"])
        for it in items[::37]:
            r = self.rows[int(it["qid"][1:])]
            self.assertEqual(it["passages"][0][1].strip(), r["flores_passage"].strip())
            self.assertEqual(it["options"], [r[f"mc_answer{j}"].strip() for j in range(1, 5)])
            self.assertEqual(it["gold"], int(r["correct_answer_num"]))
            self.assertIn(it["gold"], (1, 2, 3, 4))
            self.assertTrue(it["gold_in_context"])

    def test_closed_and_limit(self):
        items = quiet(R.build_items, make_args(mode="closed"))
        self.assertEqual(len(items), 900)
        self.assertTrue(all(it["passages"] == [] and it["gold_in_context"] is None for it in items))
        items = quiet(R.build_items, make_args(mode="closed", limit=5))
        self.assertEqual([it["qid"] for it in items], [f"b{i:03d}" for i in range(5)])

    def test_mode_requirements(self):
        with self.assertRaises(SystemExit):
            quiet(R.build_items, make_args(mode="oracle"))
        with self.assertRaises(SystemExit):
            quiet(R.build_items, make_args(mode="retrieval", dataset=DS_UZ))
        with self.assertRaises(SystemExit):
            quiet(R.build_items, make_args(mode="retrieval", dataset=DS_UZ, results=RES_UZ,
                                           entry="rerankers/bge", k=4))
        with self.assertRaises(SystemExit):
            R.belebele_rows("../etc")

    @unittest.skipUnless(os.path.exists(RES_UZ), "natija fayli yo'q")
    def test_retrieval_k(self):
        pq = R.load_entry(RES_UZ, "rerankers/bge")
        for k in (1, 2, 3):
            items = quiet(R.build_items, make_args(mode="retrieval", dataset=DS_UZ, results=RES_UZ,
                                                   entry="rerankers/bge", k=k))
            for it in items[:50]:
                self.assertEqual([p for p, _ in it["passages"]], pq[it["qid"]]["top3"][:k])
                self.assertEqual(it["gold_in_context"], (pq[it["qid"]]["rank"] or 99) <= k)
        with self.assertRaises(SystemExit):
            R.load_entry(RES_UZ, "rerankers/yoq")

    @unittest.skipUnless(HAVE_RU, "rus_Cyrl xom fayli yo'q")
    def test_cross_lingual_id_lang(self):
        ru = raw_rows(RAW_RU)
        uz_by_key = {R.row_key(r): r for r in self.rows}
        ds_path = os.path.join(DATA, "belebele_cross_rus_Cyrl__uzn_Latn.json")
        if not os.path.exists(ds_path):
            self.skipTest("cross to'plam yo'q")
        # --id-lang siz: ruscha savollar o'zbekcha qatorlarga mos kelmaydi -> to'xtashi kerak
        with self.assertRaises(SystemExit):
            quiet(R.build_items, make_args(mode="oracle", dataset=ds_path))
        items = quiet(R.build_items, make_args(mode="oracle", dataset=ds_path, id_lang="rus_Cyrl"))
        self.assertEqual(len(items), 900)
        for it in items[::53]:
            i = int(it["qid"][1:])
            uzr = uz_by_key[R.row_key(ru[i])]
            self.assertEqual(it["question"], uzr["question"].strip())  # LLM o'zbekcha savolni ko'radi
            self.assertEqual(it["gold"], int(uzr["correct_answer_num"]))
            self.assertEqual(it["passages"][0][1].strip(), uzr["flores_passage"].strip())


@unittest.skipUnless(HAVE_UZ, "Belebele ma'lumoti yo'q")
class TestMainResume(unittest.TestCase):
    """main() ni soxta Ollama bilan: davom ettirish, sozlama nazorati, xatolar."""

    def setUp(self):
        self.calls = []
        self.fail_qids = set()
        self.orig = R.ask_ollama

        self.extra = {}

        def fake(messages, model, host, num_ctx, num_predict):
            u = messages[-1]["content"]
            self.calls.append(u)
            if any(f"\n1) {o}\n" in u for o in self.fail_qids):
                raise RuntimeError("soxta xato")
            return {"message": {"content": "2"}, "prompt_eval_count": 100, "eval_count": 1, **self.extra}
        R.ask_ollama = fake
        self.tmp = tempfile.TemporaryDirectory()
        self.out = os.path.join(self.tmp.name, "sub", "c.jsonl")

    def tearDown(self):
        R.ask_ollama = self.orig
        self.tmp.cleanup()

    def run_main(self, *extra):
        quiet(R.main, ["--mode", "closed", "--model", "fake", "--workers", "2", "--out", self.out, *extra])
        with open(self.out[:-6] + "_summary.json") as f:
            return json.load(f)

    def test_resume_and_config_guard(self):
        s = self.run_main("--limit", "4")
        self.assertEqual((s["n"], s["n_target"], len(self.calls)), (4, 4, 4))
        s = self.run_main("--limit", "4")
        self.assertEqual(len(self.calls), 4)  # hammasi keshdan
        s = self.run_main("--limit", "6")
        self.assertEqual((s["n"], len(self.calls)), (6, 6))
        with self.assertRaises(SystemExit):
            self.run_main("--limit", "6", "--num-predict", "4")
        # chala qator: keyingi ishga tushirishda shu savol qayta so'raladi, fayl buzilmaydi
        with open(self.out, "a") as f:
            f.write('{"qid": "b006", "pre')
        s = self.run_main("--limit", "8")
        self.assertEqual((s["n"], len(self.calls)), (8, 8))
        self.assertEqual(sorted(quiet(R.load_cache, self.out)), [f"b{i:03d}" for i in range(8)])

    def test_failed_items_not_cached(self):
        rows = raw_rows(RAW_UZ)
        self.fail_qids = {rows[1]["mc_answer1"].strip()}
        s = self.run_main("--limit", "3")
        self.assertEqual((s["n"], s["missing"], s["errors_this_run"]), (2, 1, 1))
        self.fail_qids = set()
        s = self.run_main("--limit", "3")
        self.assertEqual((s["n"], s["missing"], s["errors_this_run"]), (3, 0, 0))

    def test_bad_args(self):
        with self.assertRaises(SystemExit):
            self.run_main("--limit", "-1")

    def test_server_sec_va_throughput(self):
        self.extra = {"prompt_eval_duration": 2_000_000_000, "eval_duration": 500_000_000, "done_reason": "stop"}
        s = self.run_main("--limit", "3")
        self.assertAlmostEqual(s["mean_server_sec_per_q"], 2.5)
        self.assertEqual(s["n_done_this_run"], 3)
        self.assertIsNotNone(s["throughput_sec_per_q"])
        self.assertIn("mean_sec_per_q", s)
        self.assertEqual(s["finish_reason_counts"], {"stop": 3})
        self.assertEqual((s["workers"], s["stale_requeried_this_run"]), (2, 0))
        recs = quiet(R.load_cache, self.out)
        self.assertEqual(recs["b000"]["server_sec"], 2.5)
        self.assertIsNone(recs["b000"]["config"]["reasoning"])  # ollama: cfg o'zgarmagan
        thr = s["throughput_sec_per_q"]
        s = self.run_main("--limit", "3")  # hammasi keshdan: oldingi ishga tushirishning vaqt maydonlari saqlanadi
        self.assertEqual(s["n_done_this_run"], 3)
        self.assertEqual(s["throughput_sec_per_q"], thr)
        self.assertIn("timing_note", s)
        self.assertAlmostEqual(s["mean_server_sec_per_q"], 2.5)
        os.remove(self.out[:-6] + "_summary.json")  # oldingi xulosa yo'q bo'lsa: throughput yo'q (wall / 0 emas)
        s = self.run_main("--limit", "3")
        self.assertEqual(s["n_done_this_run"], 0)
        self.assertIsNone(s["throughput_sec_per_q"])
        self.assertNotIn("timing_note", s)

    def test_bosh_javob_keshlanmaydi(self):
        # think=False e'tiborsiz qolsa: content bo'sh, matn thinking da -> XATO, keshga yozilmaydi, qayta so'raladi
        self.extra = {"message": {"content": "", "thinking": "o'ylayapman..."}, "done_reason": "length"}
        s = self.run_main("--limit", "2")
        self.assertEqual((s["n"], s["errors_this_run"]), (0, 2))
        self.assertEqual(quiet(R.load_cache, self.out), {})
        self.extra = {}
        s = self.run_main("--limit", "2")
        self.assertEqual((s["n"], s["errors_this_run"], len(self.calls)), (2, 0, 4))
        self.assertIsNone(quiet(R.load_cache, self.out)["b000"]["thinking_chars"])

    def test_eskirgan_kontekst_qayta_soraladi(self):
        self.run_main("--limit", "4")
        self.assertEqual(len(self.calls), 4)
        with open(self.out, encoding="utf-8") as f:
            lines = [json.loads(x) for x in f]
        lines[1]["passages"] = ["eski_p"]   # natija fayli o'zgargan: boshqa top-k
        lines[2]["ctx_sha1"] = "eski_xesh"  # korpus matni o'zgargan
        with open(self.out, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in lines)
        buf = io.StringIO()
        with redirect_stdout(buf):
            R.main(["--mode", "closed", "--model", "fake", "--workers", "2", "--out", self.out, "--limit", "4"])
        self.assertIn("OGOHLANTIRISH: 2 savolda keshdagi matnlar", buf.getvalue())
        self.assertEqual(len(self.calls), 6)  # faqat 2 ta eskirgan savol qayta so'raldi
        with open(self.out[:-6] + "_summary.json") as f:
            s = json.load(f)
        self.assertEqual((s["n"], s["stale_requeried_this_run"], s["n_done_this_run"]), (4, 2, 2))
        recs = quiet(R.load_cache, self.out)  # yangi qator eskisini bosib o'tadi
        self.assertEqual(recs["b001"]["passages"], [])
        self.assertEqual(R.stale_qids(recs, quiet(R.build_items, make_args(mode="closed", limit=4))), [])
        self.run_main("--limit", "4")
        self.assertEqual(len(self.calls), 6)  # endi hammasi keshdan


@unittest.skipUnless(HAVE_UZ, "Belebele ma'lumoti yo'q")
class TestMainOpenRouter(unittest.TestCase):
    """--backend openrouter: soxta openrouter_chat bilan (tarmoq va kalit ishlatilmaydi)."""

    def setUp(self):
        import api_modellar as am
        self.am = am
        self.calls = []
        self.empty_for = set()

        def fake(messages, model, max_tokens=512, temperature=0.0, seed=0, reasoning_effort=None, log_op="chat",
                 **kw):
            u = messages[-1]["content"]
            self.calls.append({"reasoning_effort": reasoning_effort, "max_tokens": max_tokens})
            if any(f"\n1) {o}\n" in u for o in self.empty_for):
                raise am.ApiXato("openrouter chat: bo'sh javob (finish_reason=length, reasoning_tokens=16)")
            return {"text": "2", "finish_reason": "stop", "reasoning_tokens": None, "cost": 0.001,
                    "usage": {"prompt_tokens": 90, "completion_tokens": 1}, "model": model, "provider": "Prov",
                    "id": "gen-x"}
        p = mock.patch.object(am, "openrouter_chat", side_effect=fake)
        p.start()
        self.addCleanup(p.stop)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = os.path.join(self.tmp.name, "or.jsonl")

    def run_main(self, *extra):
        buf = io.StringIO()
        with redirect_stdout(buf):
            R.main(["--mode", "closed", "--backend", "openrouter", "--model", "x/y", "--workers", "2",
                    "--out", self.out, *extra])
        with open(self.out[:-6] + "_summary.json") as f:
            return json.load(f), buf.getvalue()

    def test_standart_reasoning_none_va_bosh_javob_keshlanmaydi(self):
        rows = raw_rows(RAW_UZ)
        self.empty_for = {rows[1]["mc_answer1"].strip()}
        s, _ = self.run_main("--limit", "3")
        self.assertTrue(all(c["reasoning_effort"] == "none" for c in self.calls))
        self.assertEqual(s["config"]["reasoning"], "none")
        self.assertEqual((s["n"], s["missing"], s["errors_this_run"]), (2, 1, 1))
        recs = quiet(R.load_cache, self.out)
        self.assertNotIn("b001", recs)  # bo'sh javob "noto'g'ri" deb keshlanmadi
        self.assertEqual((recs["b000"]["finish_reason"], recs["b000"]["served_by"]), ("stop", "Prov"))
        self.assertIn("reasoning_tokens", recs["b000"])
        self.empty_for = set()
        s, _ = self.run_main("--limit", "3")
        self.assertEqual((s["n"], s["errors_this_run"], len(self.calls)), (3, 0, 4))  # faqat b001 qayta
        self.assertAlmostEqual(s["total_cost_usd"], 0.003)
        # model standarti (reasoning maydoni yuborilmaydi) - boshqa sozlama, eski kesh bilan aralashmaydi
        with self.assertRaises(SystemExit):
            self.run_main("--limit", "3", "--reasoning", "default", "--num-predict", "2048")

    def test_reasoning_default_va_ogohlantirish(self):
        s, out = self.run_main("--limit", "2", "--reasoning", "default")
        self.assertIsNone(s["config"]["reasoning"])
        self.assertTrue(all(c["reasoning_effort"] is None for c in self.calls))
        self.assertIn("OGOHLANTIRISH: fikrlash o'chirilmagan", out)
        s, out = self.run_main("--limit", "2", "--reasoning", "default")  # eski (None) kesh bilan mos
        self.assertEqual(len(self.calls), 2)
        os.remove(self.out)
        s, out = self.run_main("--limit", "1", "--reasoning", "low", "--num-predict", "2048")
        self.assertEqual(self.calls[-1], {"reasoning_effort": "low", "max_tokens": 2048})
        self.assertNotIn("fikrlash o'chirilmagan", out)


if __name__ == "__main__":
    unittest.main()
