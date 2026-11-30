"""compare_uz_retrieval.py yadrosi uchun testlar (CPU, model yuklanmaydi).

Tekshiriladi: evaluate_scores(positive_only), bo'sh nomzodlar ro'yxati (rerank sikli, mxbai, isitish),
atomar JSON saqlash, xato bergan reranker/embedderdan keyin xotira bo'shatish, batch hajmini uzatish,
Qwen3Reranker'da faqat tanani kesish (suffix saqlanadi).

Ishga tushirish (loyiha papkasidan):
    .venv/bin/python -m unittest discover -s tests -v
"""
import contextlib
import io
import json
import os
import sys
import tempfile
import time
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import compare_uz_retrieval as cur  # noqa: E402

def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


CORPUS = [{"id": "d1", "text": "Toshkent O'zbekiston poytaxti"},
          {"id": "d2", "text": "Samarqand qadimiy shahar"},
          {"id": "d3", "text": "Amudaryo katta daryo"}]


class TestEvaluateScores(unittest.TestCase):
    def setUp(self):
        self.queries = [{"id": "q1", "text": "a", "relevant": ["d3"]},
                        {"id": "q2", "text": "b", "relevant": ["d2"]}]
        # q1: faqat d1 musbat, to'g'ri javob (d3) 0 ball; q2: hammasi 0
        self.scores = np.array([[0.5, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32)

    def test_positive_only_nol_balllarni_chiqaradi(self):
        avg, per_q, rankings = cur.evaluate_scores(self.scores, self.queries, CORPUS, positive_only=True)
        self.assertEqual(rankings, [["d1"], []])
        self.assertEqual(avg["nDCG@10"], 0.0)
        self.assertEqual(per_q[1]["R@10"], 0.0)

    def test_positive_only_siz_indeks_tartibida_toldiradi(self):
        avg, per_q, rankings = cur.evaluate_scores(self.scores, self.queries, CORPUS, positive_only=False)
        self.assertEqual(rankings, [["d1", "d2", "d3"], ["d1", "d2", "d3"]])
        # tasodifiy "topilish": q1 da d3 3-o'rinda, q2 da d2 2-o'rinda
        self.assertGreater(avg["nDCG@10"], 0.0)

    def test_manfiy_ball_ham_chiqariladi(self):
        sc = np.array([[-0.1, 0.2, 0.0]], dtype=np.float32)
        _, _, rankings = cur.evaluate_scores(sc, self.queries[:1], CORPUS, positive_only=True)
        self.assertEqual(rankings, [["d2"]])


class FakeReranker:
    """score() ga kelgan nomzodlarni yozib boradi; ball = matn uzunligi (uzunroq = yuqori)."""

    def __init__(self, hf=None, device=None, batch_size=None, fail=False):
        self.calls, self.batch_size, self.fail = [], batch_size, fail

    def score(self, query, docs):
        if self.fail:
            raise RuntimeError("MPS backend out of memory (soxta)")
        if not docs:
            raise ValueError("bo'sh ro'yxat rerankerga berilmasligi kerak")
        self.calls.append((query, list(docs)))
        return [float(len(d)) for d in docs]


class TestRerankQueries(unittest.TestCase):
    def setUp(self):
        self.texts = {d["id"]: d["text"] for d in CORPUS}
        self.queries = [{"id": "q1", "text": "x", "relevant": ["d1"]},
                        {"id": "q2", "text": "y", "relevant": ["d3"]},
                        {"id": "q3", "text": "z", "relevant": ["d2"]}]

    def test_bosh_nomzodlar_rerankerga_berilmaydi(self):
        base_rank = [[], ["d2", "d3", "d1"], ["d3"]]
        rr = FakeReranker()
        with mock.patch.object(cur, "free_memory"):
            per_q, rankings, n_nan, elapsed, mem = cur.rerank_queries(
                rr, self.queries, base_rank, self.texts, top_k=2, device="cpu", free_every=0)
        self.assertEqual(len(rr.calls), 2)  # q1 (bo'sh) chaqirilmadi
        self.assertEqual(rankings[0], [])
        self.assertEqual(per_q[0]["nDCG@10"], 0.0)
        # q2: top-2 (d2, d3) uzunlik bo'yicha qayta tartiblanadi, d1 (top_k dan tashqari) oxirida qoladi
        self.assertEqual(rankings[1], ["d2", "d3", "d1"] if len(self.texts["d2"]) > len(self.texts["d3"])
                         else ["d3", "d2", "d1"])
        self.assertEqual(rankings[1][-1], "d1")
        self.assertEqual(n_nan, 0)
        self.assertIsNone(mem)  # CPU da xotira o'lchanmaydi
        self.assertGreaterEqual(elapsed, 0.0)

    def test_davriy_free_memory_vaqtga_kirmaydi(self):
        base_rank = [["d1", "d2"]] * 3
        calls = []

        def slow_free():
            calls.append(1)
            time.sleep(0.3)

        with mock.patch.object(cur, "free_memory", slow_free):
            _, _, _, elapsed, _ = cur.rerank_queries(
                FakeReranker(), self.queries, base_rank, self.texts, top_k=2, device="cpu", free_every=1)
        self.assertEqual(len(calls), 3)
        self.assertLess(elapsed, 0.3)  # 3 x 0.3 s tozalash vaqti o'lchovdan chiqarilgan

    def test_nan_sanaladi(self):
        class NanRR(FakeReranker):
            def score(self, query, docs):
                return [float("nan")] * len(docs)

        with mock.patch.object(cur, "free_memory"):
            _, _, n_nan, _, _ = cur.rerank_queries(
                NanRR(), self.queries[:1], [["d1", "d2"]], self.texts, top_k=2, device="cpu", free_every=0)
        self.assertEqual(n_nan, 2)


class TestMxbaiBosh(unittest.TestCase):
    def test_bosh_docs_rank_chaqirilmaydi(self):
        rr = cur.MxbaiReranker.__new__(cur.MxbaiReranker)
        rr.m = mock.Mock()
        rr.m.rank.side_effect = ValueError("Input 'k' must be positive")
        rr.batch_size = 20
        self.assertEqual(rr.score("savol", []), [])
        rr.m.rank.assert_not_called()

    def test_batch_size_rank_ga_uzatiladi(self):
        rr = cur.MxbaiReranker.__new__(cur.MxbaiReranker)
        rr.m = mock.Mock()
        rr.m.rank.return_value = [mock.Mock(index=1, score=0.9), mock.Mock(index=0, score=0.1)]
        rr.batch_size = 20
        self.assertEqual(rr.score("q", ["a", "b"]), [0.1, 0.9])
        self.assertEqual(rr.m.rank.call_args.kwargs["batch_size"], 20)
        self.assertEqual(rr.m.rank.call_args.kwargs["top_k"], 2)


class TestMxbaiForwardPatch(unittest.TestCase):
    """patch_mxbai_forward: logits_to_keep=1 + use_cache=False bilan ball kutubxonaning asl forward'i bilan bir xil
    bo'lishi kerak (chap padding'li batch). Kichik tasodifiy Qwen2 (CPU, bir necha KB) - haqiqiy model yuklanmaydi."""

    def test_scores_match_library_forward(self):
        import types
        try:
            import torch
            from transformers import Qwen2Config, Qwen2ForCausalLM
            from mxbai_rerank.mxbai_rerank_v2 import MxbaiRerankV2
        except ImportError as e:  # pragma: no cover
            self.skipTest(str(e))
        torch.manual_seed(0)
        cfg = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
                          tie_word_embeddings=True)
        model = Qwen2ForCausalLM(cfg).eval()
        m = MxbaiRerankV2.__new__(MxbaiRerankV2)
        object.__setattr__(m, "model", model)
        object.__setattr__(m, "yes_loc", 16)
        object.__setattr__(m, "no_loc", 15)
        object.__setattr__(m, "tokenizer", types.SimpleNamespace(padding_side="left"))
        # chap padding: har xil uzunlikdagi 3 qator, pad=0, mask=0
        lens = [9, 4, 12]
        L = max(lens)
        ids = torch.zeros(3, L, dtype=torch.long)
        mask = torch.zeros(3, L, dtype=torch.long)
        for i, n in enumerate(lens):
            ids[i, L - n:] = torch.randint(1, 64, (n,))
            mask[i, L - n:] = 1
        with torch.inference_mode():
            ref = MxbaiRerankV2.forward(m, input_ids=ids, attention_mask=mask)
            cur.patch_mxbai_forward(m)
            self.assertIn("forward", vars(m))  # instance forward predict()/self.forward() da ishlatiladi
            got = m.forward(input_ids=ids, attention_mask=mask)
        self.assertEqual(got.logits.shape, ref.logits.shape)
        self.assertTrue(torch.allclose(got.logits, ref.logits, atol=1e-5), (got.logits, ref.logits))
        self.assertTrue(torch.equal(got.predictions, ref.predictions))
        self.assertIsNone(got.loss)

    def test_requires_left_padding(self):
        import types
        try:
            from mxbai_rerank.mxbai_rerank_v2 import MxbaiRerankV2
        except ImportError as e:  # pragma: no cover
            self.skipTest(str(e))
        m = MxbaiRerankV2.__new__(MxbaiRerankV2)
        object.__setattr__(m, "tokenizer", types.SimpleNamespace(padding_side="right"))
        with self.assertRaises(AssertionError):
            cur.patch_mxbai_forward(m)


class TestAtomicSave(unittest.TestCase):
    def test_yozadi_va_tmp_qoldirmaydi(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "natija.json")
            cur.save_results_atomic({"embedders": {"a": {"x": "o'zbek"}}, "rerankers": {}}, p)
            self.assertEqual(read_json(p)["embedders"]["a"]["x"], "o'zbek")
            self.assertEqual(os.listdir(d), ["natija.json"])

    def test_xatoda_eski_fayl_saqlanadi(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "natija.json")
            cur.save_results_atomic({"embedders": {"eski": 1}}, p)
            with self.assertRaises(TypeError):
                cur.save_results_atomic({"embedders": {"yangi": object()}}, p)  # JSON ga o'girilmaydi
            self.assertEqual(read_json(p), {"embedders": {"eski": 1}})
            self.assertEqual(os.listdir(d), ["natija.json"])


class FakeTok:
    """Bo'sh joy bo'yicha tokenlovchi (HF tokenizer interfeysining kerakli qismi)."""

    def __init__(self):
        self.vocab = {}

    def encode(self, text, add_special_tokens=False):
        return [self.vocab.setdefault(w, len(self.vocab) + 1) for w in text.split()]

    def __call__(self, texts, padding=False, truncation=False, add_special_tokens=True,
                 return_attention_mask=True, max_length=None):
        ids = [self.encode(t) for t in texts]
        if truncation and max_length is not None:
            ids = [x[:max_length] for x in ids]
        return {"input_ids": ids}


class TestQwen3Kesish(unittest.TestCase):
    def setUp(self):
        self.rr = cur.Qwen3Reranker.__new__(cur.Qwen3Reranker)
        self.rr.tok = FakeTok()
        self.rr._init_template(max_len=60)

    def test_uzun_hujjatda_suffix_saqlanadi(self):
        ids = self.rr.build_input_ids("poytaxt qayer", ["qisqa hujjat", " ".join(f"so'z{i}" for i in range(500))])
        sfx, pfx = self.rr.suffix_ids, self.rr.prefix_ids
        self.assertTrue(sfx)
        for x in ids:
            self.assertEqual(x[:len(pfx)], pfx)
            self.assertEqual(x[-len(sfx):], sfx)  # ball shu oxirgi tokendan o'qiladi
            self.assertLessEqual(len(x), 60)
        self.assertEqual(len(ids[1]), 60)

    def test_qisqa_hujjat_kesilmaydi(self):
        ids = self.rr.build_input_ids("q", ["bir ikki uch"])[0]
        body = self.rr.tok.encode(f"<Instruct>: {self.rr.INSTRUCTION}\n<Query>: q\n<Document>: bir ikki uch")
        self.assertEqual(ids, self.rr.prefix_ids + body + self.rr.suffix_ids)


class TestLoadRerankerBatch(unittest.TestCase):
    def test_custom_loaderga_batch_size_uzatiladi(self):
        import qoshimcha_yuklovchilar as qy
        with mock.patch.dict(qy.CUSTOM_RERANKERS, {"Fake": FakeReranker}):
            cfg = {"type": "custom", "loader": "Fake", "hf": "x"}
            self.assertEqual(cur.load_reranker(cfg, "cpu", batch_size=20).batch_size, 20)
            self.assertIsNone(cur.load_reranker(cfg, "cpu").batch_size)  # None -> klass standarti

    def test_crossencoder_standart_32(self):
        with mock.patch("sentence_transformers.CrossEncoder") as ce:
            rr = cur.CrossEncoderReranker("x", "cpu")
            self.assertEqual(rr.batch_size, 32)
            rr = cur.CrossEncoderReranker("x", "cpu", batch_size=20)
            ce.return_value.predict.return_value = [0.5]
            rr.score("q", ["d"])
            self.assertEqual(ce.return_value.predict.call_args.kwargs["batch_size"], 20)


class TestMainIntegratsiya(unittest.TestCase):
    """main(): leksik modellar + soxta rerankerlar bilan to'liq yo'l (model yuklanmaydi)."""

    def setUp(self):
        import qoshimcha_yuklovchilar as qy
        self.qy = qy
        self.tmp = tempfile.TemporaryDirectory()
        self.data = os.path.join(self.tmp.name, "data.json")
        self.out = os.path.join(self.tmp.name, "out.json")
        queries = [{"id": "q0", "text": "Xorazm vohasi", "relevant": ["d1"]},  # korpus bilan umumiy so'z yo'q
                   {"id": "q1", "text": "Toshkent poytaxti", "relevant": ["d1"]},
                   {"id": "q2", "text": "Samarqand shahar", "relevant": ["d2"]}]
        with open(self.data, "w", encoding="utf-8") as f:
            json.dump({"corpus": CORPUS, "queries": queries}, f)
        self.instances = []

        def make(fail):
            def ctor(hf, device, batch_size=None):
                inst = FakeReranker(hf, device, batch_size=batch_size, fail=fail)
                self.instances.append(inst)
                return inst
            return ctor

        self.patches = [
            mock.patch.dict(qy.CUSTOM_RERANKERS, {"FakeOk": make(False), "FakeFail": make(True)}),
            mock.patch.dict(cur.RERANKERS, {
                "fake_fail": {"type": "custom", "loader": "FakeFail", "hf": "fake/fail"},
                "fake_ok": {"type": "custom", "loader": "FakeOk", "hf": "fake/ok"}}),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def run_main(self, *argv):
        buf = io.StringIO()
        with mock.patch.object(sys, "argv", ["compare_uz_retrieval.py", *argv]), \
                contextlib.redirect_stdout(buf):
            cur.main()
        return buf.getvalue()

    def test_bosh_nomzod_xato_reranker_va_saqlash(self):
        frees = []
        with mock.patch.object(cur, "free_memory", lambda: frees.append(1)):
            out = self.run_main("--data", self.data, "--models", "tfidf", "--rerank", "--rerank-base", "tfidf",
                                "--rerankers", "fake_fail", "fake_ok", "--device", "cpu", "--out", self.out)
        self.assertIn("XATO: RuntimeError", out)          # birinchi reranker yiqildi
        self.assertIn("=> nDCG@10=", out)                  # har model tugashi bilan qator chiqadi
        res = read_json(self.out)
        self.assertNotIn("fake_fail", res["rerankers"])
        ok = res["rerankers"]["fake_ok"]
        self.assertEqual(ok["batch_size"], 20)             # --rr-batch-size standarti
        self.assertIsNone(ok["mem_gb"])
        self.assertEqual(ok["per_query"]["q0"]["rank"], None)
        self.assertEqual(ok["per_query"]["q1"]["rank"], 1)
        # isitish q0 (bo'sh) emas, birinchi bo'sh bo'lmagan ro'yxat (q1) bilan; q0 rerankerga berilmagan
        ok_inst = [i for i in self.instances if not i.fail][0]
        self.assertEqual(ok_inst.calls[0][0], "Toshkent poytaxti")
        self.assertNotIn("Xorazm vohasi", [c[0] for c in ok_inst.calls])
        self.assertGreaterEqual(len(frees), 2)             # har reranker (xato bergani ham) keyin bo'shatiladi
        self.assertFalse(os.path.exists(self.out + ".tmp"))

    def test_rr_batch_size_0_klass_standarti(self):
        with mock.patch.object(cur, "free_memory"):
            self.run_main("--data", self.data, "--models", "bm25", "--rerank", "--rerank-base", "bm25",
                          "--rerankers", "fake_ok", "--rr-batch-size", "0", "--device", "cpu", "--out", self.out)
        res = read_json(self.out)
        self.assertIsNone(res["rerankers"]["fake_ok"]["batch_size"])
        self.assertIn("bm25", res["embedders"])

    def test_embedder_xatosidan_keyin_davom_etadi_va_bosqichma_bosqich_saqlaydi(self):
        frees, saved = [], []
        real_save = cur.save_results_atomic

        def boom(*a, **k):
            raise RuntimeError("encode yiqildi")

        def spy_save(results, path):
            saved.append(sorted(results["embedders"]))
            real_save(results, path)

        with mock.patch.dict(cur.EMBEDDERS, {"fake_emb": {"hf": "fake/emb"}}), \
                mock.patch.object(cur, "embed_rank", boom), \
                mock.patch.object(cur, "free_memory", lambda: frees.append(1)), \
                mock.patch.object(cur, "save_results_atomic", spy_save):
            out = self.run_main("--data", self.data, "--models", "tfidf", "fake_emb", "bm25",
                                "--device", "cpu", "--out", self.out)
        self.assertIn("XATO: RuntimeError: encode yiqildi", out)
        self.assertEqual(len(frees), 1)                    # faqat neyron model uchun (leksik uchun emas)
        self.assertEqual(saved[:2], [["tfidf"], ["bm25", "tfidf"]])  # har modeldan keyin saqlandi
        res = read_json(self.out)
        self.assertEqual(sorted(res["embedders"]), ["bm25", "tfidf"])


    def test_emb_batch_size_uzatiladi_va_yoziladi(self):
        seen = []

        def fake_rank(name, cfg, queries, corpus, device, batch_size=16):
            seen.append(batch_size)
            return np.zeros((len(queries), len(corpus)), dtype=np.float32), 0.0

        with mock.patch.dict(cur.EMBEDDERS, {"fake_emb": {"hf": "fake/emb"}}), \
                mock.patch.object(cur, "embed_rank", fake_rank), mock.patch.object(cur, "free_memory"):
            self.run_main("--data", self.data, "--models", "fake_emb", "bm25", "--device", "cpu", "--out", self.out)
            res = read_json(self.out)
            self.assertEqual(seen, [16])                                    # standart 16 (eski natijalar)
            self.assertEqual(res["embedders"]["fake_emb"]["emb_batch_size"], 16)
            self.assertNotIn("emb_batch_size", res["embedders"]["bm25"])    # leksik modelga yozilmaydi
            self.assertIn("pytorch_cuda_alloc_conf", res["env"])
            self.run_main("--data", self.data, "--models", "fake_emb", "--emb-batch-size", "2",
                          "--device", "cpu", "--out", self.out)
            self.assertEqual(seen, [16, 2])
            self.assertEqual(read_json(self.out)["embedders"]["fake_emb"]["emb_batch_size"], 2)

    def test_st_wrapper_batch_size_encode_ga_uzatiladi(self):
        w = cur._STWrapper.__new__(cur._STWrapper)
        w.cfg, w.m = {"q_prompt": "query"}, mock.Mock()
        w.encode(["a"], "query", batch_size=2)
        self.assertEqual(w.m.encode.call_args.kwargs["batch_size"], 2)
        w.encode(["a"], "document")
        self.assertEqual(w.m.encode.call_args.kwargs["batch_size"], 16)


class TestYangiYozuvlar(unittest.TestCase):
    def test_yangi_yozuvlar_va_eskilari_ozgarmagan(self):
        E = cur.EMBEDDERS
        self.assertEqual(E["e5_small_uz_512"]["max_seq_length"], 512)
        self.assertEqual(E["minilm_uz_512"]["max_seq_length"], 512)
        self.assertNotIn("max_seq_length", E["e5_small_uz"])
        self.assertNotIn("max_seq_length", E["minilm_uz"])
        # Qwen rasmiy shabloni: "Instruct: {}\nQuery:" (oxirida bo'sh joy yo'q), hujjatga ko'rsatma yo'q
        for k in ("qwen3_4b_off", "qwen3_0.6b_off"):
            self.assertEqual(E[k]["q_prefix"], "Instruct: Retrieval the relevant passage for the given query\nQuery:")
            self.assertNotIn("q_prompt", E[k])
            self.assertNotIn("d_prefix", E[k])
        self.assertEqual(E["qwen3_4b"]["q_prompt"], "query")
        self.assertEqual((E["gemma2_ret"]["q_prompt"], E["gemma2_ret"]["d_prompt"]),
                         ("Retrieval-query", "Retrieval-document"))
        self.assertEqual(E["gemma2"]["q_prompt"], "QuestionAnswering")
        self.assertTrue(E["e5_instruct_web"]["q_prefix"].endswith("\nQuery: "))
        self.assertIn("Given a question", E["e5_instruct"]["q_prefix"])


if __name__ == "__main__":
    unittest.main()
