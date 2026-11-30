"""api_modellar.py uchun testlar. Tarmoq ISHLATILMAYDI: urllib.request.urlopen mock qilinadi,
so'rov tanasi/sarlavhalari tekshiriladi va soxta javoblar beriladi (faqat unittest; pytest bilan ham ishlaydi).

Ishga tushirish (loyiha papkasidan):
    .venv/bin/python -m unittest tests.test_api_modellar -v
    # yoki: .venv/bin/python tests/test_api_modellar.py
"""
import contextlib
import email.message
import io
import json
import os
import sys
import tempfile
import unittest
import urllib.error
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import api_modellar as am  # noqa: E402

ALL_KEYS = ["OPENAI_API_KEY", "COHERE_API_KEY", "CO_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY",
            "VOYAGE_API_KEY", "JINA_API_KEY", "OPENROUTER_API_KEY"]


def env(**kw):
    """Faqat berilgan API kalitlari o'rnatilgan muhit (qolgan API kalitlari olib tashlanadi)."""
    base = {k: v for k, v in os.environ.items() if k not in ALL_KEYS}
    base.update(kw)
    return mock.patch.dict(os.environ, base, clear=True)


class FakeResp:
    def __init__(self, obj):
        self._raw = json.dumps(obj).encode("utf-8")

    def read(self):
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def http_error(code, body=b"{}", headers=None):
    msg = email.message.Message()
    for k, v in (headers or {}).items():
        msg[k] = v
    return urllib.error.HTTPError("https://x.test", code, "err", msg, io.BytesIO(body))


class FakeServer:
    """urlopen o'rnini bosuvchi: har bir so'rovni yozib oladi va handler(payload) javobini qaytaradi."""

    def __init__(self, handler):
        self.handler = handler
        self.requests = []

    def __call__(self, req, timeout=None):
        payload = json.loads(req.data.decode("utf-8"))
        self.requests.append({"url": req.full_url, "headers": dict(req.header_items()),
                              "method": req.get_method(), "payload": payload})
        out = self.handler(payload)
        if isinstance(out, Exception):
            raise out
        return FakeResp(out)

    def header(self, i, name):
        # urllib sarlavha nomini capitalize() qiladi: "x-goog-api-key" -> "X-goog-api-key"
        return self.requests[i]["headers"].get(name.capitalize())


def vec_for(text, dim=4):
    """Matnga bog'liq deterministik (normallanmagan) vektor."""
    rng = np.random.default_rng(abs(hash(text)) % (2 ** 32))
    return (rng.normal(size=dim) * 5).tolist()


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cache = self.tmp.name
        p = mock.patch.object(am.time, "sleep")
        self.sleep = p.start()
        self.addCleanup(p.stop)
        # Haqiqiy .env fayli (foydalanuvchi kaliti) testlarga ta'sir qilmasin
        p2 = mock.patch.object(am, "DOTENV_PATH", os.path.join(self.cache, "yoq.env"))
        p2.start()
        self.addCleanup(p2.stop)
        self.addCleanup(self.tmp.cleanup)

    @contextlib.contextmanager
    def serve(self, handler):
        srv = FakeServer(handler)
        with mock.patch.object(am.urllib.request, "urlopen", side_effect=srv):
            yield srv

    def assert_unit_float32(self, arr, n):
        self.assertEqual(arr.dtype, np.float32)
        self.assertEqual(arr.shape[0], n)
        np.testing.assert_allclose(np.linalg.norm(arr, axis=1), 1.0, atol=1e-5)


# ---------------------------------------------------------------------------
# Embedding provayderlari
# ---------------------------------------------------------------------------
def openai_like(payload, key="input"):
    texts = payload[key]
    data = [{"object": "embedding", "index": i, "embedding": vec_for(t)} for i, t in enumerate(texts)]
    return {"object": "list", "data": data[::-1],  # tartibni ataylab teskari beramiz
            "model": payload.get("model"), "usage": {"prompt_tokens": 7, "total_tokens": 7}}


class TestOpenAI(Base):
    def test_payload_va_parsing(self):
        with env(OPENAI_API_KEY="sk-test"), self.serve(openai_like) as srv:
            m = am.API_EMBEDDERS["openai_3l"](cache_dir=self.cache)
            out = m.encode(["salom dunyo", "Toshkent poytaxt"], "query")
        r = srv.requests[0]
        self.assertEqual(r["url"], "https://api.openai.com/v1/embeddings")
        self.assertEqual(r["method"], "POST")
        self.assertEqual(srv.header(0, "Authorization"), "Bearer sk-test")
        self.assertEqual(r["payload"], {"model": "text-embedding-3-large",
                                        "input": ["salom dunyo", "Toshkent poytaxt"],
                                        "encoding_format": "float"})
        self.assert_unit_float32(out, 2)
        # index bo'yicha qayta tartiblangan bo'lishi kerak
        exp = am._l2norm([vec_for("salom dunyo"), vec_for("Toshkent poytaxt")])
        np.testing.assert_allclose(out, exp, atol=1e-6)
        self.assertEqual(m.usage_tokens, 7)

    def test_dimensions_va_query_document_kesh_umumiy(self):
        with env(OPENAI_API_KEY="sk-test"), self.serve(openai_like) as srv:
            m = am.OpenAIEmbedder(model="text-embedding-3-small", dim=256, cache_dir=self.cache)
            m.encode(["a"], "query")
            m.encode(["a"], "document")  # OpenAI'da input_type yo'q -> kesh umumiy, qayta chaqirmaydi
        self.assertEqual(len(srv.requests), 1)
        self.assertEqual(srv.requests[0]["payload"]["dimensions"], 256)

    def test_estimate_cost(self):
        self.assertAlmostEqual(am.OpenAIEmbedder().estimate_cost(1_000_000), 0.13)
        self.assertAlmostEqual(am.estimate_cost("openai_3s", 2_000_000), 0.04)


class TestCohere(Base):
    @staticmethod
    def handler(payload):
        return {"id": "x", "embeddings": {"float": [vec_for(t) for t in payload["texts"]]},
                "texts": payload["texts"], "meta": {"billed_units": {"input_tokens": len(payload["texts"])}}}

    def test_payload_input_type(self):
        with env(COHERE_API_KEY="co-test"), self.serve(self.handler) as srv:
            m = am.API_EMBEDDERS["cohere_embed"](cache_dir=self.cache)
            q = m.encode(["savol"], "query")
            d = m.encode(["hujjat 1", "hujjat 2"], "document")
        self.assertEqual(srv.requests[0]["url"], "https://api.cohere.com/v2/embed")
        self.assertEqual(srv.header(0, "Authorization"), "Bearer co-test")
        p0, p1 = srv.requests[0]["payload"], srv.requests[1]["payload"]
        self.assertEqual(p0, {"model": "embed-v5.0-pro", "texts": ["savol"], "input_type": "search_query",
                              "embedding_types": ["float"], "truncate": "END"})
        self.assertEqual(p1["input_type"], "search_document")
        self.assertEqual(p1["texts"], ["hujjat 1", "hujjat 2"])
        self.assert_unit_float32(q, 1)
        self.assert_unit_float32(d, 2)
        self.assertEqual(m.usage_tokens, 3)

    def test_co_api_key_va_96_talik_bolaklar(self):
        texts = [f"matn {i}" for i in range(200)]
        with env(CO_API_KEY="co-alias"), self.serve(self.handler) as srv:
            self.assertTrue(am.CohereEmbedder.available())
            out = am.CohereEmbedder(cache_dir=self.cache).encode(texts, "document")
        self.assertEqual([len(r["payload"]["texts"]) for r in srv.requests], [96, 96, 8])
        self.assertEqual(srv.header(0, "Authorization"), "Bearer co-alias")
        np.testing.assert_allclose(out[150], am._l2norm(vec_for("matn 150"))[0], atol=1e-6)


class TestGemini(Base):
    @staticmethod
    def handler(payload):
        return {"embeddings": [{"values": vec_for(r["content"]["parts"][0]["text"])} for r in payload["requests"]],
                "usageMetadata": {"promptTokenCount": 11}}

    def test_embedding2_prefiks_taskType_yoq(self):
        with env(GEMINI_API_KEY="g-test"), self.serve(self.handler) as srv:
            m = am.API_EMBEDDERS["gemini_embed"](cache_dir=self.cache)
            q = m.encode(["Poytaxt qayer?"], "query")
            d = m.encode(["Toshkent - poytaxt.", "Samarqand"], "document")
        r0 = srv.requests[0]
        self.assertEqual(r0["url"], "https://generativelanguage.googleapis.com/v1beta/models/"
                                    "gemini-embedding-2:batchEmbedContents")
        self.assertNotIn("key=", r0["url"])  # kalit URL'da emas
        self.assertEqual(srv.header(0, "x-goog-api-key"), "g-test")
        self.assertEqual(r0["payload"], {"requests": [{
            "model": "models/gemini-embedding-2",
            "content": {"parts": [{"text": "task: question answering | query: Poytaxt qayer?"}]}}]})
        reqs = srv.requests[1]["payload"]["requests"]
        self.assertEqual(len(reqs), 2)  # har bir matn alohida request (aggregatsiya bo'lmasligi uchun)
        self.assertEqual(reqs[0]["content"]["parts"][0]["text"], "title: none | text: Toshkent - poytaxt.")
        self.assertNotIn("taskType", reqs[0])
        self.assert_unit_float32(q, 1)
        self.assert_unit_float32(d, 2)
        self.assertEqual(m.usage_tokens, 22)

    def test_embedding001_taskType_va_google_api_key(self):
        with env(GOOGLE_API_KEY="g-alias"), self.serve(self.handler) as srv:
            m = am.API_EMBEDDERS["gemini_embed_001"](cache_dir=self.cache, dim=768)
            m.encode(["savol"], "query")
            m.encode(["hujjat"], "document")
        rq = srv.requests[0]["payload"]["requests"][0]
        rd = srv.requests[1]["payload"]["requests"][0]
        self.assertIn("gemini-embedding-001:batchEmbedContents", srv.requests[0]["url"])
        self.assertEqual(srv.header(0, "x-goog-api-key"), "g-alias")
        self.assertEqual(rq["taskType"], "RETRIEVAL_QUERY")
        self.assertEqual(rd["taskType"], "RETRIEVAL_DOCUMENT")
        self.assertEqual(rq["content"]["parts"][0]["text"], "savol")  # prefikssiz
        self.assertEqual(rq["outputDimensionality"], 768)
        self.assertEqual(rq["model"], "models/gemini-embedding-001")

    def test_100_talik_bolaklar(self):
        with env(GEMINI_API_KEY="g"), self.serve(self.handler) as srv:
            am.GeminiEmbedder(cache_dir=self.cache).encode([f"t{i}" for i in range(250)], "document")
        self.assertEqual([len(r["payload"]["requests"]) for r in srv.requests], [100, 100, 50])


class TestVoyage(Base):
    def test_payload_va_parsing(self):
        with env(VOYAGE_API_KEY="pa-test"), self.serve(openai_like) as srv:
            m = am.API_EMBEDDERS["voyage_embed"](cache_dir=self.cache)
            q = m.encode(["savol"], "query")
            m.encode(["hujjat"], "document")
        self.assertEqual(srv.requests[0]["url"], "https://api.voyageai.com/v1/embeddings")
        self.assertEqual(srv.header(0, "Authorization"), "Bearer pa-test")
        self.assertEqual(srv.requests[0]["payload"], {"input": ["savol"], "model": "voyage-4-large",
                                                      "input_type": "query", "truncation": True})
        self.assertEqual(srv.requests[1]["payload"]["input_type"], "document")
        self.assert_unit_float32(q, 1)
        self.assertEqual(m.max_batch_tokens, 72_000)  # 0.6 * 120K (voyage-4-large chegarasi)


class TestJina(Base):
    def test_payload_va_parsing(self):
        with env(JINA_API_KEY="jina_test"), self.serve(openai_like) as srv:
            m = am.API_EMBEDDERS["jina_embed"](cache_dir=self.cache)
            out = m.encode(["birinchi", "ikkinchi"], "query")
            m.encode(["hujjat"], "passage")
        self.assertEqual(srv.requests[0]["url"], "https://api.jina.ai/v1/embeddings")
        self.assertEqual(srv.header(0, "Authorization"), "Bearer jina_test")
        self.assertEqual(srv.requests[0]["payload"], {
            "model": "jina-embeddings-v5-text-small", "input": ["birinchi", "ikkinchi"],
            "task": "retrieval.query", "normalized": True, "embedding_type": "float", "truncate": True})
        self.assertEqual(srv.requests[1]["payload"]["task"], "retrieval.passage")
        np.testing.assert_allclose(out[1], am._l2norm(vec_for("ikkinchi"))[0], atol=1e-6)


# ---------------------------------------------------------------------------
# Rerankerlar
# ---------------------------------------------------------------------------
DOCS = ["Toshkent O'zbekiston poytaxti.", "Olma meva.", "Poytaxt - Toshkent shahri."]
SCORES = [0.9, 0.05, 0.7]


def ranked(key):
    order = sorted(range(len(SCORES)), key=lambda i: -SCORES[i])
    return [{"index": i, "relevance_score": SCORES[i]} for i in order]


class TestRerankers(Base):
    def test_cohere(self):
        resp = {"results": ranked("cohere"), "id": "x", "meta": {"billed_units": {"input_tokens": 50}}}
        with env(COHERE_API_KEY="co"), self.serve(lambda p: resp) as srv:
            rr = am.API_RERANKERS["cohere_rerank"](cache_dir=self.cache)
            s = rr.score("Poytaxt qayer?", DOCS)
        self.assertEqual(srv.requests[0]["url"], "https://api.cohere.com/v2/rerank")
        self.assertEqual(srv.header(0, "Authorization"), "Bearer co")
        self.assertEqual(srv.requests[0]["payload"], {"model": "rerank-v5.0-pro", "query": "Poytaxt qayer?",
                                                      "documents": DOCS, "top_n": 3})
        self.assertEqual(s, SCORES)  # asl hujjat tartibida
        self.assertEqual(rr.usage_tokens, 50)

    def test_voyage(self):
        resp = {"object": "list", "data": ranked("voyage"), "model": "rerank-3", "usage": {"total_tokens": 40}}
        with env(VOYAGE_API_KEY="pa"), self.serve(lambda p: resp) as srv:
            s = am.API_RERANKERS["voyage_rerank"](cache_dir=self.cache).score("Poytaxt qayer?", DOCS)
        self.assertEqual(srv.requests[0]["url"], "https://api.voyageai.com/v1/rerank")
        self.assertEqual(srv.requests[0]["payload"], {"query": "Poytaxt qayer?", "documents": DOCS,
                                                      "model": "rerank-3", "truncation": True})
        self.assertEqual(s, SCORES)

    def test_jina(self):
        resp = {"model": "jina-reranker-v3.5", "object": "list", "results": ranked("jina"),
                "usage": {"total_tokens": 30}}
        with env(JINA_API_KEY="jina"), self.serve(lambda p: resp) as srv:
            s = am.API_RERANKERS["jina_rerank"](cache_dir=self.cache).score("Poytaxt qayer?", DOCS)
        self.assertEqual(srv.requests[0]["url"], "https://api.jina.ai/v1/rerank")
        self.assertEqual(srv.header(0, "Authorization"), "Bearer jina")
        self.assertEqual(srv.requests[0]["payload"], {"model": "jina-reranker-v3.5", "query": "Poytaxt qayer?",
                                                      "documents": DOCS, "top_n": 3, "return_documents": False})
        self.assertEqual(s, SCORES)

    def test_kesh_va_bosh_royxat(self):
        def handler(p):
            return {"results": [{"index": i, "relevance_score": 1.0 / (i + 1)} for i in range(len(p["documents"]))],
                    "meta": {}}
        with env(COHERE_API_KEY="co"), self.serve(handler) as srv:
            rr = am.CohereReranker(cache_dir=self.cache)
            self.assertEqual(rr.score("q", []), [])
            a = rr.score("q", DOCS)
            b = rr.score("q", DOCS)  # keshdan
            rr.score("q", DOCS[:2])  # boshqa nomzodlar to'plami -> yangi chaqiriq
        self.assertEqual(len(srv.requests), 2)
        self.assertEqual(a, b)
        self.assertGreater(rr.usage_tokens, 0)  # meta bo'lmasa taxminiy tokenlar yoziladi

    def test_notogri_index_xato(self):
        resp = {"results": [{"index": 5, "relevance_score": 0.1}]}
        with env(COHERE_API_KEY="co"), self.serve(lambda p: resp):
            with self.assertRaises(am.ApiXato):
                am.CohereReranker(cache_dir=self.cache).score("q", ["bitta"])

    def test_yetishmayotgan_ball_xato(self):
        resp = {"results": [{"index": 0, "relevance_score": 0.1}]}  # 2 hujjatdan faqat 1 tasi
        with env(COHERE_API_KEY="co"), self.serve(lambda p: resp):
            with self.assertRaises(am.ApiXato):
                am.CohereReranker(cache_dir=self.cache).score("q", ["a", "b"])

    def test_bolaklarga_bolish(self):
        def handler(p):
            return {"results": [{"index": i, "relevance_score": float(len(d))} for i, d in enumerate(p["documents"])]}
        docs = [f"d{'x' * i}" for i in range(5)]
        with env(COHERE_API_KEY="co"), self.serve(handler) as srv:
            rr = am.CohereReranker(cache_dir=self.cache)
            rr.max_docs = 2
            with contextlib.redirect_stderr(io.StringIO()):
                s = rr.score("q", docs)
        self.assertEqual([len(r["payload"]["documents"]) for r in srv.requests], [2, 2, 1])
        self.assertEqual(s, [float(len(d)) for d in docs])

    def test_estimate_cost(self):
        self.assertAlmostEqual(am.VoyageReranker().estimate_cost(1_000_000), 0.05)
        self.assertAlmostEqual(am.estimate_cost("cohere_rerank_fast", 1_000_000), 0.02)
        self.assertEqual(am.ApiReranker.rerank_tokens("abc", ["abcdef", "abc"]), 1 * 2 + 3)


# ---------------------------------------------------------------------------
# Kesh, qayta urinish, kalitlar, ro'yxat, __main__
# ---------------------------------------------------------------------------
class TestKesh(Base):
    def test_ikkinchi_chaqiriq_bepul_va_kalitsiz(self):
        with env(VOYAGE_API_KEY="pa"), self.serve(openai_like) as srv:
            m = am.VoyageEmbedder(cache_dir=self.cache)
            a = m.encode(["x", "y"], "query")
        self.assertEqual(len(srv.requests), 1)
        # kalit yo'q, tarmoq yo'q -> keshdan o'qiydi
        with env(), self.serve(lambda p: self.fail("tarmoqqa chiqmasligi kerak")):
            b = am.VoyageEmbedder(cache_dir=self.cache).encode(["y", "x"], "query")
        np.testing.assert_allclose(b, a[::-1], atol=1e-7)
        files = list((am.Path(self.cache) / "emb").rglob("*.npy"))
        self.assertEqual(len(files), 2)
        self.assertTrue((am.Path(self.cache) / "usage.jsonl").exists())

    def test_qisman_kesh_takrorlar_va_tur(self):
        with env(JINA_API_KEY="j"), self.serve(openai_like) as srv:
            m = am.JinaEmbedder(cache_dir=self.cache)
            m.encode(["a"], "query")
            out = m.encode(["a", "b", "b", "a"], "query")  # faqat "b" yuboriladi, bir marta
            m.encode(["a"], "document")  # boshqa tur -> alohida vektor
        self.assertEqual([r["payload"]["input"] for r in srv.requests], [["a"], ["b"], ["a"]])
        self.assertEqual(out.shape, (4, 4))
        np.testing.assert_allclose(out[0], out[3])

    def test_kalit_yoq_xato(self):
        with env(), self.serve(lambda p: self.fail("chaqirilmasin")):
            self.assertFalse(am.OpenAIEmbedder.available())
            with self.assertRaises(am.ApiXato) as cm:
                am.OpenAIEmbedder(cache_dir=self.cache).encode(["x"], "query")
        self.assertIn("OPENAI_API_KEY", str(cm.exception))

    def test_bosh_royxat_va_notogri_kind(self):
        m = am.OpenAIEmbedder(cache_dir=self.cache)
        self.assertEqual(m.encode([], "query").shape[0], 0)
        with self.assertRaises(ValueError):
            m.encode(["x"], "boshqa")


class TestQaytaUrinish(Base):
    def test_429_va_503_dan_keyin_muvaffaqiyat(self):
        calls = []

        def handler(p):
            calls.append(1)
            if len(calls) == 1:
                return http_error(429, b'{"message":"rate"}', {"Retry-After": "3"})
            if len(calls) == 2:
                return http_error(503)
            return openai_like(p)

        with env(OPENAI_API_KEY="k"), self.serve(handler), contextlib.redirect_stderr(io.StringIO()):
            out = am.OpenAIEmbedder(cache_dir=self.cache).encode(["x"], "query")
        self.assertEqual(len(calls), 3)
        self.assertEqual([c.args[0] for c in self.sleep.call_args_list], [3.0, 4.0])  # Retry-After, 2*2^1
        self.assert_unit_float32(out, 1)

    def test_google_retry_delay_va_tarmoq_xatosi(self):
        calls = []

        def handler(p):
            calls.append(1)
            if len(calls) == 1:
                return http_error(429, b'{"error":{"details":[{"retryDelay": "7s"}]}}')
            if len(calls) == 2:
                return urllib.error.URLError("connection reset")
            return TestGemini.handler(p)

        with env(GEMINI_API_KEY="g"), self.serve(handler), contextlib.redirect_stderr(io.StringIO()):
            am.GeminiEmbedder(cache_dir=self.cache).encode(["x"], "query")
        self.assertEqual([c.args[0] for c in self.sleep.call_args_list], [7.0, 4.0])

    def test_400_darhol_xato(self):
        with env(OPENAI_API_KEY="k"), self.serve(lambda p: http_error(400, b'{"error":"bad"}')) as srv:
            with self.assertRaises(am.ApiXato) as cm:
                am.OpenAIEmbedder(cache_dir=self.cache).encode(["x"], "query")
        self.assertEqual(len(srv.requests), 1)
        self.sleep.assert_not_called()
        self.assertIn("HTTP 400", str(cm.exception))
        self.assertNotIn("Bearer", str(cm.exception))

    def test_urinishlar_tugaydi(self):
        with env(OPENAI_API_KEY="k"), self.serve(lambda p: http_error(500)) as srv, \
                contextlib.redirect_stderr(io.StringIO()):
            m = am.OpenAIEmbedder(cache_dir=self.cache, max_retries=3)
            with self.assertRaises(am.ApiXato):
                m.encode(["x"], "query")
        self.assertEqual(len(srv.requests), 4)
        self.assertEqual([c.args[0] for c in self.sleep.call_args_list], [2.0, 4.0, 8.0])


class TestRoyxatVaMain(Base):
    def test_kerakli_kalitlar(self):
        for k in ["openai_3l", "cohere_embed", "gemini_embed", "voyage_embed", "jina_embed"]:
            self.assertIn(k, am.API_EMBEDDERS)
            self.assertTrue(issubclass(am.API_EMBEDDERS[k].func, am.ApiEmbedder))
        for k in ["cohere_rerank", "voyage_rerank", "jina_rerank"]:
            self.assertIn(k, am.API_RERANKERS)
            self.assertTrue(issubclass(am.API_RERANKERS[k].func, am.ApiReranker))
        for reg in (am.API_EMBEDDERS, am.API_RERANKERS):
            for k, ctor in reg.items():
                obj = ctor(cache_dir=self.cache)  # konstruktor tarmoqsiz
                if getattr(obj, "price_unknown", False):
                    continue  # OpenRouter rerank: narx faqat javobdagi usage.cost dan ma'lum
                self.assertIsNotNone(obj.price_per_million(), k)

    def test_available_api_models(self):
        with env(VOYAGE_API_KEY="pa", GOOGLE_API_KEY="g"):
            av = am.available_api_models()
        self.assertIn("voyage_embed", av["embedders"])
        self.assertIn("gemini_embed", av["embedders"])
        self.assertIn("voyage_rerank", av["rerankers"])
        self.assertNotIn("openai_3l", av["embedders"])
        self.assertNotIn("cohere_rerank", av["rerankers"])

    def test_main_tarmoqsiz_va_kalitni_chiqarmaydi(self):
        buf = io.StringIO()
        with env(OPENAI_API_KEY="sk-SECRET-123"), \
                mock.patch.object(am.urllib.request, "urlopen", side_effect=AssertionError("tarmoq!")), \
                contextlib.redirect_stdout(buf):
            am.main([])
        out = buf.getvalue()
        self.assertIn("openai", out)
        self.assertNotIn("SECRET", out)
        self.assertRegex(out, r"\[BOR \] openai")
        self.assertRegex(out, r"\[yo'q\] cohere")

    def test_main_estimate(self):
        data = {"corpus": [{"id": "d1", "text": "a" * 300}, {"id": "d2", "text": "b" * 300}],
                "queries": [{"id": "q1", "text": "c" * 30, "relevant": ["d1"]}]}
        path = os.path.join(self.cache, "d.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)
        buf = io.StringIO()
        with env(), mock.patch.object(am.urllib.request, "urlopen", side_effect=AssertionError("tarmoq!")), \
                contextlib.redirect_stdout(buf):
            am.main(["--estimate", path, "--top-k", "2"])
        out = buf.getvalue()
        self.assertIn("~210 token", out)  # 10 + 100 + 100
        self.assertIn("openai_3l", out)
        self.assertIn("jina_rerank", out)

    def test_api_embed_rank(self):
        queries = [{"id": "q", "text": "savol"}]
        corpus = [{"id": "a", "text": "savol"}, {"id": "b", "text": "boshqa"}]
        with env(OPENAI_API_KEY="k"), self.serve(openai_like):
            scores, elapsed = am.api_embed_rank("openai_3l", queries, corpus, cache_dir=self.cache)
        self.assertEqual(scores.shape, (1, 2))
        self.assertEqual(scores.dtype, np.float32)
        self.assertAlmostEqual(float(scores[0, 0]), 1.0, places=5)  # OpenAI: query == document vektori



# ---------------------------------------------------------------------------
# Sharhlovchi (reviewer) qo'shgan qiyin holatlar
# ---------------------------------------------------------------------------
class TestQiyinHolatlar(Base):
    def test_bitta_satr_harflarga_bolinmaydi(self):
        m = am.OpenAIEmbedder(cache_dir=self.cache)
        with self.assertRaises(TypeError):
            m.encode("salom", "query")  # avval list("salom") -> 5 ta harf vektori qaytardi
        with self.assertRaises(TypeError):
            m.encode([None], "query")
        rr = am.CohereReranker(cache_dir=self.cache)
        with self.assertRaises(TypeError):
            rr.score("q", "hujjat")
        with self.assertRaises(TypeError):
            rr.score(None, ["a"])

    def test_kind_notogri_turi(self):
        with self.assertRaises(ValueError):
            am.OpenAIEmbedder(cache_dir=self.cache).encode(["x"], 5)

    def test_kirill_matn_token_byudjeti(self):
        # 30 ta 9000 belgili kirill matn: eski baho (3 belgi/token) bilan 90K token -> bitta so'rov
        # (OpenAI tokenizatorida ~180-270K+ haqiqiy token); yangi ehtiyotkor baho bo'laklarga bo'ladi.
        texts = [("Ўзбекистон пойтахти Тошкент шаҳри " * 300)[:9000] + str(i) for i in range(30)]
        with env(OPENAI_API_KEY="k"), self.serve(openai_like) as srv:
            am.OpenAIEmbedder(cache_dir=self.cache).encode(texts, "document")
        sizes = [len(r["payload"]["input"]) for r in srv.requests]
        self.assertEqual(sum(sizes), 30)
        self.assertGreater(len(sizes), 1)
        for r in srv.requests:
            self.assertLessEqual(sum(am._tokenlar_yuqori(t) for t in r["payload"]["input"]), 180_000)
        # lotin (ASCII) matn uchun avvalgidek ~3 belgi/token
        self.assertEqual(am._tokenlar_yuqori("abcdef"), 2)
        self.assertEqual(am._tokenlar_yuqori("Ўз"), 2)
        self.assertEqual(am._tokenlar_yuqori(""), 1)

    def test_unicode_variantlar_alohida_kesh(self):
        # o' (ASCII apostrof), oʻ (U+02BB), o’ (U+2019) va NFD - turli matnlar, turli vektorlar
        import unicodedata
        variants = ["o'zbek", "o\u02bbzbek", "o\u2019zbek", "\u040e\u0437\u0431\u0435\u043a",
                    unicodedata.normalize("NFD", "\u040e\u0437\u0431\u0435\u043a")]
        self.assertEqual(len(set(variants)), 5)
        with env(VOYAGE_API_KEY="pa"), self.serve(openai_like) as srv:
            out = am.VoyageEmbedder(cache_dir=self.cache).encode(variants, "document")
        self.assertEqual(srv.requests[0]["payload"]["input"], variants)
        self.assertEqual(len(list((am.Path(self.cache) / "emb").rglob("*.npy"))), 5)
        self.assert_unit_float32(out, 5)

    def test_bosh_satr_va_faqat_bosh_joy(self):
        with env(COHERE_API_KEY="co"), self.serve(TestCohere.handler) as srv:
            out = am.CohereEmbedder(cache_dir=self.cache).encode(["", "  ", "a"], "document")
        self.assertEqual(srv.requests[0]["payload"]["texts"], [" ", " ", "a"])
        self.assertEqual(out.shape[0], 3)
        # bo'sh va bo'sh joyli matnlar alohida kesh kaliti (asl matn bo'yicha)
        self.assertEqual(len(list((am.Path(self.cache) / "emb").rglob("*.npy"))), 3)

    def test_nan_vektor_keshga_yozilmaydi(self):
        def handler(p):
            return {"data": [{"index": 0, "embedding": [float("nan"), 1.0, 0.0, 0.0]}],
                    "usage": {"total_tokens": 1}}
        with env(OPENAI_API_KEY="k"), self.serve(handler):
            with self.assertRaises(am.ApiXato):
                am.OpenAIEmbedder(cache_dir=self.cache).encode(["x"], "query")
        self.assertEqual(list(am.Path(self.cache).rglob("*.npy")), [])

    def test_kutilmagan_javob_shakli_apixato(self):
        with env(OPENAI_API_KEY="k"), self.serve(lambda p: {"error": {"message": "oops"}}):
            with self.assertRaises(am.ApiXato):
                am.OpenAIEmbedder(cache_dir=self.cache).encode(["x"], "query")
        with env(JINA_API_KEY="j"), self.serve(lambda p: {"results": [{"idx": 0}]}):
            with self.assertRaises(am.ApiXato):
                am.JinaReranker(cache_dir=self.cache).score("q", ["a"])
        with env(OPENAI_API_KEY="k"), self.serve(  # turli uzunlikdagi vektorlar
                lambda p: {"data": [{"index": 0, "embedding": [1, 2]}, {"index": 1, "embedding": [1]}]}):
            with self.assertRaises(am.ApiXato):
                am.OpenAIEmbedder(cache_dir=self.cache).encode(["a", "b"], "query")

    def test_vektor_soni_mos_emas(self):
        with env(OPENAI_API_KEY="k"), self.serve(lambda p: {"data": [{"index": 0, "embedding": [1, 0]}]}):
            with self.assertRaises(am.ApiXato):
                am.OpenAIEmbedder(cache_dir=self.cache).encode(["a", "b"], "query")

    def test_nol_vektor_nan_bermaydi(self):
        with env(OPENAI_API_KEY="k"), self.serve(
                lambda p: {"data": [{"index": 0, "embedding": [0.0, 0.0, 0.0]}], "usage": {}}):
            out = am.OpenAIEmbedder(cache_dir=self.cache).encode(["x"], "query")
        self.assertTrue(np.isfinite(out).all())

    def test_buzilgan_kesh_fayli_qayta_hisoblanadi(self):
        with env(JINA_API_KEY="j"), self.serve(openai_like) as srv:
            m = am.JinaEmbedder(cache_dir=self.cache)
            a = m.encode(["x"], "query")
            f = next((am.Path(self.cache) / "emb").rglob("*.npy"))
            f.write_bytes(b"\x93NUMPY buzilgan")
            b = m.encode(["x"], "query")
        self.assertEqual(len(srv.requests), 2)
        np.testing.assert_allclose(a, b, atol=1e-7)
        self.assertEqual(list(am.Path(self.cache).rglob("*.tmp")), [])  # vaqtinchalik fayl qolmaydi

    def test_qisman_muvaffaqiyatdan_keyin_davom_ettirish(self):
        # 2-bo'lak xato bersa, 1-bo'lak keshda qoladi va qayta ishga tushirishda yuborilmaydi
        calls = []

        def handler(p):
            calls.append(list(p["texts"]))
            if len(calls) == 2:
                return http_error(400, b'{"message":"bad"}')
            return TestCohere.handler(p)
        texts = [f"m{i}" for i in range(150)]
        with env(COHERE_API_KEY="co"), self.serve(handler):
            with self.assertRaises(am.ApiXato):
                am.CohereEmbedder(cache_dir=self.cache).encode(texts, "document")
        with env(COHERE_API_KEY="co"), self.serve(TestCohere.handler) as srv:
            out = am.CohereEmbedder(cache_dir=self.cache).encode(texts, "document")
        self.assertEqual([len(r["payload"]["texts"]) for r in srv.requests], [54])
        self.assertEqual(srv.requests[0]["payload"]["texts"], texts[96:])
        np.testing.assert_allclose(out[10], am._l2norm(vec_for("m10"))[0], atol=1e-6)

    def test_determinizm_kesh_bilan_tarmoqsiz_bir_xil(self):
        texts = ["a", "b", "c", "b"]
        with env(VOYAGE_API_KEY="pa"), self.serve(openai_like):
            a = am.VoyageEmbedder(cache_dir=self.cache).encode(texts, "query")
        with env(), self.serve(lambda p: self.fail("tarmoq")):
            b = am.VoyageEmbedder(cache_dir=self.cache).encode(texts, "query")
        np.testing.assert_array_equal(a, b)

    def test_api_embed_rank_bosh_royxatlar(self):
        corpus = [{"id": "a", "text": "x"}]
        with env(OPENAI_API_KEY="k"), self.serve(openai_like):
            s, _ = am.api_embed_rank("openai_3l", [], corpus, cache_dir=self.cache)
            self.assertEqual(s.shape, (0, 1))
            s, _ = am.api_embed_rank("openai_3l", [{"id": "q", "text": "x"}], [], cache_dir=self.cache)
            self.assertEqual(s.shape, (1, 0))

    def test_api_embed_rank_tartib(self):
        # ball matritsasi [savol, hujjat] tartibida va hujjatlar tartibi saqlanadi
        queries = [{"id": "q1", "text": "bir"}, {"id": "q2", "text": "ikki"}]
        corpus = [{"id": "d1", "text": "ikki"}, {"id": "d2", "text": "bir"}, {"id": "d3", "text": "uch"}]
        with env(OPENAI_API_KEY="k"), self.serve(openai_like):
            s, _ = am.api_embed_rank("openai_3l", queries, corpus, cache_dir=self.cache)
        self.assertEqual(s.shape, (2, 3))
        self.assertEqual(int(np.argmax(s[0])), 1)
        self.assertEqual(int(np.argmax(s[1])), 0)


class TestAtomikYozish(Base):
    def test_vaqtinchalik_fayl_nomlari_noyob(self):
        # parallel jarayonlar bir xil kalitni yozganda umumiy "x.npy.tmp" bir-birini buzardi
        c = am._DiskCache(self.cache, "emb", "t")
        seen = []
        real = am.os.replace

        def spy(src, dst):
            seen.append(str(src))
            return real(src, dst)
        with mock.patch.object(am.os, "replace", side_effect=spy):
            c.put_vec("ab" * 20, np.ones(3))
            c.put_vec("ab" * 20, np.zeros(3))
            c.put_json("cd" * 20, [1.0])
        self.assertEqual(len(set(seen)), 3)
        np.testing.assert_array_equal(c.get_vec("ab" * 20), np.zeros(3, dtype=np.float32))
        self.assertEqual(c.get_json("cd" * 20), [1.0])
        self.assertEqual(list(am.Path(self.cache).rglob("*.tmp")), [])

    def test_yozish_xatosida_tmp_ochiriladi(self):
        c = am._DiskCache(self.cache, "emb", "t")
        with mock.patch.object(am.os, "replace", side_effect=OSError("disk")):
            with self.assertRaises(OSError):
                c.put_vec("ef" * 20, np.ones(3))
        self.assertEqual(list(am.Path(self.cache).rglob("*.tmp")), [])


class TestRerankQiyin(Base):
    def test_kesh_kaliti_ajratuvchi_bilan_toqnashmaydi(self):
        # eski kalit: sha1(prov \x1f model \x1f query \x1f "\x1e".join(docs)) -> quyidagi ikki holat bir xil edi
        def handler(p):
            return {"results": [{"index": i, "relevance_score": float(len(p["query"]))}
                                for i in range(len(p["documents"]))]}
        with env(COHERE_API_KEY="co"), self.serve(handler) as srv:
            rr = am.CohereReranker(cache_dir=self.cache)
            a = rr.score("a\x1fb", ["c"])
            b = rr.score("a", ["b\x1fc"])
        self.assertEqual(len(srv.requests), 2)
        self.assertNotEqual(a, b)

    def test_tartib_va_takroriy_hujjatlar(self):
        docs = ["x", "y", "x"]

        def handler(p):
            res = [{"index": i, "relevance_score": [0.3, 0.9, 0.31][i]} for i in range(3)]
            return {"results": sorted(res, key=lambda r: -r["relevance_score"])}
        with env(COHERE_API_KEY="co"), self.serve(handler):
            s = am.CohereReranker(cache_dir=self.cache).score("q", docs)
        self.assertEqual(s, [0.3, 0.9, 0.31])

    def test_bosh_hujjat_satri_yuborilmaydi(self):
        resp = {"data": [{"index": 0, "relevance_score": 0.1}, {"index": 1, "relevance_score": 0.2}],
                "usage": {"total_tokens": 3}}
        with env(VOYAGE_API_KEY="pa"), self.serve(lambda p: resp) as srv:
            am.VoyageReranker(cache_dir=self.cache).score("q", ["", "b"])
        self.assertEqual(srv.requests[0]["payload"]["documents"], [" ", "b"])

    def test_nan_ball_xato(self):
        resp = {"results": [{"index": 0, "relevance_score": float("nan")}]}
        with env(JINA_API_KEY="j"), self.serve(lambda p: resp):
            with self.assertRaises(am.ApiXato):
                am.JinaReranker(cache_dir=self.cache).score("q", ["a"])
        self.assertEqual(list(am.Path(self.cache).rglob("*.json")), [])

    def test_manfiy_index_xato(self):
        resp = {"results": [{"index": -1, "relevance_score": 0.5}, {"index": 0, "relevance_score": 0.4}]}
        with env(COHERE_API_KEY="co"), self.serve(lambda p: resp):
            with self.assertRaises(am.ApiXato):
                am.CohereReranker(cache_dir=self.cache).score("q", ["a", "b"])

    def test_bolaklarda_index_offset(self):
        # har bir bo'lakda index 0 dan boshlanadi -> start qo'shilishi kerak (off-by-one yo'q)
        def handler(p):
            return {"results": [{"index": i, "relevance_score": float(d[1:])} for i, d in enumerate(p["documents"])][::-1]}
        docs = [f"d{i}" for i in range(7)]
        with env(COHERE_API_KEY="co"), self.serve(handler):
            rr = am.CohereReranker(cache_dir=self.cache)
            rr.max_docs = 3
            with contextlib.redirect_stderr(io.StringIO()):
                s = rr.score("q", docs)
        self.assertEqual(s, [float(i) for i in range(7)])

    def test_voyage_jina_usage_yoq_taxminiy_token(self):
        with env(VOYAGE_API_KEY="pa"), self.serve(lambda p: {"data": [{"index": 0, "relevance_score": 1}]}):
            rr = am.VoyageReranker(cache_dir=self.cache)
            rr.score("savol", ["hujjat"])
        self.assertGreater(rr.usage_tokens, 0)

    def test_usage_jsonl_manba_belgilari(self):
        """tokens_source: taxminiy token soni "taxmin" deb belgilanadi; narx noma'lum bo'lsa usd_source
        "noma'lum" (avval usd=None bo'lsa ham "taxmin" yozilardi)."""
        def recs():
            with open(os.path.join(self.cache, "usage.jsonl"), encoding="utf-8") as f:
                return [json.loads(x) for x in f if x.strip()]
        with env(VOYAGE_API_KEY="pa"), self.serve(lambda p: {"data": [{"index": 0, "relevance_score": 1}]}):
            am.VoyageReranker(cache_dir=self.cache).score("savol", ["hujjat"])  # usage yo'q
        with env(VOYAGE_API_KEY="pa"), self.serve(lambda p: {"data": [{"index": 0, "relevance_score": 1}],
                                                             "usage": {"total_tokens": 9}}):
            am.VoyageReranker(cache_dir=self.cache).score("savol", ["boshqa"])
        with env(COHERE_API_KEY="co"), self.serve(lambda p: {"results": [{"index": 0, "relevance_score": 0.5}]}):
            am.CohereReranker(model="rerank-noma-lum", cache_dir=self.cache).score("q", ["a"])  # narx yo'q
        with env(GEMINI_API_KEY="g"), self.serve(lambda p: {"embeddings": [{"values": [1.0, 0.0]}]}):
            am.GeminiEmbedder(cache_dir=self.cache).encode(["x"], "query")  # usageMetadata yo'q
        r = recs()
        self.assertEqual([x["tokens_source"] for x in r], ["taxmin", "api", "taxmin", "taxmin"])
        self.assertEqual([x["usd_source"] for x in r], ["taxmin", "taxmin", "noma'lum", "taxmin"])
        self.assertIsNone(r[2]["usd"])
        self.assertTrue(all("id" not in x for x in r))

    def test_kalitsiz_kesh_ishlaydi_kalitsiz_yangi_xato(self):
        resp = {"results": [{"index": 0, "relevance_score": 0.7}]}
        with env(COHERE_API_KEY="co"), self.serve(lambda p: resp):
            am.CohereReranker(cache_dir=self.cache).score("q", ["a"])
        with env(), self.serve(lambda p: self.fail("tarmoq")):
            rr = am.CohereReranker(cache_dir=self.cache)
            self.assertEqual(rr.score("q", ["a"]), [0.7])
            with self.assertRaises(am.ApiXato):
                rr.score("q", ["b"])


class TestHttpQiyin(Base):
    def test_incomplete_read_qayta_urinadi(self):
        import http.client
        calls = []

        def handler(p):
            calls.append(1)
            if len(calls) == 1:
                return http.client.IncompleteRead(b"{")
            if len(calls) == 2:
                return ConnectionResetError("reset")
            return openai_like(p)
        with env(OPENAI_API_KEY="k"), self.serve(handler), contextlib.redirect_stderr(io.StringIO()):
            am.OpenAIEmbedder(cache_dir=self.cache).encode(["x"], "query")
        self.assertEqual(len(calls), 3)

    def test_ssl_xatosi_qayta_urinadi(self):
        import ssl
        calls = []

        def handler(p):
            calls.append(1)
            return ssl.SSLError("bad record") if len(calls) == 1 else openai_like(p)
        with env(OPENAI_API_KEY="k"), self.serve(handler), contextlib.redirect_stderr(io.StringIO()):
            am.OpenAIEmbedder(cache_dir=self.cache).encode(["x"], "query")
        self.assertEqual(len(calls), 2)

    def test_json_emas_javob(self):
        class Html(FakeResp):
            def __init__(self):
                self._raw = b"<html>proxy</html>"
        with env(OPENAI_API_KEY="k"), mock.patch.object(am.urllib.request, "urlopen", return_value=Html()):
            with self.assertRaises(am.ApiXato):
                am.OpenAIEmbedder(cache_dir=self.cache).encode(["x"], "query")

    def test_retry_after_sana_formatida(self):
        calls = []

        def handler(p):
            calls.append(1)
            if len(calls) == 1:
                return http_error(429, b"{}", {"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"})
            return openai_like(p)
        with env(OPENAI_API_KEY="k"), self.serve(handler), contextlib.redirect_stderr(io.StringIO()):
            am.OpenAIEmbedder(cache_dir=self.cache).encode(["x"], "query")
        self.assertEqual([c.args[0] for c in self.sleep.call_args_list], [2.0])  # eksponensialga qaytadi

    def test_retry_after_katta_qiymat_cheklanadi(self):
        calls = []

        def handler(p):
            calls.append(1)
            return http_error(503, b"{}", {"Retry-After": "3600"}) if len(calls) == 1 else openai_like(p)
        with env(OPENAI_API_KEY="k"), self.serve(handler), contextlib.redirect_stderr(io.StringIO()):
            am.OpenAIEmbedder(cache_dir=self.cache).encode(["x"], "query")
        self.assertEqual([c.args[0] for c in self.sleep.call_args_list], [60.0])

    def test_insufficient_quota_darhol_xato(self):
        body = b'{"error":{"code":"insufficient_quota","message":"You exceeded your current quota"}}'
        with env(OPENAI_API_KEY="k"), self.serve(lambda p: http_error(429, body)) as srv:
            with self.assertRaises(am.ApiXato):
                am.OpenAIEmbedder(cache_dir=self.cache).encode(["x"], "query")
        self.assertEqual(len(srv.requests), 1)
        self.sleep.assert_not_called()

    def test_xato_matnida_kalit_yashiriladi(self):
        body = b'{"error":"Incorrect API key provided: sk-SECRET-abcdef123"}'
        with env(OPENAI_API_KEY="sk-SECRET-abcdef123"), self.serve(lambda p: http_error(401, body)):
            with self.assertRaises(am.ApiXato) as cm:
                am.OpenAIEmbedder(cache_dir=self.cache).encode(["x"], "query")
        self.assertNotIn("SECRET", str(cm.exception))
        self.assertIn("HTTP 401", str(cm.exception))

    def test_max_retries_nol(self):
        with env(OPENAI_API_KEY="k"), self.serve(lambda p: http_error(503)) as srv:
            with self.assertRaises(am.ApiXato):
                am.OpenAIEmbedder(cache_dir=self.cache, max_retries=0).encode(["x"], "query")
        self.assertEqual(len(srv.requests), 1)


class TestGeminiConfigFallback(Base):
    def test_unknown_name_dan_keyin_embedContentConfig(self):
        def handler(p):
            r0 = p["requests"][0]
            if "taskType" in r0:
                return http_error(400, b'{"error":{"code":400,"message":"Invalid JSON payload received. '
                                       b'Unknown name \\"taskType\\" at \'requests[0]\': Cannot find field."}}')
            return TestGemini.handler(p)
        with env(GEMINI_API_KEY="g"), self.serve(handler) as srv, contextlib.redirect_stderr(io.StringIO()):
            m = am.API_EMBEDDERS["gemini_embed_001"](cache_dir=self.cache, dim=768)
            m.encode(["savol"], "query")
            m.encode(["hujjat"], "document")  # endi to'g'ridan-to'g'ri config uslubida
        self.assertEqual(len(srv.requests), 3)
        r = srv.requests[1]["payload"]["requests"][0]
        self.assertEqual(r["embedContentConfig"], {"taskType": "RETRIEVAL_QUERY", "outputDimensionality": 768})
        self.assertNotIn("taskType", r)
        self.assertEqual(srv.requests[2]["payload"]["requests"][0]["embedContentConfig"]["taskType"],
                         "RETRIEVAL_DOCUMENT")

    def test_boshqa_400_qayta_yuborilmaydi(self):
        with env(GEMINI_API_KEY="g"), self.serve(lambda p: http_error(400, b'{"error":"API key not valid"}')) as srv:
            with self.assertRaises(am.ApiXato):
                am.API_EMBEDDERS["gemini_embed_001"](cache_dir=self.cache).encode(["x"], "query")
        self.assertEqual(len(srv.requests), 1)

    def test_embedding2_dimsiz_config_yoq(self):
        with env(GEMINI_API_KEY="g"), self.serve(TestGemini.handler) as srv:
            am.GeminiEmbedder(cache_dir=self.cache).encode(["x"], "document")
        r = srv.requests[0]["payload"]["requests"][0]
        self.assertEqual(set(r), {"model", "content"})

    def test_query_task_kesh_tegi(self):
        a = am.GeminiEmbedder(cache_dir=self.cache)
        b = am.GeminiEmbedder(cache_dir=self.cache, query_task="search result")
        self.assertNotEqual(a._cache_key("query", "x"), b._cache_key("query", "x"))
        self.assertEqual(b.format_text("x", "query"), "task: search result | query: x")


if __name__ == "__main__":
    unittest.main()
