"""OpenRouter adapterlari (api_modellar.py) uchun tarmoqsiz testlar: soxta urlopen bilan."""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import api_modellar as am  # noqa: E402
from test_api_modellar import Base, env, vec_for  # noqa: E402


def or_embed_handler(payload):
    texts = payload["input"]
    data = [{"object": "embedding", "index": i,
             "embedding": vec_for(t + "|" + str(payload.get("input_type")))} for i, t in enumerate(texts)]
    return {"object": "list", "data": data[::-1], "model": payload["model"],
            "usage": {"prompt_tokens": 11, "total_tokens": 11, "cost": 0.000123}}


def usage_recs(cache):
    path = os.path.join(cache, "usage.jsonl")
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def chat_resp(content="3", finish_reason="stop", usage=None, **extra):
    ch = {"index": 0, "finish_reason": finish_reason, "message": {"role": "assistant", "content": content}}
    ch.update(extra.pop("choice", {}))
    out = {"id": "gen-123", "model": "m", "provider": "Prov",
           "choices": [ch],
           "usage": usage if usage is not None else {"prompt_tokens": 100, "completion_tokens": 1,
                                                     "total_tokens": 101, "cost": 0.0005}}
    out.update(extra)
    return out


class TestDotenv(Base):
    def test_env_fayldan_oqiladi_va_environ_ozgarmaydi(self):
        path = os.path.join(self.cache, ".env")
        with open(path, "w", encoding="utf-8") as f:
            f.write("# izoh\nexport OPENROUTER_API_KEY='sk-or-TEST-1'\nBOSHQA=1\n")
        with env(), mock.patch.object(am, "DOTENV_PATH", path):
            self.assertTrue(am.OpenRouterEmbedder.available())
            self.assertEqual(am.OpenRouterEmbedder.api_key(), "sk-or-TEST-1")
            self.assertNotIn("OPENROUTER_API_KEY", os.environ)
            self.assertFalse(am.OpenAIEmbedder.available())

    def write_env(self, text, encoding="utf-8"):
        path = os.path.join(self.cache, ".env")
        with open(path, "w", encoding=encoding) as f:
            f.write(text)
        return mock.patch.object(am, "DOTENV_PATH", path)

    def test_bom_izoh_va_oxirgi_moslik(self):
        cases = [
            ("OPENROUTER_API_KEY=sk-or-BOM\n", "utf-8-sig", "sk-or-BOM"),             # BOM birinchi kalitda
            ("OPENROUTER_API_KEY=sk-or-A  # izoh\n", "utf-8", "sk-or-A"),              # qo'shtirnoqsiz + izoh
            ("OPENROUTER_API_KEY='sk-or-B' # izoh\n", "utf-8", "sk-or-B"),             # qo'shtirnoqli + izoh
            ('OPENROUTER_API_KEY="sk-or-C # ichida"\n', "utf-8", "sk-or-C # ichida"),  # qo'shtirnoq ichidagi #
            ("OPENROUTER_API_KEY=sk-or#D\n", "utf-8", "sk-or#D"),                       # bo'shliqsiz # - qiymat qismi
            ("OPENROUTER_API_KEY=eski\nexport OPENROUTER_API_KEY=yangi\n", "utf-8", "yangi"),  # oxirgisi yutadi
            ("OPENROUTER_API_KEY=eski\nOPENROUTER_API_KEY=\n", "utf-8", None),        # oxirgisi bo'sh -> yo'q
            ("OPENROUTER_API_KEY='yopilmagan\n", "utf-8", "yopilmagan"),
            ("OPENROUTER_API_KEY=  # faqat izoh\n", "utf-8", None),
        ]
        for text, enc, want in cases:
            with self.subTest(text=text), env(), self.write_env(text, enc):
                self.assertEqual(am.OpenRouterEmbedder.api_key(), want)

    def test_kalit_yoq(self):
        with env():
            self.assertFalse(am.OpenRouterEmbedder.available())
            with self.assertRaises(am.ApiXato):
                am.openrouter_chat([{"role": "user", "content": "x"}], "m")


class TestOpenRouterEmbed(Base):
    def test_input_type_payload_kesh_va_haqiqiy_narx(self):
        emb = am.API_EMBEDDERS["or_cohere_5pro"](cache_dir=self.cache)
        with env(OPENROUTER_API_KEY="sk-or-SECRET"), self.serve(or_embed_handler) as srv:
            q = emb.encode(["savol bir", "savol ikki"], "query")
            d = emb.encode(["savol bir"], "document")
            q2 = emb.encode(["savol bir", "savol ikki"], "query")  # keshdan
        self.assertEqual(len(srv.requests), 2)
        p0 = srv.requests[0]["payload"]
        self.assertEqual(srv.requests[0]["url"], "https://openrouter.ai/api/v1/embeddings")
        self.assertEqual(p0["model"], "cohere/embed-5-pro")
        self.assertEqual(p0["input_type"], "search_query")
        self.assertEqual(srv.requests[1]["payload"]["input_type"], "search_document")
        self.assertEqual(srv.header(0, "Authorization"), "Bearer sk-or-SECRET")
        self.assert_unit_float32(q, 2)
        np.testing.assert_allclose(q, q2)
        self.assertLess(float(q[0] @ d[0]), 0.999)  # query va document vektorlari alohida
        recs = usage_recs(self.cache)
        self.assertEqual(recs[0]["usd"], 0.000123)
        self.assertEqual(recs[0]["usd_source"], "api")
        self.assertEqual(recs[0]["tokens_source"], "api")

    def test_prefiks_va_none(self):
        qw = am.API_EMBEDDERS["or_qwen3_8b"](cache_dir=self.cache)
        oa = am.API_EMBEDDERS["or_openai_3l"](cache_dir=self.cache)
        with env(OPENROUTER_API_KEY="k"), self.serve(or_embed_handler) as srv:
            qw.encode(["salom"], "query")
            qw.encode(["salom"], "document")
            oa.encode(["salom"], "query")
            oa.encode(["salom"], "document")  # none: query bilan umumiy kesh -> so'rov yo'q
        ins = [r["payload"]["input"][0] for r in srv.requests]
        self.assertEqual(ins[0], am.QWEN3_QUERY_PREFIX + "salom")
        self.assertEqual(ins[1], "salom")
        self.assertEqual(len(srv.requests), 3)
        self.assertNotIn("input_type", srv.requests[2]["payload"])

    def test_gemini2_prefiks(self):
        g = am.API_EMBEDDERS["or_gemini_2"](cache_dir=self.cache)
        self.assertEqual(g.format_text("x", "query"), "task: question answering | query: x")
        self.assertEqual(g.format_text("x", "document"), "title: none | text: x")

    def test_probe(self):
        emb = am.API_EMBEDDERS["or_voyage_4l"](cache_dir=self.cache)
        with env(OPENROUTER_API_KEY="k"), self.serve(or_embed_handler) as srv:
            c = emb.probe()
            emb.probe()  # cache=False: har safar so'raladi
        self.assertLess(c, 0.999)
        self.assertEqual(len(srv.requests), 4)
        self.assertEqual([r["op"] for r in usage_recs(self.cache)], ["probe:query", "probe:document"] * 2)

    def test_qwen3_provayder_qadalgan_va_kesh_tegida(self):
        qw = am.API_EMBEDDERS["or_qwen3_8b"](cache_dir=self.cache)
        self.assertEqual(qw.provider_prefs, {"order": ["nebius"], "allow_fallbacks": False})
        free = am.OpenRouterEmbedder(model="qwen/qwen3-embedding-8b", qd=("prefix", am.QWEN3_QUERY_PREFIX, ""),
                                     price=0.01, cache_dir=self.cache)
        self.assertIn('"allow_fallbacks": false', qw.cache_tag())
        self.assertNotEqual(qw.cache_tag(), free.cache_tag())  # marshrut boshqa -> kesh boshqa
        self.assertNotEqual(qw._cache_key("query", "x"), free._cache_key("query", "x"))
        with env(OPENROUTER_API_KEY="k"), self.serve(or_embed_handler) as srv:
            qw.encode(["salom"], "query")
            free.encode(["salom"], "query")  # boshqa kesh -> yana so'rov
        self.assertEqual(srv.requests[0]["payload"]["provider"], {"order": ["nebius"], "allow_fallbacks": False})
        self.assertNotIn("provider", srv.requests[1]["payload"])
        self.assertEqual(len(srv.requests), 2)

    def test_usage_id_va_token_manbai(self):
        def h(p):
            out = or_embed_handler(p)
            out["id"] = "emb-77"
            out["usage"] = {"cost": 0.0001}  # token soni yo'q
            return out
        emb = am.API_EMBEDDERS["or_mistral"](cache_dir=self.cache)
        with env(OPENROUTER_API_KEY="k"), self.serve(h):
            emb.encode(["a"], "query")
        rec = usage_recs(self.cache)[0]
        self.assertEqual((rec["id"], rec["tokens"], rec["tokens_source"]), ("emb-77", 0, "noma'lum"))
        self.assertEqual(rec["usd_source"], "api")

    def test_402_kredit_tugadi_darhol_xato(self):
        from test_api_modellar import http_error
        emb = am.API_EMBEDDERS["or_mistral"](cache_dir=self.cache)
        with env(OPENROUTER_API_KEY="sk-or-SECRET-9"), \
                self.serve(lambda p: http_error(402, b'{"error":{"message":"Insufficient credits"}}')) as srv:
            with self.assertRaises(am.ApiXato) as cm:
                emb.encode(["a"], "query")
        self.assertEqual(len(srv.requests), 1)  # 402 qayta urinilmaydi
        self.assertIn("402", str(cm.exception))
        self.assertNotIn("SECRET", str(cm.exception))

    def test_402_weight_exceeds_budget_darhol_xato(self):
        from test_api_modellar import http_error
        body = (b'{"error":{"code":402,"message":"too expensive","metadata":{"reason":"weight_exceeds_budget",'
                b'"limit_source":"openrouter_credits"}}}')
        emb = am.API_EMBEDDERS["or_mistral"](cache_dir=self.cache)
        with env(OPENROUTER_API_KEY="k"), self.serve(lambda p: http_error(402, body)) as srv:
            with self.assertRaises(am.ApiXato):
                emb.encode(["a"], "query")
        self.assertEqual(len(srv.requests), 1)
        self.sleep.assert_not_called()

    def test_402_in_flight_budget_qayta_urinadi(self):
        from test_api_modellar import http_error
        body = (b'{"error":{"code":402,"message":"This request would exceed your available credits given your '
                b'current in-flight requests.","metadata":{"reason":"in_flight_budget_exhausted",'
                b'"limit_source":"openrouter_in_flight_budget"}}}')
        calls = []

        def h(p):
            calls.append(1)
            return http_error(402, body, {"Retry-After": "1"}) if len(calls) == 1 else or_embed_handler(p)
        emb = am.API_EMBEDDERS["or_mistral"](cache_dir=self.cache)
        with env(OPENROUTER_API_KEY="k"), self.serve(h) as srv, contextlib.redirect_stderr(io.StringIO()):
            out = emb.encode(["a"], "query")
        self.assertEqual(len(srv.requests), 2)
        self.assertEqual([c.args[0] for c in self.sleep.call_args_list], [1.0])
        self.assert_unit_float32(out, 1)

    def test_529_qayta_urinadi(self):
        from test_api_modellar import http_error
        calls = []

        def h(p):
            calls.append(1)
            return http_error(529, b'{"error":{"message":"Provider Overloaded"}}') if len(calls) == 1 \
                else or_embed_handler(p)
        emb = am.API_EMBEDDERS["or_mistral"](cache_dir=self.cache)
        with env(OPENROUTER_API_KEY="k"), self.serve(h) as srv, contextlib.redirect_stderr(io.StringIO()):
            emb.encode(["a"], "query")
        self.assertEqual(len(srv.requests), 2)
        self.assertEqual([c.args[0] for c in self.sleep.call_args_list], [2.0])  # Retry-After yo'q: 2*2^0


class TestProbeEmbedRank(Base):
    """api_embed_rank: input_type modellarida probe vaqt o'lchovidan oldin, natija LAST_PROBE da."""
    Q = [{"id": "q", "text": "savol"}]
    C = [{"id": "a", "text": "savol"}, {"id": "b", "text": "boshqa"}]

    def setUp(self):
        super().setUp()
        am.LAST_PROBE.clear()

    def run_rank(self, name, handler=or_embed_handler, **envkw):
        with env(**envkw), self.serve(handler) as srv, contextlib.redirect_stdout(io.StringIO()) as out:
            scores, _ = am.api_embed_rank(name, self.Q, self.C, cache_dir=self.cache)
        return scores, srv, out.getvalue()

    def test_probe_ishlaydi_keshlanadi(self):
        s, srv, out = self.run_rank("or_gemini_001", OPENROUTER_API_KEY="k")
        self.assertEqual(s.shape, (1, 2))
        self.assertEqual(len(srv.requests), 4)  # 2 probe + query + document
        self.assertEqual(srv.requests[0]["payload"]["input"], [am.OpenRouterEmbedder.PROBE_TEXT])
        self.assertEqual(srv.requests[0]["payload"]["input_type"], "RETRIEVAL_QUERY")
        self.assertEqual(srv.requests[1]["payload"]["input_type"], "RETRIEVAL_DOCUMENT")
        c = am.LAST_PROBE["or_gemini_001"]
        self.assertLess(c, 0.9999)
        self.assertIn("[probe] or_gemini_001", out)
        # ikkinchi marta: probe ham, vektorlar ham keshdan -> tarmoqsiz va kalitsiz
        am.LAST_PROBE.clear()
        s2, srv2, _ = self.run_rank("or_gemini_001", handler=lambda p: self.fail("tarmoq"))
        self.assertEqual(len(srv2.requests), 0)
        self.assertEqual(am.LAST_PROBE["or_gemini_001"], c)
        np.testing.assert_allclose(s, s2)

    def test_input_type_etiborsiz_xato(self):
        def ignore(p):  # provayder input_type ni tashlab yuboradi
            return or_embed_handler({**p, "input_type": None})
        with self.assertRaises(am.ApiXato) as cm:
            self.run_rank("or_voyage_4l", handler=ignore, OPENROUTER_API_KEY="k")
        self.assertIn("input_type", str(cm.exception))
        self.assertGreater(am.LAST_PROBE["or_voyage_4l"], 0.9999)  # qiymat baribir yoziladi
        # muvaffaqiyatsiz probe keshlanmaydi: provayder tuzatilgach qayta tekshiriladi va o'tadi
        s, srv, _ = self.run_rank("or_voyage_4l", OPENROUTER_API_KEY="k")
        self.assertEqual(srv.requests[0]["payload"]["input"], [am.OpenRouterEmbedder.PROBE_TEXT])
        self.assertLess(am.LAST_PROBE["or_voyage_4l"], 0.9999)

    def test_prefiks_va_none_modellarida_probe_yoq(self):
        for name in ("or_qwen3_8b", "or_openai_3l"):
            _, srv, _ = self.run_rank(name, OPENROUTER_API_KEY="k")
            self.assertEqual(len(srv.requests), 2, name)
            self.assertNotIn(name, am.LAST_PROBE)

    def test_kalitsiz_probe_keshda_yoq(self):
        # vektorlar keshda (masalan eski ishga tushirish), probe esa yo'q va kalit ham yo'q -> tekshirilmadi
        emb = am.API_EMBEDDERS["or_nemotron_8b"](cache_dir=self.cache)
        with env(OPENROUTER_API_KEY="k"), self.serve(or_embed_handler):
            emb.encode(["savol"], "query")
            emb.encode(["savol", "boshqa"], "document")
        s, srv, out = self.run_rank("or_nemotron_8b", handler=lambda p: self.fail("tarmoq"))
        self.assertEqual(s.shape, (1, 2))
        self.assertIsNone(am.LAST_PROBE["or_nemotron_8b"])
        self.assertIn("tekshirilmadi", out)

    def test_kalit_bor_probe_xatosi_otkaziladi(self):
        from test_api_modellar import http_error
        with self.assertRaises(am.ApiXato):
            self.run_rank("or_cohere_5pro", handler=lambda p: http_error(401, b"{}"), OPENROUTER_API_KEY="k")


class TestOpenRouterRerank(Base):
    def test_rerank(self):
        def h(p):
            n = len(p["documents"])
            return {"model": p["model"], "results": [{"index": i, "relevance_score": 1.0 / (i + 1)}
                                                     for i in reversed(range(n))],
                    "usage": {"total_tokens": 50, "cost": 0.002}}
        rr = am.API_RERANKERS["or_cohere_rr5"](cache_dir=self.cache)
        with env(OPENROUTER_API_KEY="k"), self.serve(h) as srv:
            s = rr.score("savol", ["a", "b", "c"])
            s2 = rr.score("savol", ["a", "b", "c"])  # keshdan
        self.assertEqual(len(srv.requests), 1)
        self.assertEqual(srv.requests[0]["url"], "https://openrouter.ai/api/v1/rerank")
        self.assertEqual(srv.requests[0]["payload"]["top_n"], 3)
        self.assertEqual(s, [1.0, 0.5, 1.0 / 3])
        self.assertEqual(s, s2)
        self.assertAlmostEqual(rr.usage_usd, 0.002)
        rec = usage_recs(self.cache)[0]
        self.assertEqual((rec["usd_source"], rec["tokens_source"], rec["tokens"]), ("api", "api", 50))

    def test_rerank_narx_va_token_yoq_nomalum_deb_yoziladi(self):
        def h(p):
            return {"id": "rr-1", "model": p["model"], "results": [{"index": 0, "relevance_score": 0.3}],
                    "usage": {"search_units": 1}}
        rr = am.API_RERANKERS["or_qwen3_rr8b"](cache_dir=self.cache)
        with env(OPENROUTER_API_KEY="k"), self.serve(h):
            rr.score("savol", ["hujjat"])
        rec = usage_recs(self.cache)[0]
        self.assertIsNone(rec["usd"])
        self.assertEqual(rec["usd_source"], "noma'lum")  # avval: usd=None, lekin "taxmin" deb belgilanardi
        self.assertEqual(rec["tokens_source"], "taxmin")  # chars/3 bahosi
        self.assertGreater(rec["tokens"], 0)
        self.assertEqual(rec["id"], "rr-1")
        self.assertEqual(rr.usage_usd, 0.0)


class TestOpenRouterChat(Base):
    def test_chat(self):
        def h(p):
            self.assertEqual(p["temperature"], 0.0)
            self.assertEqual(p["reasoning"], {"enabled": False})
            return {"model": p["model"], "provider": "X",
                    "choices": [{"message": {"role": "assistant", "content": "3"}}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 1, "total_tokens": 101, "cost": 0.0005}}
        with env(OPENROUTER_API_KEY="k"), self.serve(h) as srv:
            r = am.openrouter_chat([{"role": "user", "content": "?"}], "google/gemini-3-flash-preview",
                                   max_tokens=8, reasoning_effort="none", cache_dir=self.cache)
        self.assertEqual(r["text"], "3")
        self.assertEqual(r["cost"], 0.0005)
        self.assertEqual(srv.requests[0]["url"], "https://openrouter.ai/api/v1/chat/completions")

    def chat(self, handler, **kw):
        with env(OPENROUTER_API_KEY="k"), self.serve(handler) as srv:
            r = am.openrouter_chat([{"role": "user", "content": "?"}], "m", max_tokens=16,
                                   cache_dir=self.cache, log_op="rag", **kw)
        return r, srv

    def test_finish_reason_reasoning_tokens_va_usage_qatori(self):
        usage = {"prompt_tokens": 100, "completion_tokens": 9, "total_tokens": 109, "cost": 0.001,
                 "completion_tokens_details": {"reasoning_tokens": 8}}
        r, srv = self.chat(lambda p: chat_resp("2", "stop", usage, choice={"native_finish_reason": "STOP"}))
        self.assertNotIn("reasoning", srv.requests[0]["payload"])  # reasoning_effort=None -> yuborilmaydi
        self.assertEqual((r["text"], r["finish_reason"], r["reasoning_tokens"]), ("2", "stop", 8))
        self.assertEqual((r["native_finish_reason"], r["id"], r["provider"]), ("STOP", "gen-123", "Prov"))
        rec = usage_recs(self.cache)[0]
        self.assertEqual((rec["op"], rec["tokens"], rec["tokens_source"]), ("rag", 109, "api"))
        self.assertEqual((rec["usd"], rec["usd_source"], rec["id"]), (0.001, "api", "gen-123"))
        self.assertEqual((rec["served_by"], rec["finish_reason"]), ("Prov", "stop"))
        self.assertNotIn("error", rec)

    def test_content_qismlar_royxati(self):
        r, _ = self.chat(lambda p: chat_resp([{"type": "text", "text": "4"}]))
        self.assertEqual(r["text"], "4")

    def test_choices_error_apixato_va_usage_yoziladi(self):
        def h(p):
            return chat_resp("", "error", choice={"error": {"code": 502, "message": "upstream died"}})
        with self.assertRaises(am.ApiXato) as cm:
            self.chat(h)
        self.assertIn("provayder xatosi", str(cm.exception))
        self.assertIn("502", str(cm.exception))
        rec = usage_recs(self.cache)[0]
        self.assertEqual((rec["error"], rec["finish_reason"], rec["usd"]), ("provider_error", "error", 0.0005))

    def test_finish_reason_error_qisman_matn_bilan(self):
        with self.assertRaises(am.ApiXato):
            self.chat(lambda p: chat_resp("The answer is", "error"))

    def test_choices_error_message_siz(self):
        def h(p):
            return {"id": "g", "choices": [{"finish_reason": "error", "error": {"code": 503}}]}
        with self.assertRaises(am.ApiXato) as cm:
            self.chat(h)
        self.assertIn("provayder xatosi", str(cm.exception))
        self.assertEqual(usage_recs(self.cache), [])  # usage yo'q -> qator yozilmaydi

    def test_bosh_javob_length_apixato(self):
        usage = {"prompt_tokens": 100, "completion_tokens": 16, "total_tokens": 116, "cost": 0.0002,
                 "completion_tokens_details": {"reasoning_tokens": 16}}
        with self.assertRaises(am.ApiXato) as cm:
            self.chat(lambda p: chat_resp(None, "length", usage))
        msg = str(cm.exception)
        self.assertIn("bo'sh javob", msg)
        self.assertIn("finish_reason=length", msg)
        self.assertIn("reasoning_tokens=16", msg)
        rec = usage_recs(self.cache)[0]
        self.assertEqual((rec["error"], rec["usd"], rec["tokens"]), ("empty", 0.0002, 116))

    def test_bosh_javob_faqat_bosh_joy(self):
        with self.assertRaises(am.ApiXato):
            self.chat(lambda p: chat_resp("  \n", "stop"))

    def test_yuqori_darajadagi_xato(self):
        with self.assertRaises(am.ApiXato):
            self.chat(lambda p: {"error": {"code": 400, "message": "bad"}})
        self.assertEqual(usage_recs(self.cache), [])

    def test_choices_yoq(self):
        with self.assertRaises(am.ApiXato) as cm:
            self.chat(lambda p: {"id": "g", "choices": [], "usage": {"total_tokens": 5}})
        self.assertIn("o'qib bo'lmadi", str(cm.exception))
        self.assertEqual(usage_recs(self.cache)[0]["error"], "parse")

    def test_usage_cost_yoq_nomalum(self):
        self.chat(lambda p: chat_resp("1", usage={}))
        rec = usage_recs(self.cache)[0]
        self.assertEqual((rec["usd"], rec["usd_source"], rec["tokens_source"]), (None, "noma'lum", "noma'lum"))

    def test_key_info_kalitni_qaytarmaydi(self):
        def fake(req, timeout=None):
            from test_api_modellar import FakeResp
            self.assertEqual(req.get_method(), "GET")
            return FakeResp({"data": {"label": "sk-or-v1-ab...", "limit": 40, "limit_remaining": 39.5,
                                      "usage": 0.5, "is_free_tier": False,
                                      "free_model_daily_requests": {"used": 3, "limit": 1000, "remaining": 997}}})
        with env(OPENROUTER_API_KEY="sk-or-SECRET"), mock.patch.object(am.urllib.request, "urlopen", side_effect=fake):
            info = am.openrouter_key_info()
        self.assertEqual(info["limit_remaining"], 39.5)
        self.assertEqual(info["free_model_daily_requests"]["remaining"], 997)
        self.assertNotIn("SECRET", json.dumps(info))


if __name__ == "__main__":
    unittest.main()
