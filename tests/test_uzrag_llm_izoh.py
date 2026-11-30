"""uzrag_llm_izoh.py (LLM izohlovchilar, Batch API) uchun testlar. API chaqirilmaydi.

Ishga tushirish:  .venv/bin/python -m unittest tests.test_uzrag_llm_izoh -v
"""
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from types import SimpleNamespace as NS

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import uzrag_annotatsiya as UA  # noqa: E402
import uzrag_llm_izoh as L  # noqa: E402


def msg(text=None, stop="end_turn", inp=100, out=20, model="claude-opus-5-5"):
    content = [NS(type="thinking", thinking="")]
    if text is not None:
        content.append(NS(type="text", text=text))
    return NS(content=content, stop_reason=stop, model=model,
              usage=NS(input_tokens=inp, output_tokens=out, cache_creation_input_tokens=0, cache_read_input_tokens=0))


def fake_data(tmp):
    corpus, queries, pool = [], [], []
    for dom, n in (("lex", 12), ("wiki", 12)):
        for i in range(n):
            did = f"{dom}{i}_{i}" if dom == "lex" else f"wiki{i}"
            corpus.append({"id": did, "text": f"{i}-modda sarlavha\n{dom} matni {i}", "domain": dom})
    for dom in ("lex", "wiki"):
        for i in range(3):
            src = f"{dom}{i}_{i}" if dom == "lex" else f"wiki{i}"
            for style, suf in (("rasmiy", "r"), ("sozlashuv", "s")):
                qid = f"{src}_{suf}"
                queries.append({"id": qid, "relevant": [src], "style": style, "text": f"savol {qid}"})
                for did in (src, f"{dom}{i + 1}_{i + 1}" if dom == "lex" else f"wiki{i + 1}"):
                    pool.append({"pair_id": f"{abs(hash((qid, did))) % 16**12:012x}", "qid": qid, "query": f"savol {qid}",
                                 "doc_id": did, "doc_title": "sarlavha", "doc_text": "matn", "systems": ["arctic"]})
    dpath, ppath = os.path.join(tmp, "data.json"), os.path.join(tmp, "pool.jsonl")
    L.write_json(dpath, {"corpus": corpus, "queries": queries})
    with open(ppath, "w") as f:
        for p in pool:
            f.write(json.dumps(p) + "\n")
    return dpath, ppath, pool


class TestParams(unittest.TestCase):
    def test_build_params_tuzilishi(self):
        p = L.build_params("claude-fable-5", "low", 8000, "Savol?", "1-modda", "Matn")
        self.assertEqual(p["model"], "claude-fable-5")
        self.assertNotIn("temperature", p)  # bu modellarda temperature 400 beradi
        self.assertNotIn("thinking", p)  # Fable 5 / Opus 5.5: thinking doim yoqiq, aniq sozlama 400 bo'lishi mumkin
        self.assertEqual(p["output_config"]["effort"], "low")
        self.assertEqual(p["output_config"]["format"]["schema"]["properties"]["score"]["enum"], [0, 1, 2])
        self.assertEqual(p["system"][0]["text"], L.SYSTEM_PROMPT_PAIR)
        self.assertNotIn("cache_control", p["system"][0])  # yo'riqnoma kesh minimumidan qisqa
        c = p["messages"][0]["content"]
        self.assertIn("<question>\nSavol?\n</question>", c)
        self.assertIn('<document title="1-modda">\nMatn\n</document>', c)

    def test_sarlavhasiz_hujjat(self):
        c = L.user_message("S", "", "M")
        self.assertIn("<document>\nM\n</document>", c)


class TestParse(unittest.TestCase):
    def test_holatlar(self):
        self.assertEqual(L.parse_score(msg('{"score": 2}')), (2, "ok"))
        self.assertEqual(L.parse_score(msg('{"score": 0}')), (0, "ok"))
        self.assertEqual(L.parse_score(msg(None, stop="refusal")), (None, "refusal"))
        self.assertEqual(L.parse_score(msg('{"sco', stop="max_tokens")), (None, "max_tokens"))
        self.assertEqual(L.parse_score(msg(None)), (None, "no_text"))
        self.assertEqual(L.parse_score(msg("salom")), (None, "bad_json"))
        self.assertEqual(L.parse_score(msg('{"score": 3}')), (None, "bad_score"))
        self.assertEqual(L.parse_score(msg('{"score": true}')), (None, "bad_score"))  # bool int emas


class TestTayyorlaVaCollect(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.dpath, self.ppath, self.pool = fake_data(self.tmp)
        self.dir = os.path.join(self.tmp, "A")
        with redirect_stdout(io.StringIO()):
            L.main(["tayyorla", "--pool", self.ppath, "--data", self.dpath, "--annotator", "A",
                    "--model", "claude-opus-5-5", "--neg", "5", "--mode", "juftlik", "--dir", self.dir])
        self.m = L.load_manifest(self.dir)
        self.reqs = L.load_requests(self.dir)

    def test_manifest_va_sorovlar(self):
        self.assertEqual(self.m["n_pairs"], len(self.pool))
        self.assertEqual(self.m["n_neg_controls"], 5)
        self.assertEqual(self.m["n_source_pairs"], 12)
        self.assertEqual(len(self.reqs), len(self.pool) + 5)
        self.assertTrue(all(L.CUSTOM_ID_RE.match(r["custom_id"]) for r in self.reqs))
        self.assertEqual(len({r["custom_id"] for r in self.reqs}), len(self.reqs))

    def test_salbiy_nazorat_pool_va_manbadan_tashqarida_va_shu_sohada(self):
        data = L.read_json(self.dpath)
        src = {q["id"]: set(q["relevant"]) for q in data["queries"]}
        in_pool = {}
        for p in self.pool:
            in_pool.setdefault(p["qid"], set()).add(p["doc_id"])
        negs = L.negative_controls(self.pool, data, 5, 0)
        self.assertEqual(negs, L.negative_controls(self.pool, data, 5, 0))  # deterministik
        for n in negs:
            self.assertNotIn(n["doc_id"], in_pool[n["qid"]] | src[n["qid"]])
            self.assertEqual(L.domain_of(n["doc_id"]), L.domain_of(next(iter(src[n["qid"]]))))
            self.assertNotIn("\n", n["doc_title"])  # uzrag_pool kabi: 1-qator sarlavha

    def test_collect_izoh_formati_kappa_bilan_mos(self):
        results = []
        for i, r in enumerate(self.reqs):
            if i == 0:
                results.append({"custom_id": r["custom_id"], "type": "errored", "message": None, "error": "server"})
            elif i == 1:
                results.append({"custom_id": r["custom_id"], "type": "succeeded", "message": msg(None, "refusal"),
                                "error": None})
            else:
                results.append({"custom_id": r["custom_id"], "type": "succeeded",
                                "message": msg('{"score": %d}' % (2 if r["custom_id"].startswith("p_") else 0)),
                                "error": None})
        raw, izoh, rep = L.collect(results, self.m)
        self.assertEqual(izoh["annotator"], "A")
        self.assertEqual(izoh["n"], len(self.pool))
        self.assertEqual({l["pair_id"] for l in izoh["labels"]}, {p["pair_id"] for p in self.pool})
        self.assertEqual(sum(l["score"] is None for l in izoh["labels"]), 2)
        self.assertTrue(any(l["note"] == "llm:refusal" for l in izoh["labels"]))
        self.assertEqual(rep["negative_control_random_docs"]["share_0"], 1.0)
        self.assertEqual(rep["status_requests"]["ok"], len(self.reqs) - 2)
        # salbiy nazorat izoh fayliga kirmaydi
        self.assertFalse(any(l["pair_id"].startswith("n") and len(l["pair_id"]) == 5 for l in izoh["labels"]))
        # uzrag_annotatsiya kappa shu faylni o'qiy oladi
        pa = os.path.join(self.tmp, "izoh_A.json")
        L.write_json(pa, izoh)
        izoh_b = dict(izoh, annotator="B")
        pb = os.path.join(self.tmp, "izoh_B.json")
        L.write_json(pb, izoh_b)
        out = os.path.join(self.tmp, "qrels.json")
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            UA.main(["kappa", pa, pb, "--out", out])
        q = L.read_json(out)
        self.assertEqual(q["agreement"]["n_common"], len(self.pool) - 2)
        self.assertEqual(q["agreement"]["agreement"], 1.0)

    def test_qayta_urinish_muvaffaqiyatlisi_ustun_va_narx_ikkalasini_hisoblaydi(self):
        cid = self.reqs[0]["custom_id"]
        results = [{"custom_id": cid, "type": "succeeded", "message": msg(None, "max_tokens", inp=100, out=50),
                    "error": None},
                   {"custom_id": cid, "type": "succeeded", "message": msg('{"score": 1}', inp=100, out=10),
                    "error": None},
                   {"custom_id": cid, "type": "errored", "message": None, "error": "keyin"}]  # ok ustidan yozmaydi
        raw, izoh, rep = L.collect(results, self.m)
        row = next(r for r in raw if r["custom_id"] == cid)
        self.assertEqual((row["scores"], row["status"]), ({"score": 1}, "ok"))
        self.assertEqual(rep["usage_total"]["output_tokens"], 60)
        self.assertEqual(rep["missing_requests"], len(self.reqs) - 1)

    def test_force_bilan_keyingi_natija_birinchi_okni_almashtirmaydi_narx_hammasini_oladi(self):
        cid = self.reqs[0]["custom_id"]
        res = [{"custom_id": cid, "type": "succeeded", "message": msg('{"score": 2}', inp=1000, out=100), "error": None},
               {"custom_id": cid, "type": "succeeded", "message": msg('{"score": 0}', inp=1000, out=100), "error": None},
               {"custom_id": cid, "type": "succeeded", "message": msg(None, "max_tokens", inp=1000, out=8000),
                "error": None}]
        raw, izoh, rep = L.collect(res, self.m)
        row = next(r for r in raw if r["custom_id"] == cid)
        self.assertEqual((row["scores"], row["attempts"]), ({"score": 2}, 3))
        self.assertEqual(rep["usage_total"], {"input_tokens": 3000, "output_tokens": 8200,
                                              "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0})
        self.assertEqual(rep["resubmitted_ids"], 1)

    def test_uch_muvaffaqiyatsiz_urinish_narxi_toliq(self):
        cid = self.reqs[0]["custom_id"]
        res = [{"custom_id": cid, "type": "succeeded", "message": msg(None, "max_tokens", inp=1000, out=8000),
                "error": None} for _ in range(2)]
        res.append({"custom_id": cid, "type": "succeeded", "message": msg('{"score": 1}', inp=1000, out=100),
                    "error": None})
        _, _, rep = L.collect(res, self.m)
        self.assertEqual(rep["usage_total"]["input_tokens"], 3000)
        self.assertEqual(rep["usage_total"]["output_tokens"], 16100)

    def test_tayyorla_batch_bor_bolsa_rad_etadi(self):
        L.write_json(os.path.join(self.dir, "batch.json"), {"batches": [{"id": "msgbatch_x", "n": 1}]})
        with self.assertRaises(SystemExit):
            L.main(["tayyorla", "--pool", self.ppath, "--data", self.dpath, "--annotator", "A",
                    "--model", "claude-opus-5-5", "--dir", self.dir])

    def test_only_failed_yigilmagan_bolsa_rad_va_faqat_tranzient(self):
        L.write_json(os.path.join(self.dir, "batch.json"), {"batches": [{"id": "b1", "n": 1}]})
        L.write_jsonl(os.path.join(self.dir, "natija_xom.jsonl"), [])
        with self.assertRaises(SystemExit):  # collected_batches yo'q -> eskirgan
            L.main(["yubor", "--dir", self.dir, "--only-failed"])
        ids = [r["custom_id"] for r in self.reqs]
        rows = [{"custom_id": ids[0], "status": "ok"}, {"custom_id": ids[1], "status": "max_tokens"},
                {"custom_id": ids[2], "status": "errored"}]  # qolganlari: natija_yoq
        L.write_jsonl(os.path.join(self.dir, "natija_xom.jsonl"), rows)
        L.write_json(os.path.join(self.dir, "batch.json"), {"batches": [{"id": "b1", "n": 1}], "collected_batches": 1})
        sent = []

        class FakeBatches:
            def create(self, requests):
                sent.extend(requests)
                return NS(id="b2", processing_status="in_progress")

        fake = NS(messages=NS(batches=FakeBatches()))
        fake.with_options = lambda **kw: fake
        old = L.make_client
        L.make_client = lambda: fake
        try:
            with redirect_stdout(io.StringIO()):
                L.main(["yubor", "--dir", self.dir, "--only-failed"])
        finally:
            L.make_client = old
        got = {r["custom_id"] for r in sent}
        self.assertNotIn(ids[0], got)
        self.assertNotIn(ids[1], got)  # max_tokens: --include-model-failures siz qayta to'lanmaydi
        self.assertIn(ids[2], got)
        self.assertEqual(len(got), len(ids) - 2)
        st = L.read_json(os.path.join(self.dir, "batch.json"))
        self.assertEqual(st["batches"][-1]["prompt_sha"], self.m["prompt_sha"])

    def test_narx_hisobi(self):
        c, tot = L.cost_usd("claude-opus-5-5", [{"input_tokens": 1_000_000, "output_tokens": 1_000_000}], batch=True)
        self.assertAlmostEqual(c, (4.0 + 20.0) * 0.5)
        c2, _ = L.cost_usd("claude-fable-5", [{"input_tokens": 1_000_000}], batch=False)
        self.assertAlmostEqual(c2, 10.0)

    def test_bolaklash(self):
        old = L.MAX_BATCH_REQUESTS
        try:
            L.MAX_BATCH_REQUESTS = 4
            ch = list(L.chunks(self.reqs))
        finally:
            L.MAX_BATCH_REQUESTS = old
        self.assertEqual(sum(len(c) for c in ch), len(self.reqs))
        self.assertTrue(all(len(c) <= 4 for c in ch))
        self.assertEqual([r["custom_id"] for c in ch for r in c], [r["custom_id"] for r in self.reqs])

    def test_yubor_ikkinchi_marta_force_siz_rad_etadi(self):
        L.write_json(os.path.join(self.dir, "batch.json"), {"batches": [{"id": "msgbatch_x", "n": 1}]})
        with self.assertRaises(SystemExit):
            L.main(["yubor", "--dir", self.dir])


class TestGuruh(unittest.TestCase):
    """guruh rejimi: bitta so'rov = bitta savol + uning hujjatlari (+ yashirin salbiy nazorat)."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.dpath, self.ppath, self.pool = fake_data(self.tmp)
        self.dir = os.path.join(self.tmp, "G")
        self.pdir = os.path.join(self.tmp, "P")
        with redirect_stdout(io.StringIO()):
            for d, mode in ((self.dir, "guruh"), (self.pdir, "juftlik")):
                L.main(["tayyorla", "--pool", self.ppath, "--data", self.dpath, "--annotator", "A",
                        "--model", "claude-opus-5", "--neg", "5", "--mode", mode, "--dir", d])
        self.m = L.load_manifest(self.dir)
        self.reqs = L.load_requests(self.dir)

    def test_sorovlar_savol_boyicha_va_har_juftlik_bir_marta(self):
        qids = {p["qid"] for p in self.pool}
        self.assertEqual(len(self.reqs), len(qids))
        self.assertEqual(self.m["mode"], "guruh")
        self.assertEqual(self.m["max_tokens"], 16000)
        self.assertEqual(sorted(p["pair_id"] for p in self.m["pairs"]), sorted(p["pair_id"] for p in self.pool))
        self.assertEqual(len(self.m["neg_controls"]), 5)
        seen = set()
        for it in self.m["pairs"] + self.m["neg_controls"]:
            meta = self.m["requests"][it["custom_id"]]
            self.assertEqual(meta["qid"], it["qid"])  # nazorat o'z savoli guruhida
            self.assertIn(it["key"], meta["keys"])
            self.assertNotIn((it["custom_id"], it["key"]), seen)
            seen.add((it["custom_id"], it["key"]))
        self.assertEqual(len(seen), sum(len(v["keys"]) for v in self.m["requests"].values()))

    def test_sxema_va_xabar(self):
        r = self.reqs[0]
        keys = self.m["requests"][r["custom_id"]]["keys"]
        self.assertEqual(keys, [f"D{i}" for i in range(1, len(keys) + 1)])
        sch = r["params"]["output_config"]["format"]["schema"]
        self.assertEqual(sch["required"], keys)
        self.assertFalse(sch["additionalProperties"])
        self.assertEqual(r["params"]["system"][0]["text"], L.SYSTEM_PROMPT_GROUP)
        c = r["params"]["messages"][0]["content"]
        self.assertEqual(c.count("<question>"), 1)
        for k in keys:
            self.assertIn(f'<document id="{k}"', c)
        self.assertNotIn("temperature", r["params"])
        self.assertNotIn("thinking", r["params"])

    def test_tartib_deterministik(self):
        self.assertEqual(L.group_order("q1", 0, 10), L.group_order("q1", 0, 10))
        self.assertEqual(sorted(L.group_order("q1", 0, 10)), list(range(10)))
        self.assertTrue(any(L.group_order(f"q{i}", 0, 10) != list(range(10)) for i in range(5)))

    def test_parse_scores(self):
        self.assertEqual(L.parse_scores(msg('{"D1": 2, "D2": 0}'), ["D1", "D2"]), ({"D1": 2, "D2": 0}, "ok"))
        self.assertEqual(L.parse_scores(msg('{"D1": 2}'), ["D1", "D2"]), (None, "bad_score"))  # yetishmaydi
        self.assertEqual(L.parse_scores(msg('{"D1": 2, "D2": 0, "D3": 1}'), ["D1", "D2"]), (None, "bad_score"))
        self.assertEqual(L.parse_scores(msg('[2, 0]'), ["D1", "D2"]), (None, "bad_json"))

    def _answers(self, cid):
        """Manba hujjat -> 2, salbiy nazorat -> 0, qolgani -> 1."""
        ans = {}
        for p in self.m["pairs"]:
            if p["custom_id"] == cid:
                ans[p["key"]] = 2 if p["is_source"] else 1
        for c in self.m["neg_controls"]:
            if c["custom_id"] == cid:
                ans[c["key"]] = 0
        return ans

    def test_collect_baholarni_togri_hujjatga_bogalaydi(self):
        results = [{"custom_id": r["custom_id"], "type": "succeeded",
                    "message": msg(json.dumps(self._answers(r["custom_id"]))), "error": None} for r in self.reqs]
        raw, izoh, rep = L.collect(results, self.m)
        src = {(p["qid"], p["doc_id"]): p["is_source"] for p in self.m["pairs"]}
        for l in izoh["labels"]:
            self.assertEqual(l["score"], 2 if src[(l["qid"], l["doc_id"])] else 1)
        self.assertEqual(rep["positive_control_source_docs"]["share_2"], 1.0)
        self.assertEqual(rep["negative_control_random_docs"]["share_0"], 1.0)
        self.assertEqual(rep["status_requests"], {"ok": len(self.reqs)})
        self.assertEqual(izoh["llm"]["mode"], "guruh")

    def test_collect_bitta_sorov_xatosi_butun_guruhni_none_qiladi(self):
        bad = self.reqs[0]["custom_id"]
        results = [{"custom_id": r["custom_id"], "type": "succeeded",
                    "message": msg('{"D1": 1}' if r["custom_id"] == bad else json.dumps(self._answers(r["custom_id"]))),
                    "error": None} for r in self.reqs]
        _, izoh, _ = L.collect(results, self.m)
        n_bad = sum(1 for p in self.m["pairs"] if p["custom_id"] == bad)
        self.assertEqual(sum(l["score"] is None for l in izoh["labels"]), n_bad)

    def test_sinov_tanlovi_ikki_rejimda_bir_xil_savollar(self):
        pm, preqs = L.load_manifest(self.pdir), L.load_requests(self.pdir)
        qg, rg = L.sinov_pick(self.m, self.reqs, 3, 0)
        qp, rp = L.sinov_pick(pm, preqs, 3, 0)
        self.assertEqual(qg, qp)
        self.assertEqual(len(rg), 3)
        self.assertEqual(len(rp), sum(1 for v in pm["requests"].values() if v["qid"] in qp))

    def test_solishtir(self):
        pm, preqs = L.load_manifest(self.pdir), L.load_requests(self.pdir)
        _, rg = L.sinov_pick(self.m, self.reqs, 3, 0)
        _, rp = L.sinov_pick(pm, preqs, 3, 0)
        L.write_jsonl(os.path.join(self.dir, "sinov.jsonl"),
                      [{"custom_id": r["custom_id"], "scores": self._answers(r["custom_id"]), "status": "ok"} for r in rg])
        prow = []
        for r in rp:
            it = next(x for x in pm["pairs"] + pm["neg_controls"] if x["custom_id"] == r["custom_id"])
            s = 0 if r["custom_id"].startswith("n_") else (2 if it.get("is_source") else 1)
            prow.append({"custom_id": r["custom_id"], "scores": {"score": s}, "status": "ok"})
        L.write_jsonl(os.path.join(self.pdir, "sinov.jsonl"), prow)
        out = os.path.join(self.tmp, "sol.json")
        with redirect_stdout(io.StringIO()):
            L.main(["solishtir", "--a", self.dir, "--b", self.pdir, "--out", out])
        res = L.read_json(out)
        self.assertEqual(res["n_common"], len(prow))
        self.assertEqual((res["n_only_a"], res["n_only_b"]), (0, 0))
        self.assertEqual(res["exact_agreement"], 1.0)

    def test_prompt_sha_rejimga_bogliq(self):
        self.assertNotEqual(L.prompt_sha("guruh"), L.prompt_sha("juftlik"))
        self.assertEqual(self.m["prompt_sha"], L.prompt_sha("guruh"))


class TestRound2(unittest.TestCase):
    """2-tur: --exclude-qrels (salbiy nazorat oldingi tur baholanganlaridan qochadi) va --retest-n."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.dpath, self.ppath, self.pool = fake_data(self.tmp)
        # 1-tur: pool'ning yarmi baholangan (qrels + A izohi); 2-tur pool: qolgan yarmi
        half = len(self.pool) // 2
        r1, r2 = self.pool[:half], self.pool[half:]
        self.r1_path = os.path.join(self.tmp, "pool1.jsonl")
        self.r2_path = os.path.join(self.tmp, "pool2.jsonl")
        L.write_jsonl(self.r1_path, r1)
        L.write_jsonl(self.r2_path, r2)
        self.qrels = {}
        for i, p in enumerate(r1):
            self.qrels.setdefault(p["qid"], {})[p["doc_id"]] = i % 3
        self.qpath = os.path.join(self.tmp, "qrels.json")
        L.write_json(self.qpath, {"qrels": self.qrels})
        self.lpath = os.path.join(self.tmp, "izoh_A.json")
        L.write_json(self.lpath, {"labels": [{"pair_id": p["pair_id"], "score": i % 3} for i, p in enumerate(r1)]})
        self.dir = os.path.join(self.tmp, "A2")
        with redirect_stdout(io.StringIO()):
            L.main(["tayyorla", "--pool", self.r2_path, "--data", self.dpath, "--annotator", "A",
                    "--model", "claude-opus-5", "--neg", "5", "--mode", "juftlik", "--dir", self.dir,
                    "--exclude-qrels", self.qpath, "--retest-pool", self.r1_path, "--retest-labels", self.lpath,
                    "--retest-n", "2"])
        self.m = L.load_manifest(self.dir)
        self.reqs = L.load_requests(self.dir)

    def test_manifest(self):
        rt = self.m["retest_controls"]
        self.assertEqual(len(rt), 6)  # har darajadan 2
        self.assertEqual(sorted(r["r1_final"] for r in rt), [0, 0, 1, 1, 2, 2])
        self.assertTrue(all(r["r1_score"] == r["r1_final"] for r in rt))
        self.assertEqual(len(self.reqs), self.m["n_pairs"] + 5 + 6)
        self.assertTrue(all(L.CUSTOM_ID_RE.match(r["custom_id"]) for r in self.reqs))
        self.assertEqual(len({r["custom_id"] for r in self.reqs}), len(self.reqs))
        # salbiy nazorat oldingi tur baholanganlariga tushmaydi
        for c in self.m["neg_controls"]:
            self.assertNotIn(c["doc_id"], self.qrels.get(c["qid"], {}))

    def test_collect_retest_hisoboti_va_izohga_kirmaydi(self):
        res = []
        for r in self.reqs:
            cid = r["custom_id"]
            if cid.startswith("r_"):
                it = next(x for x in self.m["retest_controls"] if x["custom_id"] == cid)
                s = it["r1_final"]
            else:
                s = 0
            res.append({"custom_id": cid, "type": "succeeded", "message": msg('{"score": %d}' % s), "error": None})
        _, izoh, rep = L.collect(res, self.m)
        self.assertEqual(izoh["n"], self.m["n_pairs"])
        self.assertFalse({l["pair_id"] for l in izoh["labels"]} & {r["pair_id"] for r in self.m["retest_controls"]})
        rt = rep["retest_previous_round"]
        self.assertEqual(rt["vs_own_previous"]["exact"], 1.0)
        self.assertEqual(rt["vs_final_qrels"]["mean_shift"], 0.0)
        self.assertIsNone(rep["positive_control_source_docs"]["share_2"]) if rep["positive_control_source_docs"]["n_scored"] == 0 else None
        json.dumps(rep, allow_nan=False)

    def test_retest_qrelssiz_xato(self):
        with self.assertRaises(SystemExit), redirect_stdout(io.StringIO()):
            L.main(["tayyorla", "--pool", self.r2_path, "--data", self.dpath, "--annotator", "A",
                    "--model", "claude-opus-5", "--neg", "0", "--mode", "juftlik",
                    "--dir", os.path.join(self.tmp, "X"), "--retest-n", "2"])


if __name__ == "__main__":
    unittest.main()
