"""uzrag_claude.py (Claude bilan savol yaratish: eksport/import) uchun testlar. Model chaqirilmaydi.

Ishga tushirish:  .venv/bin/python -m unittest tests.test_uzrag_claude -v
"""
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import uzrag_claude as C  # noqa: E402
import uzrag_savollar as S  # noqa: E402


def fake_corpus(path, n=7, prefix="lex"):
    with open(path, "w", encoding="utf-8") as f:
        for i in range(n):
            doc = 100 + i % 3 if prefix == "lex" else f"wiki{i % 3}"
            text = ("Ishchi yillik mehnat taʼtili olish huquqiga ega va ish beruvchi uni berishi shart " * 3).strip()
            r = {"id": f"{prefix}{doc}_{i}", "doc": doc, "title_lat": f"{i + 1}-modda. Taʼtil", "text_lat": text,
                 "n_words": len(text.split())}
            if prefix == "lex":
                r.update({"title_cyr": f"{i + 1}-модда. Таътил", "text_cyr": "Ишчи йиллик меҳнат таътили олади"})
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


GOOD = {"rasmiy": "Yillik mehnat taʼtilini qanday olsa boʻladi?",
        "sozlashuv": "otpuskani qanaqa olsa boladi aka",
        "sozlashuv_kirill": "отпускани қанақа олса бўлади ака"}


def run(argv):
    buf = io.StringIO()
    with redirect_stdout(buf):
        r = C.main(argv)
    return r, buf.getvalue()


class TestExportImport(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = self.tmp.name
        self.src = os.path.join(self.d, "lex.jsonl")
        fake_corpus(self.src)
        self.outdir = os.path.join(self.d, "b")

    def tearDown(self):
        self.tmp.cleanup()

    def export(self, *extra):
        return run(["export", "--src", self.src, "--n", "5", "--batch", "2", "--min-words", "1",
                    "--outdir", self.outdir, *extra])

    def test_export_matches_uzrag_savollar(self):
        self.export()
        recs = [json.loads(l) for l in open(self.src, encoding="utf-8")]
        chosen = S.sample(recs, 5, 0, 1, 400)
        meta = json.load(open(os.path.join(self.outdir, "meta.json")))
        self.assertEqual(meta["ids"], [r["id"] for r in chosen])
        self.assertEqual(meta["n_batches"], 3)
        b0 = json.load(open(os.path.join(self.outdir, "batch_000.json"), encoding="utf-8"))
        self.assertEqual(b0["system"], S.system_for(chosen[0]))
        self.assertEqual(b0["prompt_version"], S.PROMPT_VERSION)
        self.assertEqual([it["user"] for it in b0["items"]], [S.build_user(r) for r in chosen[:2]])
        self.assertNotIn("modda", b0["items"][0]["user"].split("\n")[0].lower())  # modda raqami berilmaydi
        with self.assertRaises(SystemExit):  # qayta eksport --force siz
            self.export()
        self.export("--force")

    def write_out(self, batch, items, model="claude-opus-5-5"):
        with open(os.path.join(self.outdir, f"batch_{batch:03d}.out.json"), "w", encoding="utf-8") as f:
            json.dump({"model": model, "items": items}, f, ensure_ascii=False)

    def test_import_roundtrip(self):
        self.export()
        ids = json.load(open(os.path.join(self.outdir, "meta.json")))["ids"]
        self.write_out(0, [{"id": ids[0], **GOOD},
                           {"id": ids[1], **GOOD, "revised": True,
                            "draft": {"rasmiy": "eski savol matni bu", "sozlashuv": "eski gap",
                                      "sozlashuv_kirill": "эски гап"}}])
        bad = dict(GOOD, sozlashuv_kirill="otpuskani qanaqa olsa boladi")  # kirill emas -> tekshiruvdan o'tmaydi
        self.write_out(1, [{"id": ids[2], **bad}])
        out = os.path.join(self.d, "q.jsonl")
        _, txt = run(["import", "--src", self.src, "--rawdir", self.outdir, "--out", out])
        rows = [json.loads(l) for l in open(out, encoding="utf-8")]
        qrows = [r for r in rows if "qid" in r]
        self.assertEqual(len(qrows), 4)
        self.assertEqual([r for r in rows if "error" in r][0]["src_id"], ids[2])
        r0 = qrows[0]
        self.assertEqual((r0["qid"], r0["style"], r0["text_cyr_src"]), (f"{ids[0]}_r", "rasmiy", "translit"))
        self.assertEqual(r0["backend"], "claude-code")
        self.assertEqual(r0["model"], "claude-opus-5-5")
        self.assertEqual(r0["prompt"], S.PROMPT_VERSION)
        for k in ("overlap", "overlap_body", "overlap_noapos", "overlap_cyr"):
            self.assertIn(k, r0)
        s1 = [r for r in qrows if r["qid"] == f"{ids[1]}_s"][0]
        self.assertEqual(s1["text_cyr"], GOOD["sozlashuv_kirill"])
        self.assertTrue(s1["critic_revised"])
        self.assertEqual((s1["draft_text"], s1["draft_text_cyr"]), ("eski gap", "эски гап"))
        self.assertIn("yo'q 2", txt)  # ids[3], ids[4] javobsiz
        # S.load_progress bilan mos: tayyor manbalar va xato urinishlar
        done, errors, versions = S.load_progress(out)
        self.assertEqual(done, {ids[0], ids[1]})
        self.assertEqual(errors, {ids[2]: 1})
        self.assertEqual(versions, {S.PROMPT_VERSION})

    def test_import_rejects_unknown_and_duplicate_ids(self):
        self.export()
        ids = json.load(open(os.path.join(self.outdir, "meta.json")))["ids"]
        out = os.path.join(self.d, "q.jsonl")
        self.write_out(0, [{"id": "lex999_0", **GOOD}])
        with self.assertRaises(SystemExit):
            run(["import", "--src", self.src, "--rawdir", self.outdir, "--out", out])
        self.write_out(0, [{"id": ids[0], **GOOD}])
        self.write_out(1, [{"id": ids[0], **GOOD}])
        with self.assertRaises(SystemExit):
            run(["import", "--src", self.src, "--rawdir", self.outdir, "--out", out])

    def test_export_rejects_mixed_sources(self):
        wiki = os.path.join(self.d, "wiki.jsonl")
        fake_corpus(wiki, prefix="wiki")
        mixed = os.path.join(self.d, "mixed.jsonl")
        with open(mixed, "w", encoding="utf-8") as f:
            f.write(open(self.src, encoding="utf-8").read() + open(wiki, encoding="utf-8").read())
        with self.assertRaises(SystemExit):
            run(["export", "--src", mixed, "--n", "14", "--batch", "14", "--min-words", "1",
                 "--outdir", os.path.join(self.d, "m")])


if __name__ == "__main__":
    unittest.main()
