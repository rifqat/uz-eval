"""nllb_tarjima.py uchun testlar (faqat standart unittest; pytest bilan ham ishlaydi).

Tez testlar modelni yuklamaydi (soxta tokenizer/model). Haqiqiy NLLB-600M bilan sinov (MPS, ~10 s) faqat
NLLB_REAL_TEST=1 bo'lganda ishlaydi:
    .venv/bin/python -m unittest tests.test_nllb_tarjima -v
    NLLB_REAL_TEST=1 HF_HUB_OFFLINE=1 .venv/bin/python -m unittest tests.test_nllb_tarjima -v
"""
import json
import os
import re
import sys
import tempfile
import unittest
from unittest import mock

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import nllb_tarjima as N  # noqa: E402
from nllb_tarjima import NllbTranslator, has_letters, resolve_lang, resolve_model, split_long, split_sentences  # noqa: E402


def rejoin(parts):
    return "".join(s + sep for s, sep in parts)


# ---------------------------------------------------------------------------
# Soxta tokenizer va model (so'z = token)
# ---------------------------------------------------------------------------
class FakeTok:
    PAD, EOS, DEC = 1, 2, 2
    SPECIAL = {"uzn_Latn": 900001, "rus_Cyrl": 900002, "eng_Latn": 900003}

    def __init__(self, src_lang="uzn_Latn"):
        self.src_lang = src_lang
        self.w2i, self.i2w = {}, {}

    def _id(self, w):
        if w not in self.w2i:
            i = 10 + len(self.w2i)
            self.w2i[w], self.i2w[i] = i, w
        return self.w2i[w]

    def get_vocab(self):
        return dict(self.SPECIAL)

    def convert_tokens_to_ids(self, t):
        return self.SPECIAL[t]

    def __call__(self, texts, add_special_tokens=True, return_tensors=None, padding=False, truncation=False,
                 max_length=None):
        ids = []
        for t in texts:
            x = [self._id(w) for w in t.split()]
            if add_special_tokens:
                x = [self.SPECIAL[self.src_lang]] + x + [self.EOS]
            if truncation and max_length:
                x = x[:max_length]
            ids.append(x)
        if return_tensors != "pt":
            return {"input_ids": ids}
        L = max(len(x) for x in ids)
        inp = torch.tensor([x + [self.PAD] * (L - len(x)) for x in ids])
        att = torch.tensor([[1] * len(x) + [0] * (L - len(x)) for x in ids])
        return {"input_ids": inp, "attention_mask": att}

    def batch_decode(self, gen, skip_special_tokens=True):
        out = []
        for row in gen.tolist():
            ws = [self.i2w[i] for i in row if i in self.i2w] if skip_special_tokens else [str(i) for i in row]
            out.append(" ".join(ws))
        return out


class FakeModel:
    """'Tarjima' = so'zlar KATTA harfda (yangi tokenlar), [</s>, forced_bos, ...] bilan, oxiri padding."""

    def __init__(self, tok):
        self.tok, self.calls = tok, []

    def generate(self, input_ids, attention_mask, **kw):
        self.calls.append({"shape": tuple(input_ids.shape), **kw})
        rows = []
        for ids, att in zip(input_ids.tolist(), attention_mask.tolist()):
            words = [self.tok.i2w[i] for i, a in zip(ids, att) if a and i in self.tok.i2w]
            rows.append([self.tok.DEC, kw["forced_bos_token_id"]] + [self.tok._id(w.upper()) for w in words]
                        + [self.tok.EOS])
        L = max(len(r) for r in rows)
        return torch.tensor([r + [self.tok.PAD] * (L - len(r)) for r in rows])


def fake_translator(src="uzn_Latn", tgt="rus_Cyrl", split="always", batch_size=32, max_batch_tokens=4096,
                    max_src_tokens=512, translate_fn=None):
    """Modelni yuklamasdan NllbTranslator obyektini yig'ish."""
    tr = object.__new__(NllbTranslator)
    tr.torch = torch
    tr.model_id = "fake/nllb"
    tr.src_in, tr.tgt_out = resolve_lang(src), resolve_lang(tgt)
    tr.src = "uzn_Latn" if tr.src_in == N.UZ_CYRL else tr.src_in
    tr.tgt = "uzn_Latn" if tr.tgt_out == N.UZ_CYRL else tr.tgt_out
    tr.device, tr.dtype = "cpu", torch.float32
    tr.num_beams, tr.batch_size, tr.max_batch_tokens = 4, batch_size, max_batch_tokens
    tr.max_src_tokens, tr.split, tr.verbose, tr.load_seconds = max_src_tokens, split, False, 0.0
    tr.tok = FakeTok(tr.src)
    tr.tgt_id = tr.tok.convert_tokens_to_ids(tr.tgt)
    tr.model = FakeModel(tr.tok)
    if translate_fn is not None:
        tr.calls = []

        def ts(segments):
            tr.calls.append(list(segments))
            return [translate_fn(s) for s in segments]
        tr.translate_segments = ts
    return tr


# ---------------------------------------------------------------------------
# Segmentatsiya
# ---------------------------------------------------------------------------
class TestSplitSentences(unittest.TestCase):
    CASES = [
        "Birinchi jumla.\n12", "Salom.\nOk", "A sentence here.\n—", "  Bosh bo'shliq. Ikkinchi gap.  ",
        "1. Birinchi band. 2. Ikkinchi band.", "U keldi... Keyin ketdi!", "Narxi 5.5 mln. so'm. Yana",
        "A. Navoiy tug'ildi. U shoir.", '"Salom!" dedi u. Keyin ketdi.', "Ha. Yo'q.", "12", "—", "", "   ",
        "\n\n", "Abc. Def ghi.", "Line1\r\nLine2", "Жил-был кот. Он спал. И т.д. Конец.",
        "Hello world?! Yes.", "x\n\ny", "Raqam: 1.\n2.\n3.", "Birinchi gap.  \n  Ikkinchi gap.",
        "\n\nBosh qator.\nIkkinchi qator.\n\n", "Oʻzbekiston Respublikasi. Gʻalaba kuni!", "a. b. c.",
        "Savol? «Javob» shu. (Izoh) bor.", "…", "Tugadi.\t\tYana bir.",
    ]

    def test_rejoin_preserves_text(self):
        for c in self.CASES:
            self.assertEqual(rejoin(split_sentences(c)), c.lstrip(), repr(c))

    def test_no_empty_and_no_newline_inside_segment(self):
        for c in self.CASES:
            for s, sep in split_sentences(c):
                self.assertTrue(s.strip(), repr(c))
                self.assertEqual(s, s.strip(), repr(c))
                self.assertNotIn("\n", s, repr(c))
                self.assertFalse(sep.strip(), repr(c))  # ajratgich faqat bo'shliq

    def test_trailing_short_piece_after_newline_stays_separate(self):
        self.assertEqual(split_sentences("Salom.\nOk"), [("Salom.", "\n"), ("Ok", "")])
        self.assertEqual(split_sentences("x\n\ny"), [("x", "\n\n"), ("y", "")])
        self.assertEqual(split_sentences("Raqam: 1.\n2.\n3."), [("Raqam: 1.", "\n"), ("2.", "\n"), ("3.", "")])

    def test_short_piece_merges_within_line(self):
        self.assertEqual(split_sentences("Ha. Yo'q."), [("Ha. Yo'q.", "")])
        self.assertEqual(split_sentences("1. Birinchi band. 2. Ikkinchi band."),
                         [("1. Birinchi band.", " "), ("2. Ikkinchi band.", "")])
        # oxirgi qisqa bo'lak bir qator ichida oldingisiga qo'shiladi
        self.assertEqual(split_sentences("Birinchi gap tugadi. Ok"), [("Birinchi gap tugadi. Ok", "")])

    def test_initials_and_abbreviations(self):
        self.assertEqual(len(split_sentences("A. Navoiy tug'ildi. U shoir.")), 2)
        self.assertEqual(len(split_sentences("Prof. Karimov keldi. Dr. Smith ham.")), 2)
        self.assertEqual(len(split_sentences("В 1991 г. Узбекистан стал независимым. Это важно.")), 2)
        self.assertEqual(len(split_sentences("U keldi dedi u. Keyin ketdi.")), 2)

    def test_no_split_before_lowercase(self):
        self.assertEqual(len(split_sentences("Narxi 5 mln. so'm bo'ldi.")), 1)

    def test_real_datasets_roundtrip(self):
        for name in ("belebele_uzn.json", "webfaq_uzb.json", "belebele_cross_uzn_Latn__rus_Cyrl.json"):
            path = os.path.join(ROOT, "data", name)
            if not os.path.exists(path):
                continue
            with open(path, encoding="utf-8") as f:
                d = json.load(f)
            for x in d["corpus"] + d["queries"]:
                parts = split_sentences(x["text"])
                self.assertEqual(rejoin(parts), x["text"].lstrip(), x["id"])
                for s, _ in parts:
                    self.assertNotIn("\n", s, x["id"])


class TestSplitLong(unittest.TestCase):
    @staticmethod
    def ntok(s):
        return len(s.split())

    def test_short_unchanged(self):
        self.assertEqual(split_long("a b c", self.ntok, 5), ["a b c"])

    def test_clause_then_word_split_bounds_and_content(self):
        seg = "bir ikki uch, to'rt besh olti yetti sakkiz to'qqiz o'n; a b c d e f g h i j k l m n o p"
        for mx in (1, 2, 3, 5, 8):
            pieces = split_long(seg, self.ntok, mx)
            self.assertTrue(all(self.ntok(p) <= mx for p in pieces), (mx, pieces))
            self.assertEqual(" ".join(pieces).split(), seg.split(), mx)  # so'zlar tartibi va soni saqlanadi

    def test_single_huge_word_char_slicing_nonuniform(self):
        # token = undosh harf yoki unli harflar ketma-ketligi: tokenlar belgilarga notekis taqsimlangan
        def ntok(s):
            return len(re.findall(r"[aeiou]+|[^aeiou]", s))
        word = "a" * 300 + "bcdfghjklmnpqrstvwxz" * 20
        pieces = split_long(word, ntok, 50)
        self.assertEqual("".join(pieces), word)
        self.assertTrue(all(ntok(p) <= 50 for p in pieces), [ntok(p) for p in pieces])


class TestResolve(unittest.TestCase):
    def test_lang_codes(self):
        self.assertEqual(resolve_lang("uzn"), "uzn_Latn")
        self.assertEqual(resolve_lang("RU"), "rus_Cyrl")
        self.assertEqual(resolve_lang("uzn_Cyrl"), "uzn_Cyrl")
        self.assertEqual(resolve_lang("uzn_cyrl"), "uzn_Cyrl")
        self.assertEqual(resolve_lang("RUS_CYRL"), "rus_Cyrl")
        self.assertEqual(resolve_lang("eng-Latn"), "eng_Latn")
        self.assertEqual(resolve_lang(" kaz_Cyrl "), "kaz_Cyrl")
        self.assertEqual(resolve_lang("zho_Hans"), "zho_Hans")

    def test_models(self):
        self.assertEqual(resolve_model("1.3b"), "facebook/nllb-200-distilled-1.3B")
        self.assertEqual(resolve_model("3.3B"), "facebook/nllb-200-3.3B")
        self.assertEqual(resolve_model("org/custom"), "org/custom")


# ---------------------------------------------------------------------------
# Partiyalash va generatsiya (soxta model)
# ---------------------------------------------------------------------------
class TestBatching(unittest.TestCase):
    def test_batches_cover_all_and_respect_limits(self):
        tr = fake_translator(batch_size=3, max_batch_tokens=40)
        lens = sorted([30, 18, 12, 12, 11, 9, 7, 7, 5, 3, 3, 1, 0], reverse=True)
        items = [(f"s{i}", n) for i, n in enumerate(lens)]
        batches = list(tr._batches(items))
        flat = [i for b in batches for i in b]
        self.assertEqual(flat, list(range(len(items))))  # hammasi, bir martadan, tartib bilan
        for b in batches:
            self.assertLessEqual(len(b), 3)
            if len(b) > 1:  # bitta element budjetdan oshsa ham yolg'iz partiya bo'ladi
                self.assertLessEqual((items[b[0]][1] + 2) * len(b), 40)

    def test_translate_segments_order_and_generate_args(self):
        tr = fake_translator(batch_size=2, max_batch_tokens=10**6)
        segs = ["bir", "uch so'zli gap", "ikki so'z", "to'rt so'zdan iborat gap", "yana bir"]
        out = tr.translate_segments(segs)
        self.assertEqual(out, [s.upper() for s in segs])  # uzunlik bo'yicha saralash tartibni buzmaydi
        self.assertEqual(len(tr.model.calls), 3)
        for c in tr.model.calls:
            self.assertEqual(c["forced_bos_token_id"], FakeTok.SPECIAL["rus_Cyrl"])
            self.assertFalse(c["do_sample"])
            self.assertEqual(c["num_beams"], 4)
            self.assertIsNone(c["max_length"])
            self.assertEqual(c["max_new_tokens"], min(int(1.5 * c["shape"][1]) + 16, N.MAX_POS - 2))
        # birinchi partiyada eng uzunlari
        self.assertEqual(tr.model.calls[0]["shape"], (2, 6))

    def test_translate_segments_empty(self):
        tr = fake_translator()
        self.assertEqual(tr.translate_segments([]), [])
        self.assertEqual(tr.model.calls, [])


class TestTranslate(unittest.TestCase):
    def test_order_dedup_rejoin(self):
        tr = fake_translator(translate_fn=lambda s: f"<{s}>")
        texts = ["Birinchi gap. Ikkinchi gap.", "Ikkinchi gap.", "Yangi qator.\n\nKeyingisi.", "", "   "]
        out, st = tr.translate(texts)
        self.assertEqual(out, ["<Birinchi gap.> <Ikkinchi gap.>", "<Ikkinchi gap.>",
                               "<Yangi qator.>\n\n<Keyingisi.>", "", "   "])
        self.assertEqual(st["texts"], 5)
        self.assertEqual(st["segments"], 5)
        self.assertEqual(st["unique_segments"], 4)
        self.assertEqual(len(tr.calls), 1)
        self.assertEqual(len(tr.calls[0]), len(set(tr.calls[0])))

    def test_letter_free_segments_pass_through(self):
        tr = fake_translator(translate_fn=lambda s: f"<{s}>")
        out, st = tr.translate(["Ro'yxat:\n1.\nBirinchi band.\n—\n2023", "12", "..."])
        self.assertEqual(out, ["<Ro'yxat:>\n1.\n<Birinchi band.>\n—\n2023", "12", "..."])
        self.assertEqual(st["passthrough_segments"], 5)
        self.assertEqual(tr.calls[0], ["Ro'yxat:", "Birinchi band."])
        self.assertFalse(has_letters("12.05 — (3)"))
        self.assertTrue(has_letters("12 ta"))

    def test_uzn_latn_apostrophes_normalized_to_ascii(self):
        tr = fake_translator(translate_fn=lambda s: s)
        out, st = tr.translate(["Bank kartasi yoʻqolsa nima qilish kerak?", "Gʻalaba va maʼno", "O`zbek tili"])
        self.assertEqual(out, ["Bank kartasi yo'qolsa nima qilish kerak?", "G'alaba va ma'no", "O'zbek tili"])
        self.assertEqual(st["apostrophes_normalized"], 3)
        tr2 = fake_translator(src="rus_Cyrl", tgt="uzn_Latn", translate_fn=lambda s: s)
        out2, st2 = tr2.translate(["Слово ‘тест’ здесь."])
        self.assertEqual(out2, ["Слово ‘тест’ здесь."])  # boshqa tillarga tegilmaydi
        self.assertEqual(st2["apostrophes_normalized"], 0)

    def test_uzn_cyrl_source_and_target(self):
        tr = fake_translator(src="uzn_Cyrl", tgt="rus_Cyrl", translate_fn=lambda s: s)
        out, st = tr.translate(["Банк картаси йўқолса нима қилиш керак?"])
        self.assertEqual(out, ["Bank kartasi yo'qolsa nima qilish kerak?"])
        self.assertEqual(st["transliterated"], 1)
        self.assertEqual(tr.tok.src_lang, "uzn_Latn")
        tr2 = fake_translator(src="rus_Cyrl", tgt="uzn_Cyrl", translate_fn=lambda s: "Bank kartasi yo'qoldi.")
        self.assertEqual(tr2.tgt_id, FakeTok.SPECIAL["uzn_Latn"])
        out2, _ = tr2.translate(["Карта пропала."])
        self.assertEqual(out2, ["Банк картаси йўқолди."])

    def test_long_segments_split_and_rejoined(self):
        tr = fake_translator(max_src_tokens=3, translate_fn=lambda s: f"<{s}>")
        out, _ = tr.translate(["bir ikki uch to'rt besh olti yetti. Ikkinchi gap."])
        self.assertEqual(out, ["<bir ikki uch> <to'rt besh olti> <yetti.> <Ikkinchi gap.>"])
        self.assertTrue(all(len(s.split()) <= 3 for s in tr.calls[0]))

    def test_split_long_mode(self):
        tr = fake_translator(split="long", translate_fn=lambda s: f"<{s}>")
        out, st = tr.translate(["  Birinchi gap. Ikkinchi gap.  "])
        self.assertEqual(out, ["<Birinchi gap. Ikkinchi gap.>"])
        self.assertEqual(st["segments"], 1)

    def test_end_to_end_with_fake_model_deterministic(self):
        tr = fake_translator(batch_size=2)
        texts = ["Bir gap. Ikki gap bor.", "Uch.\nTo'rt besh olti yetti.", "Bir gap."]
        a, _ = tr.translate(texts)
        b, _ = tr.translate(list(reversed(texts)))
        self.assertEqual(a, ["BIR GAP. IKKI GAP BOR.", "UCH.\nTO'RT BESH OLTI YETTI.", "BIR GAP."])
        self.assertEqual(b, list(reversed(a)))

    def test_bad_params_raise(self):
        with self.assertRaises(ValueError):
            NllbTranslator(max_src_tokens=0)
        with self.assertRaises(ValueError):
            NllbTranslator(split="sometimes")


# ---------------------------------------------------------------------------
# CLI: JSON formati
# ---------------------------------------------------------------------------
class TestMainJson(unittest.TestCase):
    def run_main(self, data, argv):
        with tempfile.TemporaryDirectory() as td:
            src, out = os.path.join(td, "in.json"), os.path.join(td, "out.json")
            with open(src, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False)

            def fake_init(self, model="600M", src_lang="uzn_Latn", tgt_lang="rus_Cyrl", **kw):
                ft = fake_translator(src_lang, tgt_lang, translate_fn=lambda s: f"T[{s}]")
                self.__dict__.update(ft.__dict__)
                self.model_id = N.resolve_model(model)

            with mock.patch.object(NllbTranslator, "__init__", fake_init), \
                    mock.patch.object(sys, "argv", ["nllb_tarjima.py", "--src", src, "--out", out] + argv), \
                    mock.patch("builtins.print"):
                N.main()
            with open(out, encoding="utf-8") as f:
                return json.load(f)

    DATA = {"corpus": [{"id": "p1", "text": "Hujjat matni."}, {"id": "p2", "text": "Ikkinchi hujjat."}],
            "queries": [{"id": "q1", "text": "Savol bormi?", "relevant": ["p1"], "split": "test"},
                        {"id": "q2", "text": "Oʻzbek savol?", "relevant": ["p2"]}]}

    def test_queries_then_corpus(self):
        d1 = self.run_main(self.DATA, ["--field", "queries"])
        self.assertEqual(d1["corpus"], self.DATA["corpus"])  # boshqa maydon o'zgarmaydi
        q1 = d1["queries"][0]
        self.assertEqual(q1, {"id": "q1", "text": "T[Savol bormi?]", "relevant": ["p1"], "split": "test",
                              "orig": "Savol bormi?"})
        self.assertEqual(d1["queries"][1]["orig"], "Oʻzbek savol?")  # orig asl ko'rinishda (normalizatsiyasiz)
        self.assertEqual(d1["queries"][1]["text"], "T[O'zbek savol?]")
        t = d1["translation"]
        self.assertEqual((t["model"], t["from"], t["to"], t["field"]),
                         ("facebook/nllb-200-distilled-600M", "uzn_Latn", "rus_Cyrl", "queries"))
        for k in ("seconds", "load_seconds", "num_beams", "split", "max_src_tokens", "device", "dtype", "texts",
                  "segments", "unique_segments", "transliterated", "apostrophes_normalized",
                  "passthrough_segments"):
            self.assertIn(k, t)
        self.assertEqual(t["apostrophes_normalized"], 1)
        self.assertTrue(d1["description"].startswith("Savollar facebook/"))  # bosh " | " yo'q
        self.assertNotIn("translation_history", d1)

        d2 = self.run_main(d1, ["--field", "corpus", "--from", "rus", "--to", "uzn", "--model", "1.3B"])
        self.assertEqual(d2["queries"], d1["queries"])
        self.assertEqual(d2["corpus"][0], {"id": "p1", "text": "T[Hujjat matni.]", "orig": "Hujjat matni."})
        self.assertEqual(d2["translation"]["field"], "corpus")
        self.assertEqual(d2["translation"]["from"], "rus_Cyrl")
        self.assertEqual(d2["translation_history"], [d1["translation"]])
        self.assertIn(" | Korpus facebook/nllb-200-distilled-1.3B", d2["description"])


# ---------------------------------------------------------------------------
# Haqiqiy model (ixtiyoriy)
# ---------------------------------------------------------------------------
@unittest.skipUnless(os.environ.get("NLLB_REAL_TEST") == "1", "NLLB_REAL_TEST=1 bo'lganda ishlaydi")
class TestRealNllb600M(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tr = NllbTranslator("600M", "uzn_Latn", "rus_Cyrl", verbose=False)

    def test_forced_bos_russian_and_deterministic(self):
        tok = self.tr.tok
        enc = tok(["Salom dunyo"])["input_ids"][0]
        self.assertEqual(tok.convert_ids_to_tokens(enc)[0], "uzn_Latn")
        self.assertEqual(enc[-1], tok.eos_token_id)
        s3 = ["Toshkentdan Samarqandga poyezdda qancha vaqt ketadi?",
              "Matnga ko'ra, yo'lbarslar va sherlar o'rtasidagi farq nimada?",
              "Bank kartasi yo'qolsa nima qilish kerak?"]
        a, _ = self.tr.translate(s3)
        b, _ = self.tr.translate(s3)
        self.assertEqual(a, b)
        self.assertEqual([self.tr.translate([s])[0][0] for s in s3], a)  # partiya/padding ta'sir qilmaydi
        for o in a:
            cyr = sum("а" <= c.lower() <= "я" or c in "ёЁ" for c in o)
            lat = sum("a" <= c.lower() <= "z" for c in o)
            self.assertGreater(cyr, 10 * max(lat, 1) - 1, o)
            self.assertNotIn("rus_Cyrl", o)
        self.assertIn("Ташкент", a[0])
        self.assertIn("карт", a[2])

    def test_rus_to_uzn_passages(self):
        tr = NllbTranslator("600M", "rus_Cyrl", "uzn_Latn", verbose=False)
        with open(os.path.join(ROOT, "data", "belebele_cross_uzn_Latn__rus_Cyrl.json"), encoding="utf-8") as f:
            d = json.load(f)
        ps = [d["corpus"][0]["text"], d["corpus"][1]["text"]]
        out, st = tr.translate(ps)
        self.assertEqual(st["segments"], 10)
        for p, o in zip(ps, out):
            lat = sum("a" <= c.lower() <= "z" for c in o)
            cyr = sum("а" <= c.lower() <= "я" for c in o)
            self.assertGreater(lat, 20 * max(cyr, 1), o)
            # jumla soni saqlanadi (har bir segment alohida tarjima qilinib qayta qo'shilgan)
            self.assertEqual(len(split_sentences(o)), len(split_sentences(p)), o)
            self.assertGreater(len(o), 0.6 * len(p))


if __name__ == "__main__":
    unittest.main()
