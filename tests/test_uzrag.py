"""Yangi o'zbekcha to'plam vositalari va ikki tilli indeks uchun tarmoqsiz testlar."""
import contextlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import uzrag_lex as ul  # noqa: E402
import uzrag_annotatsiya as ua  # noqa: E402
import uzrag_savollar as us  # noqa: E402
import uzrag_wiki as uw  # noqa: E402
import uzrag_pool as up  # noqa: E402

LEX_HTML = """<html><body>
<div class="ACT_TITLE lx_elem"><div class="lx_elem2"><div class="lx_elem3"><span>Ҳужжатга таклиф юбориш</span></div></div>
<div name="-10" id="-10">Oʻzbekiston Respublikasining Mehnat kodeksi</div></div>
<div class="TEXT_HEADER_DEFAULT lx_elem"><div class="lx_elem2"><div class="lx_elem3"><span>UI</span></div></div>
<div name="-11" id="-11">I BOʻLIM. UMUMIY QOIDALAR</div></div>
<div class="TEXT_HEADER_DEFAULT lx_elem"><div class="lx_elem2"></div><div name="-12" id="-12">1-bob. Asosiy qoidalar</div></div>
<div class="CLAUSE_DEFAULT lx_elem"><div class="lx_elem2"><div class="lx_elem3"><span>UI</span></div></div>
<div name="-20" id="-20">1-modda. Munosabatlar</div></div>
<div class="INDEXES_ON_REF lx_no_select"><div name="onLBC-1" id="onLBC-1">[OKOZ: 05.00]</div></div>
<div class="ACT_TEXT lx_elem"><div class="lx_elem2"></div><div name="-21" id="-21">Birinchi <a href="#">havola</a> &amp; matn.</div></div>
<div class="ACT_TEXT lx_elem"><div class="lx_elem2"></div><div name="-22" id="-22">Ikkinchi paragraf.</div></div>
<div class="COMMENT lx_elem"><div name="-23" id="-23">(tahririy izoh)</div></div>
<div class="CLAUSE_DEFAULT lx_elem"><div class="lx_elem2"></div><div name="-30" id="-30">2-modda. Vazifalar</div></div>
<div class="ACT_TEXT lx_elem"><div class="lx_elem2"></div><div name="-31" id="-31">Uchinchi.</div></div>
</body></html>"""


class TestLex(unittest.TestCase):
    def test_parse_va_moddalar(self):
        el = ul.parse(LEX_HTML)
        kinds = [k for k, _, _ in el]
        self.assertNotIn("COMMENT", kinds)
        self.assertTrue(all("Ҳужжат" not in t and "UI" not in t and "OKOZ" not in t for _, _, t in el))
        arts = ul.articles(el)
        self.assertEqual(sorted(arts), [20, 30])
        self.assertEqual(arts[20]["title"], "1-modda. Munosabatlar")
        self.assertEqual(arts[20]["text"], "Birinchi havola & matn.\nIkkinchi paragraf.")
        self.assertEqual(arts[20]["chapter"], "I BOʻLIM. UMUMIY QOIDALAR / 1-bob. Asosiy qoidalar")
        self.assertEqual(arts[20]["doc_title"], "Oʻzbekiston Respublikasining Mehnat kodeksi")
        self.assertEqual(arts[30]["text"], "Uchinchi.")

    def test_publication_origin_va_eskirgan_kind(self):
        # [24] lx_elem bo'lmagan konteynerdagi raqamli div oxirgi lx_elem turini "meros" qilib olmasin
        html_ = LEX_HTML.replace("</body>", """<div class="CHANGES_ORIGINS"><div name="-40" id="-40">(o'zgartirish izohi)</div></div>
<div class="PUBLICATION_ORIGIN"><label id="s1"></label><div name="-41" id="-41">(Qonunchilik maʼlumotlari milliy bazasi, 29.10.2022-y.)</div></div>
</body>""")
        el = ul.parse(html_)
        self.assertNotIn(-41, [e for _, e, _ in el])
        self.assertNotIn(-40, [e for _, e, _ in el])
        self.assertEqual(ul.articles(el)[30]["text"], "Uchinchi.")

    def test_jadval_izoh_va_ustki_indeks(self):
        # [25] BY_DEFAULT jadvali va FOOTNOTE moddaga qo'shiladi; [27] <sup> -> ustki indeks
        html_ = """<html><body>
<div class="CLAUSE_DEFAULT lx_elem"><div class="lx_elem2"></div><div name="-50" id="-50">289<sup>1</sup>-modda. Soliq stavkalari</div></div>
<div class="ACT_TEXT lx_elem"><div class="lx_elem2"></div><div name="-51" id="-51">Ushbu Kodeks 126<sup>1</sup>-moddasining stavkalari quyidagicha:</div></div>
<div class="BY_DEFAULT lx_elem"><div class="lx_elem2"></div><div name="-52" id="-52"></div></div>
<div class="BY_DEFAULT lx_elem"><div class="lx_elem2"></div><div name="-53" id="-53"><table><tbody>
<tr>
<td><p><b>T/r</b></p></td>
<td><p><b>Turi</b></p></td>
<td><p>Stavka</p></td></tr>
<tr><td><p>1.</p></td><td>
<p>Sigaret*</p></td><td><p>2026-yildan:</p><p>340 000 soʻm</p></td></tr></tbody></table></div></div>
<div class="FOOTNOTE lx_elem"><div class="lx_elem2"></div><div name="-54" id="-54">* Izoh matni.</div></div>
<div class="TEXT_HEADER_DEFAULT lx_elem"><div class="lx_elem2"></div><div name="-55" id="-55">2-bob. Boshqa</div></div>
<div class="BY_DEFAULT lx_elem"><div class="lx_elem2"></div><div name="-56" id="-56">bob boshidagi jadval</div></div>
</body></html>"""
        arts = ul.articles(ul.parse(html_))
        self.assertEqual(list(arts), [50])
        self.assertEqual(arts[50]["title"], "289¹-modda. Soliq stavkalari")
        self.assertEqual(arts[50]["text"], "Ushbu Kodeks 126¹-moddasining stavkalari quyidagicha:\n"
                                           "T/r | Turi | Stavka\n1. | Sigaret* | 2026-yildan: 340 000 soʻm\n"
                                           "* Izoh matni.")

    def test_bob_ierarxiyasi(self):
        # [26] kirill "қисман" QISM emas; "§" bobni almashtirmaydi; yangi bob eski § ni olib tashlaydi
        self.assertEqual(ul.header_level("6-§. Иш ҳақи қисман сақланадиган таътиллар"), 4)
        self.assertEqual(ul.header_level("УМУМИЙ ҚИСМ"), 0)
        self.assertEqual(ul.header_level("1-Kichik boʻlim ASOSIY QOIDALAR"), 2)
        self.assertEqual(ul.header_level("5-bob. Soliq organlari boʻlimlari"), 3)
        H = "TEXT_HEADER_DEFAULT"
        el = [(H, 1, "УМУМИЙ ҚИСМ"), (H, 2, "I БЎЛИМ. УМУМИЙ"), (H, 3, "3-боб. Субъектлар"),
              (H, 4, "6-§. Иш ҳақи қисман сақланадиган таътиллар"), ("CLAUSE_DEFAULT", 5, "10-модда. А"),
              (H, 6, "4-боб. Бошқа"), ("CLAUSE_DEFAULT", 7, "11-модда. Б")]
        arts = ul.articles(el)
        self.assertEqual(arts[5]["chapter"], "УМУМИЙ ҚИСМ / I БЎЛИМ. УМУМИЙ / 3-боб. Субъектлар / "
                                             "6-§. Иш ҳақи қисман сақланадиган таътиллар")
        self.assertEqual(arts[7]["chapter"], "УМУМИЙ ҚИСМ / I БЎЛИМ. УМУМИЙ / 4-боб. Бошқа")

    def test_yozuv_tekshiruvi(self):
        uz = {1: {"title": "1-модда. Меҳнат", "text": "Ҳар ким меҳнат қилиш ҳуқуқига эга, ўз ғоялари билан."}}
        ru = {1: {"title": "Статья 1. Труд", "text": "Каждый имеет право на труд и свободный выбор работы."}}
        lat = {1: {"title": "1-modda. Mehnat", "text": "Har kim mehnat qilish huquqiga ega."}}
        ul.check_script(uz, "cyr")
        ul.check_script(lat, "lat")
        with self.assertRaises(ValueError):
            ul.check_script(ru, "cyr")    # ruscha nashr ID si
        with self.assertRaises(ValueError):
            ul.check_script(uz, "lat")
        with self.assertRaises(ValueError):
            ul.check_script({}, "lat")

    def test_main_xato_baland_ovozda_va_meta(self):
        # [28] olinmagan hujjat: meta faylda ro'yxat va nolga teng bo'lmagan chiqish kodi
        cyr_html = (LEX_HTML.replace("Oʻzbekiston Respublikasining Mehnat kodeksi", "Ўзбекистон Республикасининг Меҳнат кодекси")
                    .replace("1-modda. Munosabatlar", "1-модда. Муносабатлар")
                    .replace("2-modda. Vazifalar", "2-модда. Вазифалар")
                    .replace("Birinchi <a href=\"#\">havola</a> &amp; matn.", "Биринчи ҳавола ва қўшимча ғоя матни.")
                    .replace("Ikkinchi paragraf.", "Иккинчи параграф.").replace("Uchinchi.", "Учинчи."))

        def fake_fetch(doc, script, delay):
            if doc == 2:
                raise RuntimeError("https://lex.uz/docs/-2 olinmadi")
            return LEX_HTML if script == "lat" else cyr_html

        with tempfile.TemporaryDirectory() as t, mock.patch.object(ul, "fetch", fake_fetch), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as cm:
                ul.main(["--docs", "1", "2", "--min-words", "1", "--out", f"{t}/lex.jsonl"])
            self.assertNotEqual(cm.exception.code, 0)
            meta = json.load(open(f"{t}/lex.meta.json"))
            self.assertEqual([d["doc"] for d in meta["docs"]], [1])
            self.assertEqual([d["doc"] for d in meta["failed"]], [2])
            self.assertEqual(meta["docs"][0]["kept"], 2)
            recs = [json.loads(l) for l in open(f"{t}/lex.jsonl")]
            self.assertEqual(recs[0]["title_cyr"], "1-модда. Муносабатлар")
            # hammasi olinsa - 0 bilan tugaydi
            ul.main(["--docs", "1", "--min-words", "1", "--out", f"{t}/lex2.jsonl"])
            self.assertEqual(json.load(open(f"{t}/lex2.meta.json"))["failed"], [])


class TestKappa(unittest.TestCase):
    def test_darslik_misoli(self):
        a = [1] * 25 + [0] * 25
        b = [1] * 20 + [0] * 5 + [1] * 10 + [0] * 15
        self.assertAlmostEqual(ua.cohen_kappa(a, b, [0, 1]), 0.4)

    def test_toliq_kelishuv_va_qrels(self):
        with tempfile.TemporaryDirectory() as t:
            lab = lambda who, scores: {"annotator": who, "labels": [
                {"pair_id": f"p{i}", "qid": f"q{i // 2}", "doc_id": f"d{i}", "score": s, "note": ""}
                for i, s in enumerate(scores)]}
            json.dump(lab("A", [2, 0, 1, 2, None]), open(f"{t}/a.json", "w"))
            json.dump(lab("B", [2, 0, 2, 2, 1]), open(f"{t}/b.json", "w"))
            ua.main(["kappa", f"{t}/a.json", f"{t}/b.json", "--out", f"{t}/q.json"])
            out = json.load(open(f"{t}/q.json"))
            self.assertEqual(out["agreement"]["n_common"], 4)
            self.assertEqual(out["qrels"]["q1"]["d2"], 1)  # kelishmovchilik -> minimum
            self.assertEqual(len(out["disagreements"]), 1)

    def test_html_tartib_aralashadi_va_xavfsiz(self):
        with tempfile.TemporaryDirectory() as t:
            with open(f"{t}/pool.jsonl", "w") as f:
                for i in range(20):
                    f.write(json.dumps({"pair_id": f"p{i}", "qid": "q", "query": "savol", "doc_id": f"d{i}",
                                        "doc_text": "</script><b>x</b>"}) + "\n")
            ua.main(["html", "--pool", f"{t}/pool.jsonl", "--annotator", "A", "--out", f"{t}/a.html"])
            s = open(f"{t}/a.html").read()
            self.assertEqual(s.count("</script>"), 1)  # ma'lumot ichidagi </script> qochirilgan
            self.assertNotIn("__DATA__", s)

    def test_html_joy_belgilari_malumot_ichida_almashtirilmaydi(self):
        # [31] ma'lumotdagi "__WHO__"/"__HASH__" matni o'zgarmasin; har bir '<' qochiriladi
        tricky = "matn __WHO__ __HASH__ __DATA__ <!--<script> </script>\u2028oxiri"
        with tempfile.TemporaryDirectory() as t:
            with open(f"{t}/pool.jsonl", "w") as f:
                f.write(json.dumps({"pair_id": "p0", "qid": "q", "query": "savol", "doc_id": "d0",
                                    "doc_text": tricky}) + "\n")
            ua.main(["html", "--pool", f"{t}/pool.jsonl", "--annotator", "A<b>", "--out", f"{t}/a.html"])
            s = open(f"{t}/a.html", encoding="utf-8").read()
            script = s[s.index("<script>") + 8:s.rindex("</script>")]
            m = re.search(r"const DATA = (\[.*?\]); const WHO = (\".*?\");", script)
            self.assertNotIn("<", m.group(0))
            self.assertNotIn("<!--", script)
            self.assertEqual(json.loads(m.group(1))[0]["doc_text"], tricky)
            self.assertEqual(json.loads(m.group(2)), "A<b>")

    def _labels(self, t, name, scores, who):
        json.dump({"annotator": who, "labels": [
            {"pair_id": f"p{i}", "qid": f"q{i // 2}", "doc_id": f"d{i}", "score": sc, "note": ""}
            for i, sc in enumerate(scores)]}, open(f"{t}/{name}", "w"))

    def test_bitta_izohlovchi_siyosati_va_hakam(self):
        # [33] faqat bitta izohlovchi baholagan juftliklar: drop (ogohlantirish) / use; hakam har qanday juftlikka
        with tempfile.TemporaryDirectory() as t, contextlib.redirect_stdout(io.StringIO()):
            self._labels(t, "a.json", [2, 0, 1, None, None], "A")
            self._labels(t, "b.json", [2, 1, 1, 2], "B")
            json.dump({"labels": [{"pair_id": "p1", "qid": "q0", "doc_id": "d1", "score": 1},
                                  {"pair_id": "p9", "qid": "q7", "doc_id": "d9", "score": 2}]},
                      open(f"{t}/adj.json", "w"))
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                ua.main(["kappa", f"{t}/a.json", f"{t}/b.json", "--out", f"{t}/q1.json"])
            self.assertIn("OGOHLANTIRISH", err.getvalue())
            q1 = json.load(open(f"{t}/q1.json"))
            self.assertNotIn("d3", q1["qrels"].get("q1", {}))
            self.assertEqual(q1["agreement"]["single_annotated_dropped"], 1)
            with contextlib.redirect_stderr(io.StringIO()):
                ua.main(["kappa", f"{t}/a.json", f"{t}/b.json", "--single", "use", "--adjudication",
                         f"{t}/adj.json", "--out", f"{t}/q2.json"])
            q2 = json.load(open(f"{t}/q2.json"))
            self.assertEqual(q2["qrels"]["q1"]["d3"], 2)      # faqat B baholagan
            self.assertEqual(q2["qrels"]["q0"]["d1"], 1)      # hakam (A=0, B=1)
            self.assertEqual(q2["qrels"]["q7"]["d9"], 2)      # faqat hakam faylida
            self.assertEqual(q2["disagreements"], [])
            self.assertEqual(q2["agreement"]["adjudicated"], 2)

    def test_nan_kappa_null_boladi(self):
        with tempfile.TemporaryDirectory() as t, contextlib.redirect_stdout(io.StringIO()):
            self._labels(t, "a.json", [2, 2, 2], "A")
            self._labels(t, "b.json", [2, 2, 2], "B")
            ua.main(["kappa", f"{t}/a.json", f"{t}/b.json", "--out", f"{t}/q.json"])

            def bad(c):
                raise ValueError(c)
            out = json.loads(open(f"{t}/q.json").read(), parse_constant=bad)  # NaN bo'lsa xato beradi
            self.assertIsNone(out["agreement"]["kappa_3"])
            self.assertEqual(out["agreement"]["agreement"], 1.0)


JS_STUB = r"""
const els = {}; const store = {}; const blurred = [];
function el(id){ if(!els[id]) els[id] = {id, textContent:"", value:"", style:{}, scrollTop:0, classList:{toggle(){}},
  onclick:null, oninput:null, click(){ if (this.onclick) this.onclick(); }}; return els[id]; }
const btns = [2,1,0].map(s => ({dataset:{s:String(s)}, classList:{toggle(){}}, onclick:null, blur(){ blurred.push(s); }}));
globalThis.document = {getElementById: el, querySelectorAll: () => btns, addEventListener(t,f){ globalThis._key=f; },
  createElement(){ return {click(){}}; }, activeElement: null};
globalThis.localStorage = {getItem:k=>(k in store ? store[k] : null), setItem:(k,v)=>{store[k]=String(v);},
  key:j=>Object.keys(store)[j], get length(){ return Object.keys(store).length; }};
globalThis.URL = {createObjectURL: () => "blob:x"}; globalThis.Blob = function(parts){ globalThis._blob = parts.join(""); };
store["uzrag_izoh_A_2_deadbeef"] = JSON.stringify({p1: {s: 1, t: "x"}, pZ: {s: 2, t: "x"}});
store["uzrag_izoh_A_x_2_deadbeef"] = JSON.stringify({p2: {s: 0, t: "x"}});
"""

JS_ACTIONS = r"""
const res = {};
res.carried = st["p1"] ? st["p1"].s : null; res.other_annotator = st["p2"] ? "leaked" : null; res.notInData = !!st["pZ"];
res.firstShown = DATA[i].pair_id;
const key = e => _key(Object.assign({target: {tagName: "BODY"}, repeat: false, ctrlKey: false, metaKey: false, altKey: false}, e));
key({key: "2", repeat: true}); key({key: "2", ctrlKey: true}); key({key: "1", metaKey: true});
res.afterGuarded = Object.keys(st).filter(k => st[k].s !== undefined).sort().join(",");
btns[0].onclick(); res.blurred = blurred.join(",");
el("note").value = "faqat izoh"; el("note").oninput();
el("dl").onclick(); const out = JSON.parse(globalThis._blob);
res.scores = out.labels.map(x => x.pair_id + "=" + JSON.stringify(x.score)).join(",");
res.text0 = DATA.find(p => p.pair_id === "p0").doc_text;
JSON.stringify(res)
"""


@unittest.skipUnless(sys.platform == "darwin" and shutil.which("osascript"), "JavaScriptCore (osascript) kerak")
class TestAnnotatorJS(unittest.TestCase):
    """Yaratilgan HTML ichidagi skriptni JavaScriptCore'da (osascript -l JavaScript, DOM stub bilan) ishga tushirish."""

    def test_js_xatti_harakati(self):
        tricky = "__WHO__ </script><!--<script> matn"
        pool = [{"pair_id": "p0", "qid": "q0", "query": "savol 0", "doc_id": "d0", "doc_text": tricky},
                {"pair_id": "p1", "qid": "q0", "query": "savol 0", "doc_id": "d1", "doc_text": "b"},
                {"pair_id": "p2", "qid": "q1", "query": "savol 1", "doc_id": "d2", "doc_text": "c"}]
        with tempfile.TemporaryDirectory() as t:
            with open(f"{t}/pool.jsonl", "w") as f:
                for p in pool:
                    f.write(json.dumps(p, ensure_ascii=False) + "\n")
            ua.main(["html", "--pool", f"{t}/pool.jsonl", "--annotator", "A", "--keep-order", "--out", f"{t}/a.html"])
            s = open(f"{t}/a.html", encoding="utf-8").read()
            script = s[s.index("<script>") + 8:s.rindex("</script>")]
            with open(f"{t}/t.js", "w", encoding="utf-8") as f:
                f.write(JS_STUB + script + JS_ACTIONS)
            r = subprocess.run(["osascript", "-l", "JavaScript", f"{t}/t.js"], capture_output=True, text=True,
                               timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        res = json.loads(r.stdout.strip())
        self.assertEqual(res["carried"], 1)              # [34] eski kalitdagi baho pair_id bo'yicha ko'chdi
        self.assertIsNone(res["other_annotator"])        # "A_x" izohlovchisining bahosi aralashmadi
        self.assertFalse(res["notInData"])
        self.assertEqual(res["firstShown"], "p0")
        self.assertEqual(res["afterGuarded"], "p1")      # [32] e.repeat / Ctrl / Cmd bilan baho qo'yilmadi
        self.assertEqual(res["blurred"], "2")            # [32] bosilgan tugmadan fokus olinadi
        # p0 = 2 (tugma), p1 = 1 (ko'chgan); p2 - faqat izoh: score null (undefined emas)
        self.assertEqual(res["scores"], "p0=2,p1=1,p2=null")
        self.assertEqual(res["text0"], tricky)           # [31]


class TestSavollar(unittest.TestCase):
    GOOD = '{"rasmiy": "Ta\'til necha kun?", "sozlashuv": "otpuska nechi kun", "sozlashuv_kirill": "отпуска нечи кун"}'

    def test_parse_json(self):
        self.assertEqual(us.parse_json("```json\n" + self.GOOD + "\n```"),
                         {"rasmiy": "Ta'til necha kun?", "sozlashuv": "otpuska nechi kun",
                          "sozlashuv_kirill": "отпуска нечи кун"})
        self.assertIsNone(us.parse_json("javob yo'q"))
        self.assertIsNone(us.parse_json('{"rasmiy": "x"}'))  # 1 so'z - juda qisqa
        # [30] qisman javob (bitta uslub yoki kirill varianti yo'q) - xato
        self.assertIsNone(us.parse_json('{"rasmiy": "Ta\'til necha kun?", "sozlashuv": "otpuska nechi kun"}'))
        self.assertIsNone(us.parse_json('{"rasmiy": "Ta\'til necha kun?", "sozlashuv": "x"}'))
        # [4] kirill varianti kirillda bo'lishi shart
        self.assertIsNone(us.parse_json('{"rasmiy": "Ta\'til necha kun?", "sozlashuv": "otpuska nechi kun",'
                                        ' "sozlashuv_kirill": "otpuska nechi kun"}'))

    def test_tirnoqlar_juft_bolsa_olinadi(self):
        self.assertEqual(us.strip_quotes('"Ta\'til necha kun?"'), "Ta'til necha kun?")
        self.assertEqual(us.strip_quotes("«“Mehnat nima?”»"), "Mehnat nima?")
        self.assertEqual(us.strip_quotes("«“Mehnat” nima?»"), "“Mehnat” nima?")
        self.assertEqual(us.strip_quotes("«Mehnat» kodeksi nima deydi?"), "«Mehnat» kodeksi nima deydi?")
        self.assertEqual(us.strip_quotes('"Mehnat" va "ta\'til" farqi"'), '"Mehnat" va "ta\'til" farqi"')
        self.assertEqual(us.strip_quotes('Nima deydi «Mehnat»'), 'Nima deydi «Mehnat»')

    def test_sample_teng_taqsimot(self):
        recs = [{"id": f"{d}_{i}", "doc": d, "n_words": 50} for d in ("A", "B") for i in range(10)]
        s = us.sample(recs, 6, 0, 25, 400)
        self.assertEqual(sorted(r["doc"] for r in s).count("A"), 3)

    def test_sample_aralash_hujjat_turlari(self):
        # [29] lex (int doc) + wiki (str doc) birga - TypeError bermasin; lex tartibi raqamli qoladi
        recs = ([{"id": f"lex{d}_{i}", "doc": d, "n_words": 50} for d in (111189, 6257288, 97664) for i in range(3)]
                + [{"id": f"wiki5_{i}", "doc": "wiki5", "n_words": 50} for i in range(3)])
        s = us.sample(recs, 4, 0, 25, 400)
        self.assertEqual([r["doc"] for r in s], [97664, 111189, 6257288, "wiki5"])
        lex_only = [r for r in recs if isinstance(r["doc"], int)]
        self.assertEqual([r["id"] for r in us.sample(lex_only, 9, 3, 25, 400)],
                         [r["id"] for r in us.sample(lex_only, 9, 3, 25, 400)])

    def test_overlap(self):
        self.assertEqual(us.overlap("ta'til kunlari", "Har yilgi ta'til kunlari 21 kun"), 1.0)
        self.assertLess(us.overlap("otpuska qancha", "Har yilgi ta'til kunlari"), 0.5)

    def test_overlap_indekslangan_hujjat_bilan(self):
        # [23] sarlavha ham hisobga olinadi; apostrofsiz variant alohida
        rec = {"id": "lex1_2", "title_lat": "5-modda. Oʻgʻil farzand", "text_lat": "Ota-ona bolani boqishi shart.",
               "title_cyr": "5-модда. Ўғил фарзанд", "text_cyr": "Ота-она болани боқиши шарт."}
        o = us.overlaps("ogil farzand boqish", "ўғил фарзанд боқиш", rec)
        self.assertGreater(o["overlap"], o["overlap_body"])
        self.assertGreater(o["overlap_noapos"], o["overlap"])
        self.assertEqual(o["overlap_cyr"], 1.0)

    def test_build_user_modda_raqami(self):
        self.assertTrue(us.build_user({"title_lat": "121¹-modda. Ish vaqti", "text_lat": "t"})
                        .startswith("Passage title: Ish vaqti\n"))
        self.assertTrue(us.build_user({"title_cyr": "5-модда. Иш вақти", "text_cyr": "t"}, "text_cyr", "title_cyr")
                        .startswith("Passage title: Иш вақти\n"))

    def test_yozuvlar_kirill_manbasi(self):
        # [4] rasmiy: transliteratsiya; so'zlashuv: LLM'ning kirill varianti
        rec = {"id": "lex1_2", "doc": 1, "title_lat": "T", "text_lat": "Har yilgi taʼtil 21 kun."}
        qs = {"rasmiy": "Yillik taʼtil necha kun?", "sozlashuv": "otpuska nechi kun boladi",
              "sozlashuv_kirill": "отпуска нечи кун бўлади"}
        r, s = us.make_records(rec, qs, {"prompt": us.PROMPT_VERSION})
        self.assertEqual((r["style"], r["text_cyr_src"]), ("rasmiy", "translit"))
        self.assertEqual(r["text_cyr"], us_to_cyr("Yillik taʼtil necha kun?"))
        self.assertEqual((s["style"], s["text_cyr"], s["text_cyr_src"]), ("sozlashuv", "отпуска нечи кун бўлади", "llm"))
        self.assertEqual(s["qid"], "lex1_2_s")
        self.assertIn("overlap_noapos", s)

    def _run(self, t, replies, seeds, extra=()):
        def fake(system, user, model, host, timeout=600, seed=0):
            seeds.append(seed)
            return replies.pop(0), None
        with mock.patch.object(us, "ask_ollama", fake), contextlib.redirect_stdout(io.StringIO()):
            us.main(["--src", f"{t}/src.jsonl", "--n", "1", "--workers", "1", "--out", f"{t}/q.jsonl", *extra])

    def test_qisman_javob_qayta_soraladi_boshqa_seed_bilan(self):
        # [30] qisman javob -> error yozuvi; keyingi ishga tushirishda seed = avvalgi xatolar soni
        with tempfile.TemporaryDirectory() as t:
            with open(f"{t}/src.jsonl", "w") as f:
                f.write(json.dumps({"id": "lex1_2", "doc": 1, "title_lat": "T", "text_lat": "matn " * 30,
                                    "n_words": 30}) + "\n")
            seeds = []
            self._run(t, ['{"rasmiy": "Ta\'til necha kun?"}'], seeds)
            self._run(t, [self.GOOD], seeds)
            self._run(t, [], seeds)  # tayyor - qayta so'ralmaydi
            self.assertEqual(seeds, [0, 1])
            lines = [json.loads(l) for l in open(f"{t}/q.jsonl")]
            self.assertEqual([("error" in d, d.get("style")) for d in lines],
                             [(True, None), (False, "rasmiy"), (False, "sozlashuv")])
            self.assertEqual(lines[2]["text_cyr"], "отпуска нечи кун")
            self.assertEqual(lines[1]["seed"], 1)
            # --max-attempts: yana xato bo'lgan manba tashlanadi
            with open(f"{t}/q.jsonl", "w") as f:
                f.write(json.dumps({"src_id": "lex1_2", "error": "parse"}) + "\n")
            seeds.clear()
            self._run(t, [], seeds, ["--max-attempts", "1"])
            self.assertEqual(seeds, [])

    def test_boshqa_prompt_versiyasi_aralashmaydi(self):
        with tempfile.TemporaryDirectory() as t:
            with open(f"{t}/src.jsonl", "w") as f:
                f.write(json.dumps({"id": "lex1_2", "doc": 1, "text_lat": "matn " * 30, "n_words": 30}) + "\n")
            with open(f"{t}/q.jsonl", "w") as f:
                f.write(json.dumps({"qid": "lex9_1_r", "src_id": "lex9_1", "prompt": "v2"}) + "\n")
            with self.assertRaises(SystemExit):
                self._run(t, [], [])

    def test_openrouter_standart_fikrlashsiz_va_bosh_javob_xato(self):
        calls = []

        def chat(messages, model, **kw):
            calls.append(kw)
            return {"text": "  ", "finish_reason": "length", "reasoning_tokens": 400, "cost": 0.0}
        fake = types.SimpleNamespace(openrouter_chat=chat)
        with mock.patch.dict(sys.modules, {"api_modellar": fake}):
            with self.assertRaises(RuntimeError):  # bo'sh javob yozilmaydi (keyingi safar qayta so'raladi)
                us.ask_openrouter("s", "u", "m", "none", seed=2)
        self.assertEqual(calls[0]["reasoning_effort"], "none")
        self.assertEqual(calls[0]["seed"], 2)
        self.assertEqual(us.build_parser().parse_args(["--src", "x", "--out", "y"]).reasoning, "none")


def us_to_cyr(t):
    from uz_translit import to_cyr
    return to_cyr(t)


class TestPool(unittest.TestCase):
    def test_build_kirill_savollar_va_ikki_uslub(self):
        # [4] cyrQ/cyr: rasmiy - transliteratsiya, so'zlashuv - LLM kirill; [30] faqat ikki uslubli manbalar
        corpus = [{"id": "lex1_2", "title_lat": "1-modda. A", "text_lat": "aa", "title_cyr": "1-модда. А", "text_cyr": "аа"},
                  {"id": "lex1_3", "title_lat": "2-modda. B", "text_lat": "bb", "title_cyr": "2-модда. Б", "text_cyr": "бб"},
                  {"id": "lex1_4", "title_lat": "3-modda. C", "text_lat": "cc", "title_cyr": "3-модда. Ц", "text_cyr": "цц"}]
        qs = [{"qid": "lex1_2_r", "src_id": "lex1_2", "style": "rasmiy", "text": "Savol qanday?", "text_cyr": "Савол қандай?",
               "text_cyr_src": "translit"},
              {"qid": "lex1_2_s", "src_id": "lex1_2", "style": "sozlashuv", "text": "savol qanaqa", "text_cyr": "савол қанақа",
               "text_cyr_src": "llm"},
              {"qid": "lex1_3_r", "src_id": "lex1_3", "style": "rasmiy", "text": "Faqat rasmiy?", "text_cyr": "Фақат расмий?"},
              # eski (v2) yozuvlar: text_cyr_src yo'q
              {"qid": "lex1_4_r", "src_id": "lex1_4", "style": "rasmiy", "text": "Eski savol?", "text_cyr": "Эски савол?"},
              {"qid": "lex1_4_s", "src_id": "lex1_4", "style": "sozlashuv", "text": "eski savol", "text_cyr": "эски савол"}]
        with tempfile.TemporaryDirectory() as t:
            with open(f"{t}/c.jsonl", "w") as f:
                f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in corpus)
            with open(f"{t}/q.jsonl", "w") as f:
                f.writelines(json.dumps(q, ensure_ascii=False) + "\n" for q in qs)
            with contextlib.redirect_stdout(io.StringIO()):
                up.main(["build", "--corpus", f"{t}/c.jsonl", "--queries", f"{t}/q.jsonl", "--prefix", f"{t}/u"])
            lat = json.load(open(f"{t}/u_lat.json"))
            cyr = json.load(open(f"{t}/u_cyrQ.json"))
        self.assertEqual([q["id"] for q in lat["queries"]], ["lex1_2_r", "lex1_2_s", "lex1_4_r", "lex1_4_s"])
        self.assertEqual([(q["id"], q["text"], q["cyr_src"]) for q in cyr["queries"]],
                         [("lex1_2_r", "Савол қандай?", "translit"), ("lex1_2_s", "савол қанақа", "llm"),
                          ("lex1_4_r", "Эски савол?", "translit")])
        self.assertEqual(lat["meta"]["n_queries_dropped_single_style"], 1)
        self.assertEqual(lat["meta"]["query_cyr_source"],
                         {"rasmiy": {"translit": 2}, "sozlashuv": {"llm": 1, "v2_translit_apostrofsiz": 1}})

    def test_pair_id_savol_matniga_bogliq(self):
        # [34] qid qayta ishlatilib matn o'zgarsa - yangi pair_id
        self.assertNotEqual(up.pair_id("q1", "d1", "eski savol"), up.pair_id("q1", "d1", "yangi savol"))
        self.assertEqual(up.pair_id("q1", "d1", "a"), up.pair_id("q1", "d1", "a"))


class TestWikiChunks(unittest.TestCase):
    def test_bolimlar_va_manbalar_tashlanadi(self):
        text = ("Kirish " * 50 + "\n\n== Tarixi ==\n" + "Tarix " * 60 + "\n\n== Manbalar ==\n" + "havola " * 80)
        parts = uw.chunks(text, 40, 250)
        self.assertEqual([s for s, _ in parts], ["", "Tarixi"])

    def test_plain_sifat_filtrlari_va_takrorlar(self):
        # [35] kirillcha, jadval (tab), bibliografiya va deyarli takroriy bo'laklar tashlanadi
        prose = ("Samarqand qadimiy shahar boʻlib, u Zarafshon vodiysida joylashgan va Buyuk ipak yoʻlida muhim "
                 "savdo markazi boʻlgan. Shahar tarixi ikki ming yildan ortiq davrni oʻz ichiga oladi va unda "
                 "koʻplab meʼmoriy yodgorliklar saqlanib qolgan, ular orasida Registon maydoni alohida oʻrin tutadi.")
        dup = prose.replace("muhim", "eng muhim")
        cyr = ("Самарқанд қадимий шаҳар бўлиб, у Зарафшон водийсида жойлашган ва Буюк ипак йўлида муҳим савдо "
               "маркази бўлган. Шаҳар тарихи икки минг йилдан ортиқ даврни ўз ичига олади ва унда кўплаб меъморий "
               "ёдгорликлар сақланиб қолган. Улар орасида Регистон майдони ва Шоҳи Зинда мажмуаси алоҳида ўрин "
               "тутади ва ҳар йили минглаб сайёҳлар уларни кўргани келади.")
        bib = ("Karimov, A. (1999). Samarqand tarixi va madaniyati haqida batafsil ilmiy tadqiqot. Toshkent: Fan "
               "nashriyoti, 1999. ISBN 9789943000000. OCLC 12345678. Ikkinchi nashr, qayta ishlangan va "
               "toʻldirilgan, koʻplab rasmlar va xaritalar bilan boyitilgan. Rahimov, B. (2005). Buxoro "
               "meʼmorchiligi tarixi. Toshkent: Sharq, 2005. ISBN 9789943000001. 320 bet.")
        text = "\n".join(["Tarixi", prose, "Ustun A\tUstun B\tUstun C", "1\t2\t3", "Takror", dup,
                          "Kirillcha", cyr, "Kitoblar", bib, "Meʼmorchilik", prose.replace("Samarqand", "Buxoro")
                          .replace("Zarafshon vodiysida", "Zarafshon daryosi quyi oqimida")
                          .replace("Registon maydoni", "Poyi Kalon majmuasi")])
        stats = uw.Counter()
        parts = uw.chunks_plain(text, 40, 250, stats=stats)
        self.assertEqual([sec for sec, _ in parts], ["Tarixi", "Meʼmorchilik"])  # tab qatori sarlavha emas
        self.assertTrue(all("\t" not in t for _, t in parts))
        self.assertEqual(stats["near_duplicate"], 1)
        self.assertEqual(stats["nonlatin"], 1)
        self.assertEqual(stats["bibliography"], 1)
        self.assertIsNotNone(uw.chunk_problem("\uf02d" + prose, 40))


class TestRRF(unittest.TestCase):
    def test_rrf(self):
        sys.modules.setdefault("compare_uz_retrieval", __import__("compare_uz_retrieval"))
        import ikki_tilli_indeks as iti
        a = np.array([[0.9, 0.1, 0.5]])
        b = np.array([[0.2, 0.8, 0.7]])
        r = iti.rrf(a, b)
        # a: d0=1, d2=2, d1=3;  b: d1=1, d2=2, d0=3
        # d0 = d1 = 1/61 + 1/63 (0.032266) > d2 = 2/62 (0.032258): 1/(k+r) qavariq bo'lgani uchun
        self.assertAlmostEqual(float(r[0, 0]), 1 / 61 + 1 / 63, places=6)
        self.assertAlmostEqual(float(r[0, 1]), float(r[0, 0]), places=6)
        self.assertAlmostEqual(float(r[0, 2]), 2 / 62, places=6)
        self.assertLess(float(r[0, 2]), float(r[0, 0]))
        d, lo, hi = iti.paired_ci([1, 1, 1, 0], [0, 0, 0, 0])
        self.assertAlmostEqual(d, 0.75)
        self.assertLessEqual(lo, d)


if __name__ == "__main__":
    unittest.main()
