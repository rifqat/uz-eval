"""uz_translit.py uchun testlar (faqat standart kutubxona, model yuklanmaydi).

Ishga tushirish:  .venv/bin/python -m unittest tests/test_uz_translit.py -v
Juftliklar standart o'zbek imlosi bo'yicha (lotin 1995 alifbosi <-> o'zbek kirill alifbosi).
Kamroq ishonchli juftliklar (oylar nomidagi ь) alohida sinfda belgilangan.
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
import uz_translit as T  # noqa: E402

OK = "ʻ"   # ʻ
TQ = "ʼ"   # ʼ

# (lotin — veb matnlardagidek ASCII apostrof bilan, kirill)
LAT_CYR = [
    ("O'zbekiston", "Ўзбекистон"),
    ("Toshkent", "Тошкент"),
    ("shahar", "шаҳар"),
    ("yangi", "янги"),
    ("ertaga", "эртага"),
    ("yer", "ер"),
    ("ma'lumot", "маълумот"),
    ("g'alaba", "ғалаба"),
    ("o'qituvchi", "ўқитувчи"),
    ("choy", "чой"),
    ("mehnat", "меҳнат"),
    ("xalq", "халқ"),
    ("qishloq", "қишлоқ"),
    ("san'at", "санъат"),
    ("Is'hoq", "Исҳоқ"),
    ("yo'l", "йўл"),
    ("Yangiyo'l", "Янгийўл"),
    ("yoz", "ёз"),
    ("yulduz", "юлдуз"),
    ("yaxshi", "яхши"),
    ("dunyo", "дунё"),
    ("daryo", "дарё"),
    ("ayol", "аёл"),
    ("tayyor", "тайёр"),
    ("Yevropa", "Европа"),
    ("poyezd", "поезд"),
    ("poeziya", "поэзия"),
    ("aeroport", "аэропорт"),
    ("e'tibor", "эътибор"),
    ("e'lon", "эълон"),
    ("she'r", "шеър"),
    ("sher", "шер"),
    ("ta'lim", "таълим"),
    ("mo''jiza", "мўъжиза"),
    ("ya'ni", "яъни"),
    ("mas'uliyat", "масъулият"),
    ("qit'a", "қитъа"),
    ("in'om", "инъом"),
    ("jur'at", "журъат"),
    ("a'lo", "аъло"),
    ("Ne'mat", "Неъмат"),
    ("ming", "минг"),
    ("kitob", "китоб"),
    ("hayot", "ҳаёт"),
    ("hafta", "ҳафта"),
    ("telefon", "телефон"),
    ("respublika", "республика"),
    ("iqtisodiyot", "иқтисодиёт"),
    ("ijtimoiy", "ижтимоий"),
    ("Samarqand", "Самарқанд"),
    ("Farg'ona", "Фарғона"),
    ("Buxoro", "Бухоро"),
    ("Xorazm", "Хоразм"),
    ("Qoraqalpog'iston", "Қорақалпоғистон"),
    ("jamiyat", "жамият"),
    ("siyosat", "сиёсат"),
    ("Mustaqillik", "Мустақиллик"),
    ("oila", "оила"),
    ("eshik", "эшик"),
    ("kecha", "кеча"),
    ("ishchi", "ишчи"),
    ("o'g'il", "ўғил"),
    ("bo'ladi", "бўлади"),
    ("ko'cha", "кўча"),
    ("qo'shiq", "қўшиқ"),
    ("g'oya", "ғоя"),
    ("muammo", "муаммо"),
    ("shoir", "шоир"),
    ("yoshlar", "ёшлар"),
    ("Yoqub", "Ёқуб"),
    ("Yusuf", "Юсуф"),
    ("bog'", "боғ"),
    ("tog'lar", "тоғлар"),
    ("sherlarning", "шерларнинг"),
    ("Rossiya", "Россия"),
    ("Yaponiya", "Япония"),
    # -t + -sa/-sin/-siz: ts -> тс bo'lib qolishi shart
    ("aytsa", "айтса"),
    ("ketsin", "кетсин"),
    ("otsiz", "отсиз"),
    ("baxtsiz", "бахтсиз"),
    # o'zlashmalar: ц, ь, ъ
    ("politsiya", "полиция"),
    ("funktsiya", "функция"),
    ("funksiya", "функция"),
    ("aksiya", "акция"),
    ("revolyutsiya", "революция"),
    ("litsey", "лицей"),
    ("protsent", "процент"),
    ("tsex", "цех"),
    ("koeffitsiyent", "коэффициент"),
    ("obyekt", "объект"),
    ("subyekt", "субъект"),
    ("premyer", "премьер"),
    ("karyera", "карьера"),
    ("kompyuter", "компьютер"),
    ("byudjet", "бюджет"),
    ("aktyor", "актёр"),
]

# (kirill, lotin unicode, lotin ascii)
CYR_LAT = [
    ("Ўзбекистон", f"O{OK}zbekiston", "O'zbekiston"),
    ("маълумот", f"ma{TQ}lumot", "ma'lumot"),
    ("ғалаба", f"g{OK}alaba", "g'alaba"),
    ("Исҳоқ", f"Is{TQ}hoq", "Is'hoq"),
    ("ер", "yer", "yer"),
    ("Европа", "Yevropa", "Yevropa"),
    ("поезд", "poyezd", "poyezd"),
    ("телефон", "telefon", "telefon"),
    ("поэзия", "poeziya", "poeziya"),
    ("эртага", "ertaga", "ertaga"),
    ("шаҳар", "shahar", "shahar"),
    ("ШАҲАР", "SHAHAR", "SHAHAR"),
    ("Шаҳар", "Shahar", "Shahar"),
    ("АҚШ", "AQSH", "AQSH"),
    ("ЎЗБЕКИСТОН", f"O{OK}ZBEKISTON", "O'ZBEKISTON"),
    ("Ёқуб", "Yoqub", "Yoqub"),
    ("ЁҚУБ", "YOQUB", "YOQUB"),
    ("Ш.", "Sh.", "Sh."),
    ("тайёр", "tayyor", "tayyor"),
    ("йўл", f"yo{OK}l", "yo'l"),
    ("мўъжиза", f"mo{OK}{TQ}jiza", "mo''jiza"),
    ("шеър", f"she{TQ}r", "she'r"),
    ("меъёр", f"me{TQ}yor", "me'yor"),
    ("объект", "obyekt", "obyekt"),
    ("съезд", "syezd", "syezd"),
    ("премьер", "premyer", "premyer"),
    ("компьютер", "kompyuter", "kompyuter"),
    ("цирк", "sirk", "sirk"),
    ("концерт", "konsert", "konsert"),
    ("акция", "aksiya", "aksiya"),
    ("лицей", "litsey", "litsey"),
    ("полиция", "politsiya", "politsiya"),
    ("борщ", "borsh", "borsh"),
    ("ЮНЕСКО", "YUNESKO", "YUNESKO"),
    ("ўқитувчи", f"o{OK}qituvchi", "o'qituvchi"),
    ("Қорақалпоғистон", f"Qoraqalpog{OK}iston", "Qoraqalpog'iston"),
]


class TestToCyr(unittest.TestCase):
    def test_word_pairs(self):
        self.assertGreaterEqual(len(LAT_CYR), 40)
        for lat, cyr in LAT_CYR:
            with self.subTest(lat=lat):
                self.assertEqual(T.to_cyr(lat), cyr)

    def test_apostrophe_variants(self):
        for ap in ["'", "‘", "’", "ʻ", "ʼ", "`"]:
            with self.subTest(ap=ap):
                self.assertEqual(T.to_cyr(f"o{ap}qituvchi"), "ўқитувчи")
                self.assertEqual(T.to_cyr(f"g{ap}alaba"), "ғалаба")
                self.assertEqual(T.to_cyr(f"ma{ap}lumot"), "маълумот")
                self.assertEqual(T.to_cyr(f"Is{ap}hoq"), "Исҳоқ")

    def test_case(self):
        self.assertEqual(T.to_cyr("Shahar SHAHAR shahar"), "Шаҳар ШАҲАР шаҳар")
        self.assertEqual(T.to_cyr("O'ZBEKISTON"), "ЎЗБЕКИСТОН")
        self.assertEqual(T.to_cyr("MA'LUMOT"), "МАЪЛУМОТ")
        self.assertEqual(T.to_cyr("AQSH AQSh MChJ"), "АҚШ АҚШ МЧЖ")
        self.assertEqual(T.to_cyr("Chorshanba CHOY"), "Чоршанба ЧОЙ")
        self.assertEqual(T.to_cyr("YANGI YO'L"), "ЯНГИ ЙЎЛ")

    def test_sentence(self):
        self.assertEqual(T.to_cyr("Toshkent — O'zbekiston poytaxti. U 2,5 mln aholiga ega."),
                         "Тошкент — Ўзбекистон пойтахти. У 2,5 млн аҳолига эга.")
        self.assertEqual(T.to_cyr("Bugun havo yaxshi, ertaga yomg'ir yog'adi."),
                         "Бугун ҳаво яхши, эртага ёмғир ёғади.")
        # sana: kirill matnlarida yil/oy oldidagi chiziqcha yozilmaydi (lex.uz, president.uz); 5-sinf tegilmaydi
        self.assertEqual(T.to_cyr("2019-yil 5-sinf (bir-ekin)"), "2019 йил 5-синф (бир-экин)")
        self.assertEqual(T.to_cyr("2019-yil 5-sinf (bir-ekin)", dates=False), "2019-йил 5-синф (бир-экин)")

    def test_urls_emails_domains_untouched(self):
        self.assertEqual(T.to_cyr("Batafsil: https://lex.uz/docs/123. Yoki info@my.gov.uz ga yozing."),
                         "Батафсил: https://lex.uz/docs/123. Ёки info@my.gov.uz га ёзинг.")
        self.assertEqual(T.to_cyr("lex.uz saytida va www.kun.uz/news"), "lex.uz сайтида ва www.kun.uz/news")

    def test_roman_numerals_and_initials(self):
        self.assertEqual(T.to_cyr("XXI asr, IV bob"), "XXI аср, IV боб")
        self.assertEqual(T.to_cyr("I. UMUMIY QOIDALAR"), "I. УМУМИЙ ҚОИДАЛАР")
        self.assertEqual(T.to_cyr("Prezident I. Karimov"), "Президент И. Каримов")
        self.assertEqual(T.to_cyr("DIL MILLIY"), "ДИЛ МИЛЛИЙ")   # rim raqami emas

    def test_foreign_tokens(self):
        self.assertEqual(T.to_cyr("Microsoft va Windows, YouTube, iPhone"),
                         "Microsoft ва Windows, YouTube, iPhone")
        self.assertEqual(T.to_cyr("iPhone'ni sotib oldim"), "iPhone'ни сотиб олдим")
        self.assertEqual(T.to_cyr("COVID-19"), "COVID-19")
        self.assertEqual(T.to_cyr("Cezar", keep_foreign=False), "Цезар")

    def test_quotes_and_non_latin_untouched(self):
        self.assertEqual(T.to_cyr("'Toshkent' va «Samarqand»"), "'Тошкент' ва «Самарқанд»")
        self.assertEqual(T.to_cyr("Салом, dunyo!"), "Салом, дунё!")
        self.assertEqual(T.to_cyr(""), "")
        self.assertEqual(T.to_cyr("123 + 456 = 579"), "123 + 456 = 579")


class TestToLat(unittest.TestCase):
    def test_word_pairs(self):
        for cyr, lat_u, lat_a in CYR_LAT:
            with self.subTest(cyr=cyr):
                self.assertEqual(T.to_lat(cyr), lat_u)
                self.assertEqual(T.to_lat(cyr, apostrophe="ascii"), lat_a)

    def test_sentence(self):
        self.assertEqual(T.to_lat("Тошкент — Ўзбекистон пойтахти. Батафсил: https://lex.uz"),
                         f"Toshkent — O{OK}zbekiston poytaxti. Batafsil: https://lex.uz")
        self.assertEqual(T.to_lat("Премьер-министр"), "Premyer-ministr")

    def test_misc_letters(self):
        self.assertEqual(T.to_lat("ы"), "i")
        self.assertEqual(T.to_lat("ь"), "")
        self.assertEqual(T.to_lat("Ёз ЁЗ"), "Yoz YOZ")
        self.assertEqual(T.to_lat("ЦЕХ"), "SEX")

    def test_bad_apostrophe_arg(self):
        with self.assertRaises(ValueError):
            T.to_lat("салом", apostrophe="fancy")


class TestRoundTrip(unittest.TestCase):
    # Kanonik lotin (ʻ va ʼ bilan) -> kirill -> lotin
    LAT = [
        f"O{OK}zbekiston", f"ma{TQ}lumot", f"Is{TQ}hoq", "yer", "ertaga", "tayyor", f"yo{OK}l",
        "poeziya", "obyekt", "premyer", "kompyuter", "litsey", "politsiya", "dunyo", "Yevropa",
        f"mo{OK}{TQ}jiza", f"Qoraqalpog{OK}iston", "SHAHAR", "AQSH", f"me{TQ}yor",
        f"Toshkent — O{OK}zbekiston poytaxti. Bugun havo yaxshi, ertaga yomg{OK}ir yog{OK}adi.",
        f"Sherlar to{OK}dalar deb nomlanuvchi katta guruhlarda yashaydigan eng ijtimoiy mushuklardir.",
    ]
    # Kirill -> lotin -> kirill
    CYR = [
        "Ўзбекистон", "маълумот", "ер", "Европа", "поэзия", "объект", "съезд", "премьер", "тайёр",
        "йўл", "Исҳоқ", "лицей", "полиция", "акция", "АҚШ", "ШАҲАР", "мўъжиза", "меъёр", "эртага",
        "функция", "компьютер", "Ёқуб",
        "Тошкент — Ўзбекистон пойтахти. Бугун ҳаво яхши, эртага ёмғир ёғади.",
    ]

    def test_lat_cyr_lat(self):
        for s in self.LAT:
            with self.subTest(s=s):
                self.assertEqual(T.to_lat(T.to_cyr(s)), s)

    def test_cyr_lat_cyr(self):
        for s in self.CYR:
            with self.subTest(s=s):
                self.assertEqual(T.to_cyr(T.to_lat(s)), s)
                self.assertEqual(T.to_cyr(T.to_lat(s, apostrophe="ascii")), s)

    def test_ascii_input_normalizes(self):
        # ASCII apostrofli matn aylanma o'girishdan keyin kanonik unicode ko'rinishga keladi
        s = "O'zbekiston ma'lumot Is'hoq mo''jiza bog'"
        self.assertEqual(T.to_lat(T.to_cyr(s)), T.normalize_apostrophes(s))

    def test_known_non_invertible(self):
        # rasmiy imlo: ц so'z boshida -> s, shuning uchun lug'atda yo'q so'zlar tiklanmaydi (hujjatlashtirilgan);
        # цирк endi lug'at orqali tiklanadi, цинк esa yo'q
        self.assertEqual(T.to_cyr(T.to_lat("цинк")), "синк")
        self.assertEqual(T.to_cyr(T.to_lat("цирк")), "цирк")


class TestLessCertain(unittest.TestCase):
    """Kamroq ishonchli: rus imlosidagi ь oylar nomida (qo'shimchasiz shaklda) qo'yiladi,
    qo'shimchali shaklda qo'yilmaydi (масалан: "7 февраль", "7 февралдаги")."""

    def test_months(self):
        self.assertEqual(T.to_cyr("sentabr"), "сентябрь")
        self.assertEqual(T.to_cyr("oktabr"), "октябрь")
        self.assertEqual(T.to_cyr("sentabrda"), "сентябрда")
        self.assertEqual(T.to_cyr("7-fevraldagi"), "7 февралдаги")
        self.assertEqual(T.to_cyr("7-fevraldagi", dates=False), "7-февралдаги")
        self.assertEqual(T.to_lat("сентябрь"), "sentabr")
        self.assertEqual(T.to_lat("октябрида"), "oktabrida")


class TestHelpers(unittest.TestCase):
    def test_normalize_apostrophes(self):
        self.assertEqual(T.normalize_apostrophes("O'zbekiston ma’lumot Is'hoq mo''jiza bog' 'Toshkent' lex.uz/o'z"),
                         f"O{OK}zbekiston ma{TQ}lumot Is{TQ}hoq mo{OK}{TQ}jiza bog{OK} 'Toshkent' lex.uz/o'z")
        self.assertEqual(T.normalize_apostrophes(f"O{OK}zbekiston ma{TQ}lumot", "ascii"),
                         "O'zbekiston ma'lumot")

    def test_detect_script(self):
        self.assertEqual(T.detect_script("Salom dunyo"), "lat")
        self.assertEqual(T.detect_script("Салом дунё"), "cyr")
        self.assertEqual(T.detect_script("Salom дунё"), "mixed")
        self.assertEqual(T.detect_script("123"), "none")


class TestCLI(unittest.TestCase):
    def _data(self):
        return {"description": "kichik sinov",
                "corpus": [{"id": "d1", "text": "Toshkent O'zbekiston poytaxti."},
                           {"id": "d2", "text": "Sherlar to'dalarda yashaydi."}],
                "queries": [{"id": "q1", "text": "O'zbekiston poytaxti qaysi?", "relevant": ["d1"]},
                            {"id": "q2", "text": "Перевод", "orig": "Tarjima", "relevant": ["d2"]}]}

    def _run(self, data, args):
        with tempfile.TemporaryDirectory() as td:
            inp, out = os.path.join(td, "in.json"), os.path.join(td, "out.json")
            with open(inp, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False)
            with redirect_stdout(io.StringIO()):
                rc = T.main(["--in", inp, "--out", out] + args)
            self.assertEqual(rc, 0)
            with open(out, encoding="utf-8") as f:
                return json.load(f)

    def test_queries_only(self):
        res = self._run(self._data(), ["--to", "cyr", "--queries"])
        q1 = res["queries"][0]
        self.assertEqual(q1["text"], "Ўзбекистон пойтахти қайси?")
        self.assertEqual(q1["orig"], "O'zbekiston poytaxti qaysi?")
        self.assertEqual(q1["relevant"], ["d1"])
        # oldindan bor "orig" saqlanadi, transliteratsiyadan oldingi matn alohida maydonda
        self.assertEqual(res["queries"][1]["orig"], "Tarjima")
        self.assertEqual(res["queries"][1]["orig_translit"], "Перевод")
        self.assertEqual(res["corpus"][0]["text"], "Toshkent O'zbekiston poytaxti.")   # korpus tegilmagan
        self.assertNotIn("orig", res["corpus"][0])
        self.assertEqual(res["translit"]["to"], "cyr")
        self.assertIn("uz_translit", res["description"])

    def test_both_default_and_back_to_lat(self):
        res = self._run(self._data(), ["--to", "cyr"])
        self.assertEqual(res["corpus"][1]["text"], "Шерлар тўдаларда яшайди.")
        self.assertEqual(res["corpus"][1]["orig"], "Sherlar to'dalarda yashaydi.")
        res2 = self._run(res, ["--to", "lat", "--corpus", "--apostrophe", "ascii"])
        self.assertEqual(res2["corpus"][1]["text"], "Sherlar to'dalarda yashaydi.")
        self.assertEqual(res2["corpus"][1]["orig"], "Sherlar to'dalarda yashaydi.")   # birinchi asl matn

    def test_text_mode(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            T.main(["--text", "Oʻzbekiston maʼlumot", "--to", "cyr"])
        self.assertEqual(buf.getvalue().strip(), "Ўзбекистон маълумот")


# ---------------------------------------------------------------------------
# Haqiqiy parallel matnlar (ikki yozuvda rasmiy e'lon qilingan manbalar, 2026-11 da yuklab olingan):
#   lex:const2023  — O'zbekiston Respublikasi Konstitutsiyasi (2023): https://lex.uz/docs/6445145 (kirill)
#                    va https://lex.uz/docs/-6445145 (lotin)
#   lex:mehnat     — Mehnat kodeksi: lex.uz/docs/6257288 / -6257288
#   lex:talim      — "Taʼlim toʻgʻrisida" qonun: lex.uz/docs/5013007 / -5013007
#   lex:shaxsiy    — "Shaxsga doir maʼlumotlar toʻgʻrisida" qonun: lex.uz/docs/4396419 / -4396419
#   lex:8569942    — lex.uz/docs/8569942 / -8569942
#   president:N:k  — president.uz/uz/lists/view/N (kirill) va president.uz/oz/lists/view/N (lotin), k-paragraf
# Paragraflar hujjat tuzilmasi bo'yicha 1:1 tekislangan (raqamlar ketma-ketligi mosligi tekshirilgan).
# REAL_PAIRS: tasodifiy (seed=7) tanlangan 40-170 belgili paragraflar; FIXED_PAIRS: asl versiya xato
# qilgan, tuzatishdan keyin to'g'ri bo'lgan paragraflar (календарь, судья, принцип, бюджет, sana ...).
# Format: (manba, lotin, kirill).
# ---------------------------------------------------------------------------
REAL_PAIRS = [
    ('lex:const2023:568',
     'Vazirlar Mahkamasining faoliyatini tashkil etish tartibi va vakolat doirasi qonun bilan belgilanadi.',
     'Вазирлар Маҳкамасининг фаолиятини ташкил этиш тартиби ва ваколат доираси қонун билан белгиланади.'),
    ('lex:const2023:727',
     'OLTINCHI BOʻLIM. KONSTITUTSIYANI OʻZGARTIRISH TARTIBI',
     'ОЛТИНЧИ БЎЛИМ. КОНСТИТУЦИЯНИ ЎЗГАРТИРИШ ТАРТИБИ'),
    ('lex:const2023:593',
     '2) hududlarni iqtisodiy, ijtimoiy, madaniy va ekologik jihatdan rivojlantirishni taʼminlashga qaratilgan chora-tadbirlarni amalga oshirish;',
     '2) ҳудудларни иқтисодий, ижтимоий, маданий ва экологик жиҳатдан ривожлантиришни таъминлашга қаратилган чора-тадбирларни амалга ошириш;'),
    ('lex:const2023:168',
     'Mehnatga haq toʻlashning eng kam miqdori insonning munosib turmush darajasini taʼminlash zarurati hisobga olingan holda belgilanadi.',
     'Меҳнатга ҳақ тўлашнинг энг кам миқдори инсоннинг муносиб турмуш даражасини таъминлаш зарурати ҳисобга олинган ҳолда белгиланади.'),
    ('lex:const2023:450',
     'Oʻzbekiston Respublikasi Oliy Majlisining Qonunchilik palatasi Spikeri farmoyishlar chiqaradi.',
     'Ўзбекистон Республикаси Олий Мажлисининг Қонунчилик палатаси Спикери фармойишлар чиқаради.'),
    ('lex:const2023:730',
     'Ushbu Konstitutsiya 1-moddasining va ushbu modda ikkinchi qismining qoidalari qayta koʻrib chiqilishi mumkin emas.',
     'Ушбу Конституция 1-моддасининг ва ушбу модда иккинчи қисмининг қоидалари қайта кўриб чиқилиши мумкин эмас.'),
    ('lex:const2023:349',
     '2) Oʻzbekiston Respublikasining konstitutsiyaviy qonunlarini, qonunlarini qabul qilish, ularga oʻzgartirish va qoʻshimchalar kiritish;',
     '2) Ўзбекистон Республикасининг конституциявий қонунларини, қонунларини қабул қилиш, уларга ўзгартириш ва қўшимчалар киритиш;'),
    ('lex:const2023:200',
     'Davlat uzluksiz taʼlim tizimi, uning har xil turlari va shakllari, davlat va nodavlat taʼlim tashkilotlari rivojlanishini taʼminlaydi.',
     'Давлат узлуксиз таълим тизими, унинг ҳар хил турлари ва шакллари, давлат ва нодавлат таълим ташкилотлари ривожланишини таъминлайди.'),
    ('lex:const2023:397',
     '11) mahalliy davlat hokimiyati vakillik organlariga oʻz faoliyatini amalga oshirishda koʻmaklashish;',
     '11) маҳаллий давлат ҳокимияти вакиллик органларига ўз фаолиятини амалга оширишда кўмаклашиш;'),
    ('lex:const2023:414',
     'Oʻzbekiston Respublikasi Oliy Majlisining Qonunchilik palatasi va Senati alohida-alohida majlis oʻtkazadilar.',
     'Ўзбекистон Республикаси Олий Мажлисининг Қонунчилик палатаси ва Сенати алоҳида-алоҳида мажлис ўтказадилар.'),
    ('lex:const2023:651',
     'Konstitutsiyaviy sudni tashkil etish va uning faoliyati tartibi qonun bilan belgilanadi.',
     'Конституциявий судни ташкил этиш ва унинг фаолияти тартиби қонун билан белгиланади.'),
    ('lex:const2023:212',
     'Har kimga ilmiy, texnikaviy va badiiy ijod erkinligi, madaniyat yutuqlaridan foydalanish huquqi kafolatlanadi. Intellektual mulk qonun bilan muhofaza qilinadi.',
     'Ҳар кимга илмий, техникавий ва бадиий ижод эркинлиги, маданият ютуқларидан фойдаланиш ҳуқуқи кафолатланади. Интеллектуал мулк қонун билан муҳофаза қилинади.'),
    ('lex:const2023:565',
     'Oʻzbekiston Respublikasi Prezidenti Bosh vazirni, Oʻzbekiston Respublikasi Vazirlar Mahkamasining amaldagi tarkibini yoki aʼzosini isteʼfoga chiqarishga haqli.',
     'Ўзбекистон Республикаси Президенти Бош вазирни, Ўзбекистон Республикаси Вазирлар Маҳкамасининг амалдаги таркибини ёки аъзосини истеъфога чиқаришга ҳақли.'),
    ('lex:const2023:486',
     'Oʻzbekiston Respublikasi Prezidentining shaxsi daxlsizdir va qonun bilan muhofaza etiladi.',
     'Ўзбекистон Республикаси Президентининг шахси дахлсиздир ва қонун билан муҳофаза этилади.'),
    ('lex:const2023:46',
     'Oʻzbekiston Respublikasida ijtimoiy hayot siyosiy institutlar, mafkuralar va fikrlarning xilma-xilligi asosida rivojlanadi.',
     'Ўзбекистон Республикасида ижтимоий ҳаёт сиёсий институтлар, мафкуралар ва фикрларнинг хилма-хиллиги асосида ривожланади.'),
    ('lex:const2023:81',
     'Inson bilan davlat organlarining oʻzaro munosabatlarida yuzaga keladigan qonunchilikdagi barcha ziddiyatlar va noaniqliklar inson foydasiga talqin etiladi.',
     'Инсон билан давлат органларининг ўзаро муносабатларида юзага келадиган қонунчиликдаги барча зиддиятлар ва ноаниқликлар инсон фойдасига талқин этилади.'),
    ('lex:const2023:555',
     '2) Vazirlar Mahkamasining majlislarida raislik qiladi, uning qarorlarini imzolaydi;',
     '2) Вазирлар Маҳкамасининг мажлисларида раислик қилади, унинг қарорларини имзолайди;'),
    ('lex:const2023:141',
     'Davlat Internet jahon axborot tarmogʻidan foydalanishni taʼminlash uchun shart-sharoitlar yaratadi.',
     'Давлат Интернет жаҳон ахборот тармоғидан фойдаланишни таъминлаш учун шарт-шароитлар яратади.'),
    ('lex:const2023:618',
     'Oʻzbekiston Respublikasi fuqarosi bir vaqtning oʻzida ikkidan ortiq davlat hokimiyati vakillik organining deputati boʻlishi mumkin emas.',
     'Ўзбекистон Республикаси фуқароси бир вақтнинг ўзида иккидан ортиқ давлат ҳокимияти вакиллик органининг депутати бўлиши мумкин эмас.'),
    ('lex:const2023:599',
     'Tumanga boʻysunadigan shaharlarning hokimlari tuman hokimi tomonidan tayinlanadi va lavozimidan ozod etiladi hamda xalq deputatlari tuman Kengashi tomonidan tasdiqlanadi.',
     'Туманга бўйсунадиган шаҳарларнинг ҳокимлари туман ҳокими томонидан тайинланади ва лавозимидан озод этилади ҳамда халқ депутатлари туман Кенгаши томонидан тасдиқланади.'),
    ('president:5480:0',
     'O‘zbekiston Respublikasi Prezidenti Shavkat Mirziyoyev 31-avgust kuni Qirg‘iz Respublikasi Prezidenti Sadir Japarov bilan telefon orqali muloqot qildi.',
     'Ўзбекистон Республикаси Президенти Шавкат Мирзиёев 31 август куни Қирғиз Республикаси Президенти Садир Жапаров билан телефон орқали мулоқот қилди.'),
    ('president:4810:26',
     'Davlatimiz rahbari Qozog‘iston Prezidentini o‘ziga qulay vaqtda tashrif bilan O‘zbekistonga kelishga taklif qildi.',
     'Давлатимиз раҳбари Қозоғистон Президентини ўзига қулай вақтда ташриф билан Ўзбекистонга келишга таклиф қилди.'),
    ('president:5880:10',
     "Ma'lumotlardan foydalanilganda www.president.uz ga havola ko‘rsatilishi shart",
     'Маълумотлардан фойдаланилганда www.president.uz га ҳавола кўрсатилиши шарт'),
    ('president:5080:5',
     'Investitsion hamkorlikni kengaytirish va ustuvor tarmoqlarda yangi istiqbolli loyihalarni amalga oshirish uchun katta salohiyat mavjudligi qayd etildi.',
     'Инвестицион ҳамкорликни кенгайтириш ва устувор тармоқларда янги истиқболли лойиҳаларни амалга ошириш учун катта салоҳият мавжудлиги қайд этилди.'),
    ('president:5640:11',
     'Xayitboyev Xamidullo Mirabdullo o‘g‘li – Andijon viloyati Izboskan tumani ichki ishlar bo‘limi profilaktika katta inspektori',
     'Хайитбоев Хамидулло Мирабдулло ўғли – Андижон вилояти Избоскан тумани ички ишлар бўлими профилактика катта инспектори'),
    ('president:6520:5',
     'Davlatimiz rahbari massivdagi ijtimoiy-iqtisodiy loyihalarga investorlarni jalb etish, xizmat turlarini ko‘paytirish bo‘yicha ko‘rsatmalar berdi.',
     'Давлатимиз раҳбари массивдаги ижтимоий-иқтисодий лойиҳаларга инвесторларни жалб этиш, хизмат турларини кўпайтириш бўйича кўрсатмалар берди.'),
    ('president:5080:8',
     'Diqqat! Agar siz matnda xatoliklarni aniqlasangiz, ularni belgilab, ma`muriyatni xabardor qilish uchun Ctrl+Enter tugmalarini bosing',
     'Диққат! Агар сиз матнда хатоликларни аниқласангиз, уларни белгилаб, маъмуриятни хабардор қилиш учун Ctrl+Enter тугмаларини босинг'),
    ('president:8200:2',
     "Ma'lumotlardan foydalanilganda www.president.uz ga havola ko‘rsatilishi shart",
     'Маълумотлардан фойдаланилганда www.president.uz га ҳавола кўрсатилиши шарт'),
    ('president:6600:2',
     'Yetakchilar O‘zbekiston bilan Ozarbayjon o‘rtasidagi ko‘p qirrali strategik sheriklik munosabatlarini yanada kengaytirish yuzasidan fikr almashdilar.',
     'Етакчилар Ўзбекистон билан Озарбайжон ўртасидаги кўп қиррали стратегик шериклик муносабатларини янада кенгайтириш юзасидан фикр алмашдилар.'),
    ('president:5560:17',
     '© 2026 O‘zbekiston Respublikasi Prezidentining rasmiy veb-sayti',
     '© 2026 Ўзбекистон Республикаси Президентининг расмий веб-сайти'),
    ('president:6680:1',
     'Uchrashuvda O‘zbekistonning tez fursatda JSTga a’zo bo‘lishi bo‘yicha ko‘rilayotgan chora-tadbirlar muhokama qilindi.',
     'Учрашувда Ўзбекистоннинг тез фурсатда ЖСТга аъзо бўлиши бўйича кўрилаётган чора-тадбирлар муҳокама қилинди.'),
    ('president:8440:96',
     'Hech qachon unutmaylik: biz barchamiz bitta xalq, bitta mamlakat, bitta oilamiz!',
     'Ҳеч қачон унутмайлик: биз барчамиз битта халқ, битта мамлакат, битта оиламиз!'),
    ('president:5080:2',
     'Vazir xorijiy biznesning mamlakatimizga boʼlgan katta qiziqishini yana bir bor tasdiqlagan Toshkent forumining muvaffaqiyatli oʼtkazilgani bilan tabrikladi.',
     'Вазир хорижий бизнеснинг мамлакатимизга бўлган катта қизиқишини яна бир бор тасдиқлаган Тошкент форумининг муваффақиятли ўтказилгани билан табриклади.'),
    ('president:6360:0',
     "Ma'lumotlardan foydalanilganda www.president.uz ga havola ko‘rsatilishi shart",
     'Маълумотлардан фойдаланилганда www.president.uz га ҳавола кўрсатилиши шарт'),
    ('president:5400:2',
     'Diqqat! Agar siz matnda xatoliklarni aniqlasangiz, ularni belgilab, ma`muriyatni xabardor qilish uchun Ctrl+Enter tugmalarini bosing',
     'Диққат! Агар сиз матнда хатоликларни аниқласангиз, уларни белгилаб, маъмуриятни хабардор қилиш учун Ctrl+Enter тугмаларини босинг'),
    ('president:6520:9',
     'Diqqat! Agar siz matnda xatoliklarni aniqlasangiz, ularni belgilab, ma`muriyatni xabardor qilish uchun Ctrl+Enter tugmalarini bosing',
     'Диққат! Агар сиз матнда хатоликларни аниқласангиз, уларни белгилаб, маъмуриятни хабардор қилиш учун Ctrl+Enter тугмаларини босинг'),
    ('president:8380:7',
     'Avvalo, moliyaviy sog‘lomlashtirish va tannarxni kamaytirish masalalariga e’tibor qaratildi.',
     'Аввало, молиявий соғломлаштириш ва таннархни камайтириш масалаларига эътибор қаратилди.'),
    ('president:7400:13',
     'Shuningdek, Xitoy tajribasi asosida 19 ta tuman-shaharning har biri sanoatning aniq yo‘nalishiga ixtisoslashtirilib, sanoat zonalari tashkil qilinadi.',
     'Шунингдек, Хитой тажрибаси асосида 19 та туман-шаҳарнинг ҳар бири саноатнинг аниқ йўналишига ихтисослаштирилиб, саноат зоналари ташкил қилинади.'),
    ('president:7800:8',
     'Tojikiston Respublikasi Prezidenti Emomali Rahmon;',
     'Тожикистон Республикаси Президенти Эмомали Раҳмон;'),
    ('president:4000:8',
     'Diqqat! Agar siz matnda xatoliklarni aniqlasangiz, ularni belgilab, ma`muriyatni xabardor qilish uchun Ctrl+Enter tugmalarini bosing',
     'Диққат! Агар сиз матнда хатоликларни аниқласангиз, уларни белгилаб, маъмуриятни хабардор қилиш учун Ctrl+Enter тугмаларини босинг'),
    ('lex:mehnat:1089',
     '160-modda. Mehnat shartnomasini xodimning tashabbusiga koʻra bekor qilish',
     '160-модда. Меҳнат шартномасини ходимнинг ташаббусига кўра бекор қилиш'),
    ('lex:mehnat:624',
     'Qonunchilikda aholining ijtimoiy ehtiyojmand toifalarini ishga joylashtirish sohasidagi boshqa qoʻshimcha kafolatlar ham nazarda tutilishi mumkin.',
     'Қонунчиликда аҳолининг ижтимоий эҳтиёжманд тоифаларини ишга жойлаштириш соҳасидаги бошқа қўшимча кафолатлар ҳам назарда тутилиши мумкин.'),
    ('lex:mehnat:1974',
     'tibbiy-ijtimoiy ekspert komissiyasining ishida ishtirok etayotganda;',
     'тиббий-ижтимоий эксперт комиссиясининг ишида иштирок этаётганда;'),
    ('lex:mehnat:988',
     '146-modda. Ish beruvchining boshqa joyga koʻchishi munosabati bilan joyning oʻzgarishi',
     '146-модда. Иш берувчининг бошқа жойга кўчиши муносабати билан жойнинг ўзгариши'),
    ('lex:mehnat:1374',
     'Ish beruvchi xodimning ish vaqtidan tashqari ishining davomiyligi aniq hisobga olinishini taʼminlashi shart.',
     'Иш берувчи ходимнинг иш вақтидан ташқари ишининг давомийлиги аниқ ҳисобга олинишини таъминлаши шарт.'),
    ('lex:mehnat:2542',
     'oʻquvchi tomonidan olinadigan aniq malaka;',
     'ўқувчи томонидан олинадиган аниқ малака;'),
    ('lex:talim:36',
     'davlat taʼlim standartlari va davlat taʼlim talablari doirasida taʼlim olishning hamma uchun ochiqligi;',
     'давлат таълим стандартлари ва давлат таълим талаблари доирасида таълим олишнинг ҳамма учун очиқлиги;'),
    ('lex:talim:143',
     'ishlab chiqarishdan ajralgan holda taʼlim olish (kunduzgi);',
     'ишлаб чиқаришдан ажралган ҳолда таълим олиш (кундузги);'),
    ('lex:talim:61',
     'taʼlim tizimining faoliyat koʻrsatishi va rivojlanishini taʼminlash uchun zarur boʻlgan tadqiqot ishlarini bajaruvchi ilmiy-pedagogik muassasalarni;',
     'таълим тизимининг фаолият кўрсатиши ва ривожланишини таъминлаш учун зарур бўлган тадқиқот ишларини бажарувчи илмий-педагогик муассасаларни;'),
    ('lex:talim:60',
     'taʼlim sifatini baholashni amalga oshiruvchi tashkilotlarni;',
     'таълим сифатини баҳолашни амалга оширувчи ташкилотларни;'),
    ('lex:shaxsiy:165',
     'davlat organlari oʻz vakolatlarini amalga oshirayotganda;',
     'давлат органлари ўз ваколатларини амалга ошираётганда;'),
    ('lex:shaxsiy:222',
     '29-modda. Hamma foydalanishi mumkin boʻlgan shaxsga doir maʼlumotlar',
     '29-модда. Ҳамма фойдаланиши мумкин бўлган шахсга доир маълумотлар'),
    ('lex:shaxsiy:228',
     '30-modda. Subyektning huquq va majburiyatlari',
     '30-модда. Субъектнинг ҳуқуқ ва мажбуриятлари'),
    ('lex:8569942:209',
     'ikkinchi — oltinchi qismlari tegishincha uchinchi — yettinchi qismlar deb hisoblansin;',
     'иккинчи — олтинчи қисмлари тегишинча учинчи — еттинчи қисмлар деб ҳисоблансин;'),
    ('lex:8569942:170',
     'Ekstremizmga oid jinoyatlarni sodir etganlikda aybdor deb topilgan shaxslarga nisbatan ijtimoiy moslashtirish choralari qoʻllaniladi.',
     'Экстремизмга оид жиноятларни содир этганликда айбдор деб топилган шахсларга нисбатан ижтимоий мослаштириш чоралари қўлланилади.'),
    ('lex:8569942:84',
     'Ekstremizmning oldini olish va unga qarshi kurashish boʻyicha boshqa dasturlar ham qabul qilinishi mumkin.',
     'Экстремизмнинг олдини олиш ва унга қарши курашиш бўйича бошқа дастурлар ҳам қабул қилиниши мумкин.'),
]

FIXED_PAIRS = [
    ('lex:mehnat:2993',
     'mazkur kalendar davrga toʻgʻri keladigan dam olish vaqtini.',
     'мазкур календарь даврга тўғри келадиган дам олиш вақтини.'),
    ('lex:const2023:663',
     'Sudyalar daxlsizdir.',
     'Судьялар дахлсиздир.'),
    ('lex:shaxsiy:25',
     '5-modda. Ushbu Qonunning asosiy prinsiplari',
     '5-модда. Ушбу Қонуннинг асосий принциплари'),
    ('lex:const2023:594',
     '3) mahalliy budjetni shakllantirish va ijro etish;',
     '3) маҳаллий бюджетни шакллантириш ва ижро этиш;'),
    ('lex:mehnat:279',
     'Mehnat jamoasining umumiy yigʻilishi (konferensiyasi):',
     'Меҳнат жамоасининг умумий йиғилиши (конференцияси):'),
    ('president:5000:63',
     'Diqqat! Agar siz matnda xatoliklarni aniqlasangiz, ularni belgilab, ma`muriyatni xabardor qilish uchun Ctrl+Enter tugmalarini bosing',
     'Диққат! Агар сиз матнда хатоликларни аниқласангиз, уларни белгилаб, маъмуриятни хабардор қилиш учун Ctrl+Enter тугмаларини босинг'),
    ('lex:shaxsiy:274',
     '2019-yil 2-iyul,',
     '2019 йил 2 июль,'),
    ('lex:const2023:366',
     '19) Oʻzbekiston Respublikasida korrupsiyaga qarshi kurashish toʻgʻrisidagi har yilgi milliy maʼruzani eshitish;',
     '19) Ўзбекистон Республикасида коррупцияга қарши курашиш тўғрисидаги ҳар йилги миллий маърузани эшитиш;'),
    ('lex:talim:507',
     '61-modda. Taʼlim sohasidagi rasmiy hujjatlarga apostil qoʻyish',
     '61-модда. Таълим соҳасидаги расмий ҳужжатларга апостиль қўйиш'),
    ('president:5240:7',
     'O‘zbekiston yetakchisi O‘zbekiston-Polsha amaliy hamkorligini kengaytirish istiqbollariga alohida to‘xtaldi.',
     'Ўзбекистон етакчиси Ўзбекистон-Польша амалий ҳамкорлигини кенгайтириш истиқболларига алоҳида тўхталди.'),
    ('president:5640:4',
     'Aripov Qurbonali Abduraximovich – Jizzax viloyati Ichki ishlar boshqarmasi yo‘l harakati xavfsizligi boshqarmasi yo‘l-patrul xizmati inspektori',
     'Арипов Қурбонали Абдурахимович – Жиззах вилояти Ички ишлар бошқармаси йўл ҳаракати хавфсизлиги бошқармаси йўл-патруль хизмати инспектори'),
    ('lex:mehnat:2469',
     'Ish joylari joylashtiriladigan binolar (inshootlar) tuzilishiga koʻra ularning belgilangan funksional maqsadiga hamda mehnat xavfsizligi va mehnatni muhofaza qilish talablariga mos boʻlishi kerak.',
     'Иш жойлари жойлаштириладиган бинолар (иншоотлар) тузилишига кўра уларнинг белгиланган функционал мақсадига ҳамда меҳнат хавфсизлиги ва меҳнатни муҳофаза қилиш талабларига мос бўлиши керак.'),
    ('president:8120:1',
     'Davlatimiz rahbari Ikkinchi jahon urushidagi G‘alabaning 80-yilligiga bag‘ishlangan tantanali tadbirlarda ishtirok etdi.',
     'Давлатимиз раҳбари Иккинчи жаҳон урушидаги Ғалабанинг 80 йиллигига бағишланган тантанали тадбирларда иштирок этди.'),
    ('president:7320:13',
     'Shu nuqtayi nazardan kelgusi hamkorlikning ustuvor yo‘nalishlari belgilab olindi.',
     'Шу нуқтаи назардан келгуси ҳамкорликнинг устувор йўналишлари белгилаб олинди.'),
    ('lex:talim:546',
     'qoʻshma fakultetlar, oʻquv markazlari va ilmiy laboratoriyalar tashkil etish;',
     'қўшма факультетлар, ўқув марказлари ва илмий лабораториялар ташкил этиш;'),
    ('president:7880:1',
     '1965-yilda tashkil etilgan xolding avtomobilsozlik, qurilish, energetika, neft-gaz, savdo, kema qurilishi, aviatsiya, telekommunikatsiya, turizm va ko‘chmas mulk sohalarida faoliyat yuritmoqda.',
     '1965 йилда ташкил этилган холдинг автомобилсозлик, қурилиш, энергетика, нефть-газ, савдо, кема қурилиши, авиация, телекоммуникация, туризм ва кўчмас мулк соҳаларида фаолият юритмоқда.'),
]

_APOS_ANY = "'‘’ʻʼ`´"


def _na(s):
    """Apostrof shaklini befarq qilish (president.uz ‘ ’ ishlatadi, lex.uz esa ʻ ʼ)."""
    return "".join("'" if ch in _APOS_ANY else ch for ch in s)


class TestRealParallel(unittest.TestCase):
    def test_enough_pairs(self):
        self.assertGreaterEqual(len({src for src, _, _ in REAL_PAIRS + FIXED_PAIRS}), 40)

    def _check(self, pairs):
        for src, lat, cyr in pairs:
            with self.subTest(src=src):
                self.assertEqual(T.to_cyr(lat), cyr)
                self.assertEqual(_na(T.to_lat(cyr)), _na(lat))
                if src.startswith("lex:"):      # lex.uz lotin matnlari rasmiy ʻ / ʼ dan foydalanadi
                    self.assertEqual(T.to_lat(cyr), lat)

    def test_random_pairs(self):
        self._check(REAL_PAIRS)

    def test_fixed_pairs(self):
        self._check(FIXED_PAIRS)


class TestAdversarial(unittest.TestCase):
    """Sharhlovchi qo'shgan chegaraviy holatlar (har biri haqiqiy xato yoki regressiya xavfi)."""

    def test_ts_from_s_rules(self):
        for lat, cyr in [("funksional", "функционал"), ("aksionerlik", "акционерлик"), ("aksioma", "аксиома"),
                         ("konferensiya", "конференция"), ("tendensiya", "тенденция"), ("potensial", "потенциал"),
                         ("pensiya", "пенсия"), ("pensioner", "пенсионер"), ("intensiv", "интенсив"),
                         ("stansiya", "станция"), ("instansiyasi", "инстанцияси"), ("ekspansiya", "экспансия"),
                         ("jinsiy", "жинсий"), ("versiya", "версия"), ("ketsa", "кетса"),
                         ("vitse-prezident", "вице-президент"), ("retsept", "рецепт")]:
            with self.subTest(lat=lat):
                self.assertEqual(T.to_cyr(lat), cyr)

    def test_soft_sign_words_bare_only(self):
        self.assertEqual(T.to_cyr("kalendar oy"), "календарь ой")
        self.assertEqual(T.to_cyr("Kalendar"), "Календарь")
        self.assertEqual(T.to_cyr("avtomobillar"), "автомобиллар")   # qo'shimcha bilan ь yo'q (lex.uz kabi)
        self.assertEqual(T.to_cyr("apostilga"), "апостилга")
        self.assertEqual(T.to_cyr("Sudyalar daxlsizdir."), "Судьялар дахлсиздир.")
        self.assertEqual(T.to_lat("календарь"), "kalendar")
        self.assertEqual(T.to_lat("бюджетдан"), "budjetdan")
        self.assertEqual(T.to_cyr("PRINSIP Budjet"), "ПРИНЦИП Бюджет")
        self.assertEqual(T.to_cyr("folga ishonmoq"), "фолга ишонмоқ")      # fol + ga (фольга emas)
        self.assertEqual(T.to_cyr("konserva konservativ"), "консерва консерватив")
        self.assertEqual(T.to_cyr("sirkaga"), "сиркага")                     # sirka (сирка), цирк emas

    def test_old_style_tutuq_before_e(self):
        # eski "ob'ekt" yozilishi: undosh + tutuq + e -> ъе (э emas); unli + tutuq yo'q holatlari o'zgarmagan
        self.assertEqual(T.to_cyr("ob'ektlari"), "объектлари")
        self.assertEqual(T.to_cyr("sub’ekt"), "субъект")
        self.assertEqual(T.to_cyr("e'tibor"), "эътибор")
        self.assertEqual(T.to_cyr("she'r"), "шеър")

    def test_foreign_detection_new_signals(self):
        self.assertEqual(T.to_cyr("PhD, Philips, PHP"), "PhD, Philips, PHP")
        self.assertEqual(T.to_cyr("Party va ENERGY"), "Party ва ENERGY")
        self.assertEqual(T.to_cyr("koʻphad"), "кўпҳад")     # ko'p + had: "ph" emas
        self.assertEqual(T.to_cyr("ko'phadlar"), "кўпҳадлар")
        self.assertEqual(T.to_cyr("sathi"), "сатҳи")          # th o'zbekcha so'zda
        self.assertEqual(T.to_cyr("ijtimoiy boy"), "ижтимоий бой")
        self.assertEqual(T.to_cyr("ID-karta, IT-park"), "ID-карта, IT-парк")
        self.assertEqual(T.to_cyr("ID-karta", keep_foreign=False), "ИД-карта")

    def test_plus_chain(self):
        self.assertEqual(T.to_cyr("Ctrl+Enter tugmalarini bosing"), "Ctrl+Enter тугмаларини босинг")
        self.assertEqual(T.to_cyr("AQSh+Xitoy"), "АҚШ+Хитой")
        self.assertEqual(T.to_cyr("2+2 to'rt"), "2+2 тўрт")

    def test_single_quoted_word_ending_in_o(self):
        self.assertEqual(T.to_cyr("'bino' so'zi"), "'бино' сўзи")
        self.assertEqual(T.to_cyr("‘Toshkent’ va ‘Tog‘’"), "‘Тошкент’ ва ‘Тоғ’")
        self.assertEqual(T.to_cyr("bog' va tog'"), "боғ ва тоғ")    # qo'shtirnoqsiz — oʻ/gʻ
        self.assertEqual(T.normalize_apostrophes("'bino' bog'"), f"'bino' bog{OK}")

    def test_dates(self):
        self.assertEqual(T.to_cyr("2019-yil 5-yanvardagi"), "2019 йил 5 январдаги")
        self.assertEqual(T.to_cyr("2022-2023-yillarda, 17-18-oktabr"), "2022-2023 йилларда, 17-18 октябрь")
        self.assertEqual(T.to_cyr("80-yilligiga"), "80 йиллигига")
        self.assertEqual(T.to_cyr("3 yil davomida 5-sinf, 5 yillik, 5-martaba"),
                         "3 йил давомида 5-синф, 5 йиллик, 5-мартаба")
        self.assertEqual(T.to_cyr("1,5-may 12.05-mart"), "1,5-май 12.05-март")   # sana emas
        self.assertEqual(T.to_lat("2019 йил 5 январдаги"), "2019-yil 5-yanvardagi")
        self.assertEqual(T.to_lat("26 январь куни, 3 йил, 5 мартаба"), "26-yanvar kuni, 3 yil, 5 martaba")
        self.assertEqual(T.to_lat("2019 йил", dates=False), "2019 yil")
        self.assertEqual(T.to_cyr("lex.uz/docs/2019-yil"), "lex.uz/docs/2019-yil")    # URL tegilmaydi

    def test_idempotent_on_other_script(self):
        cyr = "Ўзбекистон Республикаси 2019 йил 5 январь"
        lat = "Oʻzbekiston Respublikasi 2019-yil 5-yanvar"
        self.assertEqual(T.to_cyr(cyr), cyr)
        self.assertEqual(T.to_lat(lat), lat)
        self.assertEqual(T.to_cyr(T.to_cyr(lat)), T.to_cyr(lat))
        self.assertEqual(T.to_lat(T.to_lat(cyr)), T.to_lat(cyr))

    def test_empty_and_none(self):
        for f in (T.to_cyr, T.to_lat, T.normalize_apostrophes):
            self.assertEqual(f(""), "")
            self.assertIsNone(f(None))
        self.assertEqual(T.detect_script(""), "none")

    def test_positional_api_compat(self):
        self.assertEqual(T.to_cyr("Cezar", False), "Цезар")
        self.assertEqual(T.to_lat("ўз", "ascii"), "o'z")

    def test_deterministic(self):
        s = "Toshkent — 2019-yil 5-yanvar, Ctrl+Enter, 'bino', kalendar, funksional, ob'ekt."
        self.assertEqual({T.to_cyr(s) for _ in range(5)}, {T.to_cyr(s)})

    def test_dataset_dates_flag_and_cli(self):
        data = {"corpus": [{"id": "d1", "text": "2019-yil 5-yanvar"}],
                "queries": [{"id": "q1", "text": "2019-yil", "relevant": ["d1"]}]}
        st = T.translit_dataset(json.loads(json.dumps(data)), "cyr")
        self.assertEqual(st["corpus"], {"total": 1, "changed": 1})
        d2 = json.loads(json.dumps(data))
        T.translit_dataset(d2, "cyr", dates=False)
        self.assertEqual(d2["corpus"][0]["text"], "2019-йил 5-январь")
        self.assertFalse(d2["translit"]["dates"])
        buf = io.StringIO()
        with redirect_stdout(buf):
            T.main(["--text", "2019-yil", "--to", "cyr", "--no-dates"])
        self.assertEqual(buf.getvalue().strip(), "2019-йил")


if __name__ == "__main__":
    unittest.main()
