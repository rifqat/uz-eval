#!/usr/bin/env python3
"""
O'zbekcha lotin <-> kirill transliteratsiyasi (uz-eval uchun, faqat standart kutubxona).

Lotin yozuvi: 1995-yilgi rasmiy alifbo (2019-yil atrofidagi amaliyot bilan):
    A B D E F G H I J K L M N O P Q R S T U V X Y Z Oʻ Gʻ Sh Ch ng + tutuq belgisi (ʼ).
Kirill yozuvi: o'zbek kirill alifbosi (ў қ ғ ҳ bilan).

API:
    to_cyr(text, keep_foreign=True, dates=True)            -> kirillcha matn
    to_lat(text, apostrophe="unicode"|"ascii", dates=True) -> lotincha matn
    normalize_apostrophes(text, apostrophe)     -> lotin matnidagi oʻ/gʻ va tutuq belgilarini bir xillashtirish
    detect_script(text)                          -> "lat" | "cyr" | "mixed" | "none"

CLI (to'plamni o'girish; asl matn "orig" maydonida saqlanadi):
    python uz_translit.py --in data/belebele_uzn.json --out data/belebele_uzn_cyr.json --to cyr
    python uz_translit.py --in X.json --out Y.json --to cyr --queries      # faqat savollar
    python uz_translit.py --in X.json --out Y.json --to lat --corpus --apostrophe ascii
    python uz_translit.py --text "Oʻzbekiston maʼlumot" --to cyr           # tez sinov
    ... --no-dates                                                         # sana chiziqchasini o'zgartirmaslik

Aniqlik (lex.uz va president.uz dagi ikki yozuvli rasmiy matnlar; so'z darajasida, apostrof shakli
befarq): tuning to'plami ~121k so'z — to_cyr WER 0.55% -> 0.086%, to_lat WER 0.27% -> 0.06%;
alohida (tuningda ishlatilmagan) ~20k so'z — to_cyr WER 3.1% -> 0.32%, to_lat WER 2.8% -> 0.26%
(farqning katta qismi sana chiziqchasi qoidasi hisobiga). Qolgan xatolar: manbadagi tipografiya
(“” <-> «»), lotin manbasida kirill harfi va aksincha, chet nomlar (Hyundai, KIA).

-----------------------------------------------------------------------------
LOTIN -> KIRILL qoidalari (to_cyr)
  * oʻ/gʻ: o yoki g dan keyingi har qanday apostrof varianti (' ‘ ’ ʻ ʼ ` ´) -> ў/ғ.
    So'z oxirida ham (bog' -> боғ). Shu sababli 'bino' kabi bitta qo'shtirnoqqa
    olingan so'z oxiridagi "o'" ham ў bo'lib qoladi (o'zbek matnida «» yoki "" ko'p ishlatiladi).
  * tutuq: boshqa harfdan keyin kelib, ortidan harf keladigan apostrof -> ъ
    (maʼlumot -> маълумот, sanʼat -> санъат, moʻʼjiza -> мўъжиза). Ortidan harf
    kelmasa (yopuvchi qo'shtirnoq) yoki so'z boshida bo'lsa -> o'zgarishsiz qoladi.
    So'z bitta qo'shtirnoq bilan ochilgan bo'lsa ('bino'), oxiridagi o/g + apostrof yopuvchi
    qo'shtirnoq hisoblanadi ('бино'), qo'shtirnoqsiz bog' esa боғ.
  * sh -> ш, ch -> ч, lekin s'h / sʼh -> сҳ (Isʼhoq -> Исҳоқ); ng -> нг.
  * yo/yu/ya -> ё/ю/я; "yoʻ" -> йў (yoʻl -> йўл); tayyor -> тайёр.
  * ye -> е; undoshdan keyin "ye" (o'zlashma so'zlar) -> ье (premyer -> премьер),
    ob-/sub-/in-/ad- old qo'shimchasidan keyin -> ъе (obyekt -> объект, inyeksiya -> инъекция).
    Undoshdan keyingi yo/yu/ya ь siz yoziladi (dunyo -> дунё, byudjet -> бюджет);
    istisnolar kichik lug'atda (kompyuter -> компьютер va h.k.).
  * e: so'z boshida, unlidan yoki tutuqdan keyin -> э (ertaga -> эртага, poeziya -> поэзия),
    undoshdan keyin -> е. Istisno: i dan keyin -> е (klient -> клиент, koeffitsient), chunki
    kirillda "иэ" deyarli yo'q, "ie" esa y tushib qolgan yozilish. Undosh + tutuq + e (eski
    "ob'ekt", "sub'ekt" yozilishi) -> ъе (объект).
  * x -> х, h -> ҳ, q -> қ, j -> ж, c -> ц (faqat keep_foreign=False bo'lganda amalda ishlaydi).
  * ts -> ц EVRISTIKASI (taxmin qilmaslik uchun tor): o'zbek tilida ts ko'pincha
    -t + -sa/-sin/-siz qo'shimchalarida uchraydi (ketsa, aytsin, otsiz) va u тс bo'lib qolishi
    shart. Shuning uchun ts -> ц faqat:
      (1) so'z boshida (o'zbekcha so'z ts bilan boshlanmaydi: tsex -> цех);
      (2) ortidan i + unli/y kelganda (-tsiya, -tsion, -tsiyent: politsiya -> полиция,
          funktsiya -> функция, ratsional -> рационал);
      (3) kichik o'zak lug'atida (litsey, protsent, dotsent, kontsert, spetsial, ...).
    Qolgan barcha holatlarda тс.
    Shu bilan birga "ksiy" -> "кци": rasmiy imloda undoshdan keyingi ц -> s bo'lgani uchun
    rus tilidagi -кция so'zlari -ksiya bo'lib yoziladi (aksiya -> акция, funksiya -> функция,
    seksiya -> секция), shuningdek ksi+o (funksional -> функционал, aksioner), e+nsi+y/a
    (konferensiya, tendensiya, potensial; lekin pensiya -> пенсия) va t+ansiya (stansiya -> станция).
    -rsiya/-psiya o'girilmaydi (версия/порция, эпилепсия/концепция noaniq) — faqat o'zak lug'ati
    (konsepsiya, korrupsiya, prinsip, budjet, sentr, senzura, sivilizatsiya, vitse- ...).
  * Katta-kichik harf saqlanadi (Sh/SH/sh -> Ш/Ш/ш; to'liq katta harfli so'zlar).
  * O'zgarmaydigan qismlar: raqamlar, tinish belgilari, URL / e-mail / domenlar (lex.uz),
    rim raqamlari (XXI, IV; bir harfli "I." qator o'rtasida — ism bosh harfi deb o'giriladi),
    va keep_foreign=True bo'lsa chet so'zlar: w, ch dan boshqa c, o'zbek alifbosida yo'q lotin
    harflari (é, ü, ş ...), "ph" (PhD, Philips; koʻphad bundan mustasno), so'z oxirida undosh + y
    (Party, ENERGY) yoki camelCase (YouTube, iPhone) bo'lgan tokenlar (Microsoft, Windows,
    Rocketman); "+" bilan bog'langan zanjirning bir qismi chet so'z bo'lsa butun zanjir (Ctrl+Enter);
    ID, IT qisqartmalari. O'zbek qisqartmalari (AQSh, MChJ, ToshDU) o'giriladi. Chet so'zga apostrof bilan
    qo'shilgan o'zbek qo'shimchasi o'giriladi (iPhone'ni -> iPhone'ни).
  * Oylar va oxiri ь li o'zlashmalar (kalendar, avtomobil, neft, patrul, apostil, rol ...): faqat
    qo'shimchasiz shakl ь bilan (sentabr -> сентябрь, kalendar -> календарь); qo'shimchali shakllarda
    ь qo'yilmaydi (sentabrda -> сентябрда, avtomobillar -> автомобиллар) — lex.uz kirill matnlaridagi
    kabi. Oylardagi ь kamroq ishonchli qism.
  * Sana (dates=True): "2019-yil 5-yanvar", "80-yilligi" -> "2019 йил 5 январь", "80 йиллиги"
    (kirill rasmiy matnlarida chiziqcha yo'q); "5-sinf", "3 yil" tegilmaydi.
  * Cheklov: lug'atda yo'q o'zlashmalardagi ь tiklanmaydi (masalan bazalt -> базалт, to'g'risi
    "базальт"; tunnel -> туннел).

KIRILL -> LOTIN qoidalari (to_lat)
  * ў -> oʻ, ғ -> gʻ (U+02BB), ъ -> ʼ (U+02BC); apostrophe="ascii" bo'lsa ikkalasi ham "'".
  * қ -> q, ҳ -> h, х -> x, ш -> sh, ч -> ch, щ -> sh, ё -> yo, ю -> yu, я -> ya, ы -> i, й -> y,
    э -> e, ь -> "" (tushib qoladi).
  * е -> ye: so'z boshida, unlidan keyin, ъ/ь dan keyin; aks holda e.
  * undosh + ъ + е/ё/ю/я (rus o'zlashmalari: объект, съезд) — ъ tushib qoladi -> obyekt;
    boshqa joylarda tutuq ʼ (маълумот -> maʼlumot, меъёр -> meʼyor).
  * сҳ -> sʼh (Исҳоқ -> Isʼhoq), sh bilan adashmasligi uchun.
  * ц: rasmiy imlo bo'yicha so'z boshida va undoshdan keyin -> s (цирк -> sirk,
    концерт -> konsert, акция -> aksiya), unlidan keyin -> ts (лицей -> litsey, полиция -> politsiya).
    Shuning uchun цирк -> sirk -> сирк aylanma o'girishda tiklanmaydi.
  * Oylar: сентябр- -> sentabr, октябр- -> oktabr; бюджет -> budjet (rasmiy lotin imlosi).
  * Sana (dates=True): "2019 йил 5 январь" -> "2019-yil 5-yanvar" (faqat 4 xonali yil va 1-2 xonali
    kun + oy nomi; "3 йил давомида" tegilmaydi).
"""
import argparse
import json
import re
import sys

OKINA = "ʻ"   # ʻ  (oʻ, gʻ uchun)
TUTUQ = "ʼ"   # ʼ  (tutuq belgisi uchun)
APOS = "'‘’ʻʼ`´"   # ' ‘ ’ ʻ ʼ ` ´
_APOS_SET = set(APOS)

_LAT_LETTERS = "A-Za-zÀ-ÖØ-öø-ɏ"   # × va ÷ chiqarib tashlangan
_LAT_TOKEN_RE = re.compile(f"[{_LAT_LETTERS}][{_LAT_LETTERS}{re.escape(APOS)}]*")
_CYR_TOKEN_RE = re.compile("[Ѐ-ӿ]+")

_UZ_LAT = set("abcdefghijklmnopqrstuvwxyz")
_LAT_VOWELS = set("aeiou")
_CYR_VOWELS = set("аеёиоуэюяўы")

# ---------------------------------------------------------------------------
# Himoyalangan qismlar: URL, e-mail, domen (o'girilmaydi)
# ---------------------------------------------------------------------------
_TLDS = "uz|ru|com|org|net|gov|edu|io|ai|info|biz|kz|kg|tj|tm|az|tr|de|uk|eu|me|tv|app|dev|su"
_PROTECT_RE = re.compile(
    r"(?:https?|ftp)://[^\s<>\"«»]+"
    r"|www\.[^\s<>\"«»]+"
    r"|[\w.+-]+@[\w-]+(?:\.[\w-]+)+"
    r"|\b[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?)*"
    rf"\.(?:{_TLDS})\b(?:/[^\s<>\"«»]*)?",
    re.IGNORECASE)
_TRAIL_PUNCT = ".,;:!?)]}»\"'’”"

_ROMAN_RE = re.compile(r"^(?=[IVXLCDM]+$)M{0,4}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})$")


def _protected_spans(text):
    """URL / e-mail / domen bo'laklarining (bosh, oxir) juftlari."""
    spans = []
    for m in _PROTECT_RE.finditer(text):
        a, b = m.span()
        while b > a and text[b - 1] in _TRAIL_PUNCT:   # gap oxiridagi nuqta va h.k. URL emas
            b -= 1
        if b > a:
            spans.append((a, b))
    return spans


def _apply_outside_protected(text, seg_fn):
    out, pos = [], 0
    for a, b in _protected_spans(text):
        out.append(seg_fn(text[pos:a]))
        out.append(text[a:b])
        pos = b
    out.append(seg_fn(text[pos:]))
    return "".join(out)


def _match_case(s, src):
    """s ni src namunasidagi katta-kichiklikka moslash (KATTA / Bosh harf / kichik)."""
    letters = [ch for ch in src if ch.isalpha() and ch not in _APOS_SET]
    if len(letters) > 1 and all(ch.isupper() for ch in letters):
        return s.upper()
    if letters and letters[0].isupper():
        return s[:1].upper() + s[1:]
    return s


def _up(s, big):
    return s.upper() if big else s


# ---------------------------------------------------------------------------
# LOTIN -> KIRILL
# ---------------------------------------------------------------------------
_L2C = {"a": "а", "b": "б", "c": "ц", "d": "д", "f": "ф", "g": "г", "h": "ҳ", "i": "и", "j": "ж",
        "k": "к", "l": "л", "m": "м", "n": "н", "o": "о", "p": "п", "q": "қ", "r": "р", "s": "с",
        "t": "т", "u": "у", "v": "в", "x": "х", "y": "й", "z": "з"}
_Y_VOWEL = {"o": "ё", "a": "я", "u": "ю", "e": "е"}
_HARD_PREFIXES = {"ob", "sub", "in", "ad", "s", "pod", "raz"}   # bu old qo'shimchalardan keyin "ye" -> ъе (obyekt, syezd, podyezd)
_TS_FOLLOW_RE = re.compile(r"i[aeiouy]")         # ts + i + unli/y -> ц (-tsiya, -tsion, -tsiyent)


def _S_TO_TS(low, i):
    """low[i] == "s" (undoshdan keyin) kirillda ц bo'ladimi: rasmiy imloda ц -> s bo'lgan rus
    o'zlashmalari. Faqat parallel matnlarda tasdiqlangan, noaniqligi kam qoliplar:
      k + s + i + (y|o)     -> кци (aksiya, funksiya, funksional, aksioner, seksiya);
      e + n + s + i + (y|a) -> енци (konferensiya, tendensiya, potensial), lekin p + ensi (pensiya,
                               suspensiya) -> пенси;
      t + a + n + s + iy    -> танция (stansiya, instansiya, distansiya, substansiya).
    -rsiya (версия/порция), -psiya (эпилепсия/концепция) va boshqalar o'girilmaydi."""
    if i < 1:
        return False
    rest = low[i + 1:i + 3]
    if low[i - 1] == "k":
        return rest in ("iy", "io")
    if low[i - 1] == "n" and i >= 2:
        if low[i - 2] == "e" and rest in ("iy", "ia") and (i < 3 or low[i - 3] != "p"):
            return True
        if low[i - 2] == "a" and i >= 3 and low[i - 3] == "t" and rest == "iy":
            return True
    return False

# O'zak lug'ati (kichik harf, so'z boshidan moslanadi; qolgan qismi qoidalar bilan o'giriladi).
_CYR_STEMS = {
    # ts -> ц (qoidalar ushlamaydigan, lekin ishonchli o'zlashmalar)
    "litse": "лице",          # litsey, litsenziya
    "protse": "проце",        # protsent, protsess, protsedura
    "dotsent": "доцент",
    "patsient": "пациент",
    "kontse": "конце",        # kontsert, kontsern, kontsept(siya)
    "spetsi": "специ",        # spetsial, spetsialist, spetsifik
    "ofitsi": "офици",        # ofitsial, ofitsiant
    "printsip": "принцип",
    "sotsial": "социал",
    "sotsiolog": "социолог",
    # undosh + yo/yu/ya, lekin kirillda ь / ъ bilan yoziladigan o'zlashmalar
    "kompyuter": "компьютер",
    "pavilyon": "павильон",
    "batalyon": "батальон",
    "medalyon": "медальон",
    "bulyon": "бульон",
    "pochtalyon": "почтальон",
    "konyak": "коньяк",
    "adyutant": "адъютант",
    "konyunktur": "конъюнктур",
    # oylar (qo'shimchali shakl; rasmiy lotincha "sentabr", kirillcha "сентябр-")
    "sentabr": "сентябр",
    "oktabr": "октябр",
    # Rasmiy lotin imlosida ц -> s bo'lib yozilgan, lekin kirillda ц / ю / ь bilan yoziladigan
    # o'zlashmalar (lex.uz va president.uz parallel matnlarida eng ko'p uchragan xatolar asosida).
    "budjet": "бюджет",
    "prinsip": "принцип",
    "konsepsi": "концепци", "kontsepsi": "концепци",
    "korrupsi": "коррупци",
    "konsert": "концерт", "konsern": "концерн",
    "konferensi": "конференци",
    "konvensi": "конвенци",
    "provinsi": "провинци",
    "sivilizatsi": "цивилизаци",
    "senzur": "цензур",
    "sentr": "центр",                     # sentr, sentral, sentralizatsiya
    "sement": "цемент",
    "sirkul": "циркул", "sirkl": "циркл", "sirkd": "циркд", "sirkn": "циркн", "sirkk": "циркк",
    "farmatsevt": "фармацевт",
    "retse": "реце", "resept": "рецепт",   # retsept, retsenziya, retsessiya
    "vitse": "вице",                      # vitse-prezident, vitse-spiker
    "aksiom": "аксиом",                   # "ksi + unli" -> кци qoidasidan istisno (аксиома)
    "sudya": "судья",
    "polsha": "польша",
    "fakultet": "факультет",
    "albom": "альбом",
    "alternativ": "альтернатив",
    "poyabzal": "пойабзал",
    "nuqtayi": "нуқтаи",                  # nuqtayi nazar -> нуқтаи назар
}
_CYR_STEM_KEYS = sorted(_CYR_STEMS, key=len, reverse=True)
# Aynan so'z lug'ati (qo'shimchasiz shakl). Oylar va oxiri ь li o'zlashmalar: rus imlosidagi ь faqat
# qo'shimchasiz shaklda yoziladi (календарь, лекин автомобиллар, апостилга, нефтни — lex.uz matnlari
# bo'yicha tekshirilgan). Oylar kamroq ishonchli qism.
_CYR_WORDS = {
    "yanvar": "январь", "fevral": "февраль", "aprel": "апрель", "iyun": "июнь", "iyul": "июль",
    "sentabr": "сентябрь", "oktabr": "октябрь", "noyabr": "ноябрь", "dekabr": "декабрь",
    "sentyabr": "сентябрь", "oktyabr": "октябрь",   # norasmiy, lekin keng tarqalgan yozilish
    "kalendar": "календарь", "avtomobil": "автомобиль", "neft": "нефть", "patrul": "патруль",
    "modul": "модуль", "apostil": "апостиль", "rol": "роль", "mebel": "мебель", "model": "модель",
    "medal": "медаль", "festival": "фестиваль", "tekstil": "текстиль", "profil": "профиль",
    "parol": "пароль", "rubl": "рубль", "ansambl": "ансамбль", "spektakl": "спектакль",
    "portfel": "портфель", "dvigatel": "двигатель", "belarus": "беларусь", "sirk": "цирк",
}
# keep_foreign=True bo'lsa o'zgarishsiz qoladigan lotin qisqartmalari (kirill matnlarida ham
# lotincha yoziladi: ID-karta -> ID-карта, IT-park -> IT-парк). Katta-kichik harf aniq mos bo'lishi kerak.
_KEEP_LATIN = {"ID", "IT"}


def _is_foreign(tok):
    """Chet so'z belgilari: w, ch dan boshqa c, o'zbek alifbosida yo'q harf, camelCase."""
    letters = "".join(ch for ch in tok if ch not in _APOS_SET)
    low = letters.lower()
    if any(ch not in _UZ_LAT for ch in low):
        return True
    if "w" in low or re.search(r"c(?!h)", low):
        return True
    # "ph" (PhD, Philips, PHP) va so'z oxirida undosh + y (Philosophy, Party, ENERGY) o'zbek
    # so'zlarida uchramaydi (parallel korpus va belebele/webfaq bo'yicha tekshirilgan).
    # ko'p + h... (koʻphad -> кўпҳад) qo'shma so'zlari uchun apostrofdan keyingi "ph" hisobga olinmaydi.
    if re.search(rf"(?<![{re.escape(APOS)}])ph", tok.lower()) or \
            (len(low) >= 3 and re.search(r"[bdfghjklmnpqrstvxz]y$", low)):
        return True
    # camelCase (YouTube, iPhone, eBay, SubPals). O'zbek qisqartmalari (AQSh, MChJ, ToshDU, OʻzMUning)
    # chet so'z hisoblanmasligi uchun: Sh/Ch (oldida kichik harf bo'lmasa) bitta katta harfga
    # siqiladi va faqat "kichik + KATTA + kichik" ketma-ketligi yoki "kKatta" boshlanishi tekshiriladi.
    if re.match(r"[a-z][A-Z]", letters):
        return True
    squeezed = re.sub(r"(?<![a-z])([SC])h", r"\1", letters)
    return re.search(r"[a-z][A-Z][a-z]", squeezed) is not None


def _caps_around(tok, i):
    """i-pozitsiyadagi apostrofning ikki tomonidagi harflar katta bo'lsa True (KATTA so'z)."""
    left = next((ch for ch in reversed(tok[:i]) if ch not in _APOS_SET), "")
    right = next((ch for ch in tok[i + 1:] if ch not in _APOS_SET), "")
    return left.isupper() and right.isupper()


def _tok_to_cyr(tok, keep_foreign=True):
    if _ROMAN_RE.match(tok):
        return tok
    if keep_foreign and tok in _KEEP_LATIN:
        return tok
    if keep_foreign and _is_foreign(tok):
        # chet so'z + apostrof + o'zbek qo'shimchasi: Casino'da -> Casino'да, iPhone'ni -> iPhone'ни
        k = max(tok.rfind(a) for a in APOS)
        if 0 < k < len(tok) - 1 and not _is_foreign(tok[k + 1:]):
            return tok[:k + 1] + _tok_to_cyr(tok[k + 1:], keep_foreign)
        return tok
    low = tok.lower()
    if low in _CYR_WORDS:
        return _match_case(_CYR_WORDS[low], tok)

    out = []
    i = 0
    prev = None   # None = so'z boshi, "V" unli, "C" undosh, "Y" й, "A" tutuq
    for stem in _CYR_STEM_KEYS:
        if low.startswith(stem):
            out.append(_match_case(_CYR_STEMS[stem], tok[:len(stem)]))
            i = len(stem)
            prev = "V" if stem[-1] in _LAT_VOWELS else "C"
            break

    n = len(tok)
    while i < n:
        ch, c = tok[i], low[i]
        nx = low[i + 1] if i + 1 < n else ""
        big = ch.isupper()

        if c in _APOS_SET:
            if nx and nx not in _APOS_SET:          # so'z ichida, ortidan harf -> tutuq
                out.append(_up("ъ", _caps_around(tok, i)))
                prev = "A"
            else:                                   # yopuvchi qo'shtirnoq va h.k.
                out.append(ch)
            i += 1
            continue

        if c in "og" and nx in _APOS_SET and nx:    # oʻ, gʻ (har qanday apostrof varianti)
            out.append(_up("ў" if c == "o" else "ғ", big))
            prev = "V" if c == "o" else "C"
            i += 2
            continue

        if c == "s" and nx in _APOS_SET and nx and i + 2 < n and low[i + 2] == "h":   # s'h -> сҳ
            out.append(_up("с", big) + _up("ҳ", tok[i + 2].isupper()))
            prev = "C"
            i += 3
            continue

        if c in "sc" and nx == "h":                 # sh -> ш, ch -> ч
            out.append(_up("ш" if c == "s" else "ч", big))
            prev = "C"
            i += 2
            continue

        if c == "s" and prev == "C" and i > 0 and _S_TO_TS(low, i):
            # -ksiya / -ksion -> -кция / -кцион (aksiya -> акция, funksional -> функционал),
            # -ensiya / -ensial -> -енция / -енциал (konferensiya, potensial; pensiya bundan mustasno),
            # -tansiya -> -танция (stansiya, instansiya, distansiya)
            out.append(_up("ц", big))
            prev = "C"
            i += 1
            continue

        if c == "t" and nx == "s" and (i == 0 or _TS_FOLLOW_RE.match(low, i + 2)):
            out.append(_up("ц", big))
            prev = "C"
            i += 2
            continue

        if c == "y" and nx in _Y_VOWEL and nx:
            if nx == "o" and i + 2 < n and low[i + 2] in _APOS_SET:   # yoʻ -> йў
                out.append(_up("й", big))
                prev = "Y"
                i += 1
                continue
            sign = ""
            if nx == "e" and prev == "C":
                sign = "ъ" if low[:i] in _HARD_PREFIXES else "ь"
            out.append(_up(sign + _Y_VOWEL[nx], big))
            prev = "V"
            i += 2
            continue

        if c == "e":
            # unlidan keyin э (poeziya), lekin i dan keyin е: "иэ" kirillda deyarli uchramaydi,
            # "ie" esa y tushib qolgan o'zlashmalar (klient, koeffitsient, dieta).
            # tutuqdan keyin э (эътибор ... ), lekin undosh + tutuq + e eski "ob'ekt" yozilishi -> объект
            after_cons_tutuq = prev == "A" and i >= 2 and low[i - 2] not in _LAT_VOWELS \
                and low[i - 2] not in _APOS_SET
            hard_e = prev is None or (prev == "A" and not after_cons_tutuq) or \
                (prev == "V" and low[i - 1] != "i")
            out.append(_up("э" if hard_e else "е", big))
            prev = "V"
            i += 1
            continue

        if c in _L2C:
            out.append(_up(_L2C[c], big))
            prev = "V" if c in _LAT_VOWELS else ("Y" if c == "y" else "C")
            i += 1
            continue

        out.append(ch)   # o'zbek alifbosida yo'q belgi (keep_foreign=False holatida)
        prev = "C"
        i += 1
    return "".join(out)


_PLUS_CHAIN_RE = re.compile(f"[{_LAT_LETTERS}0-9]+(?:\\+[{_LAT_LETTERS}0-9]+)+")


def _quoted_final_apos(seg, m):
    """Token bitta qo'shtirnoq bilan ochilgan bo'lsa ('bino', ‘tog‘), oxiridagi o/g dan keyingi
    apostrof yopuvchi qo'shtirnoq deb hisoblanadi (oʻ/gʻ emas). True -> oxirgi belgini ajratish."""
    tok = m.group(0)
    return (len(tok) >= 3 and tok[-1] in _APOS_SET and tok[-2].lower() in "og"
            and tok[-3] not in _APOS_SET and m.start() > 0 and seg[m.start() - 1] in _APOS_SET)


def _seg_to_cyr(seg, keep_foreign):
    # "Ctrl+Enter", "C++"-kabi + bilan bog'langan zanjirda bitta qism chet so'z bo'lsa — butun zanjir
    # o'zgarishsiz qoladi (aks holda Ctrl+Энтер bo'lib qolardi).
    keep = []
    if keep_foreign:
        for mm in _PLUS_CHAIN_RE.finditer(seg):
            parts = [p for p in mm.group(0).split("+") if p and not p.isdigit()]
            if any(_is_foreign(p) or _ROMAN_RE.match(p) for p in parts):
                keep.append(mm.span())

    def repl(m):
        tok = m.group(0)
        if any(a <= m.start() < b for a, b in keep):
            return tok
        # Bir harfli rim raqami + nuqta qator o'rtasida bo'lsa — bu ism bosh harfi (I. Karimov, M. Rahimov):
        # o'giriladi. Qator boshida ("I. Umumiy qoidalar") yoki nuqtasiz ("V asr") — rim raqami, o'zgarmaydi.
        if len(tok) == 1 and tok in "IVXLCDM" and seg[m.end():m.end() + 1] == ".":
            line_start = seg[:m.start()].rsplit("\n", 1)[-1].strip() == ""
            if not line_start:
                return _up(_L2C.get(tok.lower(), tok), True)
        if _quoted_final_apos(seg, m):
            return _tok_to_cyr(tok[:-1], keep_foreign) + tok[-1]
        return _tok_to_cyr(tok, keep_foreign)
    return _LAT_TOKEN_RE.sub(repl, seg)


# Sana yozilishi: rasmiy lotin imlosida tartib son chiziqcha bilan ("2019-yil 5-yanvar"), kirill
# matnlarida (lex.uz, president.uz) esa chiziqchasiz ("2019 йил 5 январь"). Faqat 4 xonali yil + yil,
# son + yilligi (80-yilligi -> 80 йиллиги) va 1-2 xonali kun + oy nomi o'zgartiriladi
# ("5-sinf", "3 yil davomida", "5 yillik" tegilmaydi).
_LAT_MONTHS = "yanvar|fevral|mart|aprel|may|iyun|iyul|avgust|sentabr|sentyabr|oktabr|oktyabr|noyabr|dekabr"
_CYR_MONTHS = "январ|феврал|март|апрел|май|июн|июл|август|сентябр|октябр|ноябр|декабр"
_LAT_SFX = "(?:i|ida|idan|iga|ini|ining|idagi|da|dan|ga|ni|ning|dagi|gacha|dagacha)?"
_CYR_SFX = "ь?(?:и|ида|идан|ига|ини|ининг|идаги|да|дан|га|ни|нинг|даги|гача|дагача)?"
_DATE_LAT_RE = re.compile(
    rf"(?<![\d.,])(\d{{4}})-(?=yil)|(?<![\d.,])(\d+)-(?=yilligi)|(?<![\d.,])(\d{{1,2}})-(?=(?:{_LAT_MONTHS}){_LAT_SFX}\b)", re.IGNORECASE)
_DATE_CYR_RE = re.compile(
    rf"(?<![\d.,])(\d{{4}}) (?=йил)|(?<![\d.,])(\d+) (?=йиллиги)|(?<![\d.,])(\d{{1,2}}) (?=(?:{_CYR_MONTHS}){_CYR_SFX}(?![Ѐ-ӿ]))", re.IGNORECASE)


def _dates_lat_to_cyr_style(seg):
    """'2019-yil 5-yanvar' -> '2019 yil 5 yanvar' (o'girishdan oldin, lotin matnida)."""
    return _DATE_LAT_RE.sub(lambda m: next(g for g in m.groups() if g) + " ", seg) if "-" in seg else seg


def _dates_cyr_to_lat_style(seg):
    """'2019 йил 5 январь' -> '2019-йил 5-январь' (o'girishdan oldin, kirill matnida)."""
    return _DATE_CYR_RE.sub(lambda m: next(g for g in m.groups() if g) + "-", seg)


def to_cyr(text, keep_foreign=True, dates=True):
    """O'zbek lotin matnini kirillga o'giradi. Kirill/boshqa belgilar o'zgarishsiz qoladi.

    dates=True: "2019-yil 5-yanvar" -> "2019 йил 5 январь" (kirill matnlaridagi odatiy yozilish);
    dates=False: chiziqcha saqlanadi ("2019-йил 5-январь")."""
    if not text:
        return text
    if dates:
        text = _apply_outside_protected(text, _dates_lat_to_cyr_style)
    return _apply_outside_protected(text, lambda seg: _seg_to_cyr(seg, keep_foreign))


# ---------------------------------------------------------------------------
# KIRILL -> LOTIN
# ---------------------------------------------------------------------------
_C2L = {"а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "ж": "j", "з": "z", "и": "i", "й": "y",
        "к": "k", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t",
        "у": "u", "ф": "f", "х": "x", "ч": "ch", "ш": "sh", "щ": "sh", "ы": "i", "э": "e",
        "ё": "yo", "ю": "yu", "я": "ya", "қ": "q", "ҳ": "h", "ь": ""}
_LAT_STEMS = {"сентябр": "sentabr", "октябр": "oktabr", "бюджет": "budjet",   # budjet — rasmiy lotin imlosi
               "нуқтаи": "nuqtayi"}                                             # нуқтаи назар -> nuqtayi nazar
_LAT_STEM_KEYS = sorted(_LAT_STEMS, key=len, reverse=True)
_IOTATED = set("еёюя")


def _apos_chars(apostrophe):
    if apostrophe == "unicode":
        return OKINA, TUTUQ
    if apostrophe == "ascii":
        return "'", "'"
    raise ValueError(f"apostrophe 'unicode' yoki 'ascii' bo'lishi kerak, berildi: {apostrophe!r}")


def _tok_to_lat(tok, oq, tq):
    low = tok.lower()
    n = len(tok)
    out = []
    i = 0
    for stem in _LAT_STEM_KEYS:
        if low.startswith(stem):
            out.append(_match_case(_LAT_STEMS[stem], tok[:len(stem)]))
            i = len(stem)
            break
    while i < n:
        ch, c = tok[i], low[i]
        p = low[i - 1] if i > 0 else ""
        nx = low[i + 1] if i + 1 < n else ""
        if c == "е":
            s = "ye" if (i == 0 or p in _CYR_VOWELS or p in ("ъ", "ь")) else "e"
        elif c == "ц":
            s = "ts" if p in _CYR_VOWELS else "s"
        elif c == "ъ":
            # undosh + ъ + е/ё/ю/я — rus o'zlashmasi (объект -> obyekt): tushib qoladi;
            # unli + ъ + ё (меъёр -> meʼyor, маъюс -> maʼyus) va boshqa joylar — tutuq.
            s = "" if (nx in _IOTATED and p and p not in _CYR_VOWELS) else tq
        elif c == "ў":
            s = "o" + oq
        elif c == "ғ":
            s = "g" + oq
        elif c == "с" and nx == "ҳ":
            s = "s" + tq
        elif c in _C2L:
            s = _C2L[c]
        else:
            out.append(ch)      # o'zbek alifbosida yo'q kirill harfi (ә, ө ...) — o'zgarishsiz
            i += 1
            continue
        if ch != c and s:       # katta harf
            if len(s) == 1:
                s = s.upper()
            else:
                nxt_up = i + 1 < n and tok[i + 1].isupper()
                prv_up = i > 0 and tok[i - 1].isupper()
                all_caps = nxt_up or (i + 1 >= n and prv_up)
                s = s.upper() if all_caps else s[0].upper() + s[1:]
        out.append(s)
        i += 1
    return "".join(out)


def to_lat(text, apostrophe="unicode", dates=True):
    """O'zbek kirill matnini lotinga o'giradi. Lotin/boshqa belgilar o'zgarishsiz qoladi.

    apostrophe="unicode": oʻ/gʻ uchun U+02BB, tutuq uchun U+02BC (rasmiy ko'rinish);
    apostrophe="ascii":   ikkalasi uchun ham oddiy "'" (veb matnlarda eng ko'p uchraydigan shakl).
    dates=True: "2019 йил 5 январь" -> "2019-yil 5-yanvar" (rasmiy lotin imlosi: tartib son chiziqcha
    bilan); dates=False: probel saqlanadi.
    """
    oq, tq = _apos_chars(apostrophe)
    if not text:
        return text
    if dates:
        text = _dates_cyr_to_lat_style(text)
    return _CYR_TOKEN_RE.sub(lambda m: _tok_to_lat(m.group(0), oq, tq), text)


# ---------------------------------------------------------------------------
# Yordamchi funksiyalar
# ---------------------------------------------------------------------------
def _tok_norm_apos(tok, oq, tq):
    out = []
    n = len(tok)
    for i, ch in enumerate(tok):
        if ch in _APOS_SET and i > 0:
            nx = tok[i + 1] if i + 1 < n else ""
            if tok[i - 1].lower() in ("o", "g"):          # oʻ, gʻ
                out.append(oq)
                continue
            if nx and nx not in _APOS_SET:                # so'z ichidagi tutuq (s'h ham)
                out.append(tq)
                continue
        out.append(ch)
    return "".join(out)


def normalize_apostrophes(text, apostrophe="unicode"):
    """Lotin matnidagi oʻ/gʻ va tutuq apostroflarini bitta uslubga keltiradi (harflar o'zgarmaydi).

    o/g dan keyingi har qanday apostrof -> ʻ (yoki '), so'z ichidagi boshqa apostrof -> ʼ (yoki ').
    URL/e-mail/domenlar o'zgarmaydi.
    """
    oq, tq = _apos_chars(apostrophe)
    if not text:
        return text
    def seg_fn(seg):
        def repl(m):
            tok = m.group(0)
            if _quoted_final_apos(seg, m):      # 'bino' — oxirgi apostrof yopuvchi qo'shtirnoq
                return _tok_norm_apos(tok[:-1], oq, tq) + tok[-1]
            return _tok_norm_apos(tok, oq, tq)
        return _LAT_TOKEN_RE.sub(repl, seg)
    return _apply_outside_protected(text, seg_fn)


def detect_script(text):
    """Matn yozuvini aniqlash: 'lat', 'cyr', 'mixed' (ikkalasi ham >= 10%) yoki 'none'."""
    lat = sum(1 for ch in text if ("a" <= ch.lower() <= "z"))
    cyr = sum(1 for ch in text if "Ѐ" <= ch <= "ӿ")
    tot = lat + cyr
    if tot == 0:
        return "none"
    if lat / tot >= 0.1 and cyr / tot >= 0.1:
        return "mixed"
    return "lat" if lat > cyr else "cyr"


# ---------------------------------------------------------------------------
# To'plamni o'girish
# ---------------------------------------------------------------------------
def translit_dataset(data, to, queries=True, corpus=True, apostrophe="unicode", keep_foreign=True, dates=True):
    """data (uz-eval JSON formati) ni joyida o'giradi. Asl matn "orig" maydoniga yoziladi;
    agar "orig" allaqachon bo'lsa (masalan, tarjima to'plami), u saqlanadi va
    transliteratsiyadan oldingi matn "orig_translit" ga yoziladi. Statistika qaytaradi."""
    if to == "cyr":
        fn = lambda t: to_cyr(t, keep_foreign=keep_foreign, dates=dates)   # noqa: E731
    elif to == "lat":
        fn = lambda t: to_lat(t, apostrophe=apostrophe, dates=dates)        # noqa: E731
    else:
        raise ValueError("to 'cyr' yoki 'lat' bo'lishi kerak")
    stats = {}
    for part, flag in (("queries", queries), ("corpus", corpus)):
        if not flag:
            continue
        changed = 0
        for item in data.get(part, []):
            old = item["text"]
            new = fn(old)
            if "orig" in item and item["orig"] != old:
                item["orig_translit"] = old
            else:
                item["orig"] = old
            item["text"] = new
            changed += new != old
        stats[part] = {"total": len(data.get(part, [])), "changed": changed}
    meta = {"to": to, "queries": bool(queries), "corpus": bool(corpus), "dates": bool(dates)}
    if to == "lat":
        meta["apostrophe"] = apostrophe
    else:
        meta["keep_foreign"] = keep_foreign
    data["translit"] = meta
    if isinstance(data.get("description"), str):
        parts = [p for p, f in (("savollar", queries), ("korpus", corpus)) if f]
        data["description"] += f" [uz_translit: {'+'.join(parts)} -> {'kirill' if to == 'cyr' else 'lotin'}]"
    return stats


def main(argv=None):
    ap = argparse.ArgumentParser(description="O'zbekcha lotin <-> kirill transliteratsiyasi")
    ap.add_argument("--in", dest="inp", help="kirish to'plami (JSON)")
    ap.add_argument("--out", help="chiqish to'plami (JSON)")
    ap.add_argument("--to", required=True, choices=["cyr", "lat"], help="maqsad yozuv")
    ap.add_argument("--queries", action="store_true", help="savollarni o'girish")
    ap.add_argument("--corpus", action="store_true", help="korpusni o'girish")
    ap.add_argument("--apostrophe", default="unicode", choices=["unicode", "ascii"],
                    help="--to lat uchun: oʻ/ʼ (unicode) yoki ' (ascii)")
    ap.add_argument("--no-keep-foreign", action="store_true",
                    help="--to cyr uchun: chet so'zlarni ham o'girish (c -> ц)")
    ap.add_argument("--no-dates", action="store_true",
                    help="sanalardagi chiziqchani o'zgartirmaslik (2019-yil <-> 2019 йил)")
    ap.add_argument("--text", help="bitta matnni o'girib chiqarish (to'plamsiz)")
    ap.add_argument("--show", type=int, default=3, help="nechta misol ko'rsatish")
    args = ap.parse_args(argv)
    keep_foreign = not args.no_keep_foreign

    if args.text is not None:
        dates = not args.no_dates
        res = (to_cyr(args.text, keep_foreign, dates=dates) if args.to == "cyr"
               else to_lat(args.text, args.apostrophe, dates=dates))
        print(res)
        return 0
    if not args.inp or not args.out:
        ap.error("--in va --out kerak (yoki --text)")

    queries, corpus = args.queries, args.corpus
    if not queries and not corpus:   # hech biri berilmasa — ikkalasi ham
        queries = corpus = True
    with open(args.inp, encoding="utf-8") as f:
        data = json.load(f)
    stats = translit_dataset(data, args.to, queries=queries, corpus=corpus,
                             apostrophe=args.apostrophe, keep_foreign=keep_foreign,
                             dates=not args.no_dates)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    for part, st in stats.items():
        print(f"{part}: {st['changed']}/{st['total']} ta matn o'zgardi")
        for item in data.get(part, [])[:args.show]:
            print(f"  {item['orig'][:90]!r}\n  -> {item['text'][:90]!r}")
    print(f"Yozildi: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
