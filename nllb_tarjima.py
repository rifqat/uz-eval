#!/usr/bin/env python3
"""
To'plam savollari yoki korpusini Meta NLLB-200 bilan tarjima qilish (mahalliy, MPS/CPU, float32).

tarjima_qil_savollar.py (Ollama LLM) ning NLLB'dagi muqobili: "tarjima qilib qidirish" tajribasini
maxsus MT modeli bilan solishtirish va ikki tilli indeksatsiya (korpusni tarjima qilish) uchun.

Kirish/chiqish formati loyihadagi umumiy JSON: {"corpus":[{"id","text"}], "queries":[{"id","text","relevant"}]}.
Tanlangan maydon (--field queries|corpus) dagi har bir "text" tarjima bilan almashtiriladi, asl matn "orig"
maydonida qoladi; qolgan hamma narsa (id, relevant, split, ikkinchi maydon) o'zgarmaydi. Natija metama'lumoti:
data["translation"] = {model, from, to, field, seconds, ...}.

Modellar (qisqa nomlar ham ishlaydi): 600M = facebook/nllb-200-distilled-600M (~2.5 GB),
1.3B = facebook/nllb-200-distilled-1.3B (~5.5 GB), 3.3B = facebook/nllb-200-3.3B (~17.6 GB, float32 da ~13 GB xotira).

    python nllb_tarjima.py --model 600M \
        --src data/belebele_cross_uzn_Latn__rus_Cyrl.json --out data/belebele_mt_uzn2rus_nllb600m.json
    python nllb_tarjima.py --model 1.3B --field corpus --from rus_Cyrl --to uzn_Latn \
        --src data/belebele_cross_uzn_Latn__rus_Cyrl.json --out data/belebele_bitr_corpus_rus2uzn_nllb13b.json
    python nllb_tarjima.py --model 600M --text "Bank kartasi yo'qolsa nima qilish kerak?"     # tez sinov

Muhim tafsilotlar:
  * Til kodlari FLORES-200 bo'yicha (uzn_Latn, rus_Cyrl, eng_Latn, kaz_Cyrl, ...). NLLB'da o'zbek kirill yozuvi YO'Q;
    shuning uchun "uzn_Cyrl" psevdo-kodi qo'llab-quvvatlanadi: manba sifatida -> avval uz_translit.to_lat (ASCII
    apostrof, FLORES'dagidek) bilan lotinga o'giriladi; maqsad sifatida -> uzn_Latn ga tarjima, keyin to_cyr.
  * Tokenizer: AutoTokenizer.from_pretrained(model, src_lang=...) -> manba ketma-ketligi [src_lang] matn </s>
    (transformers 5.x, legacy_behaviour=False). Dekoder decoder_start_token_id=</s> dan boshlanadi va 1-qadamda
    maqsad til tokeni majburlanadi: generate(..., forced_bos_token_id=tok.convert_tokens_to_ids(tgt)).
    (Eski tok.lang_code_to_id transformers 5 da yo'q.)
  * Repoda faqat pytorch_model.bin bor; transformers .bin yuklaganda fon oqimida safetensors PR'idan yana
    o'sha hajmdagi faylni yuklab olishga urinadi -> DISABLE_SAFETENSORS_CONVERSION=1 o'rnatiladi.
  * NLLB jumla darajasida o'qitilgan: uzun matnlar jumlalarga bo'linadi (--split always, standart), har bir jumla
    alohida tarjima qilinib, asl bo'shliq/yangi qator ajratgichlari bilan qayta qo'shiladi. --max-src-tokens dan
    uzun jumla vergul/nuqtali vergul, so'ng so'zlar bo'yicha bo'linadi -> 1024 tokenlik chegarada hech narsa kesilmaydi.
  * Bir xil segmentlar bir marta tarjima qilinadi; segmentlar token uzunligi bo'yicha saralanib, partiyalanadi
    (--batch-size va --max-batch-tokens); max_new_tokens = 1.5 x eng uzun kirish + 16 (<= 1022).
  * Dekodlash deterministik: do_sample=False, num_beams=4 (standart).
  * uzn_Latn manbada apostrof variantlari (ʻ ʼ ‘ ’ `) ASCII "'" ga keltiriladi (uz_translit.normalize_apostrophes):
    NLLB tokenizeri ularni birlashtirmaydi va lex.uz uslubidagi "oʻ" bilan tarjima sezilarli farq qiladi.
  * Harfsiz segmentlar (ro'yxat raqami, "12", "—") tarjima qilinmaydi, o'zicha qoladi (NLLB ularda
    gallyutsinatsiya qiladi: "12" -> "12 . ~ ~ ~ См .", "—" -> "").
"""
import argparse
import json
import os
import re
import sys
import time

# .bin vaznlarini yuklaganda safetensors avtokonvertatsiyasi (va qo'shimcha 2.5-17 GB yuklash) bo'lmasin
os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

MODELS = {
    "600m": "facebook/nllb-200-distilled-600M",
    "1.3b": "facebook/nllb-200-distilled-1.3B",
    "3.3b": "facebook/nllb-200-3.3B",
}
# Qisqa kodlar (tarjima_qil_savollar.py dagi --from-lang uzn/rus/eng bilan moslik uchun)
SHORT_LANG = {"uzn": "uzn_Latn", "uzb": "uzn_Latn", "uz": "uzn_Latn", "rus": "rus_Cyrl", "ru": "rus_Cyrl",
              "eng": "eng_Latn", "en": "eng_Latn", "kaz": "kaz_Cyrl", "kir": "kir_Cyrl", "tgk": "tgk_Cyrl",
              "tur": "tur_Latn", "uzn_cyr": "uzn_Cyrl", "uzc": "uzn_Cyrl"}
UZ_CYRL = "uzn_Cyrl"  # NLLB'da yo'q psevdo-kod: transliteratsiya orqali

MAX_POS = 1024  # NLLB max_position_embeddings (enkoder ham, dekoder ham)


def resolve_model(name):
    return MODELS.get(name.lower(), name)


def resolve_lang(code):
    code = code.strip()
    if code.lower() in SHORT_LANG:
        return SHORT_LANG[code.lower()]
    m = re.fullmatch(r"([A-Za-z]{3})[_-]([A-Za-z]{4})", code)  # rus_cyrl / RUS-CYRL -> rus_Cyrl
    return f"{m.group(1).lower()}_{m.group(2).capitalize()}" if m else code


# ---------------------------------------------------------------------------
# Segmentatsiya: matn -> jumlalar (+ ajratgichlar), keyin qayta yig'ish
# ---------------------------------------------------------------------------
# Jumla oxiri: . ! ? … (bir nechtasi ham), ortidan yopuvchi qo'shtirnoq/qavs bo'lishi mumkin, keyin bo'shliq.
_END_RE = re.compile(r"[.!?…]+[\"»”’'\)\]]*(?=\s)")
_OPENERS = "\"«“„'‘([-–—"
# Nuqtadan keyin bo'linmaydigan qisqartmalar (kichik harfda, nuqtasiz)
_ABBR = {"mr", "mrs", "ms", "dr", "prof", "st", "vs", "etc", "jr", "sr", "no", "akad", "mln", "mlrd", "boshq",
         "г", "гг", "др", "ул", "им", "проф", "акад", "см", "стр", "рис", "тыс", "млн", "млрд", "руб", "doc"}


def split_sentences(text):
    """Matnni [(jumla, keyingi_ajratgich), ...] ga bo'ladi; "".join(j + a) == text.lstrip().

    Oddiy qoida: [.!?…] + bo'shliq + (bosh harf | raqam | ochuvchi belgi) -> chegara. Bitta harfli bosh
    harflar (A. Navoiy) va kichik qisqartmalar ro'yxati (prof., т.д., г.) chegara hisoblanmaydi. Yangi qatorlar
    har doim chegara. Juda qisqa yoki harfsiz bo'laklar (masalan ro'yxat raqami "1.") keyingisiga qo'shiladi.
    """
    raw = []
    for line_m in re.finditer(r"[^\n]+|\n+", text):
        chunk = line_m.group(0)
        start = len(chunk) - len(chunk.lstrip())  # qator boshidagi bo'shliq oldingi ajratgichga o'tadi
        if raw:
            raw[-1] = (raw[-1][0], raw[-1][1] + chunk[:start])
        if start == len(chunk):
            continue
        for m in _END_RE.finditer(chunk, start):
            end = m.end()
            rest = chunk[end:]
            nxt = rest.lstrip()[:1]
            if not nxt or not (nxt.isupper() or nxt.isdigit() or nxt in _OPENERS):
                continue
            if m.group(0).rstrip("\"»”’')]") == ".":  # bitta nuqta: ism bosh harfi / qisqartma emasmi?
                w = re.search(r"(\S+)$", chunk[start:m.start()])
                last = w.group(1).strip("\"«“„'‘([").split(".")[-1] if w else ""
                # "A. Navoiy" -> bo'linmaydi; lekin o'zbekcha "...dedi u. Keyin" -> bo'linadi (faqat bosh harf)
                if (len(last) == 1 and last.isupper()) or last.lower() in _ABBR:
                    continue
            ws = len(rest) - len(rest.lstrip())
            raw.append((chunk[start:end], rest[:ws]))
            start = end + ws
        if start < len(chunk):
            body = chunk[start:].rstrip()
            raw.append((body, chunk[start + len(body):]))
    # juda qisqa/harfsiz bo'laklarni keyingisiga qo'shish
    merged, carry = [], ""
    for seg, sep in raw:
        seg, carry = carry + seg, ""
        if (len(seg) <= 3 or not any(ch.isalpha() for ch in seg)) and "\n" not in sep:
            carry = seg + sep
            continue
        merged.append((seg, sep))
    if carry:
        body = carry.rstrip()
        # oxirgi qisqa bo'lak oldingi segmentga faqat bitta qator ichida qo'shiladi; yangi qatordan
        # keyingisi ("Salom.\nOk", "...\n12") alohida segment bo'lib qoladi (segment ichida \n bo'lmasin)
        if merged and "\n" not in merged[-1][1]:
            s, p = merged[-1]
            merged[-1] = (s + p + body, carry[len(body):])
        else:
            merged.append((body, carry[len(body):]))
    return merged


def has_letters(text):
    """Matnda kamida bitta harf bormi? Harfsiz segmentlar (raqam, tire, belgilar) tarjima qilinmaydi."""
    return any(ch.isalpha() for ch in text)


def _join_sep(sep):
    """Tarjimada ajratgich: yangi qatorlar saqlanadi, boshqa har qanday bo'shliq -> bitta probel."""
    return "\n" * sep.count("\n") if "\n" in sep else " "


def split_long(seg, n_tokens, max_tokens):
    """max_tokens dan uzun segmentni avval [;:,] bo'yicha, kerak bo'lsa so'zlar bo'yicha bo'laklarga bo'lish.

    n_tokens(s) -> s ning token soni. Bo'laklar orasida probel bilan qayta qo'shiladi.
    """
    if n_tokens(seg) <= max_tokens:
        return [seg]
    parts = re.split(r"(?<=[;:,])\s+", seg)
    if len(parts) == 1:
        parts = seg.split()
    pieces, cur = [], ""
    for p in parts:
        cand = f"{cur} {p}" if cur else p
        if cur and n_tokens(cand) > max_tokens:
            pieces.append(cur)
            cur = p
        else:
            cur = cand
    if cur:
        pieces.append(cur)
    out = []
    for p in pieces:
        if n_tokens(p) > max_tokens and p != seg:
            out.extend(split_long(p, n_tokens, max_tokens))
        elif n_tokens(p) > max_tokens:  # bitta so'zning o'zi juda uzun: belgilar bo'yicha qirqish
            step = max(1, len(p) // (n_tokens(p) // max_tokens + 1))
            # tokenlar belgilarga notekis taqsimlangan bo'lishi mumkin: hamma bo'lak sig'guncha qadamni kichraytirish
            while step > 1 and any(n_tokens(p[i:i + step]) > max_tokens for i in range(0, len(p), step)):
                step = max(1, step // 2)
            out.extend(p[i:i + step] for i in range(0, len(p), step))
        else:
            out.append(p)
    return out


# ---------------------------------------------------------------------------
# Tarjimon
# ---------------------------------------------------------------------------
class NllbTranslator:
    def __init__(self, model="600M", src_lang="uzn_Latn", tgt_lang="rus_Cyrl", device=None, bf16=False,
                 num_beams=4, batch_size=32, max_batch_tokens=4096, max_src_tokens=512, split="always",
                 verbose=True):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        for name, val in (("num_beams", num_beams), ("batch_size", batch_size),
                          ("max_batch_tokens", max_batch_tokens), ("max_src_tokens", max_src_tokens)):
            if int(val) < 1:
                raise ValueError(f"{name} >= 1 bo'lishi kerak, berildi: {val}")
        if split not in ("always", "long"):
            raise ValueError(f"split 'always' yoki 'long' bo'lishi kerak, berildi: {split!r}")
        self.torch = torch
        self.model_id = resolve_model(model)
        self.src_in, self.tgt_out = resolve_lang(src_lang), resolve_lang(tgt_lang)
        # uzn_Cyrl psevdo-kodi -> NLLB'ning uzn_Latn kodi + transliteratsiya
        self.src = "uzn_Latn" if self.src_in == UZ_CYRL else self.src_in
        self.tgt = "uzn_Latn" if self.tgt_out == UZ_CYRL else self.tgt_out
        from qurilma import pick_device, set_fp32_policy
        device = pick_device(device)  # cuda > mps > cpu (bir mashinada faqat bittasi bo'ladi)
        set_fp32_policy(device)  # CUDA da TF32 o'chiq
        self.device = device
        self.dtype = torch.bfloat16 if bf16 else torch.float32  # float16 hech qachon (MPS da NaN)
        self.num_beams = num_beams
        self.batch_size = batch_size
        self.max_batch_tokens = max_batch_tokens
        self.max_src_tokens = min(max_src_tokens, MAX_POS - 2)
        self.split = split
        self.verbose = verbose

        t0 = time.time()
        self.tok = AutoTokenizer.from_pretrained(self.model_id, src_lang=self.src)
        vocab = self.tok.get_vocab()
        for code in (self.src, self.tgt):
            if code not in vocab:
                langs = sorted(t for t in vocab if re.fullmatch(r"[a-z]{3}_[A-Z][a-z]{3}", t))
                raise SystemExit(f"NLLB'da '{code}' til kodi yo'q. Mavjud kodlar ({len(langs)} ta), masalan: "
                                 f"{', '.join(langs[:12])} ... (o'zbek kirill uchun: --from/--to {UZ_CYRL})")
        self.tgt_id = self.tok.convert_tokens_to_ids(self.tgt)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_id, dtype=self.dtype).to(device).eval()
        self.load_seconds = time.time() - t0
        if verbose:
            print(f"{self.model_id} yuklandi ({self.load_seconds:.0f}s, {device}, {str(self.dtype).split('.')[-1]}); "
                  f"{self.src_in} -> {self.tgt_out}", flush=True)

    # --- token sanash -----------------------------------------------------
    def _n_tokens_many(self, texts):
        if not texts:
            return []
        enc = self.tok(list(texts), add_special_tokens=False)["input_ids"]
        return [len(x) for x in enc]

    def _n_tokens(self, text):
        return self._n_tokens_many([text])[0]

    # --- segmentatsiya ----------------------------------------------------
    def _segment(self, text):
        """-> [(segment, ajratgich), ...]; har bir segment max_src_tokens dan oshmaydi."""
        if self.split == "always":
            sents = split_sentences(text)
        else:
            body = text.strip()
            sents = [(body, "")] if body else []
            if sents and self._n_tokens(body) > self.max_src_tokens:
                sents = split_sentences(body)
        lens = self._n_tokens_many([s for s, _ in sents])
        out = []
        for (s, sep), n in zip(sents, lens):
            if n <= self.max_src_tokens:
                out.append((s, sep))
            else:
                pieces = split_long(s, self._n_tokens, self.max_src_tokens)
                out.extend((p, " ") for p in pieces[:-1])
                out.append((pieces[-1], sep))
        return out

    # --- generatsiya ------------------------------------------------------
    def _batches(self, items):
        """items: [(segment, n_tokens)] uzunlik bo'yicha kamayish tartibida -> partiyalar (indekslar ro'yxati)."""
        batch, cur_max = [], 0
        for i, (_, n) in enumerate(items):
            n = n + 2  # [lang] ... </s>
            new_max = max(cur_max, n)
            if batch and (len(batch) >= self.batch_size or new_max * (len(batch) + 1) > self.max_batch_tokens):
                yield batch
                batch, new_max = [], n
            batch.append(i)
            cur_max = new_max
        if batch:
            yield batch

    def translate_segments(self, segments):
        """Noyob segmentlar ro'yxatini tarjima qiladi (tartib saqlanadi)."""
        torch = self.torch
        lens = self._n_tokens_many(segments)
        order = sorted(range(len(segments)), key=lambda i: -lens[i])
        items = [(segments[i], lens[i]) for i in order]
        result = [None] * len(segments)
        done, t0 = 0, time.time()
        batches = list(self._batches(items))
        for bi, b in enumerate(batches):
            texts = [items[j][0] for j in b]
            enc = self.tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=MAX_POS)
            enc = {k: v.to(self.device) for k, v in enc.items()}
            in_len = enc["input_ids"].shape[1]
            max_new = min(int(1.5 * in_len) + 16, MAX_POS - 2)
            with torch.inference_mode():
                gen = self.model.generate(**enc, forced_bos_token_id=self.tgt_id, num_beams=self.num_beams,
                                          do_sample=False, max_new_tokens=max_new, max_length=None)
            outs = self.tok.batch_decode(gen, skip_special_tokens=True)
            for j, o in zip(b, outs):
                result[order[j]] = o.strip()
            done += len(b)
            if self.verbose and (bi + 1) % 20 == 0:
                el = time.time() - t0
                print(f"  {done}/{len(segments)} segment ({el:.0f}s, {done / max(el, 1e-9):.1f} seg/s)", flush=True)
        return result

    def translate(self, texts):
        """Matnlar ro'yxatini tarjima qiladi. -> (tarjimalar, statistika dict)."""
        from uz_translit import normalize_apostrophes, to_cyr, to_lat  # faqat o'zbek manba/maqsadda kerak

        t0 = time.time()
        n_translit = n_apos = 0
        src_texts = []
        for t in texts:
            if self.src_in == UZ_CYRL:
                lt = to_lat(t, apostrophe="ascii")
                n_translit += lt != t
                t = lt
            elif self.src_in == "uzn_Latn":
                # oʻ/gʻ/tutuq variantlari (ʻ ʼ ‘ ’ `) -> ASCII "'" (FLORES uzn_Latn dagidek; kirill yo'li bilan bir xil).
                # NLLB tokenizeri ularni birlashtirmaydi: ʻ va ' turli tokenlar, tarjima ham farq qiladi.
                nt = normalize_apostrophes(t, apostrophe="ascii")
                n_apos += nt != t
                t = nt
            src_texts.append(t)
        plans = [self._segment(t) for t in src_texts]
        uniq = {}
        for segs in plans:
            for s, _ in segs:
                if has_letters(s):  # harfsiz segment ("12", "—", "1.") NLLB'da gallyutsinatsiya beradi -> o'zicha qoladi
                    uniq.setdefault(s, len(uniq))
        seg_list = list(uniq)
        seg_tr = self.translate_segments(seg_list)
        out = []
        n_pass = 0
        for segs, orig in zip(plans, texts):
            if not segs:
                out.append(orig)  # bo'sh/faqat bo'shliq matn o'zgarmaydi
                continue
            parts = []
            for k, (s, sep) in enumerate(segs):
                if s in uniq:
                    parts.append(seg_tr[uniq[s]])
                else:
                    parts.append(s)
                    n_pass += 1
                if k < len(segs) - 1:
                    parts.append(_join_sep(sep))
            tr = "".join(parts).strip()
            if self.tgt_out == UZ_CYRL:
                tr = to_cyr(tr)
            out.append(tr)
        secs = time.time() - t0
        n_segs = sum(len(s) for s in plans)
        stats = {"seconds": secs, "texts": len(texts), "segments": n_segs, "unique_segments": len(seg_list),
                 "texts_per_s": len(texts) / max(secs, 1e-9), "segments_per_s": len(seg_list) / max(secs, 1e-9),
                 "transliterated": n_translit, "apostrophes_normalized": n_apos, "passthrough_segments": n_pass}
        return out, stats


def main():
    ap = argparse.ArgumentParser(description="To'plam savollari/korpusini NLLB-200 bilan tarjima qilish")
    ap.add_argument("--model", default="600M", help="600M | 1.3B | 3.3B yoki to'liq HF id")
    ap.add_argument("--src", help="kirish to'plami (JSON)")
    ap.add_argument("--out", help="chiqish to'plami (JSON)")
    ap.add_argument("--field", choices=["queries", "corpus"], default="queries")
    ap.add_argument("--from", "--from-lang", dest="src_lang", default="uzn_Latn",
                    help="FLORES-200 kodi (uzn_Latn, rus_Cyrl, eng_Latn, ...) yoki uzn_Cyrl")
    ap.add_argument("--to", "--to-lang", dest="tgt_lang", default="rus_Cyrl")
    ap.add_argument("--batch-size", type=int, default=32, help="partiyadagi segmentlar soni (yuqori chegara)")
    ap.add_argument("--max-batch-tokens", type=int, default=4096,
                    help="partiya chegarasi: segmentlar soni x eng uzun segment tokenlari")
    ap.add_argument("--num-beams", type=int, default=4)
    ap.add_argument("--max-src-tokens", type=int, default=512,
                    help="bundan uzun jumla vergul/so'zlar bo'yicha bo'linadi (model chegarasi 1024)")
    ap.add_argument("--split", choices=["always", "long"], default="always",
                    help="always: har doim jumlalarga bo'lish (standart); long: faqat --max-src-tokens dan uzunlarini")
    ap.add_argument("--device", default=None, help="mps | cuda | cpu (standart: avtomatik)")
    ap.add_argument("--bf16", action="store_true", help="bfloat16 (standart float32; float16 ishlatilmaydi)")
    ap.add_argument("--text", nargs="+", help="to'plam o'rniga shu matnlarni tarjima qilib chiqarish (tez sinov)")
    args = ap.parse_args()
    if not args.text and not (args.src and args.out):
        ap.error("--src va --out (yoki --text) kerak")

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # uz_translit importi uchun
    tr = NllbTranslator(args.model, args.src_lang, args.tgt_lang, device=args.device, bf16=args.bf16,
                        num_beams=args.num_beams, batch_size=args.batch_size, max_batch_tokens=args.max_batch_tokens,
                        max_src_tokens=args.max_src_tokens, split=args.split)

    if args.text:
        out, st = tr.translate(args.text)
        for a, b in zip(args.text, out):
            print(f"  {a}\n    -> {b}")
        print(f"{len(out)} matn, {st['unique_segments']} segment, {st['seconds']:.2f}s "
              f"({st['segments_per_s']:.2f} jumla/s)")
        return

    with open(args.src, encoding="utf-8") as f:
        data = json.load(f)
    items = data[args.field]
    texts = [x["text"] for x in items]
    out, st = tr.translate(texts)
    for x, t in zip(items, out):
        x.setdefault("orig", x["text"])  # asl (eng birinchi) matn saqlanadi
        x["text"] = t
    what = "Savollar" if args.field == "queries" else "Korpus"
    note = f"{what} {tr.model_id} bilan {tr.src_in}->{tr.tgt_out} tarjima qilingan ({st['seconds']:.0f}s)."
    data["description"] = f"{data['description']} | {note}" if data.get("description") else note
    if "translation" in data:  # avvalgi tarjima (masalan, boshqa maydon) yo'qolmasin
        data.setdefault("translation_history", []).append(data["translation"])
    data["translation"] = {"model": tr.model_id, "from": tr.src_in, "to": tr.tgt_out, "field": args.field,
                           "seconds": st["seconds"], "load_seconds": tr.load_seconds, "num_beams": tr.num_beams,
                           "split": tr.split, "max_src_tokens": tr.max_src_tokens, "device": tr.device,
                           "dtype": str(tr.dtype).split(".")[-1], "texts": st["texts"], "segments": st["segments"],
                           "unique_segments": st["unique_segments"], "transliterated": st["transliterated"],
                           "apostrophes_normalized": st["apostrophes_normalized"],
                           "passthrough_segments": st["passthrough_segments"]}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    print(f"{tr.model_id}: {len(out)} ta ({args.field}), {st['unique_segments']} noyob segment, {st['seconds']:.0f}s "
          f"({st['segments_per_s']:.2f} segment/s, {st['seconds'] / max(len(out), 1):.2f} s/matn) -> {args.out}")
    for x in items[:3]:
        print(f"  {x['orig'][:150]}  ->  {x['text'][:150]}")


if __name__ == "__main__":
    main()
