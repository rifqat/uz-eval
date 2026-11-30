#!/usr/bin/env python3
"""
Pullik embedding va reranker API'lari uchun adapterlar (faqat urllib, SDK'siz).

Faqat foydalanuvchi muhit o'zgaruvchisida API kalitini bergan provayderlar ishlaydi:
    OPENAI_API_KEY                  -> OpenAI embeddings (text-embedding-3-large / -small)
    COHERE_API_KEY yoki CO_API_KEY  -> Cohere embed-v5.0 (pro/fast) + rerank-v5.0 (pro/fast)
    GEMINI_API_KEY yoki GOOGLE_API_KEY -> Google gemini-embedding-2 (+ gemini-embedding-001)
    VOYAGE_API_KEY                  -> Voyage voyage-4-large + rerank-3
    JINA_API_KEY                    -> Jina jina-embeddings-v5-text-small + jina-reranker-v3.5

Asosiy interfeys (compare_uz_retrieval.py dagi modellar bilan bir xil):
    emb = API_EMBEDDERS["openai_3l"]()          # tarmoqqa murojaat qilmaydi
    emb.available()                              # faqat muhit o'zgaruvchisini tekshiradi
    Q = emb.encode(["savol ..."], "query")       # numpy float32, L2-normallangan
    D = emb.encode(["matn ..."], "document")
    rr = API_RERANKERS["cohere_rerank"]()
    rr.score("savol", ["hujjat1", "hujjat2"])    # list[float], kattaroq = mosroq

Kesh: har bir vektor .api_cache/emb/<provayder_model>/<sha1[:2]>/<sha1>.npy da saqlanadi
(sha1 = model(+variant) + tur(query/document) + matn). Reranker natijasi esa butun nomzodlar
to'plami bo'yicha (.api_cache/rerank/...json). Shuning uchun qayta ishga tushirish bepul va
keshdagi matnlar uchun API kaliti ham kerak emas. Haqiqiy chaqiriqlar sarfi (tokenlar, taxminiy
narx) .api_cache/usage.jsonl ga yoziladi (maqoladagi xarajat jadvali uchun).

    python api_modellar.py                               # qaysi kalitlar borligini ko'rsatadi (tarmoqsiz)
    python api_modellar.py --estimate data/belebele_uzn.json   # taxminiy token va narx (tarmoqsiz)

Rasmiy hujjatlar 2026-11-06 da tekshirildi (manbalar har bir klass ustida).
"""
import argparse
import hashlib
import http.client
import json
import math
import os
import re
import sys
import tempfile
import time
import urllib.error
import urllib.request
from functools import partial
from pathlib import Path

import numpy as np
from contextlib import suppress as _suppress

CACHE_DIR = Path(__file__).resolve().parent / ".api_cache"
DOTENV_PATH = Path(__file__).resolve().parent / ".env"  # KALIT=qiymat qatorlari; hech qayerga yuklanmaydi
CHECKED = "2026-11-06"  # hujjatlar va narxlar tekshirilgan sana


def _dotenv_value(name):
    """.env faylidan bitta qiymatni o'qiydi (os.environ ni o'zgartirmaydi, hech narsa chop etmaydi).
    Shell `source` va python-dotenv kabi: fayl boshidagi UTF-8 BOM e'tiborsiz qoldiriladi, qo'shtirnoqsiz
    qiymatdagi " # izoh" olib tashlanadi, qo'shtirnoqli qiymat yopuvchi qo'shtirnoqqacha olinadi va kalit
    bir necha marta uchrasa OXIRGISI olinadi."""
    try:
        text = Path(DOTENV_PATH).read_text(encoding="utf-8-sig")
    except OSError:
        return None
    found = None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("export "):
            line = line[7:].strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k.strip() != name:
            continue
        raw = v
        v = v.strip()
        if v[:1] in ("'", '"') and v[0] in v[1:]:
            v = v[1:v.index(v[0], 1)]  # qo'shtirnoqli: yopuvchi qo'shtirnoqqacha (keyingi izoh tashlanadi)
        else:
            # " # izoh" (yoki "KEY= # izoh") tashlanadi; bo'shliqsiz "#" esa qiymat qismi ("KEY=#abc" -> "#abc",
            # bash `source` va python-dotenv kabi) - shuning uchun izoh strip'dan OLDIN, xom matnda qidiriladi
            v = re.split(r"\s+#", raw, maxsplit=1)[0].strip().strip('"').strip("'").strip()
        found = v or None  # oxirgi moslik yutadi
    return found

# Qayta urinish kerak bo'lgan HTTP holatlari: tezlik cheklovi (429), server xatolari (5xx) va
# 529 "Provider Overloaded" (OpenRouter embeddings qo'llanmasidagi keng tarqalgan xato)
RETRY_STATUSES = {408, 429, 500, 502, 503, 504, 529}


class ApiXato(RuntimeError):
    """API chaqirig'i muvaffaqiyatsiz bo'ldi (kalit yo'q, 4xx xato yoki qayta urinishlar tugadi)."""


# ---------------------------------------------------------------------------
# Yordamchi funksiyalar
# ---------------------------------------------------------------------------
def taxminiy_tokenlar(texts):
    """Juda taxminiy token soni: ~3 belgi = 1 token (o'zbekcha lotin/kirill uchun +-40%).
    Faqat narxni oldindan baholash uchun (bo'laklash _tokenlar_yuqori() bilan); haqiqiy son usage.jsonl da."""
    if isinstance(texts, str):
        texts = [texts]
    return sum(max(1, math.ceil(len(t) / 3)) for t in texts)


def _tokenlar_yuqori(t):
    """So'rovlarni bo'laklash uchun EHTIYOTKOR (yuqori) token bahosi: ASCII belgilar ~3 tadan 1 token,
    ASCII bo'lmagan har bir belgi (kirill, o', g' dagi U+02BB va h.k.) 1 token. OpenAI cl100k kabi
    tokenizatorlarda o'zbek kirill matni ~1.5-2 belgi/token bo'ladi; taxminiy_tokenlar() (3 belgi/token)
    bilan bo'laklansa, so'rov chegarasidan (OpenAI 300K, Voyage 120K) oshib HTTP 400 olinishi mumkin edi."""
    non_ascii = sum(1 for ch in t if ord(ch) > 127)
    return max(1, math.ceil((len(t) - non_ascii) / 3) + non_ascii)


def _check_texts(texts, nom="texts"):
    """Bitta satr berilsa, uni belgilarga bo'lib yubormaslik uchun xato beradi; elementlar str bo'lishi shart."""
    if isinstance(texts, (str, bytes)):
        raise TypeError(f"{nom} satrlar ro'yxati bo'lishi kerak, bitta satr berildi (masalan [{nom[:-1]}] qiling)")
    texts = list(texts)
    for t in texts:
        if not isinstance(t, str):
            raise TypeError(f"{nom} elementlari str bo'lishi kerak, berildi: {type(t).__name__}")
    return texts


def _norm_kind(kind):
    k = str(kind or "document").lower()
    if k in ("query", "q", "queries", "savol"):
        return "query"
    if k in ("document", "doc", "d", "passage", "corpus", "hujjat"):
        return "document"
    raise ValueError(f"kind 'query' yoki 'document' bo'lishi kerak, berildi: {kind!r}")


def _l2norm(mat):
    mat = np.asarray(mat, dtype=np.float32)
    if mat.ndim == 1:
        mat = mat[None, :]
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (mat / norms).astype(np.float32)


def _sha1(*parts):
    return hashlib.sha1("\x1f".join(parts).encode("utf-8")).hexdigest()


def _sha1_json(obj):
    """Ajratuvchi belgilar matn ichida uchrasa ham bir ma'noli kalit (reranker keshi uchun)."""
    return hashlib.sha1(json.dumps(obj, ensure_ascii=False).encode("utf-8")).hexdigest()


def _slug(s):
    return re.sub(r"[^A-Za-z0-9._@=-]+", "_", s)[:120]


def _batches(items, max_items, max_tokens=None):
    """Ro'yxatni bo'laklarga ajratadi: har birida <= max_items element va (taxminan) <= max_tokens token."""
    batch, tok = [], 0
    for t in items:
        n = _tokenlar_yuqori(t)
        if batch and (len(batch) >= max_items or (max_tokens and tok + n > max_tokens)):
            yield batch
            batch, tok = [], 0
        batch.append(t)
        tok += n
    if batch:
        yield batch


def _retry_delay(err, body, attempt, base, cap):
    """Kutish vaqti: Retry-After sarlavhasi yoki Google 'retryDelay' bo'lsa o'shani, aks holda
    eksponensial (base * 2^attempt, cap bilan cheklangan)."""
    try:
        ra = err.headers.get("Retry-After") if getattr(err, "headers", None) is not None else None
        if ra:
            return min(cap, max(0.0, float(ra)))
    except (TypeError, ValueError):
        pass
    m = re.search(r'"retryDelay"\s*:\s*"([0-9.]+)s"', body or "")
    if m:
        return min(cap, float(m.group(1)))
    return min(cap, base * (2 ** attempt))


def http_post_json(url, payload, headers, timeout=120, max_retries=8, base_delay=2.0, max_delay=60.0):
    """JSON POST so'rovi. 429/5xx/529 va tarmoq uzilishlarida eksponensial kutish (yoki Retry-After) bilan
    qayta urinadi. OpenRouter 402 + limit_source "openrouter_in_flight_budget" (vaqtinchalik: bajarilayotgan
    so'rovlar narxi hisob-kitob qilinguncha) ham qayta urinadi; oddiy 402 (kredit tugagan,
    weight_exceeds_budget) va boshqa 4xx darhol ApiXato beradi. Kalit hech qachon xato matniga yozilmaydi."""
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    hdrs = {"Content-Type": "application/json", "Accept": "application/json", **headers}
    # Xato matnida (ba'zi API'lar kalitni qaytaradi) kalit qiymatlari yashiriladi
    secrets = [w for v in headers.values() for w in str(v).split() if len(w) >= 8]

    def _redact(txt):
        for w in secrets:
            txt = txt.replace(w, "***")
        return txt

    for attempt in range(max_retries + 1):
        req = urllib.request.Request(url, data=body, headers=hdrs, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
            try:
                return json.loads(raw.decode("utf-8"))
            except ValueError as e:
                raise ApiXato(f"{url}: javob JSON emas: {raw[:200]!r}") from e
        except urllib.error.HTTPError as e:
            try:
                detail = _redact(e.read().decode("utf-8", "replace"))
            except Exception:
                detail = ""
            finally:
                e.close()  # soketni ochiq qoldirmaslik (qayta urinishlarda ResourceWarning)
            # OpenAI: 429 + insufficient_quota = balans tugagan, kutish foyda bermaydi
            quota_tugagan = e.code == 429 and "insufficient_quota" in detail
            # OpenRouter: 402 + in-flight budjet - vaqtinchalik, Retry-After bilan keladi ("wait for it and
            # retry", https://openrouter.ai/docs/api-reference/limits). Oddiy 402 esa darhol xato.
            in_flight = e.code == 402 and "openrouter_in_flight_budget" in detail
            if (e.code in RETRY_STATUSES or in_flight) and attempt < max_retries and not quota_tugagan:
                delay = _retry_delay(e, detail, attempt, base_delay, max_delay)
                print(f"  [api] HTTP {e.code}, {delay:.0f}s dan keyin qayta urinish "
                      f"({attempt + 1}/{max_retries})", file=sys.stderr)
                time.sleep(delay)
                continue
            raise ApiXato(f"HTTP {e.code} {url}: {detail[:500]}") from None
        except (OSError, http.client.HTTPException) as e:
            # URLError, TimeoutError, ConnectionError, ssl.SSLError (OSError avlodlari) va javobni
            # o'qish paytidagi http.client.IncompleteRead / RemoteDisconnected
            if attempt < max_retries:
                delay = min(max_delay, base_delay * (2 ** attempt))
                print(f"  [api] tarmoq xatosi ({type(e).__name__}: {_redact(str(e))}), {delay:.0f}s dan keyin qayta "
                      f"urinish ({attempt + 1}/{max_retries})", file=sys.stderr)
                time.sleep(delay)
                continue
            raise ApiXato(f"{url}: tarmoq xatosi: {_redact(str(e))}") from None
    raise ApiXato(f"{url}: qayta urinishlar tugadi")  # bu yerga yetib kelmaydi


class _DiskCache:
    """Oddiy disk keshi: vektorlar .npy, reranker natijalari .json; fayl atomik yoziladi."""

    def __init__(self, root, section, tag):
        self.dir = Path(root) / section / _slug(tag)

    def _path(self, h, ext):
        return self.dir / h[:2] / f"{h}{ext}"

    def get_vec(self, h):
        p = self._path(h, ".npy")
        if not p.exists():
            return None
        try:
            return np.load(p).astype(np.float32)
        except Exception:
            return None  # buzilgan fayl -> qayta hisoblanadi

    @staticmethod
    def _atomic_write(p, write):
        """Noyob vaqtinchalik fayl + os.replace: parallel jarayonlar bir xil kalitni yozsa ham
        (umumiy '.tmp' nomi bilan bo'lganidek) fayl buzilmaydi va FileNotFoundError chiqmaydi."""
        p.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=p.name + ".", suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as f:
                write(f)
            os.replace(tmp, p)
        except BaseException:
            with _suppress(OSError):
                os.unlink(tmp)
            raise

    def put_vec(self, h, vec):
        arr = np.asarray(vec, dtype=np.float32)
        self._atomic_write(self._path(h, ".npy"), lambda f: np.save(f, arr))

    def get_json(self, h):
        p = self._path(h, ".json")
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None

    def put_json(self, h, obj):
        data = json.dumps(obj).encode("utf-8")
        self._atomic_write(self._path(h, ".json"), lambda f: f.write(data))


class _ApiBase:
    provider = "?"
    env_keys = ()
    default_model = ""
    prices = {}  # model -> USD / 1M token (rasmiy narx sahifasidan)

    def __init__(self, model=None, cache_dir=None, timeout=120, max_retries=8):
        self.model = model or self.default_model
        self.cache_root = Path(cache_dir) if cache_dir else CACHE_DIR
        self.timeout = timeout
        self.max_retries = max_retries
        self.usage_tokens = 0  # shu obyekt orqali haqiqiy API'da sarflangan tokenlar
        self.n_api_calls = 0

    # --- kalit ---
    @classmethod
    def api_key(cls):
        """Avval muhit o'zgaruvchisi, keyin loyiha papkasidagi .env fayli (os.environ o'zgartirilmaydi)."""
        for k in cls.env_keys:
            v = os.environ.get(k, "").strip() or (_dotenv_value(k) or "")
            if v:
                return v
        return None

    @classmethod
    def available(cls):
        """Faqat muhit o'zgaruvchisini tekshiradi, tarmoqqa chiqmaydi."""
        return cls.api_key() is not None

    def _require_key(self):
        key = self.api_key()
        if not key:
            raise ApiXato(f"{self.provider}: API kaliti topilmadi ({' yoki '.join(self.env_keys)} o'rnating)")
        return key

    # --- narx ---
    def price_per_million(self):
        return self.prices.get(self.model)

    def estimate_cost(self, n_tokens):
        """Hujjatdagi narx bo'yicha taxminiy xarajat (USD). Narx noma'lum bo'lsa None.
        Bepul limitlar (Voyage 200M token, Gemini free tier) hisobga olinmaydi."""
        p = self.price_per_million()
        return None if p is None else n_tokens / 1e6 * p

    # --- so'rov ---
    def _post(self, url, payload, headers):
        resp = http_post_json(url, payload, headers, timeout=self.timeout, max_retries=self.max_retries)
        self.n_api_calls += 1
        return resp

    def _log_usage(self, op, n_items, tokens, usd=None, tokens_source=None, resp_id=None):
        """usd berilsa (masalan OpenRouter javobidagi usage.cost - haqiqiy hisob), o'sha yoziladi;
        aks holda hujjatdagi narx bo'yicha taxmin; narx ham noma'lum bo'lsa usd=None, usd_source="noma'lum"
        (taxmin deb belgilanmaydi). tokens_source: "api" (javobdagi son), "taxmin" (~3 belgi/token bahosi)
        yoki "noma'lum"; berilmasa _rerank/_embed_batch qoldirgan self._last_tokens_src olinadi.
        resp_id: javob id'si (bo'lsa) - keyinroq haqiqiy narxni GET /generation?id=... bilan tiklash uchun."""
        tokens = int(tokens or 0)
        if tokens_source is None:
            tokens_source = getattr(self, "_last_tokens_src", None) or ("api" if tokens else "noma'lum")
        self._last_tokens_src = None
        self.usage_tokens += tokens
        cost = float(usd) if usd is not None else self.estimate_cost(tokens)
        self.usage_usd = getattr(self, "usage_usd", 0.0) + (cost or 0.0)
        rec = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "provider": self.provider, "model": self.model,
               "op": op, "n": n_items, "tokens": tokens, "tokens_source": tokens_source, "usd": cost,
               "usd_source": "api" if usd is not None else ("taxmin" if cost is not None else "noma'lum")}
        if resp_id:
            rec["id"] = resp_id
        try:
            self.cache_root.mkdir(parents=True, exist_ok=True)
            with open(self.cache_root / "usage.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Embedding adapterlari
# ---------------------------------------------------------------------------
class ApiEmbedder(_ApiBase):
    max_batch = 96           # bitta so'rovdagi matnlar soni (provayder chegarasi)
    max_batch_tokens = None  # bitta so'rovdagi taxminiy tokenlar (chegaraning ~60%)
    kind_sensitive = True    # query/document uchun alohida vektor (False -> kesh umumiy)

    def __init__(self, model=None, dim=None, **kw):
        super().__init__(model, **kw)
        self.dim = dim
        self.cache = _DiskCache(self.cache_root, "emb", self.cache_tag())

    def cache_tag(self):
        return f"{self.provider}-{self.model}" + (f"@{self.dim}" if self.dim else "")

    def _cache_key(self, kind, text):
        return _sha1(self.cache_tag(), kind if self.kind_sensitive else "any", text)

    def encode(self, texts, kind="document"):
        """texts -> (n, dim) numpy float32, L2-normallangan. kind: 'query' yoki 'document'.
        Keshda bor matnlar uchun API chaqirilmaydi; takroriy matnlar bir marta yuboriladi."""
        kind = _norm_kind(kind)
        texts = _check_texts(texts)
        if not texts:
            return np.zeros((0, self.dim or 0), dtype=np.float32)
        keys = [self._cache_key(kind, t) for t in texts]
        found = {}
        for h in dict.fromkeys(keys):
            v = self.cache.get_vec(h)
            if v is not None:
                found[h] = v
        missing = list(dict.fromkeys(t for t, h in zip(texts, keys) if h not in found))
        if missing:
            self._require_key()
            for batch in _batches(missing, self.max_batch, self.max_batch_tokens):
                try:
                    vecs, tokens = self._embed_batch(batch, kind)
                    if len(vecs) != len(batch):
                        raise ApiXato(f"{self.provider}: {len(batch)} ta matnga {len(vecs)} ta vektor qaytdi")
                    vecs = _l2norm(vecs)
                except (KeyError, TypeError, IndexError, ValueError) as e:
                    # kutilmagan javob shakli (masalan 200 bilan kelgan xato JSON) -> tushunarli xato
                    raise ApiXato(f"{self.provider}: javobni o'qib bo'lmadi ({type(e).__name__}: {e})") from e
                if vecs.ndim != 2 or not np.isfinite(vecs).all():
                    # NaN/inf vektor keshga yozilsa, keyingi barcha ishga tushirishlar buzilardi
                    raise ApiXato(f"{self.provider}: API cheklanmagan (NaN/inf) yoki noto'g'ri shakldagi vektor qaytardi")
                for t, v in zip(batch, vecs):
                    h = self._cache_key(kind, t)
                    self.cache.put_vec(h, v)
                    found[h] = v
                self._log_usage(f"embed:{kind}", len(batch), tokens)
        return _l2norm(np.stack([found[h] for h in keys]))

    def _embed_batch(self, batch, kind):
        """-> (vektorlar ro'yxati, ishlatilgan tokenlar). Har bir provayder o'zi amalga oshiradi."""
        raise NotImplementedError

    @staticmethod
    def _safe(t):
        return t if t.strip() else " "  # ba'zi API'lar bo'sh satrni qabul qilmaydi


class OpenAIEmbedder(ApiEmbedder):
    """OpenAI embeddings. Query/document farqi yo'q (input_type parametri mavjud emas).
    Manbalar (tekshirildi 2026-11-06):
      https://developers.openai.com/api/reference/resources/embeddings/methods/create
        POST https://api.openai.com/v1/embeddings {model, input:[...], encoding_format, dimensions?}
        -> {data:[{embedding, index}], usage:{prompt_tokens, total_tokens}}
        Cheklovlar: <= 2048 ta input, har biri <= 8192 token, jami <= 300 000 token / so'rov.
      https://developers.openai.com/api/docs/pricing  (embeddinglar: 3-small $0.02, 3-large $0.13,
        ada-002 $0.10 / 1M token; Batch API ~50% arzon, bu yerda ishlatilmaydi)
    """
    provider = "openai"
    env_keys = ("OPENAI_API_KEY",)
    default_model = "text-embedding-3-large"
    url = "https://api.openai.com/v1/embeddings"
    max_batch = 512
    max_batch_tokens = 180_000
    kind_sensitive = False
    prices = {"text-embedding-3-large": 0.13, "text-embedding-3-small": 0.02, "text-embedding-ada-002": 0.10}

    def build_payload(self, batch, kind):
        p = {"model": self.model, "input": [self._safe(t) for t in batch], "encoding_format": "float"}
        if self.dim:
            p["dimensions"] = self.dim
        return p

    def _embed_batch(self, batch, kind):
        resp = self._post(self.url, self.build_payload(batch, kind),
                          {"Authorization": f"Bearer {self._require_key()}"})
        data = sorted(resp["data"], key=lambda x: x["index"])
        return [d["embedding"] for d in data], (resp.get("usage") or {}).get("total_tokens", 0)


class CohereEmbedder(ApiEmbedder):
    """Cohere Embed (v2 API). Eng yangi: embed-v5.0-pro / embed-v5.0-fast (umumiy fazo, 100+ til,
    o'zbekcha 'uz' ro'yxatda), standart o'lcham 2048.
    Manbalar (tekshirildi 2026-11-06):
      https://docs.cohere.com/reference/embed
        POST https://api.cohere.com/v2/embed {model, input_type, texts:[...] (<= 96), embedding_types,
        output_dimension?, truncate} -> {embeddings:{float:[[...]]}, meta:{billed_units:{input_tokens}}}
        input_type: search_query (savol) / search_document (hujjat)
      https://docs.cohere.com/docs/cohere-embed  (modellar ro'yxati)
      https://cohere.com/pricing  (Embed 5 Pro $0.12, Embed 5 Fast $0.08 / 1M token)
    """
    provider = "cohere"
    env_keys = ("COHERE_API_KEY", "CO_API_KEY")
    default_model = "embed-v5.0-pro"
    url = "https://api.cohere.com/v2/embed"
    max_batch = 96
    prices = {"embed-v5.0-pro": 0.12, "embed-v5.0-fast": 0.08}

    def build_payload(self, batch, kind):
        p = {"model": self.model, "texts": [self._safe(t) for t in batch],
             "input_type": "search_query" if kind == "query" else "search_document",
             "embedding_types": ["float"], "truncate": "END"}
        if self.dim:
            p["output_dimension"] = self.dim
        return p

    def _embed_batch(self, batch, kind):
        resp = self._post(self.url, self.build_payload(batch, kind),
                          {"Authorization": f"Bearer {self._require_key()}"})
        emb = resp["embeddings"]
        vecs = emb["float"] if isinstance(emb, dict) else emb  # v1 formatida ro'yxat bo'ladi
        bu = (resp.get("meta") or {}).get("billed_units") or {}
        return vecs, bu.get("input_tokens", 0)


class GeminiEmbedder(ApiEmbedder):
    """Google Gemini embeddings (batchEmbedContents).
    MUHIM: eng yangi gemini-embedding-2 (barqaror, 2026-04) task_type parametrini QO'LLAMAYDI;
    rasmiy hujjat vazifani matn prefiksi bilan berishni talab qiladi:
        savol:  "task: question answering | query: {matn}"   (yoki "task: search result | query: ...")
        hujjat: "title: none | text: {matn}"
    (EmbeddingGemma'dagi QuestionAnswering/Document promptlari bilan bir xil format.)
    gemini-embedding-001 uchun esa taskType = RETRIEVAL_QUERY / RETRIEVAL_DOCUMENT yuboriladi.
    gemini-embedding-2 da bitta Content ichidagi bir nechta part BITTA vektorga birlashadi, shuning
    uchun har bir matn alohida so'rov (requests[i]) sifatida yuboriladi.
    Manbalar (tekshirildi 2026-11-06):
      https://ai.google.dev/gemini-api/docs/embeddings  (task prefikslari, taskType faqat 001 uchun,
        3072 o'lcham standart va normallangan, kirish chegarasi 8192 token (001: 2048))
      https://ai.google.dev/api/embeddings/batch-embed-contents
        POST .../v1beta/models/{model}:batchEmbedContents {requests:[{model:"models/..", content:{parts:[{text}]},
        taskType?, outputDimensionality?}]} -> {embeddings:[{values:[...]}], usageMetadata:{promptTokenCount}}
        (Eslatma: API reference bu maydonlarni embedContentConfig ichida ham ko'rsatadi; qo'llanmadagi REST
        misollari esa yuqori darajadagi taskType/output_dimensionality ni ishlatadi - shu yerda ham shunday.)
        Bitta batchEmbedContents so'rovida <= 100 ta request (API xato xabaridagi chegara; hujjatda aniq yo'q).
      https://ai.google.dev/gemini-api/docs/pricing  (gemini-embedding-2: $0.20 / 1M matn token,
        gemini-embedding-001: $0.15; ikkalasida bepul daraja bor, lekin u ma'lumotlardan foydalanadi)
    Kalit URL'ga emas, x-goog-api-key sarlavhasiga qo'yiladi.
    """
    provider = "gemini"
    env_keys = ("GEMINI_API_KEY", "GOOGLE_API_KEY")
    default_model = "gemini-embedding-2"
    base_url = "https://generativelanguage.googleapis.com/v1beta"
    max_batch = 100
    max_batch_tokens = 200_000
    prices = {"gemini-embedding-2": 0.20, "gemini-embedding-001": 0.15}

    def __init__(self, model=None, dim=None, query_task="question answering", **kw):
        self.query_task = query_task
        super().__init__(model, dim, **kw)

    @property
    def use_prompt(self):
        """gemini-embedding-2 va undan keyingilari: prefiks; 001 va eskilar: taskType."""
        return not self.model.startswith(("gemini-embedding-001", "text-embedding-", "embedding-"))

    def cache_tag(self):
        tag = super().cache_tag()
        return f"{tag}|qt={self.query_task}" if self.use_prompt else tag

    def format_text(self, text, kind):
        if not self.use_prompt:
            return self._safe(text)
        if kind == "query":
            return f"task: {self.query_task} | query: {text}"
        return f"title: none | text: {text}"

    # taskType/outputDimensionality joyi: "top" - qo'llanmadagi REST misolidagidek request ning yuqori
    # darajasida; "config" - API reference'dagi EmbedContentRequest.embedContentConfig ichida
    # (2026-11-06 dagi reference faqat model, content, embedContentConfig maydonlarini ko'rsatadi).
    # "top" HTTP 400 "Unknown name"/"Cannot find field" bilan rad etilsa, avtomatik "config" ga o'tiladi.
    config_style = "top"

    def build_payload(self, batch, kind):
        reqs = []
        for t in batch:
            r = {"model": f"models/{self.model}", "content": {"parts": [{"text": self.format_text(t, kind)}]}}
            cfg = {}
            if not self.use_prompt:
                cfg["taskType"] = "RETRIEVAL_QUERY" if kind == "query" else "RETRIEVAL_DOCUMENT"
            if self.dim:
                cfg["outputDimensionality"] = self.dim
            if cfg:
                if self.config_style == "config":
                    r["embedContentConfig"] = cfg
                else:
                    r.update(cfg)
            reqs.append(r)
        return {"requests": reqs}

    def endpoint(self):
        return f"{self.base_url}/models/{self.model}:batchEmbedContents"

    def _embed_batch(self, batch, kind):
        payload = self.build_payload(batch, kind)
        try:
            resp = self._post(self.endpoint(), payload, {"x-goog-api-key": self._require_key()})
        except ApiXato as e:
            msg = str(e)
            has_cfg = any(k in payload["requests"][0] for k in ("taskType", "outputDimensionality"))
            if (self.config_style == "top" and has_cfg and "HTTP 400" in msg
                    and ("Unknown name" in msg or "Cannot find field" in msg)):
                print(f"  [api] gemini: yuqori darajadagi taskType/outputDimensionality rad etildi, "
                      f"embedContentConfig ga o'tiladi", file=sys.stderr)
                self.config_style = "config"
                resp = self._post(self.endpoint(), self.build_payload(batch, kind),
                                  {"x-goog-api-key": self._require_key()})
            else:
                raise
        vecs = [e["values"] for e in resp["embeddings"]]
        tokens = (resp.get("usageMetadata") or {}).get("promptTokenCount")
        self._last_tokens_src = "api" if tokens else "taxmin"
        return vecs, tokens or taxminiy_tokenlar(batch)


class VoyageEmbedder(ApiEmbedder):
    """Voyage AI embeddings. Eng yangi: voyage-4-large (4-seriya umumiy fazoda, ko'p tilli).
    Manbalar (tekshirildi 2026-11-06):
      https://docs.voyageai.com/reference/embeddings-api
        POST https://api.voyageai.com/v1/embeddings {input:[...], model, input_type: query|document,
        truncation, output_dimension?} -> {data:[{embedding, index}], usage:{total_tokens}}
        Cheklovlar: <= 1000 matn; jami token <= 120K (voyage-4-large), 320K (voyage-4), 1M (voyage-4-lite).
      https://docs.voyageai.com/docs/embeddings  (modellar; o'lcham 1024 standart, 256/512/2048)
      https://docs.voyageai.com/docs/pricing  (voyage-4-large $0.12, voyage-4 $0.06, voyage-4-lite $0.02
        / 1M token; har bir akkauntga birinchi 200M token bepul)
    """
    provider = "voyage"
    env_keys = ("VOYAGE_API_KEY",)
    default_model = "voyage-4-large"
    url = "https://api.voyageai.com/v1/embeddings"
    max_batch = 128
    TOKEN_LIMITS = {"voyage-4-large": 120_000, "voyage-4": 320_000, "voyage-4-lite": 1_000_000,
                    "voyage-3-large": 120_000, "voyage-3.5": 320_000, "voyage-3.5-lite": 1_000_000}
    prices = {"voyage-4-large": 0.12, "voyage-4": 0.06, "voyage-4-lite": 0.02,
              "voyage-3-large": 0.18, "voyage-3.5": 0.06, "voyage-3.5-lite": 0.02}

    def __init__(self, model=None, dim=None, **kw):
        super().__init__(model, dim, **kw)
        self.max_batch_tokens = int(0.6 * self.TOKEN_LIMITS.get(self.model, 120_000))

    def build_payload(self, batch, kind):
        p = {"input": [self._safe(t) for t in batch], "model": self.model,
             "input_type": "query" if kind == "query" else "document", "truncation": True}
        if self.dim:
            p["output_dimension"] = self.dim
        return p

    def _embed_batch(self, batch, kind):
        resp = self._post(self.url, self.build_payload(batch, kind),
                          {"Authorization": f"Bearer {self._require_key()}"})
        data = sorted(resp["data"], key=lambda x: x["index"])
        return [d["embedding"] for d in data], (resp.get("usage") or {}).get("total_tokens", 0)


class JinaEmbedder(ApiEmbedder):
    """Jina AI embeddings. Eng yangi matn modeli: jina-embeddings-v5-text-small (677M, 1024 o'lcham, 32K).
    Manbalar (tekshirildi 2026-11-06):
      https://docs.jina.ai/api.md  (POST https://api.jina.ai/v1/embeddings, EmbeddingsV5Request:
        {model, input:[...], task: retrieval.query|retrieval.passage, normalized, embedding_type,
        truncate, dimensions?} -> {data:[{index, embedding}], usage:{total_tokens, prompt_tokens}})
      https://docs.jina.ai  (meta-prompt: "latest embedding models are jina-embeddings-v5-text-nano/-small")
      https://api.jina.ai/v1/models  (ochiq katalog narxlari: v5-text-small $0.05, v5-text-nano $0.02 / 1M)
      Bitta so'rovdagi input soni hujjatda ko'rsatilmagan -> 128 ta va ~100K token bilan cheklaymiz.
    """
    provider = "jina"
    env_keys = ("JINA_API_KEY",)
    default_model = "jina-embeddings-v5-text-small"
    url = "https://api.jina.ai/v1/embeddings"
    max_batch = 128
    max_batch_tokens = 100_000
    prices = {"jina-embeddings-v5-text-small": 0.05, "jina-embeddings-v5-text-nano": 0.02,
              "jina-embeddings-v4": 0.05, "jina-embeddings-v3": 0.05}

    def build_payload(self, batch, kind):
        p = {"model": self.model, "input": [self._safe(t) for t in batch],
             "task": "retrieval.query" if kind == "query" else "retrieval.passage",
             "normalized": True, "embedding_type": "float", "truncate": True}
        if self.dim:
            p["dimensions"] = self.dim
        return p

    def _embed_batch(self, batch, kind):
        resp = self._post(self.url, self.build_payload(batch, kind),
                          {"Authorization": f"Bearer {self._require_key()}"})
        data = sorted(resp["data"], key=lambda x: x["index"])
        return [d["embedding"] for d in data], (resp.get("usage") or {}).get("total_tokens", 0)


# ---------------------------------------------------------------------------
# Reranker adapterlari: score(query, docs) -> list[float] (kattaroq = mosroq)
# ---------------------------------------------------------------------------
class ApiReranker(_ApiBase):
    max_docs = 1000  # bitta so'rovdagi hujjatlar soni

    def __init__(self, model=None, **kw):
        super().__init__(model, **kw)
        self.cache = _DiskCache(self.cache_root, "rerank", f"{self.provider}-{self.model}")

    @staticmethod
    def rerank_tokens(query, docs):
        """Taxminiy hisoblanadigan tokenlar: query_tokens * n_docs + sum(doc_tokens) (Voyage formulasi;
        Cohere/Jina uchun ham yuqori chegara sifatida ishlatiladi)."""
        return taxminiy_tokenlar(query) * len(docs) + taxminiy_tokenlar(list(docs))

    def score(self, query, docs):
        if not isinstance(query, str):
            raise TypeError(f"query str bo'lishi kerak, berildi: {type(query).__name__}")
        docs = _check_texts(docs, "docs")
        if not docs:
            return []
        # Kesh kaliti butun nomzodlar to'plami bo'yicha: listwise rerankerlarda (Jina v3/v3.5)
        # ball boshqa nomzodlarga ham bog'liq, shuning uchun hujjat bo'yicha keshlash noto'g'ri bo'lardi.
        h = _sha1_json([self.provider, self.model, query, docs])
        cached = self.cache.get_json(h)
        if isinstance(cached, list) and len(cached) == len(docs):
            return [float(x) for x in cached]
        self._require_key()
        scores = [None] * len(docs)
        if len(docs) > self.max_docs:
            print(f"  [api] {self.provider}: {len(docs)} hujjat {self.max_docs} talik bo'laklarga bo'linadi "
                  f"(bo'laklar orasidagi ballar to'liq solishtirilmasligi mumkin)", file=sys.stderr)
        for start in range(0, len(docs), self.max_docs):
            chunk = docs[start:start + self.max_docs]
            try:
                results, tokens = self._rerank(query, [ApiEmbedder._safe(d) for d in chunk])
                parsed = [(int(idx), float(s)) for idx, s in results]
            except (KeyError, TypeError, IndexError, ValueError) as e:
                raise ApiXato(f"{self.provider}: rerank javobini o'qib bo'lmadi ({type(e).__name__}: {e})") from e
            for idx, s in parsed:
                if not 0 <= idx < len(chunk):
                    raise ApiXato(f"{self.provider}: noto'g'ri index {idx} ({len(chunk)} ta hujjat)")
                if not math.isfinite(s):
                    raise ApiXato(f"{self.provider}: cheklanmagan ball {s} (index {idx})")
                scores[start + idx] = s
            self._log_usage("rerank", len(chunk), tokens)
        if any(s is None for s in scores):
            raise ApiXato(f"{self.provider}: ba'zi hujjatlar uchun ball qaytmadi")
        self.cache.put_json(h, scores)
        return scores

    def _rerank(self, query, docs):
        """-> ([(index, relevance_score), ...], tokens)."""
        raise NotImplementedError


class CohereReranker(ApiReranker):
    """Cohere Rerank (v2 API). Eng yangi: rerank-v5.0-pro / rerank-v5.0-fast (32K kontekst,
    0..1 oralig'ida kalibrlangan ball, 100+ til). Rerank 5 token bo'yicha hisoblanadi.
    Manbalar (tekshirildi 2026-11-06):
      https://docs.cohere.com/reference/rerank
        POST https://api.cohere.com/v2/rerank {model, query, documents:[str], top_n?, max_tokens_per_doc?}
        -> {results:[{index, relevance_score}], meta:{billed_units:{input_tokens | search_units}}}
        Bitta so'rovda 1000 tadan ko'p hujjat yubormaslik tavsiya etiladi.
      https://docs.cohere.com/docs/rerank  (modellar ro'yxati)
      https://cohere.com/pricing  (Rerank 5 Pro $0.05, Rerank 5 Fast $0.02 / 1M token)
    """
    provider = "cohere"
    env_keys = CohereEmbedder.env_keys
    default_model = "rerank-v5.0-pro"
    url = "https://api.cohere.com/v2/rerank"
    max_docs = 1000
    prices = {"rerank-v5.0-pro": 0.05, "rerank-v5.0-fast": 0.02}

    def build_payload(self, query, docs):
        return {"model": self.model, "query": query, "documents": docs, "top_n": len(docs)}

    def _rerank(self, query, docs):
        resp = self._post(self.url, self.build_payload(query, docs),
                          {"Authorization": f"Bearer {self._require_key()}"})
        bu = (resp.get("meta") or {}).get("billed_units") or {}
        tokens = bu.get("input_tokens")
        self._last_tokens_src = "api" if tokens else "taxmin"
        return [(r["index"], r["relevance_score"]) for r in resp["results"]], tokens or self.rerank_tokens(query, docs)


class VoyageReranker(ApiReranker):
    """Voyage reranker. Eng yangi: rerank-3 / rerank-3-lite (32K kontekst, ko'p tilli).
    Manbalar (tekshirildi 2026-11-06):
      https://docs.voyageai.com/docs/reranker  (rerank-3 tavsiya etiladi; <= 1000 hujjat;
        query <= 8000 token; jami query_tokens*n_docs + sum(doc_tokens) <= 600K)
      https://docs.voyageai.com/reference/reranker-api
        POST https://api.voyageai.com/v1/rerank {query, documents, model, top_k?, truncation}
        -> {data:[{index, relevance_score}], usage:{total_tokens}}
      https://docs.voyageai.com/docs/pricing  (rerank-3 $0.05, rerank-3-lite $0.02 / 1M token; 200M bepul)
    """
    provider = "voyage"
    env_keys = VoyageEmbedder.env_keys
    default_model = "rerank-3"
    url = "https://api.voyageai.com/v1/rerank"
    max_docs = 1000
    prices = {"rerank-3": 0.05, "rerank-3-lite": 0.02, "rerank-2.5": 0.05, "rerank-2.5-lite": 0.02}

    def build_payload(self, query, docs):
        return {"query": query, "documents": docs, "model": self.model, "truncation": True}

    def _rerank(self, query, docs):
        resp = self._post(self.url, self.build_payload(query, docs),
                          {"Authorization": f"Bearer {self._require_key()}"})
        tokens = (resp.get("usage") or {}).get("total_tokens")
        self._last_tokens_src = "api" if tokens else "taxmin"
        tokens = tokens or self.rerank_tokens(query, docs)
        return [(r["index"], r["relevance_score"]) for r in resp["data"]], tokens


class JinaReranker(ApiReranker):
    """Jina reranker. Eng yangi: jina-reranker-v3.5 (0.6B, listwise: barcha nomzodlar bitta oynada
    birga ko'riladi; hujjat uchun standart chegara 8192 token).
    Manbalar (tekshirildi 2026-11-06):
      https://docs.jina.ai/api.md  (POST https://api.jina.ai/v1/rerank, RerankerV3Request:
        {model, query, documents, top_n?, return_documents, max_doc_length?}
        -> {results:[{index, relevance_score}], usage:{total_tokens}})
      https://api.jina.ai/v1/models  (jina-reranker-v3.5 / v3: $0.05 / 1M token)
      Hujjatlar soni chegarasi ko'rsatilmagan; listwise bo'lgani uchun iloji boricha bitta so'rovda yuboring.
    """
    provider = "jina"
    env_keys = JinaEmbedder.env_keys
    default_model = "jina-reranker-v3.5"
    url = "https://api.jina.ai/v1/rerank"
    max_docs = 1000
    prices = {"jina-reranker-v3.5": 0.05, "jina-reranker-v3": 0.05, "jina-reranker-m0": 0.05,
              "jina-reranker-v2-base-multilingual": 0.05}

    def build_payload(self, query, docs):
        return {"model": self.model, "query": query, "documents": docs, "top_n": len(docs),
                "return_documents": False}

    def _rerank(self, query, docs):
        resp = self._post(self.url, self.build_payload(query, docs),
                          {"Authorization": f"Bearer {self._require_key()}"})
        tokens = (resp.get("usage") or {}).get("total_tokens")
        self._last_tokens_src = "api" if tokens else "taxmin"
        tokens = tokens or self.rerank_tokens(query, docs)
        return [(r["index"], r["relevance_score"]) for r in resp["results"]], tokens


# ---------------------------------------------------------------------------
# OpenRouter: bitta kalit (OPENROUTER_API_KEY) bilan ko'p provayderning embedding, rerank va LLM modellari
# ---------------------------------------------------------------------------
OPENROUTER_BASE = "https://openrouter.ai/api/v1"


class _OpenRouterMixin:
    """Umumiy: kalit, sarlavhalar va javobdagi haqiqiy narx (usage.cost, kredit = USD).
    Manbalar (tekshirildi 2026-11-06):
      https://openrouter.ai/docs/api/api-reference/embeddings/submit-an-embedding-request.md
        POST /api/v1/embeddings {model, input:[...], input_type? ("search_query"/"search_document"),
        dimensions?, encoding_format?, provider?} -> {data:[{embedding, index}], usage:{prompt_tokens, cost}}
      https://openrouter.ai/docs/api/api-reference/rerank/submit-a-rerank-request.md
        POST /api/v1/rerank {model, query, documents:[str], top_n?} -> {results:[{index, relevance_score}],
        usage:{search_units?, total_tokens?, cost?}}
      https://openrouter.ai/docs/api-reference/limits  (GET /api/v1/key: limit, limit_remaining,
        free_model_daily_requests; 402 = kredit tugadi, 402 + limit_source "openrouter_in_flight_budget" esa
        vaqtinchalik - Retry-After bilan qayta urinish kerak; ':free' modellar: 20 so'rov/daqiqa va
        50/kun (jami <10 kredit sotib olingan) yoki 1000/kun)
    Kalit faqat Authorization sarlavhasida yuboriladi; xato matnida yashiriladi (http_post_json).
    usage.jsonl ga javob id'si ham yoziladi (bo'lsa): usage.cost kelmagan so'rovlar narxini keyinroq
    GET /api/v1/generation?id=... bilan tiklash mumkin."""
    provider = "openrouter"
    env_keys = ("OPENROUTER_API_KEY",)

    def _headers(self):
        return {"Authorization": f"Bearer {self._require_key()}",
                "X-Title": "uz-eval retrieval benchmark"}

    @staticmethod
    def _cost(resp):
        c = (resp.get("usage") or {}).get("cost")
        try:
            return float(c) if c is not None else None
        except (TypeError, ValueError):
            return None

    def _remember(self, resp):
        """Javobdagi haqiqiy narx va id keyingi _log_usage uchun eslab qolinadi."""
        self._last_cost = self._cost(resp)
        self._last_id = resp.get("id") if isinstance(resp.get("id"), str) else None

    def _log_usage(self, op, n_items, tokens, usd=None, tokens_source=None, resp_id=None):
        if usd is None:
            usd = getattr(self, "_last_cost", None)
        if resp_id is None:
            resp_id = getattr(self, "_last_id", None)
        self._last_cost = self._last_id = None
        # usage.cost kelmasa usd=None: narx ro'yxati bo'lmasa _ApiBase "noma'lum" deb yozadi (taxmin emas)
        super()._log_usage(op, n_items, tokens, usd=usd, tokens_source=tokens_source, resp_id=resp_id)


class OpenRouterEmbedder(_OpenRouterMixin, ApiEmbedder):
    """OpenRouter orqali embedding. So'rov/hujjat farqi modelga qarab uch xil beriladi (qd):
      ("none",)                       - farq yo'q (OpenAI, Mistral)
      ("input_type", q, d)            - OpenRouter input_type maydoni (Cohere: search_query/search_document)
      ("prefix", q_prefix, d_prefix)  - matn prefiksi (model kartasidagi rasmiy ko'rsatma)
    input_type provayderga to'g'ri yetib borishini probe() bilan tekshiring: bir xil matnning query va
    document vektorlari bir xil chiqsa (cos = 1), input_type e'tiborsiz qolgan bo'ladi. api_embed_rank()
    input_type modellari uchun probe() ni avtomatik chaqiradi (natija LAST_PROBE da).
    provider_prefs (OpenRouter 'provider' obyekti: order/only/allow_fallbacks/quantizations) kesh tegiga
    kiradi: boshqa marshrut (provayder/kvantlash) vektorlari bir keshda aralashmaydi."""
    url = f"{OPENROUTER_BASE}/embeddings"
    PROBE_TEXT = "Oʻzbekiston poytaxti qaysi shahar?"
    max_batch = 64
    max_batch_tokens = 40_000

    def __init__(self, model=None, qd=("none",), price=None, provider_prefs=None, **kw):
        self.qd = tuple(qd)
        self.price = price
        self.provider_prefs = provider_prefs
        if self.qd[0] not in ("none", "input_type", "prefix"):
            raise ValueError(f"qd noto'g'ri: {qd}")
        self.kind_sensitive = self.qd[0] != "none"
        super().__init__(model, **kw)

    def price_per_million(self):
        return self.price

    def cache_tag(self):
        tag = f"{super().cache_tag()}|{'|'.join(self.qd)}"
        if self.provider_prefs:
            tag += "|" + json.dumps(self.provider_prefs, sort_keys=True)
        return tag

    def format_text(self, text, kind):
        t = self._safe(text)
        if self.qd[0] == "prefix":
            return (self.qd[1] if kind == "query" else self.qd[2]) + t
        return t

    def build_payload(self, batch, kind):
        p = {"model": self.model, "input": [self.format_text(t, kind) for t in batch], "encoding_format": "float"}
        if self.qd[0] == "input_type":
            p["input_type"] = self.qd[1] if kind == "query" else self.qd[2]
        if self.dim:
            p["dimensions"] = self.dim
        if self.provider_prefs:
            p["provider"] = self.provider_prefs
        return p

    def _embed_batch(self, batch, kind):
        resp = self._post(self.url, self.build_payload(batch, kind), self._headers())
        data = sorted(resp["data"], key=lambda x: x["index"])
        self._remember(resp)
        u = resp.get("usage") or {}
        tokens = u.get("total_tokens") or u.get("prompt_tokens")
        self._last_tokens_src = "api" if tokens else "noma'lum"
        return [d["embedding"] for d in data], tokens or 0

    def probe(self, text=None, cache=False):
        """Bir xil matnning query va document vektorlari orasidagi cos (2 ta kichik so'rov; vektorlar
        asosiy keshga yozilmaydi, sarf usage.jsonl ga op=probe:* bilan yoziladi). ~1.0 -> farq berilmayapti.
        cache=True: natija keshdan olinadi / keshga yoziladi (kalit = cache_tag + matn), shuning uchun
        keshdan qayta ishga tushirish bepul va kalitsiz ishlaydi."""
        text = self.PROBE_TEXT if text is None else text
        h = _sha1(self.cache_tag(), "probe", text)
        if cache:
            got = self.cache.get_json(h)
            if isinstance(got, dict) and isinstance(got.get("cos"), (int, float)) and math.isfinite(got["cos"]):
                return float(got["cos"])
        q, tq = self._embed_batch([text], "query")
        self._log_usage("probe:query", 1, tq)
        d, td = self._embed_batch([text], "document")
        self._log_usage("probe:document", 1, td)
        c = float(_l2norm(q)[0] @ _l2norm(d)[0])
        if not math.isfinite(c):
            raise ApiXato(f"{self.model}: probe vektorlari cheklanmagan (NaN/inf)")
        if cache and c <= PROBE_MAX_COS:  # muvaffaqiyatsiz probe keshlanmaydi (provayder tuzatsa qayta tekshiriladi)
            self.cache.put_json(h, {"cos": c, "qd": list(self.qd), "text": text,
                                    "time": time.strftime("%Y-%m-%dT%H:%M:%S")})
        return c


class OpenRouterReranker(_OpenRouterMixin, ApiReranker):
    """OpenRouter orqali rerank (Cohere formati). Narx ro'yxatda berilmagan (rerank modellari /models da 0
    ko'rinadi), shuning uchun haqiqiy narx javobdagi usage.cost dan olinadi; oldindan taxmin yo'q."""
    url = f"{OPENROUTER_BASE}/rerank"
    max_docs = 1000
    price_unknown = True

    def __init__(self, model=None, provider_prefs=None, **kw):
        self.provider_prefs = provider_prefs
        super().__init__(model, **kw)

    def build_payload(self, query, docs):
        p = {"model": self.model, "query": query, "documents": docs, "top_n": len(docs)}
        if self.provider_prefs:
            p["provider"] = self.provider_prefs
        return p

    def _rerank(self, query, docs):
        resp = self._post(self.url, self.build_payload(query, docs), self._headers())
        self._remember(resp)
        u = resp.get("usage") or {}
        tokens = u.get("total_tokens")  # sxemada ixtiyoriy; Cohere uslubida faqat search_units bo'lishi mumkin
        self._last_tokens_src = "api" if tokens else "taxmin"  # taxmin: ~3 belgi/token (rerank_tokens)
        return [(r["index"], r["relevance_score"]) for r in resp["results"]], tokens or self.rerank_tokens(query, docs)


def http_get_json(url, headers, timeout=60):
    req = urllib.request.Request(url, headers={"Accept": "application/json", **headers}, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        e.close()
        raise ApiXato(f"HTTP {e.code} {url}") from None


def openrouter_key_info():
    """Kalit holati: {"limit", "limit_remaining", "usage", ..., "free_model_daily_requests"} (kalitning o'zi
    qaytarilmaydi va chop etilmaydi). free_model_daily_requests = {"used", "limit", "remaining"}: ':free'
    modellar uchun joriy UTC kundagi so'rovlar hisobi (daqiqalik 20 so'rov chegarasi bu yerda ko'rinmaydi)."""
    key = OpenRouterEmbedder.api_key()
    if not key:
        raise ApiXato("OPENROUTER_API_KEY topilmadi (.env yoki muhit o'zgaruvchisi)")
    d = http_get_json(f"{OPENROUTER_BASE}/key", {"Authorization": f"Bearer {key}"}).get("data") or {}
    return {k: d.get(k) for k in ("label", "limit", "limit_remaining", "usage", "usage_daily", "is_free_tier",
                                  "free_model_daily_requests")}


def _append_usage(root, rec):
    try:
        root.mkdir(parents=True, exist_ok=True)
        with open(root / "usage.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
    except OSError:
        pass


def _content_text(content):
    """message.content: odatda str; ba'zi provayderlarda qismlar ro'yxati ([{"type": "text", "text": ...}])."""
    if isinstance(content, list):
        return "".join(str(p.get("text") or "") for p in content if isinstance(p, dict))
    return content if isinstance(content, str) else ""


def openrouter_chat(messages, model, max_tokens=512, temperature=0.0, seed=0, timeout=300, max_retries=8,
                    reasoning_effort=None, response_format=None, cache_dir=None, log_op="chat"):
    """OpenRouter chat completion. Qaytaradi: {"text", "finish_reason", "native_finish_reason",
    "reasoning_tokens", "usage", "cost", "model", "provider", "id"}.
    temperature=0 va seed=0 - takrorlanuvchanlik uchun (provayder seed'ni qo'llamasligi mumkin).
    reasoning_effort: None (model standarti - ko'p modellarda fikrlash YOQILGAN), "none" (o'chirish) yoki
    "low"/"medium"/... (OpenRouter 'reasoning' parametri). Fikrlash tokenlari max_tokens ichiga kiradi:
    byudjet tugasa provayder 200 + finish_reason "length" + bo'sh content qaytaradi.
    ApiXato beriladi (javob keshlanib "noto'g'ri javob" bo'lib qolmasligi uchun):
      - yuqori darajadagi "error" yoki choices[0].error / finish_reason == "error" (provayder xatosi;
        OpenRouter uni 200 javob ichida qisman matn bilan qaytaradi);
      - bo'sh content (fikrlash byudjetni yeb qo'ygan, sovuq start va h.k.).
    Sarf .api_cache/usage.jsonl ga yoziladi (op=log_op; javob id'si, xizmat qilgan provayder va finish_reason
    bilan); xato bo'lsa ham, javobda usage bo'lsa, qator xatodan oldin yoziladi (provayder hisoblagan bo'lishi mumkin)."""
    key = OpenRouterEmbedder.api_key()
    if not key:
        raise ApiXato("OPENROUTER_API_KEY topilmadi (.env yoki muhit o'zgaruvchisi)")
    payload = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
               "seed": seed, "usage": {"include": True}}
    if reasoning_effort is not None:
        payload["reasoning"] = ({"enabled": False} if reasoning_effort == "none"
                                else {"effort": reasoning_effort})
    if response_format is not None:
        payload["response_format"] = response_format
    resp = http_post_json(f"{OPENROUTER_BASE}/chat/completions", payload,
                          {"Authorization": f"Bearer {key}", "X-Title": "uz-eval retrieval benchmark"},
                          timeout=timeout, max_retries=max_retries)
    if not isinstance(resp, dict):
        raise ApiXato(f"openrouter chat: kutilmagan javob turi ({type(resp).__name__})")
    usage = resp.get("usage") if isinstance(resp.get("usage"), dict) else {}
    cost = _OpenRouterMixin._cost(resp)
    root = Path(cache_dir) if cache_dir else CACHE_DIR

    def log(finish_reason=None, error=None):
        if error is not None and not usage and cost is None:
            return  # xato va usage yo'q: hisoblanadigan narsa yo'q
        rec = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "provider": "openrouter", "model": model, "op": log_op,
               "n": 1, "tokens": int(usage.get("total_tokens") or 0),
               "tokens_source": "api" if usage.get("total_tokens") is not None else "noma'lum",
               "usd": cost, "usd_source": "api" if cost is not None else "noma'lum"}
        if isinstance(resp.get("id"), str):
            rec["id"] = resp["id"]
        if resp.get("provider"):
            rec["served_by"] = resp.get("provider")
        if finish_reason is not None:
            rec["finish_reason"] = finish_reason
        if error is not None:
            rec["error"] = error
        _append_usage(root, rec)

    if resp.get("error"):
        log(error="error")
        raise ApiXato(f"openrouter chat: {str(resp['error'])[:300]}")
    try:
        ch = resp["choices"][0]
        fr = ch.get("finish_reason")
        ch_err = ch.get("error")
        text = "" if ch_err else _content_text((ch.get("message") or {}).get("content"))
        if not ch_err and fr != "error" and "message" not in ch:
            raise KeyError("message")
    except (KeyError, IndexError, TypeError, AttributeError) as e:
        log(error="parse")
        raise ApiXato(f"openrouter chat: javobni o'qib bo'lmadi ({type(e).__name__})") from e
    details = usage.get("completion_tokens_details")
    rtok = details.get("reasoning_tokens") if isinstance(details, dict) else None
    if ch_err or fr == "error":
        log(fr, "provider_error")
        raise ApiXato(f"openrouter chat: provayder xatosi (finish_reason={fr}, provider={resp.get('provider')}): "
                      f"{str(ch_err)[:300]}")
    if not text.strip():
        log(fr, "empty")
        raise ApiXato(f"openrouter chat: bo'sh javob (finish_reason={fr}, reasoning_tokens={rtok}); "
                      f"'length' bo'lsa max_tokens ni oshiring yoki reasoning_effort='none' bering")
    log(fr)
    return {"text": text, "finish_reason": fr, "native_finish_reason": ch.get("native_finish_reason"),
            "reasoning_tokens": rtok, "usage": usage, "cost": cost, "model": resp.get("model"),
            "provider": resp.get("provider"), "id": resp.get("id")}


# OpenRouter modellari (narx: OpenRouter /api/v1/embeddings/models, 2026-11-06; USD / 1M token).
# So'rov/hujjat farqi: rasmiy model kartasi bo'yicha (prefiks) yoki input_type (Cohere).
QWEN3_QUERY_PREFIX = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"
GEMINI2_QD = ("prefix", "task: question answering | query: ", "title: none | text: ")
OR_EMBEDDERS = {
    "or_openai_3l": partial(OpenRouterEmbedder, model="openai/text-embedding-3-large", price=0.13),
    "or_openai_3s": partial(OpenRouterEmbedder, model="openai/text-embedding-3-small", price=0.02),
    "or_gemini_2": partial(OpenRouterEmbedder, model="google/gemini-embedding-2", qd=GEMINI2_QD, price=0.20),
    "or_gemini_001": partial(OpenRouterEmbedder, model="google/gemini-embedding-001",
                             qd=("input_type", "RETRIEVAL_QUERY", "RETRIEVAL_DOCUMENT"), price=0.15),
    "or_cohere_5pro": partial(OpenRouterEmbedder, model="cohere/embed-5-pro",
                              qd=("input_type", "search_query", "search_document"), price=0.12),
    "or_voyage_4l": partial(OpenRouterEmbedder, model="mongodb/voyage-4-large",
                            qd=("input_type", "query", "document"), price=0.12),
    # qwen3-embedding-8b ni 3 provayder beradi (2026-11-06, /api/v1/models/qwen/qwen3-embedding-8b/endpoints):
    # Nebius (tag nebius/bf16, bf16, ctx 40960), DeepInfra (deepinfra/us, kvantlash noma'lum, 32768),
    # SiliconFlow (siliconflow/fp8, fp8, 32768). Standart marshrut har so'rovda tasodifiy tanlaydi, shuning
    # uchun query va hujjat vektorlari turli aniqlikdan kelishi mumkin edi -> bf16 Nebius'ga qadab qo'yamiz,
    # zaxira provayder yo'q (Nebius ishlamasa so'rov xato beradi, boshqa kvantlashga jim o'tmaydi).
    "or_qwen3_8b": partial(OpenRouterEmbedder, model="qwen/qwen3-embedding-8b",
                           qd=("prefix", QWEN3_QUERY_PREFIX, ""), price=0.01,
                           provider_prefs={"order": ["nebius"], "allow_fallbacks": False}),
    "or_mistral": partial(OpenRouterEmbedder, model="mistralai/mistral-embed-2312", price=0.10),
    # ':free' -> OpenRouter cheklovi: 20 so'rov/daqiqa va 50/kun (jami <10 kredit sotib olingan) yoki 1000/kun.
    # Embedding 64 talik bo'laklarda yuboriladi (belebele ~23 so'rov), shuning uchun odatda yetadi; lekin
    # bepul endpoint tezligi va kutishlar sababli 'seconds' ni vaqt jadvalida keltirmang.
    "or_nemotron_8b": partial(OpenRouterEmbedder, model="nvidia/nemotron-3.5-embed-8b:free",
                              qd=("input_type", "query", "passage"), price=0.0),
}
OR_RERANKERS = {
    "or_cohere_rr5": partial(OpenRouterReranker, model="cohere/rerank-5-pro"),
    "or_cohere_rr5f": partial(OpenRouterReranker, model="cohere/rerank-5-fast"),
    "or_cohere_rr35": partial(OpenRouterReranker, model="cohere/rerank-v3.5"),
    "or_voyage_rr3": partial(OpenRouterReranker, model="mongodb/rerank-3"),
    "or_qwen3_rr8b": partial(OpenRouterReranker, model="qwen/qwen3-reranker-8b"),
    # ':free' -> 20 so'rov/daqiqa va 50/kun (jami <10 kredit sotib olingan) yoki 1000/kun (UTC kun).
    # Reranker savol boshiga 1 so'rov + 1 isitish yuboradi: belebele_uzn 901, webfaq_uzb 1264 so'rov ->
    # webfaq yuqori darajada ham 2 UTC kun oladi, quyi darajada esa belebele ham sig'maydi. Chegaraga yetganda
    # http_post_json ~242 s kutib xato beradi; bajarilgan savollar keshda qoladi -> ertasi kuni qayta ishga
    # tushiring. Qolgan kunlik kvota: openrouter_key_info()["free_model_daily_requests"]["remaining"].
    # Bu reranker 'seconds' ini (daqiqalik cheklov kutishlari ham kiradi) vaqt jadvalida keltirmang.
    "or_nemotron_rr": partial(OpenRouterReranker, model="nvidia/nemotron-3.5-rerank-8b:free"),
}


# ---------------------------------------------------------------------------
# Ro'yxatlar (konstruktorlar tarmoqqa chiqmaydi; .func orqali klassga murojaat qilish mumkin)
# ---------------------------------------------------------------------------
API_EMBEDDERS = {
    "openai_3l": partial(OpenAIEmbedder, model="text-embedding-3-large"),
    "openai_3s": partial(OpenAIEmbedder, model="text-embedding-3-small"),
    "cohere_embed": partial(CohereEmbedder, model="embed-v5.0-pro"),
    "cohere_embed_fast": partial(CohereEmbedder, model="embed-v5.0-fast"),
    "gemini_embed": partial(GeminiEmbedder, model="gemini-embedding-2"),
    "gemini_embed_001": partial(GeminiEmbedder, model="gemini-embedding-001"),
    "voyage_embed": partial(VoyageEmbedder, model="voyage-4-large"),
    "voyage_embed_lite": partial(VoyageEmbedder, model="voyage-4-lite"),
    "jina_embed": partial(JinaEmbedder, model="jina-embeddings-v5-text-small"),
}

API_RERANKERS = {
    "cohere_rerank": partial(CohereReranker, model="rerank-v5.0-pro"),
    "cohere_rerank_fast": partial(CohereReranker, model="rerank-v5.0-fast"),
    "voyage_rerank": partial(VoyageReranker, model="rerank-3"),
    "voyage_rerank_lite": partial(VoyageReranker, model="rerank-3-lite"),
    "jina_rerank": partial(JinaReranker, model="jina-reranker-v3.5"),
}
API_EMBEDDERS.update(OR_EMBEDDERS)
API_RERANKERS.update(OR_RERANKERS)


def available_api_models():
    """Kaliti o'rnatilgan modellar: {"embedders": [...], "rerankers": [...]} (tarmoqsiz)."""
    return {"embedders": [k for k, f in API_EMBEDDERS.items() if f.func.available()],
            "rerankers": [k for k, f in API_RERANKERS.items() if f.func.available()]}


def estimate_cost(key, n_tokens):
    """Ro'yxatdagi model uchun n_tokens ning taxminiy narxi (USD) yoki None."""
    ctor = API_EMBEDDERS.get(key) or API_RERANKERS.get(key)
    if ctor is None:
        raise KeyError(key)
    return ctor().estimate_cost(n_tokens)


# api_embed_rank() dagi input_type tekshiruvi (probe) natijasi: {ro'yxatdagi nom: cos}. Faqat
# qd=("input_type", ...) modellari uchun yoziladi (prefiks/none modellarida kalit bo'lmaydi); None = tekshirib
# bo'lmadi (kalit yo'q va probe keshda yo'q). cos > PROBE_MAX_COS bo'lsa api_embed_rank ApiXato beradi
# (provayder input_type ni e'tiborsiz qoldirgan), lekin qiymat baribir shu yerga yoziladi.
# compare_uz_retrieval.py dan o'qish (api_embed_rank chaqiruv imzosi o'zgarmagan):
#     scores, elapsed = _api.api_embed_rank(cfg["key"], queries, corpus)
#     probe_cos = _api.LAST_PROBE.get(cfg["key"])   # -> results["embedders"][name]["probe_cos"]
LAST_PROBE = {}
PROBE_MAX_COS = 0.9999


def _check_input_type(name, model):
    """input_type provayderga yetib borishini tekshiradi (vaqt o'lchovidan oldin chaqiriladi)."""
    try:
        c = model.probe(cache=True)
    except ApiXato as e:
        if model.available():
            raise
        LAST_PROBE[name] = None
        print(f"  [probe] {name}: input_type tekshirilmadi (kalit yo'q, probe keshda yo'q): {e}", flush=True)
        return None
    LAST_PROBE[name] = c
    model.probe_cos = c
    print(f"  [probe] {name} input_type={list(model.qd[1:])} query/document cos = {c:.6f}", flush=True)
    if c > PROBE_MAX_COS:
        raise ApiXato(f"{name}: provayder input_type {list(model.qd[1:])} ni e'tiborsiz qoldirdi "
                      f"(query/document cos={c:.6f} > {PROBE_MAX_COS}); boshqa input_type qiymatlarini "
                      f"(masalan search_query/search_document) yoki mahalliy adapterni ishlating")
    return c


def api_embed_rank(name, queries, corpus, **kw):
    """compare_uz_retrieval.embed_rank bilan bir xil natija: (scores[q, d], elapsed).
    qd=("input_type", ...) modellarida avval probe() bilan input_type ishlashi tekshiriladi (vaqtga kirmaydi,
    natija keshlanadi, LAST_PROBE[name] ga yoziladi); cos ~ 1 bo'lsa ApiXato.
    Diqqat: vaqt tarmoq va keshga bog'liq, mahalliy modellar vaqti bilan solishtirib bo'lmaydi."""
    model = API_EMBEDDERS[name](**kw)
    LAST_PROBE.pop(name, None)
    if getattr(model, "qd", ("none",))[0] == "input_type":
        _check_input_type(name, model)
    t0 = time.time()
    q = model.encode([x["text"] for x in queries], "query")
    d = model.encode([x["text"] for x in corpus], "document")
    elapsed = time.time() - t0
    if len(q) == 0 or len(d) == 0:  # bo'sh ro'yxatda o'lcham noma'lum (0, 0) -> matmul xatosi bo'lardi
        return np.zeros((len(q), len(d)), dtype=np.float32), elapsed
    with np.errstate(all="ignore"):
        scores = q @ d.T
    return scores.astype(np.float32), elapsed


def load_api_reranker(name, **kw):
    return API_RERANKERS[name](**kw)


# ---------------------------------------------------------------------------
# __main__: qaysi provayderlar mavjud (hech qanday API chaqirilmaydi)
# ---------------------------------------------------------------------------
def _provider_rows():
    rows = {}
    for kind, reg in (("embed", API_EMBEDDERS), ("rerank", API_RERANKERS)):
        for key, ctor in reg.items():
            cls = ctor.func
            r = rows.setdefault(cls.provider, {"env": cls.env_keys, "ok": cls.available(), "keys": []})
            r["keys"].append(f"{key}({ctor.keywords['model']})")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description="Pullik API adapterlari: mavjudlik va taxminiy narx (tarmoqsiz)")
    ap.add_argument("--estimate", metavar="DATA.json", help="To'plam uchun taxminiy token va narx")
    ap.add_argument("--top-k", type=int, default=20, help="Reranker uchun savol boshiga nomzodlar soni")
    args = ap.parse_args(argv)

    print(f"API kesh papkasi: {CACHE_DIR}")
    print(f"Hujjat va narxlar tekshirilgan sana: {CHECKED}\n")
    for prov, r in _provider_rows().items():
        flag = "BOR " if r["ok"] else "yo'q"
        print(f"[{flag}] {prov:7s} kalit: {' / '.join(r['env'])}")
        print(f"         modellar: {', '.join(r['keys'])}")
    av = available_api_models()
    print(f"\nIshlatish mumkin: embedders={av['embedders'] or '-'}  rerankers={av['rerankers'] or '-'}")

    if args.estimate:
        with open(args.estimate, encoding="utf-8") as f:
            data = json.load(f)
        qs = [q["text"] for q in data["queries"]]
        ds = [d["text"] for d in data["corpus"]]
        n_emb = taxminiy_tokenlar(qs) + taxminiy_tokenlar(ds)
        mean_doc = taxminiy_tokenlar(ds) / max(1, len(ds))
        k = min(args.top_k, len(ds))
        n_rr = int(sum(taxminiy_tokenlar(q) * k + mean_doc * k for q in qs))
        print(f"\n{args.estimate}: {len(qs)} savol, {len(ds)} hujjat")
        print(f"  embedding: ~{n_emb:,} token (savol+korpus);  rerank (top-{k}): ~{n_rr:,} token")
        print("  (token soni ~3 belgi/token bilan taxmin qilingan; bepul limitlar hisobga olinmagan)")
        for kind, reg, n in (("embed", API_EMBEDDERS, n_emb), ("rerank", API_RERANKERS, n_rr)):
            for key, ctor in reg.items():
                c = ctor().estimate_cost(n)
                print(f"  {key:20s} {ctor.keywords['model']:32s} " + (f"~${c:.4f}" if c is not None else "narx noma'lum"))


if __name__ == "__main__":
    main()
