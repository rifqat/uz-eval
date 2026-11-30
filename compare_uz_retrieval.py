#!/usr/bin/env python3
"""
O'zbekcha retrieval taqqoslash: embedding modellar + (ixtiyoriy) rerankerlar.

Ishga tushirish:
    pip install -U sentence-transformers transformers torch numpy
    # mxbai reranker uchun (ixtiyoriy): pip install mxbai-rerank

    # Faqat embeddinglar
    python compare_uz_retrieval.py --data uz_eval_sample.json

    # Tanlangan modellar
    python compare_uz_retrieval.py --models tfidf arctic e5_small_uz

    # Embedding + rerankerlar (arctic top-20 ni qayta tartiblash)
    python compare_uz_retrieval.py --rerank --rerank-base arctic --rerankers bge qwen3_0.6b qwen3_4b mxbai_large
    # --rr-batch-size 20 (standart): barcha mahalliy rerankerlar bir xil batch bilan o'lchanadi (= top-k)

Natija JSON har bir model tugashi bilan atomar qayta yoziladi (jarayon to'xtatilsa ham tayyor qismi qoladi).

Ma'lumot formati (JSON):
    {"corpus": [{"id": "d1", "text": "..."}],
     "queries": [{"id": "q1", "text": "...", "relevant": ["d1"]}]}
"""
import argparse
import gc
import json
import math
import os
import re
import time
from collections import Counter

import numpy as np

from qurilma import bf16_enabled, env_info, pick_device, set_fp32_policy

# ---------------------------------------------------------------------------
# Embedding modellar konfiguratsiyasi
#   q_prompt / d_prompt: sentence-transformers'dagi prompt_name
#   q_prefix / d_prefix: qo'lda qo'shiladigan matn prefiksi
# ---------------------------------------------------------------------------
EMBEDDERS = {
    "tfidf": {"type": "tfidf"},  # leksik baseline, model yuklamaydi
    "arctic": {
        "hf": "Snowflake/snowflake-arctic-embed-l-v2.0",
        "q_prompt": "query",
    },
    # max_seq_length 8192 (qwen3_*, gemma2): Qwen rasmiy baholash qiymati; aniq ko'rsatilmasa ST chegarasi
    # 32768/40960 (qwen3) va ~1e30 (gemma2) bo'lardi. Belebele/WebFAQ dagi eng uzun matn 1361 token
    # (2026-11-06 da tokenizerlar bilan tekshirildi), shuning uchun mavjud natijalar o'zgarmaydi;
    # faqat UzRAG'ning 14-20 ming tokenli lex moddalarida xotirani cheklaydi.
    "qwen3_4b": {
        "hf": "Qwen/Qwen3-Embedding-4B",
        "q_prompt": "query",
        "bf16": True,
        "max_seq_length": 8192,
    },
    "qwen3_0.6b": {
        "hf": "Qwen/Qwen3-Embedding-0.6B",
        "q_prompt": "query",
        "bf16": True,
        "max_seq_length": 8192,
    },
    "e5_instruct": {
        "hf": "intfloat/multilingual-e5-large-instruct",
        "q_prefix": "Instruct: Given a question, retrieve passages that answer the question\nQuery: ",
    },
    "e5_small_uz": {  # max 192 token (tokenizer_config model_max_length; max_seq_length=192 bilan o'qitilgan)
        "hf": "sukhrobnurali/uzbek-e5-small",
        "q_prefix": "query: ",
        "d_prefix": "passage: ",
    },
    "gemma2": {
        "hf": "google/embeddinggemma-2",
        "q_prompt": "QuestionAnswering",
        "d_prompt": "Document",
        "bf16": True,  # float16 ISHLATMANG (NaN beradi)
        "config_kwargs": {"vision_config": None, "audio_config": None},
        "max_seq_length": 8192,
    },
    # --- A bosqich: qo'shimcha ochiq modellar (sozlamalar model kartasi va
    #     config_sentence_transformers.json bo'yicha tekshirilgan, 2026-11-06) ---
    "bm25": {"type": "bm25"},                    # Okapi BM25 (k1=1.5, b=0.75), kirill->lotin normallash
    "bm25_stem": {"type": "bm25", "stem": True},  # + oddiy o'zbekcha qo'shimcha kesish (bm25_uz.py)
    "bge_m3": {"hf": "BAAI/bge-m3"},             # faqat dense rejim (sparse/ColBERT emas)
    "labse": {"hf": "sentence-transformers/LaBSE", "max_seq_length": 512},  # standart 256 -> 512 (BERT chegarasi)
    "me5_large": {"hf": "intfloat/multilingual-e5-large", "q_prefix": "query: ", "d_prefix": "passage: "},
    "me5_base": {"hf": "intfloat/multilingual-e5-base", "q_prefix": "query: ", "d_prefix": "passage: "},
    "gte_ml_base": {  # transformers 5 da rasmiy remote kod ishlamaydi -> native GteModel, ochiq PR #31 reviziyasi
        "hf": "Alibaba-NLP/gte-multilingual-base", "trust_remote_code": False,
        "revision": "3a27607e6a68d1ea949a635b70c7ca4796b8f574",
    },
    "granite_278m": {"hf": "ibm-granite/granite-embedding-278m-multilingual"},
    "jina_v3": {"type": "custom", "loader": "JinaV3Embedder", "hf": "jinaai/jina-embeddings-v3"},  # CC-BY-NC
    "gemma_300m": {  # google/embeddinggemma-300m ning bayt-bayt bir xil nusxasi (google repo token talab qiladi)
        "hf": "unsloth/embeddinggemma-300m", "revision": "bfa3c846ac738e62aa61806ef9112d34acb1dc5a",
        "q_prompt": "query", "d_prompt": "document", "trust_remote_code": False,
    },
    "minilm_uz": {"hf": "sukhrobnurali/uzbek-minilm"},  # max 192 token (model xususiyati)
    "nomic_v2_moe": {"type": "custom", "loader": "NomicV2MoeEmbedder", "hf": "nomic-ai/nomic-embed-text-v2-moe"},
    "arctic_m": {  # trust_remote_code=False SHART: remote kod transformers 5 da buzilgan, native GteModel to'g'ri
        "hf": "Snowflake/snowflake-arctic-embed-m-v2.0", "q_prompt": "query", "trust_remote_code": False,
    },
    # --- Sezgirlik (nazorat) yozuvlari: yuqoridagi asosiy yozuvlar o'zgarmagan, bular qo'shimcha ---
    # (a) Kesish nazorati: o'zbekcha fine-tune modellar 192 tokenda kesadi (kirill matn ~40% ko'proq token ->
    #     belebele cyr/cyrD da hujjatlarning 55% kesiladi, lotinda 19%). max_position_embeddings=512, ya'ni
    #     arxitektura bo'yicha ruxsat etilgan, lekin o'qitish uzunligidan (192) tashqarida.
    "e5_small_uz_512": {"hf": "sukhrobnurali/uzbek-e5-small", "q_prefix": "query: ", "d_prefix": "passage: ",
                        "max_seq_length": 512},
    "minilm_uz_512": {"hf": "sukhrobnurali/uzbek-minilm", "max_seq_length": 512},
    # (b) Prompt sezgirligi: ishlab chiqaruvchining rasmiy ko'rsatmasi.
    #     Qwen: QwenLM/Qwen3-Embedding evaluation/task_prompts.json dagi BelebeleRetrieval/MLQARetrieval
    #     ko'rsatmasi (WebFAQ uchun alohida yozuv yo'q) + rasmiy shablon "Instruct: {}\nQuery:" (oxirida
    #     bo'sh joy YO'Q, run_mteb.sh); hujjatlarga ko'rsatma qo'shilmaydi.
    "qwen3_4b_off": {
        "hf": "Qwen/Qwen3-Embedding-4B",
        "q_prefix": "Instruct: Retrieval the relevant passage for the given query\nQuery:",
        "bf16": True,
        "max_seq_length": 8192,
    },
    "qwen3_0.6b_off": {
        "hf": "Qwen/Qwen3-Embedding-0.6B",
        "q_prefix": "Instruct: Retrieval the relevant passage for the given query\nQuery:",
        "bf16": True,
        "max_seq_length": 8192,
    },
    #     gemma2: gemma_300m va MTEB bilan bir xil retrieval promptlari (config_sentence_transformers.json:
    #     "Retrieval-query" = "task: search result | query: ", "Retrieval-document" = "title: none | text: ").
    "gemma2_ret": {
        "hf": "google/embeddinggemma-2",
        "q_prompt": "Retrieval-query",
        "d_prompt": "Retrieval-document",
        "bf16": True,  # float16 ISHLATMANG (NaN beradi)
        "config_kwargs": {"vision_config": None, "audio_config": None},
        "max_seq_length": 8192,
    },
    #     e5_instruct: model kartasidagi umumiy ko'rsatma (format "Instruct: ...\nQuery: ", bo'sh joy bilan).
    "e5_instruct_web": {
        "hf": "intfloat/multilingual-e5-large-instruct",
        "q_prefix": "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: ",
    },
}

DEFAULT_EMBEDDERS = ["tfidf", "arctic", "qwen3_4b", "e5_instruct", "e5_small_uz", "gemma2"]

RERANKERS = {
    "bge": {"type": "crossencoder", "hf": "BAAI/bge-reranker-v2-m3"},
    "qwen3_0.6b": {"type": "qwen3", "hf": "Qwen/Qwen3-Reranker-0.6B"},
    "qwen3_4b": {"type": "qwen3", "hf": "Qwen/Qwen3-Reranker-4B"},
    "mxbai_large": {"type": "mxbai", "hf": "mixedbread-ai/mxbai-rerank-large-v2"},
    "mxbai_base": {"type": "mxbai", "hf": "mixedbread-ai/mxbai-rerank-base-v2"},
    # --- A bosqich (qoshimcha_yuklovchilar.py; transformers 5 tuzatishlari bilan tekshirilgan) ---
    "jina_v2_ml": {"type": "custom", "loader": "JinaV2Reranker", "hf": "jinaai/jina-reranker-v2-base-multilingual"},
    "gte_ml_rerank": {"type": "custom", "loader": "GteMultilingualReranker",
                      "hf": "Alibaba-NLP/gte-multilingual-reranker-base"},
    "bge_gemma": {"type": "custom", "loader": "BgeGemmaReranker", "hf": "BAAI/bge-reranker-v2-gemma"},
}

# Pullik/bulutli API modellari (api_modellar.py): kalit .env yoki muhit o'zgaruvchisidan olinadi.
try:
    import api_modellar as _api
    API_EMBEDDERS, API_RERANKERS = _api.API_EMBEDDERS, _api.API_RERANKERS
except Exception:  # API moduli bo'lmasa ham mahalliy modellar ishlayveradi
    _api, API_EMBEDDERS, API_RERANKERS = None, {}, {}

DEFAULT_RERANKERS = ["bge", "qwen3_0.6b", "qwen3_4b", "mxbai_large"]


# ---------------------------------------------------------------------------
# Metrikalar
# ---------------------------------------------------------------------------
def metrics_for_ranking(ranked_ids, relevant, ks=(1, 5, 10), grades=None):
    """relevant: relevant hujjatlar ro'yxati (R@k va MRR uchun). grades: ixtiyoriy {doc_id: baho} (darajali
    qrels, masalan UzRAG v2 da 1 = qisman, 2 = to'liq). grades berilsa nDCG@10 darajali: chiziqli foyda
    (gain = baho; trec_eval / pytrec_eval / BEIR bilan bir xil), ideal tartib baholarning kamayishi bo'yicha;
    qrels'da yo'q hujjat = 0. grades=None - eski ikkilik hisob (natijalar o'zgarmaydi)."""
    rel = set(relevant)
    out = {}
    for k in ks:
        out[f"R@{k}"] = len(rel & set(ranked_ids[:k])) / len(rel)
    if grades is None:
        dcg = sum(1.0 / math.log2(i + 2) for i, d in enumerate(ranked_ids[:10]) if d in rel)
        idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(rel), 10)))
    else:
        dcg = sum(grades.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked_ids[:10]))
        ideal = sorted((g for g in grades.values() if g > 0), reverse=True)[:10]
        idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    out["nDCG@10"] = dcg / idcg if idcg else 0.0
    rr = 0.0
    for i, d in enumerate(ranked_ids[:10]):
        if d in rel:
            rr = 1.0 / (i + 1)
            break
    out["MRR@10"] = rr
    return out


def query_metrics(ranked_ids, q):
    """Savol yozuvidan metrikalar: "qrels" ({doc_id: baho}) bo'lsa darajali nDCG, aks holda ikkilik."""
    return metrics_for_ranking(ranked_ids, q["relevant"], grades=q.get("qrels"))


def average(list_of_dicts):
    keys = list_of_dicts[0].keys()
    return {k: float(np.mean([d[k] for d in list_of_dicts])) for k in keys}


# ---------------------------------------------------------------------------
# Matn normalizatsiyasi (TF-IDF uchun): kirill -> lotin
# ---------------------------------------------------------------------------
CYR2LAT = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "yo", "ж": "j",
    "з": "z", "и": "i", "й": "y", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o",
    "п": "p", "р": "r", "с": "s", "т": "t", "у": "u", "ф": "f", "х": "x", "ц": "ts",
    "ч": "ch", "ш": "sh", "щ": "sh", "ъ": "'", "ы": "i", "ь": "", "э": "e", "ю": "yu",
    "я": "ya", "ў": "o'", "қ": "q", "ғ": "g'", "ҳ": "h",
}


def normalize(text):
    t = text.lower()
    t = "".join(CYR2LAT.get(c, c) for c in t)
    t = t.replace("ʻ", "'").replace("ʼ", "'").replace("‘", "'").replace("’", "'")
    return re.findall(r"[a-z0-9']+", t)


def tfidf_rank(queries, corpus):
    docs_tok = [normalize(d["text"]) for d in corpus]
    n = len(docs_tok)
    df = Counter(tok for toks in docs_tok for tok in set(toks))
    idf = {t: math.log((n + 1) / (c + 1)) + 1 for t, c in df.items()}

    def vec(toks):
        tf = Counter(toks)
        v = {t: (1 + math.log(c)) * idf.get(t, 0.0) for t, c in tf.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / norm for t, x in v.items()}

    dvecs = [vec(t) for t in docs_tok]
    scores = np.zeros((len(queries), n), dtype=np.float32)
    for qi, q in enumerate(queries):
        qv = vec(normalize(q["text"]))
        for di, dv in enumerate(dvecs):
            scores[qi, di] = sum(w * dv.get(t, 0.0) for t, w in qv.items())
    return scores


# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------
def pick_dtype(cfg, device):
    """dtype ni aniq tanlaymiz. transformers v5 da standart dtype="auto" (checkpoint dtype'i),
    shuning uchun aniq ko'rsatilmasa model float16 da ham yuklanib qolishi mumkin (gemma2 da NaN).
    Standart: hamma qurilmada float32 (Mac va DGX natijalari solishtirilishi uchun). bfloat16 faqat yozuvda bf16 bayrog'i
    bo'lsa VA UZ_EVAL_BF16=1 VA CUDA GPU bf16 ni apparat darajasida qo'llasa (qurilma.bf16_enabled). float16 hech qachon."""
    import torch
    if cfg.get("bf16") and bf16_enabled(device):
        return torch.bfloat16
    return torch.float32


def load_st(cfg, device):
    from sentence_transformers import SentenceTransformer

    model_kwargs = {"dtype": pick_dtype(cfg, device)}
    # trust_remote_code: standart True (eski yozuvlar o'zgarmasin); auto_map'i buzilgan modellar
    # (arctic_m, gte_ml_base) uchun False -> transformers'ning native klassi yuklanadi.
    kwargs = dict(device=device, trust_remote_code=cfg.get("trust_remote_code", True), model_kwargs=model_kwargs)
    if cfg.get("config_kwargs"):
        kwargs["config_kwargs"] = cfg["config_kwargs"]
    if cfg.get("revision"):
        kwargs["revision"] = cfg["revision"]
    m = SentenceTransformer(cfg["hf"], **kwargs)
    if cfg.get("max_seq_length"):
        m.max_seq_length = cfg["max_seq_length"]
    return m


class _STWrapper:
    """SentenceTransformer ni custom yuklovchilar bilan bir xil interfeysga keltiradi: encode(texts, kind)."""

    def __init__(self, cfg, device):
        self.cfg = cfg
        self.m = load_st(cfg, device)

    def parameters(self):
        return self.m.parameters()

    def encode(self, texts, kind, batch_size=16):
        c = self.cfg
        if kind == "query":
            return encode(self.m, texts, c.get("q_prompt"), c.get("q_prefix"), batch_size=batch_size)
        return encode(self.m, texts, c.get("d_prompt"), c.get("d_prefix"), batch_size=batch_size)


def load_embedder(cfg, device):
    if cfg.get("type") == "custom":
        import qoshimcha_yuklovchilar as qy
        return qy.CUSTOM_EMBEDDERS[cfg["loader"]](cfg["hf"], device)
    return _STWrapper(cfg, device)


def encode(model, texts, prompt_name=None, prefix=None, batch_size=16):
    if prefix:
        texts = [prefix + t for t in texts]
    kw = dict(batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True,
              show_progress_bar=False)
    if prompt_name:
        kw["prompt_name"] = prompt_name
    return model.encode(texts, **kw)


def embed_rank(name, cfg, queries, corpus, device, batch_size=16):
    """batch_size: encode() batch hajmi (standart 16 - Belebele/WebFAQ natijalari shu bilan). Uzun hujjatli
    to'plamlarda (UzRAG lex.uz moddalari 8192 tokengacha) katta modellar uchun kichikroq qiymat (--emb-batch-size);
    to'g'ri attention mask bilan farq faqat float yaxlitlash darajasida."""
    model = load_embedder(cfg, device)
    print(f"  dtype: {next(model.parameters()).dtype}" + (f" | emb batch: {batch_size}" if batch_size != 16 else ""))
    # Isitish (warm-up): MPS birinchi chaqiruvda kernellarni kompilyatsiya qiladi,
    # bu vaqt o'lchoviga kirmasligi kerak (aks holda birinchi model adolatsiz sekin chiqadi).
    # Hujjat yo'li ham isitiladi: masalan jina_v3 da retrieval.passage LoRA adapteri boshqa yo'l.
    model.encode([x["text"] for x in queries[:2]], "query", batch_size=batch_size)
    model.encode([x["text"] for x in corpus[:2]], "document", batch_size=batch_size)
    t0 = time.time()
    q = model.encode([x["text"] for x in queries], "query", batch_size=batch_size)
    d = model.encode([x["text"] for x in corpus], "document", batch_size=batch_size)
    elapsed = time.time() - t0
    # macOS Accelerate + numpy da matmul soxta "divide by zero/overflow" ogohlantirishlarini beradi;
    # haqiqiy muammo bo'lsa quyidagi NaN tekshiruvi baribir ushlaydi.
    with np.errstate(all="ignore"):
        scores = q.astype(np.float32) @ d.astype(np.float32).T
    if np.isnan(scores).any():
        print(f"  [OGOHLANTIRISH] {name}: NaN chiqdi (float16 muammosi bo'lishi mumkin)")
    del model
    free_memory()
    return scores, elapsed


def free_memory():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except ImportError:
        pass


def device_mem_gb(device):
    """Qurilma drayveri ajratgan xotira (GB): MPS da driver_allocated_memory (keshdagi bloklar bilan),
    CUDA da memory_reserved. Kesh empty_cache gacha bo'shatilmagani uchun, empty_cache oldidan o'qilgan
    qiymat o'sha oraliqdagi eng yuqori (peak) qiymatga yaqin. CPU / torch yo'q -> None."""
    try:
        import torch
        if device.startswith("mps"):
            return torch.mps.driver_allocated_memory() / 2**30
        if device.startswith("cuda"):
            return torch.cuda.memory_reserved(device) / 2**30
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# Rerankerlar
# ---------------------------------------------------------------------------
class CrossEncoderReranker:
    def __init__(self, hf, device, batch_size=None):
        import torch
        from sentence_transformers import CrossEncoder
        # dtype aniq: aks holda transformers v5 checkpoint dtype'ini oladi (bge-reranker-v2-m3 da float32, lekin buni
        # tasodifga qoldirmaymiz)
        self.m = CrossEncoder(hf, device=device, max_length=512, model_kwargs={"dtype": torch.float32})
        print(f"  dtype: {next(self.m.parameters()).dtype}")
        self.batch_size = batch_size or 32  # 32 = sentence-transformers predict() standarti

    def score(self, query, docs):
        return list(self.m.predict([(query, d) for d in docs], batch_size=self.batch_size,
                                   show_progress_bar=False))


class Qwen3Reranker:
    """Qwen3-Reranker rasmiy usuli (model kartasi): "yes"/"no" token ehtimoli.

    Rasmiy retsept bo'yicha faqat tana ("<Instruct>... <Query>... <Document>...") max_len - len(prefix) -
    len(suffix) gacha kesiladi, keyin prefix/suffix tokenlari qo'shiladi: uzun hujjatda ham javob qismi
    ("<|im_end|>...assistant\\n<think>...") saqlanadi va ball haqiqiy oxirgi tokendan o'qiladi.
    Xotira: logits_to_keep=1 -> lm_head faqat oxirgi pozitsiyaga qo'llanadi ([batch, 1, 151669]);
    to'liq [batch, L, 151669] fp32 logit (har forward'da 1.7-3.5 GB) hisoblanmaydi. Chap padding sababli
    oxirgi pozitsiya har doim suffix'ning oxirgi tokeni."""
    INSTRUCTION = "Given a question, retrieve relevant passages that answer the question"
    PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements based on "
              "the Query and the Instruct provided. Note that the answer can only be \"yes\" or "
              "\"no\".<|im_end|>\n<|im_start|>user\n")
    SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def __init__(self, hf, device, batch_size=8, max_len=8192):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.device = device
        self.batch_size = batch_size
        self.tok = AutoTokenizer.from_pretrained(hf, padding_side="left")
        # checkpoint bfloat16, shuning uchun dtype ni doim aniq beramiz (standart float32; qurilma.bf16_enabled)
        dtype = torch.bfloat16 if bf16_enabled(device) else torch.float32
        # transformers v5: torch_dtype -> dtype
        self.model = AutoModelForCausalLM.from_pretrained(hf, dtype=dtype).to(device).eval()
        print(f"  dtype: {next(self.model.parameters()).dtype}")
        self.yes = self.tok.convert_tokens_to_ids("yes")
        self.no = self.tok.convert_tokens_to_ids("no")
        self._init_template(max_len)

    def _init_template(self, max_len):
        """prefix/suffix token id'larini bir marta hisoblaydi (testlarda model yuklamasdan ham chaqiriladi)."""
        self.prefix, self.suffix = self.PREFIX, self.SUFFIX
        self.prefix_ids = self.tok.encode(self.prefix, add_special_tokens=False)
        self.suffix_ids = self.tok.encode(self.suffix, add_special_tokens=False)
        self.max_len = max_len  # rasmiy qiymat 8192 (avval butun matn 4096 da o'ngdan kesilardi)

    def build_input_ids(self, query, docs):
        """Har bir hujjat uchun padding'siz token id ro'yxati: prefix + kesilgan tana + suffix."""
        bodies = [f"<Instruct>: {self.INSTRUCTION}\n<Query>: {query}\n<Document>: {d}" for d in docs]
        enc = self.tok(bodies, padding=False, truncation=True, add_special_tokens=False,
                       return_attention_mask=False,
                       max_length=self.max_len - len(self.prefix_ids) - len(self.suffix_ids))
        return [self.prefix_ids + list(ids) + self.suffix_ids for ids in enc["input_ids"]]

    def score(self, query, docs, batch_size=None):
        bs = batch_size or self.batch_size
        out = []
        for i in range(0, len(docs), bs):
            ids = self.build_input_ids(query, docs[i:i + bs])
            enc = self.tok.pad({"input_ids": ids}, padding=True, return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                logits = self.model(**enc, logits_to_keep=1).logits[:, -1, :]
            pair = self.torch.stack([logits[:, self.no], logits[:, self.yes]], dim=1).float()
            out.extend(self.torch.softmax(pair, dim=1)[:, 1].tolist())
        return out


def patch_mxbai_forward(m):
    """mxbai MxbaiRerankV2.forward ni xotira tejaydigan, ball bo'yicha teng variant bilan almashtirish (pastdagi izoh)."""
    import torch
    # mxbai 0.1.6 forward() (mxbai_rerank_v2.py:217) self.model(...) ni logits_to_keep'siz chaqiradi -> har
    # forward'da to'liq [batch, L, 151936] fp32 logit (batch 20: belebele 5-8.6 GiB, webfaq 17 GiB gacha), undan
    # faqat [:, -1, "1"/"0"] olinadi -> run_A da MPS OOM. Qwen3Reranker kabi logits_to_keep=1: lm_head faqat oxirgi
    # pozitsiyaga ([batch, 1, 151936] = 11.6 MiB). Tokenizer chap padding bilan (mxbai_rerank_v2.py:84) -> -1 har
    # qatorda shablon suffix'ining oxirgi tokeni; kutubxona ham aynan [:, -1] ni oladi, ya'ni ball matematik jihatdan
    # bir xil (faqat suzuvchi nuqta yaxlitlash tartibi farq qilishi mumkin: lm_head GEMM va use_cache=False da
    # K/V tensor joylashuvi tufayli SDPA yadrosi). use_cache=False: ishlatilmaydigan KV kesh saqlanmaydi.
    import importlib.metadata as _md
    from mxbai_rerank.mxbai_rerank_v2 import RerankerOutput
    assert _md.version("mxbai-rerank") == "0.1.6", "forward almashtirish mxbai-rerank 0.1.6 uchun yozilgan"
    assert m.tokenizer.padding_side == "left", "logits_to_keep=1 chap padding'ni talab qiladi"

    def forward(input_ids, attention_mask, labels=None):
        assert labels is None, "faqat inference"
        last = m.model(input_ids=input_ids, attention_mask=attention_mask,
                       logits_to_keep=1, use_cache=False).logits[:, -1, :]
        logits = last[:, m.yes_loc] - last[:, m.no_loc]
        return RerankerOutput(logits=logits, predictions=(torch.sigmoid(logits) > 0.5).long())
    # predict() self.forward(**inputs) ni chaqiradi; m -> forward -> m sikli: model gc.collect() bilan bo'shaydi
    # (free_memory() uni chaqiradi)
    object.__setattr__(m, "forward", forward)
    return m


class MxbaiReranker:
    def __init__(self, hf, device, batch_size=None):
        import torch
        from mxbai_rerank import MxbaiRerankV2
        # mxbai standart torch_dtype="auto" (checkpoint dtype'i = bfloat16); qolgan modellar kabi dtype ni aniq beramiz
        # (standart float32; qurilma.bf16_enabled). attn_implementation="sdpa": mxbai flash_attn o'rnatilgan bo'lsa
        # flash_attention_2 ni yoqadi (fp32 da ishlamaydi va Mac'dagi sdpa yo'lidan farq qiladi).
        dtype = torch.bfloat16 if bf16_enabled(device) else torch.float32
        self.m = MxbaiRerankV2(hf, device=device, torch_dtype=dtype, attn_implementation="sdpa")
        self.batch_size = batch_size or 32  # 32 = mxbai rank() standarti
        print(f"  dtype: {self.m.model.dtype}")
        tok = self.m.tokenizer
        if not hasattr(tok, "prepare_for_model"):
            # mxbai-rerank 0.1.6 tokenizer.prepare_for_model() ni chaqiradi, transformers v5 da u yo'q.
            # mxbai uni faqat add_special_tokens=False, padding=False, truncation="only_second"
            # bilan ishlatadi, ya'ni: ikki ro'yxatni ulash va kerak bo'lsa ikkinchisini kesish.
            def prepare_for_model(ids, pair_ids=None, max_length=None, **_):
                pair_ids = list(pair_ids or [])
                if max_length is not None:
                    overflow = len(ids) + len(pair_ids) - max_length
                    if overflow > 0:
                        pair_ids = pair_ids[:max(0, len(pair_ids) - overflow)]
                return {"input_ids": list(ids) + pair_ids}
            object.__setattr__(tok, "prepare_for_model", prepare_for_model)
        patch_mxbai_forward(self.m)

    def score(self, query, docs):
        if not docs:  # mxbai top_k=0 da ValueError beradi (masalan BM25 asosida umumiy so'zsiz savol)
            return []
        res = self.m.rank(query, docs, return_documents=False, top_k=len(docs), batch_size=self.batch_size)
        scores = [0.0] * len(docs)
        for r in res:
            scores[r.index] = float(r.score)
        return scores


def load_reranker(cfg, device, batch_size=None):
    """batch_size: bitta forward'dagi juftlar soni. None -> har bir klassning eski standarti
    (CrossEncoder/mxbai 32, jina/gte 16, Qwen3/bge_gemma 8) - masalan ikki_tilli_indeks.py uchun.
    API rerankerlari o'z paketlashini o'zi boshqaradi, ularga berilmaydi."""
    t = cfg["type"]
    kw = {"batch_size": batch_size} if batch_size else {}
    if t == "crossencoder":
        return CrossEncoderReranker(cfg["hf"], device, **kw)
    if t == "qwen3":
        return Qwen3Reranker(cfg["hf"], device, **kw)
    if t == "mxbai":
        return MxbaiReranker(cfg["hf"], device, **kw)
    if t == "custom":
        import qoshimcha_yuklovchilar as qy
        return qy.CUSTOM_RERANKERS[cfg["loader"]](cfg["hf"], device, **kw)
    if t == "api":
        return API_RERANKERS[cfg["key"]]()
    raise ValueError(t)


def get_reranker_cfg(name):
    if name in RERANKERS:
        return RERANKERS[name]
    ctor = API_RERANKERS[name]
    return {"type": "api", "key": name, "hf": f"api:{ctor.keywords.get('model')}"}


def get_embedder_cfg(name):
    if name in EMBEDDERS:
        return EMBEDDERS[name]
    ctor = API_EMBEDDERS[name]
    return {"type": "api", "key": name, "hf": f"api:{ctor.keywords.get('model')}"}


# ---------------------------------------------------------------------------
# Hisobot
# ---------------------------------------------------------------------------
def evaluate_scores(scores, queries, corpus, positive_only=False):
    """positive_only=True (TF-IDF/BM25): ball <= 0 (birorta umumiy so'z yo'q) hujjatlar ro'yxatga kirmaydi.
    Aks holda ular top-10 ni indeks tartibida to'ldirib, tasodifan "topilgan" bo'lib qolishi mumkin
    (20 savollik kichik to'plamda TF-IDF natijasini sun'iy oshirgan; katta to'plamlarga ta'siri yo'q)."""
    ids = [d["id"] for d in corpus]
    per_q, rankings = [], []
    for qi, q in enumerate(queries):
        order = np.argsort(-scores[qi], kind="stable")
        if positive_only:
            order = [j for j in order if scores[qi][j] > 0]
        ranked = [ids[j] for j in order]
        rankings.append(ranked)
        per_q.append(query_metrics(ranked, q))
    return average(per_q), per_q, rankings


def print_failures(queries, per_q, rankings):
    for q, m, r in zip(queries, per_q, rankings):
        if m["MRR@10"] < 1:  # birinchi o'rinda relevant hujjat yo'q
            print(f"  ✗ {q['id']} '{q['text']}' -> top3: {r[:3]} (to'g'ri: {q['relevant']})")


TOP_SAVE = 20  # per_query'da saqlanadigan reyting uzunligi: keyin boshqa qrels bilan qayta baholash uchun


def per_query_details(queries, per_q, rankings):
    """Har bir savol uchun: birinchi relevant hujjatning o'rni (1 = birinchi), top3, top20 va barcha metrikalar."""
    out = {}
    for q, m, r in zip(queries, per_q, rankings):
        pos = {d: i + 1 for i, d in enumerate(r)}
        ranks = [pos[d] for d in q["relevant"] if d in pos]
        out[q["id"]] = {"rank": min(ranks) if ranks else None, "top3": r[:3], f"top{TOP_SAVE}": r[:TOP_SAVE],
                        **m}
    return out


def print_table(rows, title):
    cols = ["R@1", "R@5", "R@10", "nDCG@10", "MRR@10", "vaqt(s)"]
    name_w = max(len(r[0]) for r in rows) + 2
    print(f"\n=== {title} ===")
    print("Model".ljust(name_w) + "".join(c.rjust(10) for c in cols))
    print("-" * (name_w + 10 * len(cols)))
    for name, m, t in sorted(rows, key=lambda r: -r[1]["nDCG@10"]):
        vals = [m["R@1"], m["R@5"], m["R@10"], m["nDCG@10"], m["MRR@10"]]
        print(name.ljust(name_w) + "".join(f"{v:10.3f}" for v in vals) + f"{t:10.1f}")


def metrics_line(avg, elapsed, extra=""):
    """Model tugashi bilan chiqariladigan bitta qator (jurnal/.txt jarayonni darhol ko'rsatsin)."""
    return (f"  => nDCG@10={avg['nDCG@10']:.3f}  R@1={avg['R@1']:.3f}  R@10={avg['R@10']:.3f}  "
            f"MRR@10={avg['MRR@10']:.3f}  vaqt={elapsed:.1f}s{extra}")


def save_results_atomic(results, path):
    """JSON ni atomar yozadi: avval <path>.tmp, keyin os.replace. Jarayon yozish o'rtasida o'ldirilsa ham
    <path> da oldingi to'liq nusxa qoladi (yarim yozilgan JSON hech qachon qolmaydi)."""
    tmp = path + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


FREE_EVERY = 50  # rerank siklida har N savoldan keyin free_memory() (MPS keshi o'smasin); vaqtga kirmaydi


def _is_oom(e):
    return type(e).__name__ == "OutOfMemoryError" or "out of memory" in str(e).lower()


def score_oom_safe(rr, query, docs, stats=None):
    """rr.score; xotira yetmasa (OOM) nomzodlar ro'yxati ikkiga bo'linib qayta hisoblanadi (rekursiv, 1 tagacha).
    Ballar o'zgarmaydi: har juftlik mustaqil baholanadi (chap/o'ng padding + attention mask), faqat bitta
    forward'dagi juftlar soni kamayadi. UzRAG'da uzun hujjatlar (6.9k token gacha) 8192 tokenli LLM rerankerlarni
    batch 20 da OOM qiladi; bo'lishlar soni stats["oom_splits"] da qayd etiladi (vaqtga ta'sir qiladi)."""
    try:
        return rr.score(query, docs)
    except Exception as e:  # noqa: BLE001
        if not _is_oom(e) or len(docs) <= 1:
            raise
        oom = True
    if oom:  # traceback (va undagi tensor havolalari) except blokidan chiqqach o'chadi -> xotira bo'shaydi
        if stats is not None:
            stats["oom_splits"] = stats.get("oom_splits", 0) + 1
        free_memory()
        h = len(docs) // 2
        return score_oom_safe(rr, query, docs[:h], stats) + score_oom_safe(rr, query, docs[h:], stats)


def rerank_queries(rr, queries, base_rank, texts, top_k, device="cpu", free_every=FREE_EVERY, stats=None):
    """Har bir savolning asosiy top_k nomzodini rr.score bilan qayta tartiblaydi.

    Bo'sh nomzodlar ro'yxati (masalan BM25/TF-IDF asosida birorta umumiy so'z yo'q savol) rr ga
    berilmaydi. Har free_every savoldan keyin free_memory() chaqiriladi; uning vaqti va xotira o'lchovi
    `elapsed` ga kirmaydi. Qaytaradi: per_q, rankings, n_nan, elapsed (s), mem_gb (MPS/CUDA eng yuqori
    kuzatilgan drayver xotirasi, CPU da None)."""
    per_q, rankings, n_nan = [], [], 0
    mem = [device_mem_gb(device)]
    paused = 0.0
    t0 = time.time()
    for qi, q in enumerate(queries):
        cand = base_rank[qi][:top_k]
        s = score_oom_safe(rr, q["text"], [texts[c] for c in cand], stats) if cand else []
        n_nan += sum(1 for x in s if x != x)
        reranked = [c for _, c in sorted(zip(s, cand), key=lambda x: -x[0])]
        reranked += base_rank[qi][top_k:]
        rankings.append(reranked)
        per_q.append(query_metrics(reranked, q))
        if free_every and (qi + 1) % free_every == 0:
            tp = time.time()
            mem.append(device_mem_gb(device))
            free_memory()
            paused += time.time() - tp
    elapsed = time.time() - t0 - paused
    mem.append(device_mem_gb(device))
    mem = [m for m in mem if m is not None]
    return per_q, rankings, n_nan, elapsed, (max(mem) if mem else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="uz_eval_sample.json")
    emb_choices = list(EMBEDDERS) + list(API_EMBEDDERS)
    ap.add_argument("--models", nargs="+", default=DEFAULT_EMBEDDERS, choices=emb_choices)
    ap.add_argument("--rerank", action="store_true", help="Rerankerlarni ham sinash")
    ap.add_argument("--rerank-base", default="arctic", choices=emb_choices)
    ap.add_argument("--rerankers", nargs="+", default=DEFAULT_RERANKERS,
                    choices=list(RERANKERS) + list(API_RERANKERS))
    ap.add_argument("--top-k", type=int, default=20, help="Reranker uchun nomzodlar soni")
    ap.add_argument("--rr-batch-size", type=int, default=20,
                    help="Barcha mahalliy rerankerlar uchun bitta batch hajmi (standart 20 = top-k: har savolga "
                         "bitta forward). 0 -> har bir klassning eski standarti (32/16/8). API ga ta'sir qilmaydi")
    ap.add_argument("--emb-batch-size", type=int, default=16,
                    help="Mahalliy embedderlar encode() batch hajmi (standart 16). Uzun hujjatlarda OOM bo'lsa "
                         "kichikroq qiymat; natija JSON'ida har embedder uchun emb_batch_size yoziladi")
    ap.add_argument("--device", default=None)
    ap.add_argument("--show-failures", action="store_true", help="Topilmagan savollarni ko'rsatish")
    ap.add_argument("--out", default="uz_retrieval_results.json")
    args = ap.parse_args()
    if args.rr_batch_size < 0:
        ap.error("--rr-batch-size >= 0 bo'lishi kerak (0 = har bir klassning eski standarti)")
    if args.emb_batch_size < 1:
        ap.error("--emb-batch-size >= 1 bo'lishi kerak")

    device = pick_device(args.device)
    set_fp32_policy(device)  # CUDA da TF32 o'chiq (Mac'dagi haqiqiy fp32 bilan bir xil); MPS/CPU da hech narsa

    with open(args.data, encoding="utf-8") as f:
        data = json.load(f)
    corpus, queries = data["corpus"], data["queries"]
    print(f"Hujjatlar: {len(corpus)}, savollar: {len(queries)}, qurilma: {device}")

    results = {"embedders": {}, "rerankers": {}, "env": env_info(device)}
    rows, all_scores = [], {}

    needed = list(dict.fromkeys(args.models + ([args.rerank_base] if args.rerank else [])))
    for name in needed:
        cfg = get_embedder_cfg(name)
        print(f"\n> {name} {cfg.get('hf', '')}")
        lexical = cfg.get("type") in ("tfidf", "bm25")
        probe_cos = None
        try:
            if cfg.get("type") == "tfidf":
                t0 = time.time()
                scores = tfidf_rank(queries, corpus)
                elapsed = time.time() - t0
            elif cfg.get("type") == "bm25":
                import bm25_uz
                t0 = time.time()
                scores = bm25_uz.bm25_rank(queries, corpus, stem=cfg.get("stem", False))
                elapsed = time.time() - t0
            elif cfg.get("type") == "api":
                scores, elapsed = _api.api_embed_rank(cfg["key"], queries, corpus)
                probe_cos = getattr(_api, "LAST_PROBE", {}).get(cfg["key"])  # input_type haqiqatan ishladimi
                if np.isnan(scores).any():
                    print(f"  [OGOHLANTIRISH] {name}: NaN chiqdi")
            else:
                scores, elapsed = embed_rank(name, cfg, queries, corpus, device, batch_size=args.emb_batch_size)
        except Exception as e:  # bitta model xato bersa, qolganlari davom etadi
            print(f"  XATO: {type(e).__name__}: {e}")
            continue
        finally:
            # except bloki tugagach traceback (va undagi model havolalari) o'chgan bo'ladi -> gc bo'shatadi
            if not lexical:
                free_memory()
        all_scores[name] = scores
        avg, per_q, rankings = evaluate_scores(scores, queries, corpus, positive_only=lexical)
        results["embedders"][name] = {"hf": cfg.get("hf"), "metrics": avg, "seconds": elapsed,
                                      "per_query": per_query_details(queries, per_q, rankings)}
        if probe_cos is not None:
            results["embedders"][name]["probe_cos"] = probe_cos
        if not lexical and cfg.get("type") != "api":
            results["embedders"][name]["emb_batch_size"] = args.emb_batch_size
        print(metrics_line(avg, elapsed))
        save_results_atomic(results, args.out)  # har modeldan keyin: jarayon to'xtatilsa ham natija qoladi
        if name in args.models:
            rows.append((name, avg, elapsed))
        if args.show_failures:
            print_failures(queries, per_q, rankings)

    if rows:
        print_table(rows, "Embedding modellar")

    if args.rerank and args.rerank_base in all_scores:
        base = all_scores[args.rerank_base]
        texts = {d["id"]: d["text"] for d in corpus}
        base_lex = get_embedder_cfg(args.rerank_base).get("type") in ("tfidf", "bm25")
        base_avg, _, base_rank = evaluate_scores(base, queries, corpus, positive_only=base_lex)
        rrows = [(f"{args.rerank_base} (rerankersiz)", base_avg, 0.0)]
        # Isitish uchun birinchi bo'sh bo'lmagan nomzodlar ro'yxati (leksik asosda 0-savolniki bo'sh bo'lishi mumkin)
        warm_qi = next((qi for qi, r in enumerate(base_rank) if r), None)
        for rname in args.rerankers:
            cfg = get_reranker_cfg(rname)
            print(f"\n> reranker {rname} {cfg['hf']}")
            rr = None
            try:
                rr = load_reranker(cfg, device, batch_size=args.rr_batch_size or None)
                bs = None if cfg["type"] == "api" else getattr(rr, "batch_size", None)
                # Isitish (warm-up), vaqtga kirmaydi
                if warm_qi is not None:
                    rr.score(queries[warm_qi]["text"], [texts[c] for c in base_rank[warm_qi][:2]])
                rr_stats = {}
                per_q, rankings, n_nan, elapsed, mem_gb = rerank_queries(
                    rr, queries, base_rank, texts, args.top_k, device=device, stats=rr_stats)
                if rr_stats.get("oom_splits"):
                    print(f"  [eslatma] {rname}: {rr_stats['oom_splits']} marta OOM -> nomzodlar bo'lib hisoblandi")
                if n_nan:
                    # Masalan torch 2.8 + MPS da chap padding'li batch NaN beradi; NaN bilan saralash
                    # asosiy tartibni deyarli o'zgartirmaydi va natija "rerankersiz" bilan bir xil chiqadi.
                    print(f"  [OGOHLANTIRISH] {rname}: {n_nan} ta NaN ball — natija ishonchsiz!")
                if args.show_failures:
                    print_failures(queries, per_q, rankings)
            except Exception as e:
                print(f"  XATO: {type(e).__name__}: {e}")
                continue
            finally:
                # Xato bo'lsa ham model keyingisi yuklanishidan oldin bo'shatiladi. finally except'dan keyin
                # ishlaydi: `e` va traceback (rr.score ning self'i bilan) o'chgan, gc sikllarni ham yig'adi.
                rr = None
                free_memory()
            avg = average(per_q)
            results["rerankers"][rname] = {"hf": cfg["hf"], "base": args.rerank_base,
                                           "top_k": args.top_k, "batch_size": bs, "metrics": avg,
                                           "seconds": elapsed, "mem_gb": mem_gb,
                                           "oom_splits": rr_stats.get("oom_splits", 0),
                                           "per_query": per_query_details(queries, per_q, rankings)}
            mem_txt = f"  xotira~{mem_gb:.1f}GB" if mem_gb is not None else ""
            print(metrics_line(avg, elapsed, f"  batch={bs}{mem_txt}"))
            save_results_atomic(results, args.out)
            rrows.append((f"{args.rerank_base} + {rname}", avg, elapsed))
        print_table(rrows, f"Rerankerlar ({args.rerank_base} top-{args.top_k} ustida)")

    save_results_atomic(results, args.out)
    print(f"\nNatijalar saqlandi: {args.out}")


if __name__ == "__main__":
    main()
