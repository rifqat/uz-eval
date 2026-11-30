#!/usr/bin/env python3
"""
Oddiy SentenceTransformer / CrossEncoder bilan to'g'ri ishlamaydigan modellar uchun maxsus yuklovchilar.

Har bir klass transformers 5.22 + sentence-transformers 6.2 + torch 2.15 (MPS, float32) da
mustaqil tekshirildi (2026-11-06): checkpoint og'irliklari to'liq yuklangani, rasmiy yo'l bilan
natija mosligi va batch/padding barqarorligi. Tekshiruv skriptlari ishchi papkada saqlangan.

Embedderlar interfeysi:  enc = Klass(hf, device);  enc.encode(texts, kind)  # kind: "query" | "document"
Rerankerlar interfeysi:  rr = Klass(hf, device);   rr.score(query, docs) -> list[float] (kattaroq = mosroq)
    batch_size: compare_uz_retrieval.load_reranker(..., batch_size=--rr-batch-size) uni barcha rerankerlarga
    bir xil beradi (standart 20 = top-k); berilmasa klassning eski standarti (jina/gte 16, bge_gemma 8) qoladi.
    Bo'sh docs -> [] (sikl umuman ishlamaydi).

Ball shkalalari har xil (jina: sigmoid, gte: xom logit, bge-gemma: 'Yes' logiti) - bu bitta savol
ichidagi tartib uchun muammo emas, lekin rerankerlar ballini o'zaro qo'shish/chegaralash mumkin emas.
"""
import torch


# ---------------------------------------------------------------------------
# Embedderlar
# ---------------------------------------------------------------------------
class JinaV3Embedder:
    """jinaai/jina-embeddings-v3: so'rov va hujjat uchun alohida LoRA adapter (task) + prompt.

    transformers>=5 da XLMRobertaLoRA.__init__ post_init() ni chaqirmaydi (jinaai/xlm-roberta-flash-implementation
    PR #64 hali ochiq) -> "'XLMRobertaLoRA' object has no attribute 'all_tied_weights_keys'". Shuning uchun klassni
    yuklashdan oldin post_init() qo'shib yamaymiz. Tekshiruv: 492/492 tensor checkpoint bilan aynan bir xil,
    natija rasmiy auto_model.encode(task=...) yo'li bilan 1.5e-8 aniqlikda mos.
    Oddiy EMBEDDERS yozuvi yetmaydi: encode() ga task= berilmasa LoRA o'chiq qoladi (natija sezilarli yomonlashadi).
    Litsenziya: CC-BY-NC-4.0 (faqat notijorat; ilmiy benchmark uchun mumkin)."""

    def __init__(self, hf="jinaai/jina-embeddings-v3", device="cpu"):
        from sentence_transformers import SentenceTransformer
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        cls = get_class_from_dynamic_module(
            "jinaai/xlm-roberta-flash-implementation--modeling_lora.XLMRobertaLoRA", hf)
        if not getattr(cls, "_uz_eval_patched", False):
            orig_init = cls.__init__

            def patched_init(self, *a, **k):
                orig_init(self, *a, **k)
                if not hasattr(self, "all_tied_weights_keys"):
                    self.post_init()

            cls.__init__ = patched_init
            cls._uz_eval_patched = True
        # use_flash_attn=False: jina remote kodi CUDA + flash_attn o'rnatilgan bo'lsa flash yo'liga o'tadi (u faqat
        # fp16/bf16 da ishlaydi va Mac'dagi oddiy PyTorch yo'lidan farq qiladi). Mac'da flash yo'li baribir o'chiq edi.
        self.m = SentenceTransformer(hf, device=device, trust_remote_code=True,
                                     model_kwargs={"dtype": torch.float32, "use_flash_attn": False})

    def parameters(self):
        return self.m.parameters()

    def encode(self, texts, kind, batch_size=16):
        task = "retrieval.query" if kind == "query" else "retrieval.passage"
        return self.m.encode(texts, task=task, prompt_name=task, batch_size=batch_size,
                             normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)


class NomicV2MoeEmbedder:
    """nomic-ai/nomic-embed-text-v2-moe (trust_remote_code, nomic-bert-2048 kodi) uchun transformers 5 tuzatishlari.

    1) transformers v5 da PreTrainedModel.get_extended_attention_mask olib tashlangan -> v4 dagi nusxasini qo'shamiz.
    2) Ehtiyot chorasi: persistent=False inv_freq buferini qayta hisoblaymiz (v5 meta-qurilmada yuklash).
    Prompt: so'rov "search_query: ", hujjat "search_document: " (ST prompt_name "query" / "passage";
    "document" nomli prompt YO'Q). Tekshiruv: 148/148 tensor aynan bir xil."""

    def __init__(self, hf="nomic-ai/nomic-embed-text-v2-moe", device="cpu"):
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer(hf, device=device, trust_remote_code=True,
                                     model_kwargs={"dtype": torch.float32})
        for mod in self.m.modules():
            if type(mod).__name__ == "NomicBertModel" and not hasattr(type(mod), "get_extended_attention_mask"):
                type(mod).get_extended_attention_mask = NomicV2MoeEmbedder._ext_mask
            if hasattr(mod, "_compute_inv_freq") and hasattr(mod, "inv_freq"):
                mod.inv_freq = mod._compute_inv_freq(device=mod.inv_freq.device)
                mod._seq_len_cached = 0
                mod._cos_cached = mod._sin_cached = mod._cos_k_cached = mod._sin_k_cached = None

    @staticmethod
    def _ext_mask(self, attention_mask, input_shape=None, device=None, dtype=None):
        # 1 = token, 0 = padding -> [B,1,1,L] qo'shiladigan maska (0 / dtype.min), v4 bilan bir xil
        dtype = dtype or next(self.parameters()).dtype
        ext = attention_mask[:, None, :, :] if attention_mask.dim() == 3 else attention_mask[:, None, None, :]
        ext = ext.to(dtype=dtype)
        return (1.0 - ext) * torch.finfo(dtype).min

    def parameters(self):
        return self.m.parameters()

    def encode(self, texts, kind, batch_size=16):
        return self.m.encode(texts, prompt_name="query" if kind == "query" else "passage",
                             batch_size=batch_size, normalize_embeddings=True,
                             convert_to_numpy=True, show_progress_bar=False)


# ---------------------------------------------------------------------------
# Rerankerlar
# ---------------------------------------------------------------------------
class JinaV2Reranker:
    """jinaai/jina-reranker-v2-base-multilingual (cross-encoder, trust_remote_code).

    Rasmiy usul (model kartasi va compute_score): tokenizer([[query, doc], ...], max_length=1024) -> logit -> sigmoid.
    transformers v5 da remote kod `from ...modeling_xlm_roberta import create_position_ids_from_input_ids`
    importida yiqiladi (v5 da u XLMRobertaEmbeddings ning staticmethod'i), shuning uchun yuklashdan oldin
    modul darajasidagi nomni tiklaymiz. flash_attn yo'q -> remote kod PyTorch attention'ga o'tadi.
    Litsenziya: CC-BY-NC-4.0."""

    def __init__(self, hf, device, max_length=1024, batch_size=16):
        import transformers.models.xlm_roberta.modeling_xlm_roberta as xr
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        if not hasattr(xr, "create_position_ids_from_input_ids"):
            xr.create_position_ids_from_input_ids = xr.XLMRobertaEmbeddings.create_position_ids_from_input_ids
        self.device = device
        self.max_length = max_length
        self.batch_size = batch_size
        self.tok = AutoTokenizer.from_pretrained(hf, trust_remote_code=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            hf, trust_remote_code=True, dtype=torch.float32, use_flash_attn=False).to(device).eval()
        print(f"  dtype: {next(self.model.parameters()).dtype}")

    def score(self, query, docs):
        out = []
        for i in range(0, len(docs), self.batch_size):
            pairs = [[query, d] for d in docs[i:i + self.batch_size]]
            enc = self.tok(pairs, padding=True, truncation=True, max_length=self.max_length,
                           return_tensors="pt").to(self.device)
            with torch.inference_mode():
                logits = self.model(**enc, return_dict=True).logits.view(-1).float()
            out.extend(torch.sigmoid(logits).cpu().tolist())
        return out


class GteMultilingualReranker:
    """Alibaba-NLP/gte-multilingual-reranker-base (cross-encoder, Alibaba-NLP/new-impl remote kodi).

    Rasmiy usul: tokenizer(pairs, padding, truncation, max_length) -> model(**inputs).logits.view(-1) (xom logit).
    transformers v5 bilan ikki muammo shu yerda tuzatiladi:
      1) model meta-qurilmada quriladi, persistent=False buferlar (position_ids, rotary inv_freq) axlat/nol
         bo'lib qoladi (MPS da "index out of bounds", CPU da jimgina noto'g'ri natija) -> CPU da qayta hisoblaymiz;
      2) PreTrainedModel.get_extended_attention_mask yo'q -> v4 ekvivalenti.
    Tekshiruv: transformers 4.57.6 (CPU) bilan logitlar to'liq mos."""

    def __init__(self, hf, device, max_length=1024, batch_size=16):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.device = device
        self.max_length = max_length
        self.batch_size = batch_size
        self.tok = AutoTokenizer.from_pretrained(hf, trust_remote_code=True)
        model = AutoModelForSequenceClassification.from_pretrained(hf, trust_remote_code=True, dtype=torch.float32)
        cfg = model.config
        emb = model.base_model.embeddings
        with torch.device("cpu"):
            emb.register_buffer("position_ids", torch.arange(cfg.max_position_embeddings), persistent=False)
            if getattr(emb, "position_embedding_type", None) == "rope":
                emb._init_rope(cfg)
        base_cls = type(model.base_model)
        if not hasattr(base_cls, "get_extended_attention_mask"):
            def get_extended_attention_mask(self, attention_mask, input_shape=None, dtype=None):
                dtype = dtype or next(self.parameters()).dtype
                ext = attention_mask[:, None, None, :].to(dtype)
                return (1.0 - ext) * torch.finfo(dtype).min
            base_cls.get_extended_attention_mask = get_extended_attention_mask
        self.model = model.to(device).eval()
        print(f"  dtype: {next(self.model.parameters()).dtype}")

    def score(self, query, docs):
        out = []
        for i in range(0, len(docs), self.batch_size):
            pairs = [[query, d] for d in docs[i:i + self.batch_size]]
            enc = self.tok(pairs, padding=True, truncation=True, max_length=self.max_length,
                           return_tensors="pt").to(self.device)
            with torch.inference_mode():
                logits = self.model(**enc, return_dict=True).logits.view(-1).float()
            out.extend(logits.cpu().tolist())
        return out


class BgeGemmaReranker:
    """BAAI/bge-reranker-v2-gemma (LLM asosidagi reranker, 2.5B).

    FlagEmbedding'dagi BaseLLMReranker.compute_score_single_gpu ni oddiy transformers bilan aynan takrorlaydi:
      [bos] + tok("A: {query}")[:qmax] + tok("\\n") + tok("B: {passage}")[:max_length] (only_second kesish)
      + tok("\\n") + tok(prompt); barchasi add_special_tokens=False.
    Ball = oxirgi haqiqiy token logitlaridagi 'Yes' logit'i (normalize=False). pad_to_multiple_of=8.
    max_length: FlagEmbedding standarti 512, model kartasi misolida 1024; bu yerda 1024."""

    PROMPT = ("Given a query A and a passage B, determine whether the passage contains an answer "
              "to the query by providing a prediction of either 'Yes' or 'No'.")

    def __init__(self, hf, device, max_length=1024, batch_size=8):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.device = device
        self.max_length = max_length
        self.batch_size = batch_size
        self.tok = AutoTokenizer.from_pretrained(hf)
        self.model = AutoModelForCausalLM.from_pretrained(hf, dtype=torch.float32).to(device).eval()
        print(f"  dtype: {next(self.model.parameters()).dtype}")
        self.yes_loc = self.tok("Yes", add_special_tokens=False)["input_ids"][0]
        self.prompt_ids = self.tok(self.PROMPT, add_special_tokens=False)["input_ids"]
        self.sep_ids = self.tok("\n", add_special_tokens=False)["input_ids"]
        self.encode_max_length = max_length + len(self.sep_ids) + len(self.prompt_ids)
        self.query_max_length = max_length * 3 // 4

    def _truncate_second(self, first, second, max_length):
        n_remove = len(first) + len(second) - max_length
        if n_remove <= 0 or len(second) <= n_remove:
            return second
        if getattr(self.tok, "truncation_side", "right") == "left":
            return second[n_remove:]
        return second[:-n_remove]

    def build_inputs(self, query, docs):
        tok = self.tok
        q_ids = tok(f"A: {query}", add_special_tokens=False,
                    max_length=self.query_max_length, truncation=True)["input_ids"]
        d_batch = tok([f"B: {d}" for d in docs], add_special_tokens=False,
                      max_length=self.max_length, truncation=True)["input_ids"]
        if tok.bos_token_id is not None and tok.bos_token_id != tok.pad_token_id:
            first = [tok.bos_token_id] + list(q_ids)
        else:
            first = list(q_ids)
        feats = []
        for d_ids in d_batch:
            second = self._truncate_second(first, self.sep_ids + list(d_ids), self.encode_max_length)
            feats.append(first + second + self.sep_ids + self.prompt_ids)
        width = (max(len(x) for x in feats) + 7) // 8 * 8
        pad = tok.pad_token_id
        left = tok.padding_side == "left"
        input_ids, attn = [], []
        for ids in feats:
            n = width - len(ids)
            input_ids.append([pad] * n + ids if left else ids + [pad] * n)
            attn.append([0] * n + [1] * len(ids) if left else [1] * len(ids) + [0] * n)
        return {"input_ids": torch.tensor(input_ids), "attention_mask": torch.tensor(attn)}

    def score(self, query, docs):
        out = []
        for i in range(0, len(docs), self.batch_size):
            enc = {k: v.to(self.device) for k, v in self.build_inputs(query, docs[i:i + self.batch_size]).items()}
            mask = enc["attention_mask"]
            with torch.inference_mode():
                # Xotirani tejash: butun (batch x seq x 256000) logit o'rniga faqat oxirgi haqiqiy token
                # yashirin holatiga lm_head qo'llanadi (GemmaForCausalLM da softcap yo'q -> natija bir xil).
                hidden = self.model.model(**enc).last_hidden_state
                if bool((mask[:, -1].sum() == mask.shape[0]).item()):
                    last = hidden[:, -1, :]
                else:
                    lengths = mask.sum(dim=1) - 1
                    last = hidden[torch.arange(hidden.shape[0], device=hidden.device), lengths, :]
                logits = self.model.lm_head(last)
            out.extend(logits[:, self.yes_loc].float().cpu().tolist())
        return out


CUSTOM_EMBEDDERS = {"JinaV3Embedder": JinaV3Embedder, "NomicV2MoeEmbedder": NomicV2MoeEmbedder}
CUSTOM_RERANKERS = {"JinaV2Reranker": JinaV2Reranker, "GteMultilingualReranker": GteMultilingualReranker,
                    "BgeGemmaReranker": BgeGemmaReranker}
