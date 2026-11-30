# O'zbekcha retrieval va RAG: embedding, reranker va LLM taqqoslash natijalari (DGX)

**Sana:** 2026-11-12  
**Apparat:** DGX Station, 4 × Tesla V100-DGXS-32GB (barcha torch o'lchovlari GPU1'da, Ollama GPU2'da), Intel Xeon E5-2698 v4, 251 GiB RAM  
**Muhit:** Python 3.12.3, torch 2.14.1+cu126, transformers 5.22.1, sentence-transformers 6.2.0, mxbai-rerank 0.1.6, Ollama 0.33.3  
**Aniqlik (dtype):** barcha neyron modellar **float32**, TF32 o'chiq; float16 hech qayerda ishlatilmagan  
**Ma'lumot:** UzRAG (mahalliy: 5885 hujjat, 1200 savol, 4 yozuv varianti), Belebele `uzn_Latn` (900 savol / 488 matn), WebFAQ `uzb` (1263 savol / 1263 javob)

Bu hujjatdagi barcha raqam va vaqtlar DGX'da qaytadan o'lchangan. Avvalgi MacBook (M5 Max, MPS) natijalari
`natijalar_mac.md` da saqlangan. Ular bu yerda faqat takrorlanuvchanlikni tekshirish uchun, "Mac'da ..." deb aniq belgilab
keltiriladi (0.8 va 2.8-bo'limlar: 3-xonagacha mos).

> ## ⚠️ Avval buni o'qing
>
> - **Asosiy natija: UzRAG (1-bo'lim).** Uning relevantlik baholari (qrels) **faqat LLM'lar tomonidan** qo'yilgan
>   (Claude Opus 5 va Sonnet 5.5, keskin kelishmovchiliklarda Fable 5). Inson tekshiruvi o'tkazilmagan. Savollarni ham
>   LLM (Claude Opus 5.5) yozgan. Bu cheklovlar 1.11-bo'limda batafsil.
> - Har bir taqqoslash uchun juftlangan bootstrap 95% CI va (kerak joyda) Holm tuzatilgan p berilgan.
>   **CI 0 ni o'z ichiga olsa, farq "teng" deb yoziladi.**
> - Belebele matnlari FLORES-200'dan, NLLB ham shu ma'lumotda sozlangan (3.3-bo'lim). WebFAQ'ning ~46 % i qimor mavzusida va
>   har savolga bitta javob belgilangan.

**Mundarija:** 0. Muhit, protokol va tuzatishlar · 1. UzRAG (asosiy natija) · 2. Belebele va WebFAQ (run_A) ·
3. Tarjima, ikki tilli indeks va RAG (run_B) · 4. Xulosa · 5. Fayllar

---

## 0. Muhit, protokol va tuzatishlar

Bu hujjatdagi barcha raqamlar DGX Station'da qaytadan hisoblangan. Mac (M5 Max, MPS) natijalari faqat muhitni tekshirish uchun ishlatilgan. Ular matnda aniq belgilab keltiriladi ("Mac'da ...").

### 0.1 Apparat

| Qism | Qiymat |
|---|---|
| Mashina | `dgx-DGX-Station`, Ubuntu 24.04.2 LTS, yadro 6.11.0-21-generic, x86_64 |
| CPU | Intel Xeon E5-2698 v4 @ 2.20GHz: 1 soket, 20 yadro, 40 oqim |
| RAM | 251 GiB (`free -g`) |
| GPU | 4 × Tesla V100-DGXS-32GB (sm_70, 32768 MiB) |
| Drayver / CUDA | 580.173.02, drayver CUDA 13.0, torch build'i CUDA 12.6 (`cu126`) |

GPU'lar quyidagicha taqsimlangan (`muhit.env`, `DGX_KOCHIRISH.md` 3-bo'lim):

| GPU | Vazifa | Benchmark |
|---|---|---|
| GPU0 | ishlab turgan STT/TTS servisi | **tegilmagan** |
| GPU1 | barcha torch o'lchovlari: run_A, pool, run_B'ning torch qismi, run_C (UzRAG) | `UZ_GPU=1` |
| GPU2 | `ollama-bench` konteyneri (Ollama 0.33.3, 127.0.0.1:11435) | RAG |
| GPU3 | umumiy Ollama (11434) | **tegilmagan** |

GPU ajratish qoidasi `muhit_umumiy.sh` da yozilgan:
- `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES=$UZ_GPU`;
- tanlangan GPU'da boshqa hisoblash jarayoni bo'lsa, ish to'xtaydi (`UZ_GPU_FORCE=1` bundan mustasno).

Har bir ish boshlanganda GPU1 bo'sh bo'lgan: `=== muhit` sarlavhali 10 ta jurnalning hammasi `GPU=1` deb boshlanadi va o'sha paytda GPU1 xotirasidan atigi 10 MiB band. Ya'ni vaqt o'lchanadigan sinovlar boshlanganda GPU1'da boshqa jarayon bo'lmagan. Sinov davomida GPU'larni uzluksiz kuzatgan jurnal yo'q.

### 0.2 Dasturiy ta'minot va aniqlik

| Paket | DGX | Mac'da (taqqoslash uchun) |
|---|---|---|
| Python | 3.12.3 | 3.12.13 |
| torch | 2.14.1+cu126 | 2.15.0 (MPS) |
| transformers | 5.22.1 | 5.22.1 |
| sentence-transformers | 6.2.0 | 6.2.0 |
| mxbai-rerank | 0.1.6 | 0.1.6 |
| numpy / scikit-learn | 2.5.4 / 1.9.1 | — |

- **Hamma neyron model float32 da ishlagan.** DGX jurnallarida 929 ta `dtype:` qatori bor (`loglar/*.log` da 467 ta, `natija_A/`, `natija_uzrag/`, `natija_uzrag_v2/`, `natija_tutun/` dagi `.txt` larda 462 ta), hammasi `torch.float32`. float16 hech qayerda ishlatilmagan. bf16 faqat `UZ_EVAL_BF16=1` bilan va faqat apparat bf16'ni qo'llasa yoqiladi; V100'da (sm_70) u baribir o'chiq (`qurilma.py`).
- **TF32 o'chiq.** `muhit_umumiy.sh` `NVIDIA_TF32_OVERRIDE=0` ni o'rnatadi va `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE` ni olib tashlaydi. `qurilma.set_fp32_policy` esa `fp32_precision="ieee"` ni o'rnatadi. Natija JSON'larining `env` maydoni tekshirildi: `natija_A/`, `natija_uzrag/`, `natija_uzrag_v2/`, `natija_tutun/` dagi 53 ta JSON'dan 47 tasida `env` bor (qolgan 6 tasida yo'q: `natija_A/ikki_tilli_*.json` 5 ta va `natija_uzrag_v2/tahlil.json`). 47 tasining hammasida bir xil qiymatlar: `device_name=Tesla V100-DGXS-32GB`, `capability=sm_70`, `cuda_visible_devices=1`, `fp32_matmul=ieee`, `bf16_used=False`, Python va kutubxona versiyalari yuqoridagi jadvaldagidek.
- `muhit_dgx_freeze.txt` da flash-attn, xformers va megablocks yo'q. jina_v3 (va jina_v2_ml reranker) `use_flash_attn=False` bilan ishlaydi, mxbai esa `attn_implementation="sdpa"` bilan.
- **HF offline, commit'lar Mac bilan bir xil.** `modellar_mac.json` dagi 30 ta repo (75.52 GB) Mac'dagi commit SHA'larida yuklangan. Ular: 24 ta embedder va reranker repo'si, 3 ta NLLB hamda 3 ta yordamchi kod repo'si (`Alibaba-NLP/new-impl`, `jinaai/xlm-roberta-flash-implementation`, `nomic-ai/nomic-bert-2048`). Mac keshida bo'lmagani uchun `mixedbread-ai/mxbai-rerank-base-v2` manifestga kirmagan. `loglar/modellar.log` "Hammasi joyida: barcha repolar Mac'dagi commit'da, refs/main to'g'ri." deb tugaydi. `hf_cache` ham qayta tekshirildi: 30/30 repo'ning snapshot'i Mac commit'ida va manifestdagi barcha fayllar bor. `refs/main` 28 ta repo'da shu commit'ga ishora qiladi; qolgan 2 tasida (`Alibaba-NLP/gte-multilingual-base`, `unsloth/embeddinggemma-300m`) revision kodda pin qilingani uchun `refs/main` yozilmagan (manifestda `set_refs_main: false`). run_A, run_B va run_C `HF_HUB_OFFLINE=1` bilan ishlagan.
- Ollama: konteyner `ollama/ollama:0.33.3` (Mac bilan bir xil versiya). gemma4 digest'lari Mac'dagi bilan bir xil (`DGX_KOCHIRISH.md` dagi Mac digest'lari bilan solishtirildi): `gemma4:26b` `001e5dafc3c7…`, `gemma4:e4b` `dc35e8d9c606…` (`natija_rag/ollama_*_model.json`).

### 0.3 Testlar

Testlar CPU'da ishlaydi, model yuklanmaydi (`.venv/bin/python -m unittest discover -s tests`):

| Jurnal | Sana (fayl vaqti) | Testlar | Natija |
|---|---|---:|---|
| `loglar/testlar_dgx.txt` | 2026-11-06 | 340 | OK (3 tasi o'tkazib yuborilgan) |
| `loglar/testlar_dgx_8.txt` (oxirgisi) | 2026-11-12 | 380 | OK (3 tasi o'tkazib yuborilgan) |

Oraliq jurnallarda (`_2` … `_7`) testlar soni ketma-ket 342, 356, 356, 365, 374, 377 bo'lgan va hammasi o'tgan (har birida 3 tasi o'tkazib yuborilgan). O'tkazib yuborilgan 3 test:
- 2 tasi `TestRealNllb600M` (`NLLB_REAL_TEST=1` talab qiladi);
- 1 tasi `TestAnnotatorJS` (`osascript` faqat macOS'da bor).

### 0.4 Tutun sinovi (`uz_eval_sample.json`, 30 hujjat, 20 savol)

Sinov 2026-11-07 da GPU1'da offline o'tkazilgan (`loglar/tutun.log`, `natija_tutun/tutun.json`). 26 embedder (3 tasi leksik, 23 tasi neyron) va 7 reranker (arctic top-20 ustida) ishga tushirildi. Natija:
- XATO va NaN yo'q;
- 30 ta `dtype` qatorining hammasi `torch.float32`;
- skript "Tutun sinovi o'tdi" deb tugagan.

Mac bilan taqqoslash uchun Mac fayllari olindi: `natija_A_mac/sinov_sample_{emb,rr}.json`, `natija_embedding.json`, `natija_reranker.json`, `natija_qwen4b.json`, `natija_reranker_katta.json`. Ulardagi har bir model har bir savol bo'yicha solishtirildi: to'g'ri hujjat o'rni (`rank`) va `top3`.

| Guruh | Taqqoslangan modellar | Natija |
|---|---|---|
| Embedderlar (Mac fayli bor) | 19 ta: tfidf, bm25, bm25_stem, arctic, e5_instruct, qwen3_4b, e5_small_uz, gemma2, bge_m3, labse, me5_large, me5_base, gte_ml_base, granite_278m, jina_v3, gemma_300m, minilm_uz, nomic_v2_moe, arctic_m | 20/20 savolda `rank` va `top3` bir xil, nDCG@10 farqi 0. Istisno: tfidf eski `natija_embedding.json` bilan farq qiladi (0.5-bo'limga qarang); Mac'dagi yangi kod natijasi (`sinov_sample_emb.json`) bilan esa bir xil |
| Rerankerlar | 7 ta: bge, jina_v2_ml, gte_ml_rerank, qwen3_0.6b, mxbai_large, bge_gemma, qwen3_4b | 20/20 savolda bir xil |
| Mac per_query fayli yo'q | qwen3_0.6b (DGX 0.722; `DGX_KOCHIRISH.md` dagi Mac raqami ham 0.722), e5_small_uz_512, minilm_uz_512, qwen3_4b_off, qwen3_0.6b_off, gemma2_ret, e5_instruct_web | faqat DGX'da |

Tutun sinovidagi asosiy raqamlar (nDCG@10, DGX):

| Model | nDCG@10 |
|---|---:|
| bge_m3 | 0.982 |
| arctic | 0.957 |
| jina_v3 | 0.957 |
| qwen3_4b_off | 0.957 |
| e5_instruct | 0.945 |
| qwen3_4b | 0.938 |
| qwen3_0.6b | 0.722 |
| tfidf | 0.293 |
| arctic + bge | 0.982 |
| arctic + qwen3_4b | 0.957 |
| arctic + jina_v2_ml | 0.932 |
| arctic + qwen3_0.6b | 0.736 |
| arctic + mxbai_large | 0.688 |

20 savolda bitta savol nDCG@10'ga ko'pi bilan 0.05 qo'shadi. Shuning uchun bu jadval reyting emas, faqat muhit tekshiruvi.

### 0.5 Tuzatish: TF-IDF namunasidagi natija 0.347 -> 0.293

Eski Mac hisobotida (`natijalar_mac.md` 1-bo'lim, `natija_embedding.json`) `tfidf` nDCG@10 = 0.347 edi. Hozirgi kodda u 0.293.

- **Sabab.** `compare_uz_retrieval.evaluate_scores` ga `positive_only=True` qo'shilgan. TF-IDF va BM25 uchun bali ≤ 0 bo'lgan hujjatlar, ya'ni savol bilan birorta umumiy so'zi yo'q hujjatlar, endi reytingga kirmaydi. Ilgari bunday hujjatlar top-10 ni ixtiyoriy (bir xil ballar orasidagi) tartibda to'ldirib, to'g'ri hujjat tasodifan "topilgan" bo'lib qolishi mumkin edi.
- **Tekshiruv** (CPU'da qayta hisoblandi).
  - 20 savoldan 12 tasida to'g'ri hujjatning TF-IDF bali 0. Ular: q01, q03, q04, q05, q07, q08, q11, q12, q13, q14, q17, q19.
  - Eski natijada shulardan 3 tasi tasodifan top-10 ga tushgan: q01 (6-o'rin), q17 (7-o'rin), q19 (5-o'rin).
  - Uchalasi birga nDCG@10'ga 0.0538 qo'shgan: 0.3467 − 0.0538 = 0.2929.
  - Bali musbat 8 ta savolda eski va yangi o'rinlar bir xil.
  - Bali 0 bo'lgan hujjatlarning tartibi ixtiyoriy ekanini hozirgi kodning o'zi ko'rsatadi: `positive_only=False` bilan u 0.4025 beradi, eski 0.3467 ni emas. Ya'ni eski raqam bir xil ballar qanday tartiblanganiga bog'liq bo'lgan va uni hozirgi koddan aynan qayta hosil qilib bo'lmaydi.
- **O'zgargan metrikalar.** R@1 0.15 (o'zgarmagan), R@5 0.40 -> 0.35, R@10 0.55 -> 0.40, MRR@10 0.283 -> 0.257.
- **Mac va DGX'da natija bir xil.** Mac'dagi yangi kod (`natija_A_mac/sinov_sample_emb.json`) ham, DGX tutun sinovi ham 0.2929 beradi.
- **Katta to'plamlarga ta'siri** (eski Mac `natija_katta_*` va DGX `natija_A/*_emb.json`).
  - Belebele: tfidf 0.7363, barcha metrikalar o'zgarmagan.
  - WebFAQ: nDCG@10 0.6859 -> 0.6861 (3 xonada ikkalasi ham 0.686); R@10 0.8187 -> 0.8195 (1263 savoldan 1 tasi), MRR@10 0.6435 -> 0.6436.

### 0.6 Embedding batch hajmi va reranker OOM

**Embedder batch hajmi.** Standart `--emb-batch-size` 16. run_A bu parametrni bermaydi, shuning uchun Belebele va WebFAQ shu standart bilan hisoblangan (`natija_A/*_emb.json` da `emb_batch_size` maydoni hali yo'q edi). UzRAG'ning dastlabki (v1) sinovida (`loglar/uzrag_dastlabki.log`, 2026-11-07) 3 model batch 16 da float32'da 4 variantning hammasida OOM bergan:
- `qwen3_4b` va `qwen3_4b_off`: 4.00 GiB so'ragan, jarayon allaqachon 28.24 GiB band qilgan edi;
- `jina_v3`: bitta ajratmada 64.03 GiB so'ragan.

Sababi UzRAG'dagi uzun lex.uz moddalari. CPU'da tokenizer bilan hisoblandi (`uzrag_v1_lat`, 5885 hujjat):

| Tokenizer | Mediana | 99-persentil | Eng uzuni | > 4096 token |
|---|---:|---:|---:|---:|
| Qwen3 | 358 | 2292 | 21045 | 8 hujjat |
| jina_v3 | 229 | 1414 | 13048 | 3 hujjat |

qwen3 uchun `max_seq_length` 8192 ga cheklangan.

Shuning uchun bu 3 model UzRAG'da `--emb-batch-size 2` bilan ishlagan (`loglar/uzrag_dastlabki_bs2.log`, `run_C.sh` dagi `EMB_BS2`). Natija JSON'larida (`*_emb_bs2.json`) `emb_batch_size: 2` deb yozilgan. Qolgan barcha embedderlar batch 16 da ishlagan (v2 JSON'larida 20 ta neyron embedder uchun `emb_batch_size: 16`; v1 JSON'larida bu maydon hali yo'q edi).

**Batch hajmi ballarga ta'sir qiladimi?** Kod izohi (`embed_rank`) farq faqat float yaxlitlash darajasida deydi. Lekin bu 3 model uchun UzRAG'da batch 16 va batch 2 ni bevosita solishtirish imkoni bo'lmadi: batch 16 OOM bergani uchun taqqoslanadigan juftlik yo'q. Buni o'lchab ko'rilmagan deb hisoblash kerak. Batch 2 vaqtga ham ta'sir qiladi, shuning uchun bu 3 modelning UzRAG vaqtini batch 16 dagi modellar bilan bevosita solishtirib bo'lmaydi (masalan, `uzrag_v1_lat` da qwen3_4b batch 2 da 1986.6 s ishlagan).

**Reranker OOM'da avtomatik bo'lish.** run_C'dan boshlab `score_oom_safe` ishlatiladi: OOM bo'lsa, savolning nomzodlar ro'yxati ikkiga bo'linib, rekursiv qayta hisoblanadi. Bo'lishlar soni JSON'da `oom_splits` maydoniga yoziladi. UzRAG v2 natijalari (`natija_uzrag_v2/`; qolgan rerankerlarda — bge, jina_v2_ml, gte_ml_rerank, mxbai_large, bge_gemma — `oom_splits` = 0):

| Reranker | Variant | `oom_splits` |
|---|---|---:|
| qwen3_0.6b | lat | 17 |
| qwen3_0.6b | cyrQ | 22 |
| qwen3_0.6b | cyrD | 24 |
| qwen3_0.6b | cyr | 24 |
| qwen3_4b | lat (rr_slow) | 439 |

Kod izohiga ko'ra ballar o'zgarmaydi, chunki har bir juftlik alohida baholanadi (padding va attention mask), lekin vaqt oshadi. Bo'lish mexanizmi `tests/test_uzrag_v2.py` da soxta reranker bilan tekshirilgan. Haqiqiy modelda bo'lingan va bo'linmagan hisob solishtirilmagan.

**run_A, WebFAQ, qwen3_4b reranker.** Asosiy run_A'da bu model WebFAQ'da OOM bergan (`loglar/run_A.log` dagi XATO, "reranker (slow): webfaq_uzb" bosqichi). Keyin u alohida `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` bilan qayta ishga tushirilgan, batch o'sha 20 da qoldi (`loglar/run_A_qwen3_4b_webfaq.log`, `natija_A/webfaq_uzb_rr_qwen3_4b.json`). Natija: nDCG@10 0.901, 4813.5 s, xotira ~28.3 GB. Allokator sozlamasi ballarga ta'sir qilmaydi, faqat `mem_gb` ga ta'sir qilishi mumkin (`qurilma.env_info` izohi).

### 0.7 UzRAG v1: dastlabki sinov (izohlashsiz)

`natija_uzrag/` dagi v1 sinovida relevant hujjat faqat savolning manba hujjati deb olingan (ikkilik qrels). Bu izohlashdan oldingi dastlabki o'lchov. Asosiy UzRAG natijalari esa v2'da, darajali qrels bilan. Masalan, `uzrag_v1_lat` da (nDCG@10, faqat manba hujjat):

| Model | nDCG@10 |
|---|---:|
| arctic | 0.761 |
| bge_m3 | 0.760 |
| qwen3_4b_off (bs2) | 0.751 |
| arctic + bge | 0.826 |

Bu raqamlar v2 raqamlari bilan bevosita solishtirilmaydi, chunki relevantlik ta'rifi boshqa.

Lekin v1 DGX'da qayta ishlab chiqishni tekshirish uchun foydali. v1 va v2 korpuslari va savollari to'liq bir xil (4 variantning har birida 5885 hujjat, 1200 savol; id va matnlar bir xil). Ikki alohida ishga tushirishda (v1 2026-11-07/08; v2 run_C'da, 2026-11-10) 4 variantning hammasida natijalar har bir savol bo'yicha bir xil chiqdi:
- 26 embedder: 1200/1200 savolda `top3` bir xil;
- arctic + bge: 1200/1200 savolda `top3` bir xil.

Faqat `top3` solishtirildi, chunki v1 JSON'larida `top20` maydoni hali yo'q edi.

### 0.8 Mac va DGX: qayta ishlab chiqish

CUDA va Metal hisoblash yadrolari har xil, shuning uchun oxirgi raqamlarda farq bo'lishi kutilgan edi. run_A Mac'dagi run_A bilan solishtirildi (`natija_A_mac/` va `natija_A/`, 16 ta fayl, 207 ta (model, to'plam) yozuvi, shulardan 16 tasi reranker):
- 168 yozuvda har bir savol bo'yicha to'g'ri hujjat o'rni bir xil;
- qolgan 39 yozuvda (hammasi embedder) 900 yoki 1263 savoldan atigi 1-2 tasida o'rin farq qiladi;
- 16 reranker yozuvining hammasi har bir savolgacha bir xil;
- eng katta |Δ nDCG@10| = 7.7·10⁻⁵;
- 3 xonaga yaxlitlanganda barcha metrikalar (R@1, R@5, R@10, nDCG@10, MRR@10) 207 yozuvning hammasida Mac bilan bir xil.

Mac'dagi run_A to'liq tugamagani uchun 3 ta reranker natijasini solishtirib bo'lmaydi, ular faqat DGX'da bor: Belebele'da mxbai_large, WebFAQ'da bge_gemma va qwen3_4b.

Ya'ni float32 + IEEE fp32 sozlamasida DGX natijalari Mac'dagi bilan 3-xonagacha mos keladi. Maqoladagi barcha raqam va vaqtlar faqat DGX'dan olingan.

Yana bitta tuzatish RAG bo'limiga tegishli. run_B'dagi birinchi RAG o'tishida `ollama-bench` GPU'ni yo'qotib, CPU'da ishlagan. Bu natijalar `natija_rag_cpu/` ga ko'chirilgan va hisobotda ishlatilmaydi. Manba: sessiya xotira yozuvi va katalogning o'zi. Bilvosita dalil sifatida vaqtlar: masalan, `g26_closed` da bir savolga server vaqti `natija_rag_cpu/` da 2.42 s, `natija_rag/` da 0.23 s (`*_summary.json` dagi `mean_server_sec_per_q`).

---

## 1. UzRAG: mahalliy o'zbekcha to'plam (asosiy natija)

**Apparat:** DGX Station, Tesla V100-DGXS-32GB (benchmark GPU1, `sm_70`)  
**Muhit:** Python 3.12.3, torch 2.14.1+cu126, transformers 5.22.1, sentence-transformers 6.2.0, mxbai-rerank 0.1.6  
**Aniqlik (dtype):** barcha neyron modellar **float32**. `natija_uzrag_v2/*.txt` dagi barcha 116 ta dtype qatori `dtype: torch.float32` (12 tasida qo'shimcha `| emb batch: 2`), boshqa dtype yo'q. 13 ta natija JSON'ining hammasida `bf16_used: False`, `fp32_matmul: ieee` (TF32 o'chiq). float16 hech qayerda ishlatilmagan.  
**Ishga tushirish:** `run_C.sh`, `loglar/run_C.log`: 2026-11-10 15:35:47 da boshlangan, ertasi kuni (2026-11-11) 20:13:36 da `TAYYOR`. Jurnalda XATO yoki NaN yo'q.

> ### ⚠️ UzRAG bo'yicha eslatma
>
> 1. **Relevantlik baholarini faqat LLM'lar qo'ygan, inson tekshiruvi o'tkazilmagan** (foydalanuvchi qarori). Sifat faqat nazorat elementlari, ikki model kelishuvi va qayta baholash bilan o'lchangan (1.2-bo'lim).
> 2. **Savollarni ham LLM yozgan** (`claude-opus-5-5`), har savol bitta manba hujjatdan. Shuning uchun so'z mos kelishi manba
>    hujjat foydasiga ishlaydi.
> 3. 1200 savolda bitta savol o'rtacha nDCG@10 ga ko'pi bilan ~0.0008 qo'shadi. Har bir farq uchun manba-klaster bootstrap
>    95% CI va Holm tuzatilgan p berilgan. **CI 0 ni o'z ichiga olsa, farq "teng" deb yoziladi.**

---

### 1.1 To'plam

**Korpus: 5885 hujjat** (`data/uzrag/uzrag_v2_*.json`, `lex_moddalar.meta.json`, `wiki_bolaklar.meta.json`):

| Qism | Manba | Hujjatlar | Uzunlik (so'z, mediana / maks.) | Kirill nusxasi |
|---|---|---:|---|---|
| lex | lex.uz'dagi 12 ta normativ hujjat: Konstitutsiya (2023), Mehnat, Soliq, Fuqarolik (1- va 2-qism), Oila, Jinoyat, Ma'muriy javobgarlik, Yer, Uy-joy, Bojxona kodekslari va "Ta'lim to'g'risida" qonun. Har modda alohida hujjat (≥ 12 so'z) | 4445 | 98 / 5723 | **haqiqiy** (lex.uz'ning kirill sahifasi, element ID bo'yicha moslashtirilgan) |
| wiki | uz.wikipedia (`wikimedia/wikipedia 20231101.uz`, CC BY-SA 4.0), 300 maqola → bo'laklar (kamida 40 so'z; paragraflar 250 so'zga yetguncha birlashtiriladi, shuning uchun uzun paragrafli bo'lak 250 dan oshishi mumkin) | 1440 | 134 / 610 | transliteratsiya |

**Savollar: 1200 ta** = 600 manba hujjat × 2 uslub (lex'dan 300 va wiki'dan 300 manba):

| | rasmiy | so'zlashuv | Jami |
|---|---:|---:|---:|
| lex | 300 | 300 | 600 |
| wiki | 300 | 300 | 600 |
| Uzunlik (so'z, mediana [min–maks]) | 12 [6–19] | 8 [4–14] | |
| Manba hujjat bilan so'z kesishuvi¹ (o'rtacha) | 0.521 | 0.335 | |

¹ `overlap`: savoldagi (stem qilingan, BM25 tokenlari) so'zlarning manba hujjatda (sarlavha + matn) uchraydigan ulushi (`uzrag_savollar.py`).

**Savollar qanday yaratilgan.** Savollarni Claude Code subagentlari yozgan (`uzrag_claude.py`, prompt v4). Har 25 manbaga
avval qoralama agenti, keyin tanqidchi agent ishlagan. `savollar_claude_v4.jsonl` dagi barcha 1200 yozuvda
`model: claude-opus-5-5`. Tanqidchi 600 manbadan 103 tasini (17.2 %) tuzatgan (`critic_revised`). Har manbaga uchta matn
yozilgan: rasmiy savol, xuddi shu ehtiyojni so'zlashuv uslubida ifodalovchi savol va o'sha so'zlashuv savolining kirill
yozuvi. Promptda manbadagi o'ziga xos iboralarni ko'chirmaslik, modda raqami yoki hujjat nomini tilga olmaslik talab qilingan.

Ko'r-ko'rona audit (80 manba, `data/uzrag/claude/audit_80.json`):

| Tekshiruv | Natija |
|---|---|
| Javob manbada bor (rasmiy / so'zlashuv) | 79/80 "yes", 1/80 "partial" (ikkala uslubda ham, bir xil manba) |
| Ikki uslub bir xil narsani so'raydi | 66/80 "yes", 14/80 "mostly" |
| So'zlashuv savoli haqiqatan norasmiy | 71/80 "yes", 9/80 "weak" |
| Kirill imlosi to'g'ri va lotin bilan mos | 80/80 |
| Manbadagi iborani so'zma-so'z ko'chirgan | 9/80 |
| Hujjat yoki moddani tilga olgan | 1/80 |

**4 variant** (korpus, savollar va qrels bir xil, faqat yozuv farq qiladi):

| Variant | Savol | Hujjat |
|---|---|---|
| `lat` | lotin | lotin |
| `cyrQ` | **kirill** | lotin |
| `cyrD` | lotin | **kirill** |
| `cyr` | **kirill** | **kirill** |

Kirill savollar: rasmiy savol lotin savolning transliteratsiyasi (`uz_translit.to_cyr`, 600 ta). So'zlashuv savolini esa LLM
o'zi kirillda yozgan (ў/қ/ғ/ҳ bilan, 600 ta). Kirill hujjatlar: lex qismi lex.uz'ning haqiqiy kirill matni (4445), wiki qismi
transliteratsiya.

---

### 1.2 Relevantlik belgilash (qrels): faqat LLM izohlovchilar

**Izohlovchilar** (`uzrag_llm_izoh.py`, Message Batches API):
- **A = `claude-opus-5`**, **B = `claude-sonnet-5-5`**. Ikkalasi bir-biridan mustaqil ishlagan, rejim "juftlik" (bitta so'rov =
  bitta savol + bitta hujjat), `effort: low`, prompt v2 (`prompt_sha eabcf8a18f9b`). Fikrlash (thinking) yoqiq, temperature
  parametri yo'q, shuning uchun baholar to'liq deterministik emas.
- **`claude-opus-5-5` izohlovchi qilinmagan**, chunki barcha 1200 savolni u yozgan. O'z savoliga o'zi baho qo'ysa, o'ziga
  moyillik (self-preference) xavfi bor.
- **Hakam = `claude-fable-5`**, ko'r-ko'rona: A va B baholarini ko'rmaydi, prompt ham, sxema ham xuddi shu.

**Shkala** (`SYSTEM_PROMPT_PAIR`; inson izohlash vositasi bilan bir xil):
- **2**: hujjat savolga to'liq javob beradi (faqat shu hujjatdan javob berish mumkin);
- **1**: qisman yoki bog'liq. Mavzu shu, javobning bir qismi yoki yaqin ma'lumot bor, lekin to'liq javob emas;
- **0**: javob bermaydi (boshqa mavzu yoki yaqin mavzu, lekin so'ralgan ma'lumot yo'q).

Qoidalar: faqat shu hujjatga qarab baholash, tashqi bilim qo'shmaslik; savol uslubiga emas, axborot ehtiyojiga qarash;
yozuv (lotin yoki kirill) va hujjat uzunligi ahamiyatsiz.

#### 1.2.1 Sinov: guruhli yoki juftlik rejimi

20 tasodifiy savol, 244 (savol, hujjat) jufti. "Guruh" rejimida bitta so'rovda savol va uning pool'idagi barcha hujjatlar
beriladi, "juftlik" rejimida har juft alohida so'rov (`izoh_llm/A`, `izoh_llm/B`, `*_juftlik/sinov_xulosa.json`,
`izoh_llm/sinov_taqqos/`):

| Taqqoslash (244 juft) | Aniq mos kelish | κ (3 daraja, chiziqli) | κ (ikkilik, ≥ 1) |
|---|---:|---:|---:|
| A guruh ↔ A juftlik (bitta model, ikki rejim) | 0.934 | 0.867 | 0.847 |
| B guruh ↔ B juftlik | 0.926 | 0.839 | 0.755 |
| A ↔ B, guruh rejimi | 0.939 | 0.870 | 0.816 |
| **A ↔ B, juftlik rejimi** | **0.955** | **0.906** | **0.895** |

Juftlik rejimida ikki model orasidagi kelishuv yuqoriroq chiqdi. Guruh rejimi arzonroq bo'lardi: to'liq batch narxi bahosi
A uchun $34.09 va B uchun $13.62, juftlikda esa haqiqiy narx $55.53 va $21.64. Sinovdan keyin foydalanuvchi qimmatroq, lekin kelishuvi yuqoriroq **juftlik** rejimini tanlagan (2026-11-10).
Yakuniy izohlash ikkala turda ham shu rejimda qilingan.

#### 1.2.2 1-tur: asosiy pool

`data/uzrag/pool.jsonl`: **13 408 juft** (savolga 11.2 ta). Har savolga `lat` variantida 4 tizimning top-5 i (`bm25_stem`,
`bge_m3`, `e5_instruct`, `arctic`) va manba hujjat olingan. Bunga 300 ta salbiy nazorat jufti qo'shilgan (savol + shu sohadagi
tasodifiy, pool'da yo'q hujjat). Ular qrels'ga kirmaydi. Hammasi bo'lib 13 708 so'rov, 13 708 tasi ham `ok`.

**Nazorat elementlari** (`izoh_llm/A_juftlik/nazorat.json`, `B_juftlik/nazorat.json`):

| Nazorat | Kutilgan | A (`claude-opus-5`) | B (`claude-sonnet-5-5`) |
|---|---|---|---|
| Manba hujjat (1200) | 2 (kamida 1) | 2: 1176, 1: 24, **0: 0** | 2: 1131, 1: 66, **0: 3** |
| Tasodifiy hujjat (300) | 0 | **300/300 = 0** | **300/300 = 0** |
| Barcha pool juftlari (13 408), baholar taqsimoti | | 0: 10 791, 1: 1189, 2: 1428 | 0: 10 995, 1: 1080, 2: 1333 |

#### 1.2.3 2-tur: pool kengaytmasi

1-tur pool'i faqat `lat` reytinglaridan va 4 tizimdan tuzilgani uchun boshqa modellarning top-10 idagi hujjatlarning ko'pi
baholanmagan edi (1.10-bo'lim). Foydalanuvchi qarori bilan (2026-11-12) `uzrag_pool_kengaytir.py` quyidagicha ishlagan.
1-tur qrels bo'yicha har variantda darajali nDCG@10 ≥ 0.75 bo'lgan modellar olingan: `lat`'da 11 ta, `cyrQ`'da 3 ta,
`cyrD`'da 1 ta, `cyr`'da 1 ta (jami 16 ta). Ularning top-5 idagi **hali baholanmagan** juftlar `data/uzrag/pool2.jsonl` ga yozilgan:
**11 255 juft**, 1140 savolda. 13 ta (variant, model) tizimi yangi juft bergan. 1-tur tizimlari (`lat:arctic`, `lat:bge_m3`,
`lat:e5_instruct`) yangi juft bermagan. Juftlar variantlar bo'yicha (bir juft bir nechta variantga tegishli bo'lishi mumkin):
`lat` 6865, `cyrQ` 4775, `cyr` 1662, `cyrD` 1519.

Qo'shimcha nazorat: 200 ta yangi salbiy juft (allaqachon baholanganlari chiqarilgan) va 1-turdan 150 ta qayta baholash jufti
(yakuniy baho 0, 1 va 2 dan 50 tadan; model vaqt o'tishi bilan siljiganini tekshirish uchun). Hammasi bo'lib 11 605 so'rov,
11 605 tasi ham `ok` (`izoh_llm/A2_juftlik/nazorat.json`, `B2_juftlik/nazorat.json`):

| 2-tur nazorati | A | B |
|---|---|---|
| Tasodifiy hujjat (200), kutilgan 0 | **200/200 = 0** | **200/200 = 0** |
| Qayta baholash (150): o'zining 1-tur bahosi bilan aniq mos | **0.967** (±1 ichida: 1.000) | **0.940** (±1 ichida: 1.000) |
| Qayta baholash: yakuniy qrels bilan aniq mos | 0.927 | 0.933 |
| Yangi juftlar (11 255), baholar taqsimoti | 0: 10 605, 1: 600, 2: 50 | 0: 10 600, 1: 625, 2: 30 |

#### 1.2.4 Kelishuv va kelishmovchiliklarni hal qilish

| Qism | Juftlar | Aniq mos kelish | κ (3 daraja, chiziqli) | κ (ikkilik, ≥ 1) | \|A − B\| = 2 (hakamga) | \|A − B\| = 1 (min qoidasi) |
|---|---:|---:|---:|---:|---:|---:|
| 1-tur | 13 408 | 0.944 | **0.884** | 0.850 | 12 | 735 |
| 1-tur, manba juftlarisiz² | 12 208 | 0.943 | 0.748 | 0.741 | 9 | — |
| 2-tur (manba jufti yo'q) | 11 255 | 0.966 | **0.706** | 0.711 | 6 | 373 |
| **Birlashgan** | 24 663 | 0.954 | **0.860** | 0.825 | 18 | 1108 |
| Birlashgan, manba juftlarisiz² | 23 463 | 0.954 | 0.737 | 0.733 | 15 | — |

² Qo'shimcha hisob (`izoh_*_juftlik/izoh_*.json` dan, `uzrag_annotatsiya.cohen_kappa` bilan). Manba juftlarida deyarli hamma
baho 1 yoki 2, shuning uchun ular umumiy kappani ko'taradi. Haqiqiy qiyin holatlarni manbasiz kappa yaxshiroq ko'rsatadi.
2-turda kappa past, chunki u yerda relevant juftlar juda kam (A'da ≥ 1 ulushi 5.8 %): mos kelish yuqori (0.966) bo'lsa ham,
kam uchraydigan toifada kappa past chiqadi.

- **Hakam** (`claude-fable-5`, ko'r-ko'rona), faqat |A − B| = 2 bo'lgan juftlar:
  - 1-tur, 12 juft (`izoh_llm/hakam/hisobot.json`): A bilan 6, B bilan 4, ikkalasi bilan ham emas 2. Bu 12 juftning 3 tasi
    manba hujjat edi, ularga A 2, B 0 qo'ygan. Hakam uchalasiga 2 qo'ydi. Hakamsiz qrels'da 2 savolda birorta ham relevant hujjat
    yo'q edi (`izoh_llm/hakam/qrels_hakamsiz.json`). Yakuniy qrels'da hamma 1200 savolda kamida bitta relevant hujjat bor.
  - 2-tur, 6 juft (`izoh_llm/hakam2/hisobot.json`): A bilan 5, B bilan 1.
- **Qolgan 1108 kelishmovchilik** (|A − B| = 1) **minimum qoidasi** bilan hal qilingan, ya'ni pastroq baho olingan:
  949 ta (0, 1) jufti 0 bo'lgan, 159 ta (1, 2) jufti 1 bo'lgan.

**Xarajat** (Anthropic API):

| Bosqich | Model | Xarajat |
|---|---|---:|
| Sinov (20 savol, oddiy API): guruh A / B, juftlik A / B | opus-5 / sonnet-5-5 | $1.36 + $0.54 + $2.13 + $0.83 = **$4.87** |
| 1-tur (batch): A / B | opus-5 / sonnet-5-5 | $55.53 + $21.64 = **$77.17** |
| 1-tur hakami (12 juft) | fable-5 | **$0.21** |
| 2-tur (batch): A / B | opus-5 / sonnet-5-5 | $45.41 + $17.89 = **$63.30** |
| 2-tur hakami (6 juft) | fable-5 | **$0.11** |
| **Jami (izohlash)** | | **$145.66** |

Savollarni yaratish (Claude Code subagentlari) narxi hech qaysi faylda yozilmagan, shuning uchun jamiga kirmagan.

**Yakuniy qrels** (`data/uzrag/qrels.json`, sha256_16 `655dd4c06d4c731d`; meta `uzrag_v2_lat.json` da):
- **24 663 baholangan juft**, savolga o'rtacha 20.6 ta;
- baholar: 0: 21 971, **1: 1354**, **2: 1338**, ya'ni relevant (≥ 1) juftlar 2692 ta (10.9 %);
- savolga o'rtacha 2.24 relevant hujjat, eng ko'pi 17 ta; 1149 savolda kamida bitta "2" bor;
- manba hujjatning yakuniy bahosi: 2 baho 1131 ta, 1 baho 69 ta (min qoidasi tufayli);
- manbadan boshqa relevant hujjatlar: 1285 tasi "1", 207 tasi "2";
- soha bo'yicha relevant juftlar: lex'da 1844 ta (savolga 3.07), wiki'da 848 ta (savolga 1.41);
- turlar bo'yicha: 1-tur juftlaridan 904 tasi "1" va 1311 tasi "2"; 2-tur juftlaridan 450 tasi "1" va 27 tasi "2"
  (2-tur 477 ta yangi relevant juft topgan).

---

### 1.3 Metrika va statistika

- **nDCG@10 (darajali)**: chiziqli foyda (gain = baho 0/1/2, trec_eval/BEIR bilan bir xil). Ideal tartib savolning barcha
  baholangan hujjatlari bo'yicha tuziladi. **Baholanmagan hujjat = 0.**
- **R@10**: baho ≥ 1 bo'lgan hujjatlarning top-10 ga kirgan ulushi. **MRR@10**: birinchi baho ≥ 1 hujjatning teskari o'rni.
- **v1**: faqat manba hujjat relevant deb hisoblangan nDCG@10 (eski belgilash). Taqqoslash uchun `tahlil.md` da berilgan.
- **95% CI**: **manba-klaster bootstrap** (bir manbaning 2 savoli birga tanlanadi, n_boot = 2000, persentil). **p**: klaster
  darajasidagi ishora almashtirish (sign-flip) testi, n_perm = 10 000, ikki tomonlama. Bu testning eng kichik p qiymati
  ≈ 0.0001. **Holm** tuzatishi har bir taqqoslash oilasi ichida qilingan.
- **Pool to'liqligi**: **Judged@10**, ya'ni top-10 dagi baholangan hujjatlar ulushi (0 baho ham hisobga kiradi), va
  **condensed nDCG'@10** (Sakai 2007): baholanmagan hujjatlar saqlangan top-20 reytingdan olib tashlanib hisoblanadi.
- Reytinglar `run_C` paytida saqlangan top-20 dan **yakuniy qrels bilan qayta hisoblangan** (`uzrag_tahlil.py`).
  `run_C` 1-tur qrels bilan yozilgan, shuning uchun skript har model uchun "saqlangan nDCG@10 mos emas" ogohlantirishini
  chiqaradi. Bu kutilgan holat: reytinglar qrels'ga bog'liq emas.

---

### 1.4 Natijalar: `lat` (1200 savol, 600 manba, 33 konfiguratsiya)

Rerankerlar arctic'ning top-20 nomzodini qayta tartiblaydi (`arctic+<reranker>`).

| # | Konfiguratsiya | **nDCG@10** [95% CI] | R@10 | MRR@10 | Judged@10 | nDCG'@10 (cond.) | Eng yaxshidan farq [95% CI] | p (Holm) |
|---:|---|---|---:|---:|---:|---:|---|---:|
| 1 | `arctic+qwen3_4b` | **0.845 [0.828, 0.862]** | 0.873 | 0.893 | 0.82 | 0.848 | — | — |
| 2 | `arctic+bge` | **0.838 [0.821, 0.857]** | 0.865 | 0.892 | 0.84 | 0.841 | −0.006 [−0.015, +0.002] | 0.172 |
| 3 | `arctic+jina_v2_ml` | **0.810 [0.791, 0.829]** | 0.854 | 0.853 | 0.82 | 0.815 | −0.034 [−0.044, −0.025] | 0.003 |
| 4 | `arctic` | **0.776 [0.756, 0.798]** | 0.836 | 0.822 | 0.80 | 0.785 | −0.068 [−0.081, −0.056] | 0.003 |
| 5 | `bge_m3` | **0.775 [0.755, 0.797]** | 0.828 | 0.824 | 0.76 | 0.787 | −0.069 [−0.085, −0.054] | 0.003 |
| 6 | `qwen3_4b_off` | **0.765 [0.743, 0.789]** | 0.834 | 0.805 | 0.76 | 0.777 | −0.079 [−0.096, −0.064] | 0.003 |
| 7 | `arctic+bge_gemma` | **0.763 [0.742, 0.785]** | 0.838 | 0.798 | 0.81 | 0.771 | −0.081 [−0.093, −0.071] | 0.003 |
| 8 | `e5_instruct` | **0.758 [0.738, 0.781]** | 0.820 | 0.807 | 0.77 | 0.772 | −0.086 [−0.102, −0.071] | 0.003 |
| 9 | `e5_instruct_web` | **0.758 [0.737, 0.780]** | 0.819 | 0.804 | 0.75 | 0.770 | −0.087 [−0.102, −0.071] | 0.003 |
| 10 | `qwen3_4b` | **0.754 [0.732, 0.778]** | 0.824 | 0.792 | 0.75 | 0.766 | −0.090 [−0.107, −0.074] | 0.003 |
| 11 | `jina_v3` | **0.750 [0.728, 0.773]** | 0.820 | 0.787 | 0.73 | 0.763 | −0.095 [−0.111, −0.080] | 0.003 |
| 12 | `arctic+qwen3_0.6b` | **0.726 [0.703, 0.749]** | 0.819 | 0.751 | 0.78 | 0.744 | −0.118 [−0.132, −0.105] | 0.003 |
| 13 | `arctic+mxbai_large` | **0.710 [0.687, 0.734]** | 0.817 | 0.730 | 0.77 | 0.729 | −0.134 [−0.149, −0.120] | 0.003 |
| 14 | `me5_large` | **0.699 [0.674, 0.724]** | 0.760 | 0.745 | 0.59 | 0.731 | −0.146 [−0.164, −0.128] | 0.003 |
| 15 | `nomic_v2_moe` | **0.693 [0.668, 0.719]** | 0.760 | 0.732 | 0.63 | 0.722 | −0.151 [−0.167, −0.135] | 0.003 |
| 16 | `arctic+gte_ml_rerank` | **0.667 [0.643, 0.693]** | 0.793 | 0.687 | 0.75 | 0.699 | −0.177 [−0.194, −0.160] | 0.003 |
| 17 | `me5_base` | **0.637 [0.609, 0.666]** | 0.714 | 0.676 | 0.50 | 0.687 | −0.208 [−0.229, −0.187] | 0.003 |
| 18 | `bm25_stem` | **0.614 [0.588, 0.642]** | 0.698 | 0.633 | 0.63 | 0.635 | −0.230 [−0.251, −0.210] | 0.003 |
| 19 | `e5_small_uz_512` | **0.554 [0.523, 0.586]** | 0.644 | 0.578 | 0.44 | 0.604 | −0.291 [−0.315, −0.267] | 0.003 |
| 20 | `qwen3_0.6b_off` | **0.549 [0.519, 0.580]** | 0.641 | 0.569 | 0.45 | 0.592 | −0.295 [−0.318, −0.273] | 0.003 |
| 21 | `qwen3_0.6b` | **0.549 [0.519, 0.579]** | 0.641 | 0.570 | 0.45 | 0.593 | −0.296 [−0.318, −0.273] | 0.003 |
| 22 | `gemma2_ret` | **0.547 [0.516, 0.579]** | 0.634 | 0.560 | 0.43 | 0.594 | −0.297 [−0.321, −0.274] | 0.003 |
| 23 | `labse` | **0.544 [0.517, 0.571]** | 0.643 | 0.576 | 0.37 | 0.629 | −0.300 [−0.324, −0.277] | 0.003 |
| 24 | `gte_ml_base` | **0.539 [0.510, 0.571]** | 0.641 | 0.552 | 0.46 | 0.586 | −0.305 [−0.328, −0.282] | 0.003 |
| 25 | `e5_small_uz` | **0.535 [0.505, 0.565]** | 0.639 | 0.553 | 0.44 | 0.582 | −0.310 [−0.334, −0.287] | 0.003 |
| 26 | `gemma2` | **0.531 [0.500, 0.563]** | 0.626 | 0.541 | 0.41 | 0.579 | −0.314 [−0.337, −0.290] | 0.003 |
| 27 | `bm25` | **0.505 [0.477, 0.534]** | 0.595 | 0.525 | 0.42 | 0.550 | −0.339 [−0.362, −0.316] | 0.003 |
| 28 | `gemma_300m` | **0.494 [0.462, 0.528]** | 0.583 | 0.500 | 0.40 | 0.542 | −0.351 [−0.375, −0.326] | 0.003 |
| 29 | `granite_278m` | **0.488 [0.457, 0.520]** | 0.571 | 0.501 | 0.38 | 0.544 | −0.356 [−0.381, −0.332] | 0.003 |
| 30 | `arctic_m` | **0.481 [0.450, 0.514]** | 0.571 | 0.491 | 0.38 | 0.534 | −0.363 [−0.388, −0.339] | 0.003 |
| 31 | `tfidf` | **0.459 [0.433, 0.487]** | 0.566 | 0.468 | 0.38 | 0.528 | −0.385 [−0.409, −0.363] | 0.003 |
| 32 | `minilm_uz` | **0.311 [0.283, 0.338]** | 0.414 | 0.306 | 0.23 | 0.383 | −0.534 [−0.558, −0.509] | 0.003 |
| 33 | `minilm_uz_512` | **0.263 [0.237, 0.291]** | 0.353 | 0.265 | 0.19 | 0.338 | −0.582 [−0.608, −0.557] | 0.003 |

Suffikslar (`compare_uz_retrieval.py`): `_off` = Qwen'ning rasmiy retrieval ko'rsatmasi; `_web` = e5 model kartasidagi umumiy
"web search" ko'rsatmasi; `_ret` = embeddinggemma'ning `Retrieval-query/document` promptlari; `_512` = 192 o'rniga 512 tokenli
kesish. Kendall τ-b: v2 va v1 reytinglari 0.955, v2 va condensed reytinglari 0.958 (`tahlil.md`).

**Juftlab taqqoslash, `lat`** (qo'shimcha hisob, `uzrag_tahlil` funksiyalari bilan; Holm shu 18 ta taqqoslash oilasi ichida):

| Taqqoslash | Δ nDCG@10 | 95% CI | Yaxshi / yomon savollar | p (Holm) | Xulosa |
|---|---:|---|---|---:|---|
| `arctic+qwen3_4b` − `arctic+bge` | +0.006 | [−0.002, +0.015] | 250 / 221 | 0.861 | **teng** |
| `arctic+bge` − `arctic+jina_v2_ml` | +0.028 | [+0.020, +0.037] | 312 / 173 | 0.002 | bge yaxshi |
| `bge_m3` − `arctic` | −0.001 | [−0.015, +0.012] | 264 / 307 | 1.000 | **teng** |
| `qwen3_4b_off` − `arctic` | −0.011 | [−0.029, +0.005] | 299 / 345 | 0.861 | **teng** |
| `e5_instruct` − `arctic` | −0.018 | [−0.032, −0.005] | 252 / 349 | 0.054 | CI 0 dan past, lekin Holm'dan keyin p > 0.05 |
| `qwen3_4b` − `arctic` | −0.022 | [−0.039, −0.005] | 294 / 350 | 0.082 | xuddi shunday |
| `jina_v3` − `arctic` | −0.027 | [−0.041, −0.013] | 252 / 366 | 0.002 | arctic'dan past |
| `qwen3_4b_off` − `qwen3_4b` (prompt) | +0.011 | [+0.005, +0.017] | 204 / 164 | 0.004 | rasmiy prompt biroz yaxshi |
| `qwen3_0.6b_off` − `qwen3_0.6b` (prompt) | +0.001 | [−0.005, +0.006] | 150 / 152 | 1.000 | teng |
| `e5_instruct_web` − `e5_instruct` (prompt) | −0.000 | [−0.005, +0.004] | 142 / 186 | 1.000 | teng |
| `gemma2_ret` − `gemma2` (prompt) | +0.016 | [+0.010, +0.022] | 215 / 127 | 0.002 | retrieval prompt yaxshi |
| `e5_small_uz_512` − `e5_small_uz` (kesish) | +0.019 | [+0.006, +0.032] | 281 / 195 | 0.024 | 512 token yaxshi |
| `minilm_uz_512` − `minilm_uz` (kesish) | −0.048 | [−0.062, −0.033] | 147 / 268 | 0.002 | 512 token yomon |
| `bm25_stem` − `bm25` | +0.109 | [+0.093, +0.125] | 445 / 194 | 0.002 | stem katta foyda |
| `bm25_stem` − `e5_small_uz` | +0.080 | [+0.057, +0.103] | 472 / 295 | 0.002 | BM25 + stem o'zbekcha fine-tune modeldan yaxshi |
| `bm25_stem` − `gemma2` | +0.084 | [+0.063, +0.104] | 448 / 261 | 0.002 | xuddi shunday |
| `me5_large` − `me5_base` | +0.062 | [+0.046, +0.078] | 433 / 203 | 0.002 | |
| `arctic` − `arctic_m` | +0.295 | [+0.273, +0.319] | 736 / 67 | 0.002 | |

**Xulosa (`lat`):**
- Eng yaxshi ikki konfiguratsiya, **`arctic+qwen3_4b` (0.845) va `arctic+bge` (0.838), amalda teng**: farq +0.006
  [−0.002, +0.015]. qwen3_4b reranker esa ~45 marta sekin (1.9-bo'lim).
- Rerankersiz embedderlarda **`arctic` ≈ `bge_m3` ≈ `qwen3_4b_off`** (0.765–0.776, farqlar CI ichida). `e5_instruct` va
  `qwen3_4b` arctic'dan ~0.02 past, lekin Holm'dan keyin bu chegaraviy (p 0.05–0.08).
- `bm25_stem` (0.614) bir qator neyron modellardan ishonchli yuqori: `e5_small_uz` (+0.080 [+0.057, +0.103]), `gemma2`
  (+0.084 [+0.063, +0.104]), `labse` (+0.070 [+0.045, +0.096]) va `qwen3_0.6b` (+0.066 [+0.045, +0.086]). Oxirgi ikkisi
  yuqoridagi 18 talik oilaga kirmagan; ularning xom p qiymati ≈ 0.0001, ya'ni 20 talik oilada Holm bilan ham p < 0.01.

---

### 1.5 Variantlar bo'yicha nDCG@10 (qavsda variant ichidagi o'rin)

Sekin rerankerlar (`qwen3_4b`, `bge_gemma`, `mxbai_large`) faqat `lat`'da ishlatilgan (1.11-bo'lim).

| Konfiguratsiya | lat | cyrQ | cyrD | cyr |
|---|---:|---:|---:|---:|
| `arctic+qwen3_4b` | 0.845 (1) | — | — | — |
| `arctic+bge` | 0.838 (2) | **0.803 (1)** | **0.757 (1)** | **0.781 (1)** |
| `arctic+jina_v2_ml` | 0.810 (3) | 0.703 (6) | 0.629 (9) | 0.670 (8) |
| `arctic` | 0.776 (4) | 0.725 (5) | 0.710 (4) | 0.726 (5) |
| `bge_m3` | 0.775 (5) | 0.746 (3) | 0.698 (5) | 0.733 (3) |
| `qwen3_4b_off` | 0.765 (6) | 0.749 (2) | 0.733 (2) | 0.733 (2) |
| `arctic+bge_gemma` | 0.763 (7) | — | — | — |
| `e5_instruct` | 0.758 (8) | 0.643 (8) | 0.650 (7) | 0.657 (9) |
| `qwen3_4b` | 0.754 (10) | 0.739 (4) | 0.723 (3) | 0.726 (4) |
| `jina_v3` | 0.750 (11) | 0.472 (19) | 0.498 (17) | 0.452 (23) |
| `arctic+qwen3_0.6b` | 0.726 (12) | 0.653 (7) | 0.663 (6) | 0.706 (6) |
| `arctic+mxbai_large` | 0.710 (13) | — | — | — |
| `me5_large` | 0.699 (14) | 0.489 (18) | 0.595 (12) | 0.491 (21) |
| `nomic_v2_moe` | 0.693 (15) | 0.536 (12) | 0.516 (13) | 0.585 (13) |
| `arctic+gte_ml_rerank` | 0.667 (16) | 0.626 (10) | 0.605 (11) | 0.697 (7) |
| `bm25_stem` | 0.614 (18) | 0.616 (11) | 0.611 (10) | 0.617 (11) |
| `gte_ml_base` | 0.539 (24) | 0.527 (13) | 0.471 (19) | 0.613 (12) |
| `gemma2` | 0.531 (26) | 0.498 (17) | 0.489 (18) | 0.527 (15) |

Kirill variantlarining uchalasida ham `arctic+bge` birinchi va ikkinchi o'rindan ishonchli ajralgan: `cyrQ` −0.054
[−0.072, −0.036], `cyrD` −0.024 [−0.042, −0.006], `cyr` −0.048 [−0.068, −0.029] (`tahlil.md`; uchalasida ham 2-o'rinda
`qwen3_4b_off`). Rerankersiz embedderlarda kirill variantlarida `qwen3_4b_off` 2-o'ringa chiqadi. `cyrQ` va `cyr`'da
`qwen3_4b_off`, `bge_m3` va `qwen3_4b` arctic'dan oldinda turadi, arctic 5-o'ringa tushadi. `cyrD`'da esa `qwen3_4b_off` va
`qwen3_4b` oldinda, arctic 4-o'rinda, `bge_m3` 5-o'rinda. Bu o'rinlar orasidagi farqlarning ishonchliligi bu yerda
tekshirilmagan. Har bir variantning to'liq jadvali (CI, Judged@10, condensed bilan) `natija_uzrag_v2/tahlil.md` da.

---

### 1.6 Uslub (rasmiy / so'zlashuv) va soha (lex / wiki), `lat`

| Konfiguratsiya | lex (600) | wiki (600) | rasmiy (600) | so'zlashuv (600) | **rasmiy − so'zlashuv**³ [95% CI] |
|---|---|---|---|---|---|
| `arctic+qwen3_4b` | 0.716 [0.689, 0.740] | 0.973 [0.964, 0.982] | 0.905 [0.891, 0.919] | 0.784 [0.760, 0.810] | +0.120 [+0.097, +0.144] |
| `arctic+bge` | 0.711 [0.683, 0.737] | 0.965 [0.954, 0.975] | 0.898 [0.883, 0.913] | 0.779 [0.754, 0.805] | +0.119 [+0.096, +0.142] |
| `arctic+jina_v2_ml` | 0.660 [0.632, 0.687] | 0.960 [0.949, 0.969] | 0.876 [0.860, 0.892] | 0.744 [0.718, 0.772] | +0.131 [+0.108, +0.155] |
| `arctic` | 0.628 [0.597, 0.656] | 0.925 [0.910, 0.939] | 0.839 [0.820, 0.859] | 0.713 [0.685, 0.742] | +0.126 [+0.102, +0.150] |
| `bge_m3` | 0.617 [0.585, 0.646] | 0.933 [0.918, 0.947] | 0.840 [0.821, 0.859] | 0.710 [0.682, 0.740] | +0.130 [+0.105, +0.154] |
| `qwen3_4b_off` | 0.619 [0.588, 0.650] | 0.912 [0.895, 0.929] | 0.810 [0.790, 0.832] | 0.720 [0.691, 0.749] | +0.090 [+0.068, +0.114] |
| `e5_instruct` | 0.591 [0.559, 0.621] | 0.925 [0.908, 0.941] | 0.813 [0.792, 0.833] | 0.704 [0.677, 0.732] | +0.109 [+0.085, +0.133] |
| `jina_v3` | 0.593 [0.563, 0.623] | 0.906 [0.889, 0.923] | 0.826 [0.806, 0.847] | 0.673 [0.643, 0.704] | +0.153 [+0.128, +0.179] |
| `me5_large` | 0.491 [0.456, 0.524] | 0.906 [0.887, 0.924] | 0.761 [0.736, 0.786] | 0.637 [0.607, 0.669] | +0.124 [+0.100, +0.148] |
| `gemma2` | 0.228 [0.199, 0.260] | 0.834 [0.808, 0.856] | 0.557 [0.524, 0.591] | 0.505 [0.472, 0.539] | +0.052 [+0.028, +0.078] |
| `bm25_stem` | 0.383 [0.352, 0.413] | 0.846 [0.821, 0.869] | 0.718 [0.691, 0.744] | 0.511 [0.477, 0.546] | +0.207 [+0.180, +0.238] |
| `bm25` | 0.262 [0.236, 0.288] | 0.749 [0.719, 0.777] | 0.615 [0.584, 0.644] | 0.396 [0.363, 0.430] | +0.219 [+0.186, +0.250] |
| `tfidf` | 0.231 [0.206, 0.257] | 0.687 [0.655, 0.719] | 0.563 [0.533, 0.594] | 0.356 [0.325, 0.388] | +0.207 [+0.178, +0.237] |

³ Qo'shimcha hisob: har manba bo'yicha juftlangan farq (o'sha manbaning rasmiy savoli minus so'zlashuv savoli), 600 klaster
bootstrap. Hammasida sign-flip p ≈ 0.0001.

- **So'zlashuv savollari barcha modellarda ishonchli qiyinroq.** Eng yaxshi modellarda farq ~0.12, leksik modellarda ~0.21,
  eng kichigi `gemma2` da (+0.052). Bu farqning bir qismi so'z kesishuvidan kelishi mumkin: rasmiy savollar manbaga
  leksik jihatdan yaqinroq (o'rtacha kesishuv 0.521, so'zlashuvda 0.335).
- **lex wiki'dan ancha qiyin** (eng yaxshi model: 0.716 va 0.973). lex savollarida relevant hujjat ko'proq (savolga 3.07,
  wiki'da 1.41) va ularning ko'pi "1" (qisman): lex'da 1167 ta "1" va 677 ta "2". Shu sababli ideal DCG yuqori, kodekslar
  orasida bir-biriga o'xshash moddalar ham ko'p. lex va wiki turli savol to'plamlari, shuning uchun ular orasidagi farq
  juftlanmagan (faqat alohida CI'lar berilgan).

---

### 1.7 Yozuv barqarorligi: variant minus `lat` (juftlangan, bir xil savollar)

Holm barcha 90 ta (model × variant) taqqoslash oilasi ichida (`tahlil.md`). Condensed farq Judged@10 ning `lat`'dagi ustunligini
chiqarib tashlab tekshiradi, chunki pool asosan `lat` reytinglaridan tuzilgan.

| Model | lat | cyrQ − lat [95% CI] | cyrD − lat [95% CI] | cyr − lat [95% CI] | cyr − lat, condensed [95% CI] |
|---|---:|---|---|---|---|
| `jina_v3` | 0.750 | −0.277 [−0.301, −0.254] | −0.252 [−0.276, −0.228] | **−0.297** [−0.322, −0.274] | −0.255 [−0.279, −0.232] |
| `me5_base` | 0.637 | **−0.259** [−0.283, −0.236] | −0.173 [−0.196, −0.151] | −0.214 [−0.237, −0.190] | −0.192 [−0.216, −0.169] |
| `me5_large` | 0.699 | −0.210 [−0.231, −0.189] | −0.104 [−0.121, −0.086] | −0.208 [−0.230, −0.185] | −0.177 [−0.199, −0.154] |
| `arctic+jina_v2_ml` | 0.810 | −0.107 [−0.124, −0.090] | −0.181 [−0.198, −0.164] | −0.140 [−0.158, −0.123] | −0.105 [−0.122, −0.089] |
| `nomic_v2_moe` | 0.693 | −0.158 [−0.179, −0.139] | −0.178 [−0.198, −0.159] | −0.108 [−0.125, −0.092] | −0.092 [−0.108, −0.077] |
| `e5_instruct` | 0.758 | −0.115 [−0.134, −0.098] | −0.108 [−0.123, −0.093] | −0.102 [−0.118, −0.085] | −0.079 [−0.095, −0.064] |
| `arctic+bge` | 0.838 | −0.036 [−0.050, −0.022] | −0.081 [−0.095, −0.068] | −0.058 [−0.073, −0.044] | −0.054 [−0.069, −0.040] |
| `arctic` | 0.776 | −0.051 [−0.064, −0.037] | −0.066 [−0.079, −0.054] | −0.051 [−0.064, −0.037] | −0.035 [−0.049, −0.022] |
| `bge_m3` | 0.775 | −0.029 [−0.043, −0.015] | −0.077 [−0.091, −0.063] | −0.042 [−0.057, −0.028] | −0.029 [−0.043, −0.016] |
| `qwen3_4b_off` | 0.765 | −0.016 [−0.028, −0.005] | −0.032 [−0.042, −0.023] | −0.033 [−0.046, −0.020] | −0.025 [−0.038, −0.013] |
| `qwen3_4b` | 0.754 | −0.015 [−0.027, −0.003] | −0.031 [−0.041, −0.022] | −0.028 [−0.041, −0.016] | −0.018 [−0.030, −0.005] |
| `gemma2` | 0.531 | −0.033 [−0.048, −0.019] | −0.042 [−0.056, −0.028] | −0.004 [−0.019, +0.011] | −0.004 [−0.021, +0.013] |
| `gemma_300m` | 0.494 | −0.033 [−0.048, −0.017] | −0.052 [−0.064, −0.040] | +0.006 [−0.010, +0.023] | +0.007 [−0.010, +0.024] |
| `bm25_stem` | 0.614 | +0.002 [−0.007, +0.011] | −0.004 [−0.008, −0.001] | +0.003 [−0.006, +0.011] | +0.005 [−0.003, +0.014] |
| `bm25` | 0.505 | −0.000 [−0.009, +0.008] | −0.002 [−0.006, +0.000] | +0.001 [−0.007, +0.008] | +0.004 [−0.004, +0.011] |
| `tfidf` | 0.459 | −0.006 [−0.013, +0.002] | −0.005 [−0.009, −0.002] | +0.001 [−0.006, +0.008] | +0.004 [−0.002, +0.011] |
| `arctic+gte_ml_rerank` | 0.667 | −0.042 [−0.057, −0.026] | −0.062 [−0.079, −0.046] | **+0.030** [+0.014, +0.045] | +0.029 [+0.015, +0.043] |
| `gte_ml_base` | 0.539 | −0.012 [−0.030, +0.005] | −0.069 [−0.085, −0.052] | **+0.073** [+0.053, +0.092] | +0.074 [+0.053, +0.092] |

Asosiy kuzatuvlar:
- **Eng katta yo'qotish `jina_v3` da** (−0.25…−0.30) va **`me5_base` / `me5_large` da** (−0.10…−0.26). `lat`'da 11-o'rinda
  turgan `jina_v3` `cyr`'da 23-o'ringa tushadi. Condensed farq ham katta (`cyr`'da −0.255), demak bu asosan pool artefakti emas.
- **Eng barqaror kuchli modellar: `qwen3_4b` / `qwen3_4b_off`** (−0.015…−0.033). `bge_m3` (−0.029…−0.077) va `arctic`
  (−0.051…−0.066) ko'proq yo'qotadi: `bge_m3` `cyrQ` va `cyr`'da arctic'dan kamroq, `cyrD`'da esa ko'proq yo'qotadi.
- **`bm25`, `bm25_stem`, `tfidf` deyarli o'zgarmaydi** (farqlar ±0.006 ichida). Ularda kirill→lotin normallash bor. `cyrD`'da
  −0.002…−0.005 lik kichik farq bor: Holm'dan keyin faqat `tfidf` da ishonchli (−0.005 [−0.009, −0.002], Holm p 0.009);
  `bm25_stem` da CI 0 dan past (−0.004 [−0.008, −0.001]), lekin Holm p 0.099; `bm25` da CI 0 ni o'z ichiga oladi. Sababi haqiqiy
  kirill lex matni lotin nusxasidan biroz farq qilishi bo'lishi mumkin, lekin bu tekshirilmagan.
- **`gemma2` va `gemma_300m` da faqat yozuvlar aralash bo'lsa yo'qotish bor** (`cyrQ`, `cyrD`, −0.03…−0.05). Savol ham,
  hujjat ham kirill bo'lsa (`cyr`), farq yo'q.
- **`gte_ml_base` `cyr`'da `lat`'dan yaxshi** (+0.073 [+0.053, +0.092]), lekin `cyrD`'da yomon (−0.069). Uning reranker
  "egizagi" `gte_ml_rerank` ham `cyr`'da +0.030. Demak bu modellar savol va hujjat ikkalasi kirill bo'lganda lotindagidan
  yaxshiroq ishlaydi.
- 90 taqqoslashning 73 tasida Holm p < 0.05. Ishonchli **musbat** farq faqat `gte_ml_base` va `arctic+gte_ml_rerank` da,
  ikkalasi ham `cyr`'da (Holm p 0.009).

---

### 1.8 Rerankerlar: arctic ustida foyda yoki zarar

Qo'shimcha hisob: `arctic+<reranker>` minus `arctic`, juftlangan. Holm har variant ichidagi rerankerlar oilasida.

| Reranker | lat Δ [95% CI] (yaxshi / yomon) | cyrQ Δ [95% CI] | cyrD Δ [95% CI] | cyr Δ [95% CI] |
|---|---|---|---|---|
| `qwen3_4b` (Qwen3-Reranker-4B) | **+0.068** [+0.056, +0.081] (419 / 159) | — | — | — |
| `bge` (bge-reranker-v2-m3) | **+0.062** [+0.050, +0.075] (390 / 162) | **+0.077** [+0.064, +0.090] | **+0.047** [+0.034, +0.060] | **+0.055** [+0.041, +0.068] |
| `jina_v2_ml` | **+0.034** [+0.022, +0.047] (363 / 224) | −0.022 [−0.038, −0.007] | −0.081 [−0.098, −0.065] | −0.056 [−0.072, −0.039] |
| `bge_gemma` | −0.013 [−0.027, +0.000] (280 / 345), p Holm 0.063 | — | — | — |
| `qwen3_0.6b` (Qwen3-Reranker-0.6B) | −0.050 [−0.065, −0.035] (249 / 420) | −0.073 [−0.091, −0.056] | −0.048 [−0.065, −0.031] | −0.020 [−0.035, −0.005] |
| `mxbai_large` (mxbai-rerank-large-v2) | −0.066 [−0.081, −0.051] (219 / 453) | — | — | — |
| `gte_ml_rerank` | −0.109 [−0.126, −0.092] (187 / 528) | −0.100 [−0.118, −0.083] | −0.106 [−0.123, −0.089] | −0.029 [−0.046, −0.013] |

`bge_gemma` dan boshqa barcha farqlarda Holm p < 0.01.

- **`bge` 4 variantning hammasida ishonchli foyda beradi** (+0.047…+0.077) va kirill variantlarida sinalgan rerankerlar
  ichida yagona foydali reranker.
- **`qwen3_4b`** `lat`'da `bge` bilan teng (1.4-bo'lim), lekin ~45 marta sekin. Kirill variantlarida sinalmagan.
- **`jina_v2_ml`** faqat `lat`'da yordam beradi, kirill bor joyda arctic'ni yomonlashtiradi.
- **`qwen3_0.6b`, `mxbai_large`, `gte_ml_rerank`** arctic'ni sinalgan barcha variantlarda ishonchli yomonlashtiradi
  (`mxbai_large` faqat `lat`'da sinalgan). **`bge_gemma`** teng yoki biroz salbiy (CI yuqori chegarasi +0.000).
- Condensed nDCG'@10 bo'yicha ham barcha farqlarning ishorasi bir xil (qo'shimcha hisob; masalan `lat`'da `bge` +0.056
  [+0.044, +0.068], `qwen3_4b` +0.063 [+0.051, +0.076]).

---

### 1.9 Vaqt (`lat`, GPU1, float32)

Embedder: 5885 hujjat + 1200 savolni kodlash vaqti (warm-up va model yuklash kirmaydi; `bm25`/`tfidf` uchun indekslash va
qidiruv vaqti). Reranker: 1200 × 20 = 24 000 juft (`natija_uzrag_v2/uzrag_v2_lat_*.json`, `seconds`).

| Embedder | Vaqt (s) | batch | | Embedder | Vaqt (s) | batch |
|---|---:|---:|---|---|---:|---:|
| `bm25` / `bm25_stem` | 5.3 / 5.7 | — | | `nomic_v2_moe` | 66.9 | 16 |
| `e5_small_uz` / `minilm_uz` | 9.8 / 9.9 | 16 | | `gemma_300m` | 95.1 | 16 |
| `e5_small_uz_512` / `minilm_uz_512` | 15.3 / 15.4 | 16 | | `me5_large` / `e5_instruct` / `e5_instruct_web` | 102.2 / 102.3 / 102.9 | 16 |
| `tfidf` | 18.3 | — | | `bge_m3` / `arctic` | 141.3 / 141.6 | 16 |
| `labse` / `granite_278m` / `me5_base` | 32.0 / 33.4 / 33.7 | 16 | | `gemma2` (va `_ret`) | 145.7 | 16 |
| `gte_ml_base` / `arctic_m` | 60.8 / 61.2 | 16 | | `qwen3_0.6b` (va `_off`) | 353.7 / 353.6 | 16 |
| | | | | `jina_v3`⁴ | 433.6 | **2** |
| | | | | `qwen3_4b` / `qwen3_4b_off`⁴ | 1990.7 / 1988.5 | **2** |

⁴ float32 da batch 16 bilan OOM bergani uchun batch 2 bilan ishlatilgan (`run_C.sh`). Shuning uchun vaqt ham oshgan.

| Reranker (arctic top-20) | Vaqt (s) | ≈ 1 savolga | GPU xotira⁵ (GB) | OOM bo'linishlari⁶ |
|---|---:|---:|---:|---:|
| `jina_v2_ml` | 423.6 | 0.35 s | 9.7 | 0 |
| `gte_ml_rerank` | 477.2 | 0.40 s | 4.5 | 0 |
| `bge` | 632.9 | 0.53 s | 3.1 | 0 |
| `qwen3_0.6b` | 4600.7 | 3.8 s | 31.1 | 17 |
| `bge_gemma` | 7411.5 | 6.2 s | 26.9 | 0 |
| `mxbai_large` | 8597.1 | 7.2 s | 30.7 | 0 |
| `qwen3_4b` | 28 301.7 (~7.9 soat) | 23.6 s | 31.3 | **439** |

⁵ `mem_gb`: CUDA `memory_reserved` ning kuzatilgan eng yuqori qiymati.  
⁶ Batch 20 bilan OOM bo'lganda nomzodlar ro'yxati ikkiga bo'linib qayta hisoblangan (`score_oom_safe`). Bu vaqtni oshiradi.

Amaliy tomondan: `arctic+bge` savolga ~0.53 s, `arctic+qwen3_4b` esa ~23.6 s oladi. Sifatda ular teng
(+0.006 [−0.002, +0.015]).

---

### 1.10 Pool to'liqligi: faqat 1-tur va yakuniy qrels

Pool kengaytmasi xulosalarni o'zgartirdimi? (`natija_uzrag_v2/r1_zaxira/tahlil.json` va `tahlil.json`, qo'shimcha hisob)

| Variant | Modellar | Kendall τ-b (nDCG@10 reytingi, 1-tur ↔ yakuniy) | τ-b (condensed, 1-tur ↔ yakuniy) | Judged@10 o'rtacha (barcha modellar) | Eng yaxshi modellarda Judged@10 | Top-3 (1-tur → yakuniy) |
|---|---:|---:|---:|---|---|---|
| lat | 33 | **0.977** | 0.958 | 0.439 → **0.578** | 0.57–0.63 → 0.80–0.84 (1–4-o'rinlar) | o'zgarmagan |
| cyrQ | 30 | **0.991** | 0.982 | 0.336 → 0.452 | 0.51 → 0.76 (`arctic+bge`) | 2- va 3-o'rin almashgan (`bge_m3` ↔ `qwen3_4b_off`) |
| cyrD | 30 | **0.995** | 0.986 | 0.352 → 0.458 | 0.53 → 0.77 (`arctic+bge`) | o'zgarmagan |
| cyr | 30 | **0.991** | 0.949 | 0.355 → 0.470 | 0.51 → 0.76 (`arctic+bge`) | 2- va 3-o'rin almashgan (`bge_m3` ↔ `qwen3_4b_off`) |

- Yangi relevant hujjatlar topilgani uchun ideal DCG oshdi va deyarli barcha modellarning nDCG@10 i biroz pasaydi (`lat`'da −0.002
  dan −0.022 gacha, o'rtacha −0.010; yagona istisno `cyrQ`'dagi `minilm_uz`, +0.0003). Reyting esa deyarli o'zgarmadi.
- `lat`'da eng yaxshi ikkisining farqi 1-turda ham teng edi: −0.003 [−0.013, +0.006], yakuniyda −0.006 [−0.015, +0.002].
- Pool'ga kirmagan kuchsiz modellarda Judged@10 hali ham past (masalan `lat`'da `labse` 0.37, `minilm_uz` 0.23). Ularning nDCG@10 i
  biroz past baholangan bo'lishi mumkin. Yakuniy qrels'da condensed reyting v2 reytingi bilan τ = 0.949–0.959. Top
  konfiguratsiyalar, reranker foydasining ishorasi (1.8) va yozuv barqarorligi (1.7 dagi condensed ustun) condensed bo'yicha
  ham asosan bir xil.

---

### 1.11 Cheklovlar

1. **Qrels faqat LLM'lardan, inson tekshiruvi yo'q.** Izohlovchilarning ikkalasi ham Anthropic modeli (`claude-opus-5`,
   `claude-sonnet-5-5`), hakam ham (`claude-fable-5`). Shuning uchun ularning xatolari bir-biriga bog'liq bo'lishi mumkin.
   Nazorat elementlari (manba hujjat 1200 / 1200 da ≥ 1 (A), 1197 / 1200 da ≥ 1 (B), tasodifiy hujjatlar 500 / 500 da 0 (har
   ikki model), qayta baholashda 0.94–0.97 aniq mos kelish) baholarning izchilligini ko'rsatadi, lekin ularning to'g'riligini
   inson baholashi bilan tasdiqlamaydi. Manbasiz juftlarda kappa 0.737 (birlashgan) va 2-turda 0.706: "qisman" (1) chegarasi
   eng noaniq joy. 1108 kelishmovchilik minimum qoidasi bilan hal qilingan, bu baholarni pastga suradi (949 ta 0/1 jufti 0,
   159 ta 1/2 jufti 1 bo'lgan), ya'ni relevantlik ehtiyotkor (past) baholangan.
2. **Savollarni ham LLM yozgan, manba hujjatdan.** Manba hujjat leksik jihatdan ustun, ayniqsa rasmiy savollarda (kesishuv
   0.52 va 0.34). Bu BM25 kabi leksik usullarga va manbani yaxshi topadigan modellarga yordam beradi. Savollarni ham
   (`claude-opus-5-5`), izohlovchilarni ham Claude oilasi tashkil qiladi. Audit (80 manba) kimning qo'lida qilingani faylda
   yozilmagan.
3. **Pool asosan `lat` reytinglaridan va kuchli modellardan tuzilgan.** 1-tur: 4 tizim, faqat `lat`; 2-tur: nDCG@10 ≥ 0.75
   bo'lgan 16 ta (variant, model) tizimi, ulardan 13 tasi yangi juft bergan va bu 13 tadan 8 tasi `lat`'dan. Kuchsiz modellarda
   (`lat`'da 19–33-o'rinlar) Judged@10 0.19–0.46, ularning nDCG@10 i past baholangan bo'lishi mumkin (condensed ustuniga
   qarang). Kirill variantlarida Judged@10 `lat`'dan past (`arctic+bge` da 0.76–0.77, `lat`'da 0.84).
4. **Sekin rerankerlar (`qwen3_4b`, `bge_gemma`, `mxbai_large`) kirill variantlarida sinalmagan**: `RUN_C_SLOW_CYR`
   o'rnatilmagan, `natija_uzrag_v2/` da `uzrag_v2_{cyrQ,cyrD,cyr}_rr_slow.json` yo'q. `run_C.sh` izohiga ko'ra har variant
   ~7 soat oladi.
5. **OOM bo'linishi.** `qwen3_0.6b` reranker 17 (`lat`), 22 (`cyrQ`), 24 (`cyrD`) va 24 (`cyr`) marta, `qwen3_4b` 439 marta
   (`lat`) nomzodlarni bo'lib hisoblagan. `mxbai_large` va `bge_gemma` da bo'linish 0. Kod izohiga ko'ra ballar
   o'zgarmaydi (har juft padding (chap yoki o'ng) va attention mask bilan mustaqil baholanadi), faqat vaqt oshadi. DGX'da
   haqiqiy modelda bo'lingan va bo'linmagan ballar alohida solishtirilmagan. Unit test (`tests/test_uzrag_v2.py`) soxta
   reranker bilan faqat tartib saqlanishini tekshiradi.
6. **Embedding vaqtlari teng sharoitda emas**: `qwen3_4b`, `qwen3_4b_off` va `jina_v3` batch 2 da, qolganlari batch 16 da.
7. **Soha tarkibi**: lex 12 ta hujjatdan (asosan kodekslar), wiki 300 maqoladan. Davlat xizmatlari, ichki hujjatlar va yangilik
   matnlari yo'q (yangiliklar litsenziya sababli kiritilmagan). Wiki'ning kirill matni transliteratsiya.
8. Juftlik rejimi sinovdagi yuqoriroq kelishuv sababli tanlangan (guruh rejimidan ~1.6 marta qimmat). Fikrlash yoqiq va temperature yo'qligi
   uchun izohlash bit-bit takrorlanmaydi. Qayta baholash bo'yicha siljish kichik: o'rtacha −0.007 (A) va +0.007 (B).

---

## 2. Ochiq to'plamlar: Belebele va WebFAQ (run_A)

**Sana:** 2026-11-07. Asosiy ishga tushirish 12:39:14 dan 18:39:44 gacha davom etdi. qwen3_4b reranker WebFAQ'da alohida qayta ishga tushirildi: 19:18:06–20:39:02.  
**Apparat:** DGX Station, `Tesla V100-DGXS-32GB` (sm_70), faqat **GPU1** (`cuda_visible_devices: "1"`). Ishga tushishda GPU1'da 10 MiB band edi.  
**Muhit** (natija JSON'laridagi `env` maydoni): Python 3.12.3, torch 2.14.1+cu126 (CUDA 12.6), transformers 5.22.1, sentence-transformers 6.2.0, mxbai-rerank 0.1.6.  
**Aniqlik:** barcha neyron modellar **float32**. `loglar/run_A.log` dagi 189 ta va `loglar/run_A_qwen3_4b_webfaq.log` dagi 2 ta `dtype:` qatorining hammasi `torch.float32`. JSON'larda `bf16_used: false` va `fp32_matmul: "ieee"` (TF32 o'chiq). float16 hech qayerda ishlatilmagan.

### 2.1 run_A nimani sinaydi

`run_A.sh` model ro'yxatini `modellar_royxati.sh` dan oladi va hammasini `compare_uz_retrieval.py` orqali ketma-ket ishlatadi. Bir model xato bersa, keyingisiga o'tiladi.

**Ma'lumotlar** (`data/*.json`; variantlarning ma'nosi fayllardagi `description` va `translit` maydonlaridan olingan):

| To'plam | Savol / hujjat | Variant | Nima o'zgartirilgan |
|---|---|---|---|
| `belebele_uzn` | 900 / 488 | lat | Asl Belebele `uzn_Latn`: savoldan FLORES matniga |
| `belebele_uzn_cyrQ` | 900 / 488 | cyrQ | Savollar `uz_translit` bilan kirillga o'girilgan, korpus lotinda |
| `belebele_uzn_cyrD` | 900 / 488 | cyrD | Savollar lotinda, korpus kirillda |
| `belebele_uzn_cyr` | 900 / 488 | cyr | Savollar ham, korpus ham kirillda |
| `belebele_uzn_apostQ` | 900 / 488 | apostQ | Savollardagi apostroflar rasmiy shaklga keltirilgan: oʻ/gʻ = U+02BB, tutuq belgisi = U+02BC. Korpus o'zgarmagan (ASCII `'`) |
| `webfaq_uzb` | 1263 / 1263 | lat | WebFAQ `uzb`: FAQ savolidan javobga. 127 savolda `split = test` (MTEB qismi) |
| `webfaq_uzb_cyrQ` | 1263 / 1263 | cyrQ | Savollar kirillda, korpus lotinda |

Kirill variantlari avtomatik transliteratsiya bilan yasalgan. Ular haqiqiy kirillcha matnni emas, alifbo almashinuvini o'lchaydi.

**26 ta embedder** (`EMB`):
- **leksik (3):** `tfidf`, `bm25`, `bm25_stem`. Uchalasi ham kirill harflarini lotinga normallashtiradi (`compare_uz_retrieval.py`, `bm25_uz.py`).
- **asosiy neyron modellar (17):** `arctic`, `e5_instruct`, `qwen3_4b`, `qwen3_0.6b`, `e5_small_uz`, `gemma2`, `bge_m3`, `labse`, `me5_large`, `me5_base`, `gte_ml_base`, `granite_278m`, `jina_v3`, `gemma_300m`, `minilm_uz`, `nomic_v2_moe`, `arctic_m`.
- **nazorat yozuvlari (6):**
  - `e5_small_uz_512` va `minilm_uz_512`: 192 o'rniga 512 tokenda kesadi;
  - `qwen3_4b_off` va `qwen3_0.6b_off`: Qwen'ning rasmiy BelebeleRetrieval ko'rsatmasi;
  - `gemma2_ret`: Retrieval-query/document promptlari;
  - `e5_instruct_web`: model kartasidagi umumiy "web search" ko'rsatmasi.

**7 ta reranker** (`RR_FAST`, `RR_SLOW`). Hammasi arctic topgan top-20 nomzodni qayta tartiblaydi (`--rerank-base arctic`; `--top-k` ning standart qiymati 20, run_A.sh uni alohida bermaydi). Batch hajmi hammasida bir xil: `--rr-batch-size 20`, ya'ni har savolga bitta forward.
- **tez:** `bge` (BAAI/bge-reranker-v2-m3), `jina_v2_ml`, `gte_ml_rerank`, `qwen3_0.6b`;
- **sekin (LLM asosidagi):** `mxbai_large`, `bge_gemma`, `qwen3_4b`.

Kirill va apostrof variantlarida faqat 26 embedder va `arctic + bge` sinaldi.

**Bosqichlar** (1–5: `loglar/run_A.log` dagi `===` qatorlari; 6: `loglar/run_A_qwen3_4b_webfaq.log`):

| # | Bosqich | Vaqt |
|---|---|---|
| 1 | 26 embedder: Belebele, keyin WebFAQ | 12:39:22–12:55:21 |
| 2 | Tez rerankerlar: Belebele, keyin WebFAQ | 12:55:21–13:38:30 |
| 3 | 4 ta Belebele varianti va WebFAQ cyrQ: 26 embedder va bge | 13:38:30–14:47:05 |
| 4 | Sekin rerankerlar, Belebele | 14:47:05–17:16:01 |
| 5 | Sekin rerankerlar, WebFAQ. qwen3_4b'da **XATO (OOM)** bo'ldi, 2.7-bo'limga qarang | 17:16:01–18:39:44 |
| 6 | Faqat qwen3_4b, WebFAQ: batch 20 va `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (alohida jurnal) | 19:18:14–20:39:02 |

**Statistika usuli** (shu bo'lim uchun men hisobladim, CPU'da, `natija_A/*.json` dagi `per_query` → `nDCG@10` dan):
- **Δ:** bir xil savollar bo'yicha juftlangan o'rtacha farq.
- **95% CI:** savollar bo'yicha juftlangan bootstrap, 10 000 qayta tanlash, seed 0, 2.5–97.5 persentil.
- **"Yaxshi / yomon":** nDCG@10 oshgan va kamaygan savollar soni.
- **p:** juftlangan sign-flip testi (`uzrag_tahlil.cluster_signflip_p`, har savol alohida klaster, 10 000 almashtirish).
- **Holm tuzatishi** (`uzrag_tahlil.holm`) oila ichida qo'llandi: arctic bilan solishtirilgan 25 embedder (har to'plamda alohida), 7 reranker (har to'plamda alohida), variantlarda har variant uchun 26 model.
- **Belebele uchun qo'shimcha tekshiruv.** Belebele'da 900 savol 488 matnga tegishli. Shuning uchun matn bo'yicha klaster bootstrap ham hisoblandi (`cluster_boot_ci`). U CI chegaralarini ko'pi bilan 0.006 ga siljitdi va hech bir xulosani (CI 0 ni o'z ichiga oladimi-yo'qmi) o'zgartirmadi. Jadvallarda savol darajasidagi CI berilgan.

Bitta savol nDCG@10 o'rtachasini Belebele'da ko'pi bilan 0.0011 ga, WebFAQ'da 0.0008 ga o'zgartiradi.

### 2.2 Embedderlar: Belebele (900 savol, 488 matn)

| # | Model | HF repo | R@1 | R@5 | R@10 | **nDCG@10** | MRR@10 | Δ arctic'ga nisbatan [95% CI] | Yaxshi / yomon | Vaqt¹ (s) |
|---|---|---|---:|---:|---:|---:|---:|---|---|---:|
| 1 | `bge_m3` | BAAI/bge-m3 | 0.848 | 0.943 | 0.964 | **0.908** | 0.890 | +0.030 [+0.019, +0.042] | 93 / 44 | 6.3 |
| 2 | `e5_instruct` | intfloat/multilingual-e5-large-instruct | 0.847 | 0.939 | 0.963 | **0.907** | 0.889 | +0.029 [+0.016, +0.043] | 102 / 66 | 7.2 |
| 3 | `e5_instruct_web` | intfloat/multilingual-e5-large-instruct | 0.849 | 0.940 | 0.958 | **0.906** | 0.889 | +0.027 [+0.014, +0.041] | 97 / 61 | 7.5 |
| 4 | `nomic_v2_moe` | nomic-ai/nomic-embed-text-v2-moe | 0.831 | 0.937 | 0.953 | **0.893** | 0.874 | +0.014 [+0.002, +0.027] | 89 / 71 | 6.2 |
| 5 | **`arctic`** | Snowflake/snowflake-arctic-embed-l-v2.0 | 0.818 | 0.914 | 0.937 | **0.879** | 0.860 | — | — | 6.5 |
| 6 | `qwen3_4b_off` | Qwen/Qwen3-Embedding-4B | 0.792 | 0.913 | 0.942 | **0.872** | 0.849 | −0.007 [−0.022, +0.008] | 86 / 99 | 94.5 |
| 7 | `jina_v3` | jinaai/jina-embeddings-v3 | 0.800 | 0.902 | 0.927 | **0.862** | 0.842 | −0.016 [−0.030, −0.003] | 63 / 96 | 14.1 |
| 8 | `me5_large` | intfloat/multilingual-e5-large | 0.776 | 0.910 | 0.934 | **0.856** | 0.831 | −0.022 [−0.037, −0.008] | 81 / 127 | 6.5 |
| 9 | `qwen3_4b` | Qwen/Qwen3-Embedding-4B | 0.780 | 0.890 | 0.929 | **0.856** | 0.832 | −0.023 [−0.039, −0.008] | 81 / 111 | 96.0 |
| 10 | `bm25_stem` | — (leksik) | 0.776 | 0.901 | 0.936 | **0.855** | 0.829 | −0.024 [−0.042, −0.006] | 99 / 140 | 0.4 |
| 11 | `e5_small_uz_512` | sukhrobnurali/uzbek-e5-small | 0.714 | 0.854 | 0.889 | **0.803** | 0.775 | −0.076 [−0.093, −0.059] | 53 / 181 | 1.4 |
| 12 | `e5_small_uz` | sukhrobnurali/uzbek-e5-small | 0.708 | 0.847 | 0.881 | **0.796** | 0.769 | −0.083 [−0.100, −0.065] | 53 / 186 | 1.4 |
| 13 | `me5_base` | intfloat/multilingual-e5-base | 0.698 | 0.841 | 0.888 | **0.791** | 0.761 | −0.087 [−0.106, −0.069] | 54 / 200 | 2.3 |
| 14 | `gte_ml_base` | Alibaba-NLP/gte-multilingual-base | 0.667 | 0.816 | 0.851 | **0.760** | 0.730 | −0.119 [−0.139, −0.099] | 49 / 225 | 3.0 |
| 15 | `qwen3_0.6b_off` | Qwen/Qwen3-Embedding-0.6B | 0.662 | 0.791 | 0.830 | **0.745** | 0.718 | −0.133 [−0.154, −0.113] | 40 / 228 | 15.1 |
| 16 | `qwen3_0.6b` | Qwen/Qwen3-Embedding-0.6B | 0.662 | 0.783 | 0.824 | **0.742** | 0.716 | −0.137 [−0.158, −0.117] | 41 / 231 | 15.4 |
| 17 | `tfidf` | — (leksik) | 0.643 | 0.788 | 0.832 | **0.736** | 0.706 | −0.142 [−0.167, −0.118] | 72 / 258 | 0.9 |
| 18 | `gemma2_ret` | google/embeddinggemma-2 | 0.643 | 0.773 | 0.818 | **0.729** | 0.701 | −0.150 [−0.172, −0.128] | 46 / 249 | 7.7 |
| 19 | `gemma2` | google/embeddinggemma-2 | 0.634 | 0.773 | 0.812 | **0.722** | 0.694 | −0.156 [−0.179, −0.134] | 45 / 257 | 7.7 |
| 20 | `bm25` | — (leksik) | 0.618 | 0.773 | 0.823 | **0.718** | 0.684 | −0.161 [−0.187, −0.136] | 70 / 285 | 0.3 |
| 21 | `labse` | sentence-transformers/LaBSE | 0.591 | 0.758 | 0.822 | **0.704** | 0.666 | −0.175 [−0.199, −0.151] | 57 / 294 | 2.2 |
| 22 | `gemma_300m` | unsloth/embeddinggemma-300m | 0.594 | 0.729 | 0.773 | **0.681** | 0.652 | −0.197 [−0.222, −0.173] | 39 / 297 | 6.7 |
| 23 | `granite_278m` | ibm-granite/granite-embedding-278m-multilingual | 0.563 | 0.739 | 0.794 | **0.678** | 0.640 | −0.201 [−0.225, −0.178] | 36 / 321 | 2.3 |
| 24 | `arctic_m` | Snowflake/snowflake-arctic-embed-m-v2.0 | 0.538 | 0.696 | 0.753 | **0.641** | 0.606 | −0.238 [−0.262, −0.214] | 24 / 342 | 3.1 |
| 25 | `minilm_uz` | sukhrobnurali/uzbek-minilm | 0.356 | 0.564 | 0.634 | **0.488** | 0.442 | −0.391 [−0.418, −0.364] | 16 / 517 | 1.4 |
| 26 | `minilm_uz_512` | sukhrobnurali/uzbek-minilm | 0.349 | 0.553 | 0.629 | **0.482** | 0.436 | −0.397 [−0.423, −0.370] | 16 / 523 | 1.4 |

¹ Neyron modellarda vaqt barcha savol va hujjatlarni kodlashni o'z ichiga oladi (Belebele: 900 + 488, WebFAQ: 1263 + 1263). U isitishdan (warm-up) keyin o'lchanadi, model yuklash va o'xshashlik matritsasi bunga kirmaydi. Leksik modellarda vaqt tokenlash, indeks qurish va butun ball matritsasini hisoblashni o'z ichiga oladi (CPU). V100, float32, embedding batch 16.

CI'si 0 ni o'z ichiga olmaydigan barcha taqqoslashlar Holm tuzatishidan keyin ham p < 0.05 bo'lib qoladi. Holm bo'yicha eng katta p qiymatlar: nomic_v2_moe 0.049, jina_v3 0.048, bm25_stem 0.048. qwen3_4b_off − arctic farqi ahamiyatsiz (Holm p = 0.35).

### 2.3 Embedderlar: WebFAQ (1263 savol, 1263 javob)

| # | Model | HF repo | R@1 | R@5 | R@10 | **nDCG@10** | MRR@10 | nDCG@10 (MTEB test, 127) | Δ arctic'ga nisbatan [95% CI] | Yaxshi / yomon | Vaqt¹ (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---:|
| 1 | `jina_v3` | jinaai/jina-embeddings-v3 | 0.838 | 0.956 | 0.982 | **0.912** | 0.889 | 0.887 | +0.025 [+0.015, +0.035] | 151 / 72 | 22.6 |
| 2 | **`arctic`** | Snowflake/snowflake-arctic-embed-l-v2.0 | 0.813 | 0.933 | 0.959 | **0.887** | 0.864 | 0.855 | — | — | 9.1 |
| 3 | `bge_m3` | BAAI/bge-m3 | 0.807 | 0.922 | 0.954 | **0.881** | 0.857 | 0.863 | −0.006 [−0.016, +0.003] | 96 / 126 | 8.9 |
| 4 | `qwen3_4b_off` | Qwen/Qwen3-Embedding-4B | 0.760 | 0.912 | 0.945 | **0.855** | 0.826 | 0.845 | −0.032 [−0.043, −0.022] | 81 / 181 | 129.0 |
| 5 | `nomic_v2_moe` | nomic-ai/nomic-embed-text-v2-moe | 0.770 | 0.897 | 0.929 | **0.851** | 0.826 | 0.817 | −0.036 [−0.047, −0.026] | 75 / 181 | 9.8 |
| 6 | `e5_instruct_web` | intfloat/multilingual-e5-large-instruct | 0.759 | 0.893 | 0.924 | **0.845** | 0.819 | 0.830 | −0.043 [−0.054, −0.031] | 85 / 196 | 10.1 |
| 7 | `qwen3_4b` | Qwen/Qwen3-Embedding-4B | 0.746 | 0.899 | 0.933 | **0.842** | 0.813 | 0.820 | −0.045 [−0.057, −0.034] | 74 / 203 | 132.3 |
| 8 | `e5_instruct` | intfloat/multilingual-e5-large-instruct | 0.749 | 0.885 | 0.917 | **0.836** | 0.810 | 0.814 | −0.051 [−0.063, −0.039] | 79 / 205 | 9.7 |
| 9 | `e5_small_uz` | sukhrobnurali/uzbek-e5-small | 0.686 | 0.832 | 0.872 | **0.779** | 0.749 | 0.790 | −0.108 [−0.123, −0.093] | 59 / 308 | 2.4 |
| 10 | `e5_small_uz_512` | sukhrobnurali/uzbek-e5-small | 0.685 | 0.831 | 0.870 | **0.778** | 0.748 | 0.787 | −0.110 [−0.125, −0.095] | 59 / 309 | 2.4 |
| 11 | `me5_large` | intfloat/multilingual-e5-large | 0.666 | 0.826 | 0.880 | **0.772** | 0.738 | 0.770 | −0.115 [−0.131, −0.099] | 76 / 327 | 8.8 |
| 12 | `qwen3_0.6b_off` | Qwen/Qwen3-Embedding-0.6B | 0.649 | 0.827 | 0.874 | **0.760** | 0.723 | 0.754 | −0.127 [−0.143, −0.112] | 48 / 364 | 21.0 |
| 13 | `bm25_stem` | — (leksik) | 0.654 | 0.814 | 0.859 | **0.757** | 0.724 | 0.731 | −0.130 [−0.147, −0.113] | 69 / 351 | 0.3 |
| 14 | `gemma2_ret` | google/embeddinggemma-2 | 0.646 | 0.818 | 0.870 | **0.757** | 0.721 | 0.771 | −0.130 [−0.146, −0.115] | 46 / 349 | 12.4 |
| 15 | `me5_base` | intfloat/multilingual-e5-base | 0.652 | 0.808 | 0.859 | **0.754** | 0.720 | 0.725 | −0.133 [−0.150, −0.116] | 62 / 355 | 3.4 |
| 16 | `qwen3_0.6b` | Qwen/Qwen3-Embedding-0.6B | 0.632 | 0.820 | 0.870 | **0.751** | 0.713 | 0.741 | −0.136 [−0.152, −0.121] | 48 / 393 | 21.5 |
| 17 | `granite_278m` | ibm-granite/granite-embedding-278m-multilingual | 0.644 | 0.808 | 0.854 | **0.749** | 0.715 | 0.756 | −0.138 [−0.155, −0.122] | 58 / 360 | 3.3 |
| 18 | `gemma_300m` | unsloth/embeddinggemma-300m | 0.616 | 0.795 | 0.845 | **0.732** | 0.696 | 0.713 | −0.155 [−0.172, −0.138] | 45 / 401 | 11.1 |
| 19 | `gemma2` | google/embeddinggemma-2 | 0.609 | 0.796 | 0.853 | **0.730** | 0.691 | 0.748 | −0.157 [−0.174, −0.141] | 42 / 397 | 12.4 |
| 20 | `labse` | sentence-transformers/LaBSE | 0.595 | 0.772 | 0.843 | **0.717** | 0.677 | 0.712 | −0.170 [−0.189, −0.152] | 62 / 429 | 3.2 |
| 21 | `gte_ml_base` | Alibaba-NLP/gte-multilingual-base | 0.606 | 0.772 | 0.831 | **0.715** | 0.678 | 0.690 | −0.172 [−0.190, −0.154] | 41 / 416 | 4.4 |
| 22 | `arctic_m` | Snowflake/snowflake-arctic-embed-m-v2.0 | 0.604 | 0.777 | 0.827 | **0.715** | 0.679 | 0.722 | −0.172 [−0.190, −0.155] | 41 / 413 | 4.5 |
| 23 | `bm25` | — (leksik) | 0.574 | 0.762 | 0.814 | **0.694** | 0.656 | 0.696 | −0.193 [−0.212, −0.174] | 54 / 462 | 0.3 |
| 24 | `tfidf` | — (leksik) | 0.557 | 0.762 | 0.819 | **0.686** | 0.644 | 0.701 | −0.201 [−0.220, −0.182] | 52 / 486 | 2.5 |
| 25 | `minilm_uz_512` | sukhrobnurali/uzbek-minilm | 0.508 | 0.683 | 0.747 | **0.624** | 0.585 | 0.618 | −0.264 [−0.285, −0.243] | 32 / 550 | 2.4 |
| 26 | `minilm_uz` | sukhrobnurali/uzbek-minilm | 0.505 | 0.685 | 0.748 | **0.623** | 0.583 | 0.615 | −0.264 [−0.285, −0.243] | 31 / 553 | 2.3 |

Bitta taqqoslashdan boshqa hammasi Holm tuzatishidan keyin ham ahamiyatli qoladi: bge_m3 − arctic (Holm p = 0.17). MTEB test qismi faqat 127 savoldan iborat, shuning uchun u asosiy jadvalga qo'shimcha sifatida berilgan.

**Qo'shimcha juftlangan taqqoslashlar** (nDCG@10, 95% CI):

| Taqqoslash | Belebele | WebFAQ |
|---|---|---|
| bge_m3 − e5_instruct | +0.001 [−0.011, +0.013] (71 / 71) | +0.045 [+0.034, +0.056] (190 / 82) |
| jina_v3 − bge_m3 | −0.046 [−0.061, −0.032] (47 / 120) | +0.031 [+0.021, +0.042] (166 / 73) |
| bm25_stem − bm25 (qo'shimcha kesish) | +0.137 [+0.116, +0.158] (255 / 61) | +0.063 [+0.049, +0.077] (262 / 120) |
| qwen3_4b_off − qwen3_4b (rasmiy prompt) | +0.016 [+0.008, +0.024] (73 / 31) | +0.013 [+0.008, +0.018] (92 / 39) |
| qwen3_0.6b_off − qwen3_0.6b | +0.003 [−0.003, +0.009] (62 / 43) | +0.009 [+0.003, +0.014] (106 / 62) |
| gemma2_ret − gemma2 (retrieval promptlari) | +0.006 [−0.001, +0.013] (74 / 51) | +0.027 [+0.020, +0.034] (185 / 60) |
| e5_instruct_web − e5_instruct | −0.001 [−0.006, +0.003] (29 / 30) | +0.009 [+0.004, +0.013] (91 / 41) |
| e5_small_uz_512 − e5_small_uz (512 token) | +0.007 [+0.002, +0.012] (32 / 10) | −0.001 [−0.003, +0.001] (8 / 8) |
| minilm_uz_512 − minilm_uz | −0.006 [−0.010, −0.002] (28 / 28) | +0.001 [−0.001, +0.002] (8 / 10) |

Prompt va kesish nazoratlari 0.03 dan katta farq bermadi (eng kattasi WebFAQ'da gemma2_ret − gemma2 = +0.027). Lekin modellar bir-biriga yaqin joylashgani uchun bunday farq ham jadvaldagi o'rinni bir necha pog'onaga siljitadi: WebFAQ'da gemma2_ret 14-o'rinda, gemma2 19-o'rinda; Belebele'da qwen3_4b_off 6-o'rinda, qwen3_4b 9-o'rinda. Shunga qaramay Belebele'da qwen3_4b_off ham arctic'dan ishonchli farq qilmaydi (−0.007 [−0.022, +0.008]).

### 2.4 Rerankerlar (arctic top-20 ustida)

To'g'ri hujjat arctic top-20 ga Belebele'da savollarning 0.957 qismida, WebFAQ'da 0.982 qismida kiradi. Reranker faqat shu 20 nomzodni qayta tartiblaydi, shuning uchun bu ulushlar uning R@10 va R@1 uchun yuqori chegarasi. Barcha reranker fayllarida arctic bazasi savolma-savol embedding faylidagi bilan bir xil (tekshirildi).

#### Belebele (900 × 20 = 18 000 juft)

| Juftlik | Guruh | R@1 | R@5 | R@10 | **nDCG@10** | MRR@10 | **Δ arctic'ga nisbatan** [95% CI] | Yaxshi / yomon (nDCG) | R@1: tuzatdi / buzdi | p (Holm) | Vaqt² (s) | s/savol | Xotira³ (GB) |
|---|---|---:|---:|---:|---:|---:|---|---|---|---:|---:|---:|---:|
| `arctic` (rerankersiz) | — | 0.818 | 0.914 | 0.937 | 0.879 | 0.860 | — | — | — | — | — | — | — |
| `arctic + bge` | tez | 0.913 | 0.951 | 0.956 | **0.937** | 0.930 | **+0.058** [+0.046, +0.071] | 105 / 13 | 93 / 7 | < 0.001 | 277.3 | 0.31 | 3.7 |
| `arctic + qwen3_4b` | sekin | 0.904 | 0.951 | 0.956 | **0.933** | 0.925 | **+0.054** [+0.041, +0.067] | 111 / 22 | 95 / 17 | < 0.001 | 4852.9 | 5.39 | 29.3 |
| `arctic + jina_v2_ml` | tez | 0.888 | 0.946 | 0.954 | **0.923** | 0.913 | **+0.045** [+0.032, +0.058] | 102 / 33 | 85 / 22 | < 0.001 | 93.3 | 0.10 | 2.8 |
| `arctic + bge_gemma` | sekin | 0.874 | 0.941 | 0.952 | **0.916** | 0.904 | **+0.038** [+0.025, +0.051] | 102 / 47 | 83 / 32 | < 0.001 | 2168.9 | 2.41 | 26.5 |
| `arctic + qwen3_0.6b` | tez | 0.863 | 0.939 | 0.952 | **0.910** | 0.897 | **+0.032** [+0.018, +0.046] | 100 / 57 | 84 / 43 | < 0.001 | 791.8 | 0.88 | 8.5 |
| `arctic + mxbai_large` | sekin | 0.723 | 0.892 | 0.930 | **0.829** | 0.797 | **−0.050** [−0.067, −0.032] | 79 / 172 | 56 / 141 | < 0.001 | 1871.0 | 2.08 | 15.2 |
| `arctic + gte_ml_rerank` | tez | 0.632 | 0.868 | 0.918 | **0.775** | 0.729 | **−0.104** [−0.123, −0.085] | 72 / 245 | 39 / 206 | < 0.001 | 115.9 | 0.13 | 2.7 |

| Taqqoslash (Belebele) | Δ nDCG@10 [95% CI] | Yaxshi / yomon | p (sign-flip) |
|---|---|---|---:|
| arctic + qwen3_4b − arctic + bge | −0.004 [−0.010, +0.002] | 21 / 26 | 0.217 |
| arctic + jina_v2_ml − arctic + bge | −0.013 [−0.019, −0.007] | 13 / 41 | < 0.001 |
| arctic + bge_gemma − arctic + bge | −0.020 [−0.027, −0.014] | 9 / 63 | < 0.001 |
| arctic + qwen3_0.6b − arctic + bge | −0.026 [−0.034, −0.019] | 12 / 68 | < 0.001 |

#### WebFAQ (1263 × 20 = 25 260 juft)

| Juftlik | Guruh | R@1 | R@5 | R@10 | **nDCG@10** | MRR@10 | **Δ arctic'ga nisbatan** [95% CI] | Yaxshi / yomon (nDCG) | R@1: tuzatdi / buzdi | p (Holm) | MTEB test (127): Δ [95% CI] | Vaqt² (s) | s/savol | Xotira³ (GB) |
|---|---|---:|---:|---:|---:|---:|---|---|---|---:|---|---:|---:|---:|
| `arctic` (rerankersiz) | — | 0.813 | 0.933 | 0.959 | 0.887 | 0.864 | — | — | — | — | — | — | — | — |
| `arctic + qwen3_4b`⁴ | sekin | 0.821 | 0.951 | 0.975 | **0.901** | 0.877 | **+0.014** [+0.003, +0.025] | 145 / 107 | 83 / 73 | 0.037 | +0.002 [−0.036, +0.040] | 4813.5 | 3.81 | 28.3 |
| `arctic + bge` | tez | 0.819 | 0.946 | 0.971 | **0.897** | 0.873 | **+0.010** [−0.000⁵, +0.020] | 130 / 117 | 73 / 65 | 0.109 | +0.002 [−0.034, +0.038] | 242.2 | 0.19 | 3.3 |
| `arctic + jina_v2_ml` | tez | 0.793 | 0.925 | 0.960 | **0.878** | 0.852 | **−0.009** [−0.020, +0.002] | 117 / 147 | 69 / 95 | 0.113 | +0.004 [−0.036, +0.045] | 83.3 | 0.07 | 5.3 |
| `arctic + bge_gemma` | sekin | 0.773 | 0.905 | 0.949 | **0.860** | 0.831 | **−0.028** [−0.039, −0.016] | 100 / 190 | 61 / 112 | < 0.001 | −0.011 [−0.052, +0.028] | 2084.3 | 1.65 | 26.0 |
| `arctic + qwen3_0.6b` | tez | 0.749 | 0.902 | 0.949 | **0.848** | 0.815 | **−0.039** [−0.052, −0.027] | 92 / 216 | 53 / 134 | < 0.001 | −0.033 [−0.074, +0.007] | 785.4 | 0.62 | 16.4 |
| `arctic + mxbai_large` | sekin | 0.709 | 0.886 | 0.936 | **0.825** | 0.789 | **−0.062** [−0.075, −0.050] | 81 / 252 | 37 / 168 | < 0.001 | −0.058 [−0.098, −0.019] | 1870.3 | 1.48 | 16.9 |
| `arctic + gte_ml_rerank` | tez | 0.514 | 0.778 | 0.882 | **0.689** | 0.629 | **−0.198** [−0.216, −0.180] | 66 / 518 | 27 / 405 | < 0.001 | −0.205 [−0.263, −0.148] | 105.1 | 0.08 | 3.2 |

| Taqqoslash (WebFAQ) | Δ nDCG@10 [95% CI] | Yaxshi / yomon | p (sign-flip) |
|---|---|---|---:|
| arctic + qwen3_4b − arctic + bge | +0.004 [−0.005, +0.013] | 119 / 110 | 0.343 |
| arctic + jina_v2_ml − arctic + bge | −0.019 [−0.027, −0.010] | 79 / 145 | < 0.001 |
| arctic + bge_gemma − arctic + bge | −0.037 [−0.046, −0.029] | 57 / 183 | < 0.001 |
| arctic + qwen3_0.6b − arctic + bge | −0.049 [−0.060, −0.039] | 76 / 216 | < 0.001 |

² Faqat qayta tartiblash vaqti. Isitish, model yuklash va har 50 savoldagi `empty_cache` bunga kirmaydi. Batch 20, float32, V100.  
³ `torch.cuda.memory_reserved` (GB = 2³⁰ bayt), boshida, har 50 savolda (`empty_cache` dan oldin) va oxirida o'qilgan qiymatlarning eng kattasi. Bu haqiqiy cho'qqi emas: oraliqdagi cho'qqi bundan yuqori bo'lishi mumkin. Masalan, qwen3_4b OOM paytida jarayon 30.90 GiB ishlatgan (2.7-bo'lim).  
⁴ `natija_A/webfaq_uzb_rr_qwen3_4b.json` alohida ishga tushirishda olingan: batch 20 va `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Asosiy run_A'da shu model OOM bergan. Allokator sozlamasi hisoblash formulasini o'zgartirmasligi kerak, lekin solishtirish uchun shu sozlamasiz to'liq ishga tushirish yo'q, shuning uchun ballarga va vaqtga ta'siri o'lchanmagan.  
⁵ Aniq qiymat −0.0002, ya'ni CI 0 ni juda oz farq bilan o'z ichiga oladi.

### 2.5 Kirill va apostrof variantlari

#### nDCG@10: 26 embedder

| Model | Belebele lat | cyrQ | cyrD | cyr | apostQ | WebFAQ lat | WebFAQ cyrQ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bge_m3` | 0.908 | 0.809 | 0.848 | 0.851 | 0.908 | 0.881 | 0.842 |
| `e5_instruct` | 0.907 | 0.767 | 0.857 | 0.807 | 0.907 | 0.836 | 0.759 |
| `e5_instruct_web` | 0.906 | 0.750 | 0.849 | 0.800 | 0.906 | 0.845 | 0.755 |
| `nomic_v2_moe` | 0.893 | 0.676 | 0.748 | 0.773 | 0.889 | 0.851 | 0.731 |
| `arctic` | 0.879 | 0.768 | 0.844 | 0.825 | 0.876 | 0.887 | 0.842 |
| `qwen3_4b_off` | 0.872 | 0.851 | 0.865 | 0.861 | 0.874 | 0.855 | 0.830 |
| `jina_v3` | 0.862 | 0.527 | 0.672 | 0.574 | 0.869 | 0.912 | 0.652 |
| `me5_large` | 0.856 | 0.510 | 0.766 | 0.590 | 0.866 | 0.772 | 0.550 |
| `qwen3_4b` | 0.856 | 0.840 | 0.843 | 0.852 | 0.862 | 0.842 | 0.820 |
| `bm25_stem` | 0.855 | 0.854 | 0.854 | 0.855 | 0.855 | 0.757 | 0.755 |
| `e5_small_uz_512` | 0.803 | 0.618 | 0.681 | 0.646 | 0.810 | 0.778 | 0.663 |
| `e5_small_uz` | 0.796 | 0.614 | 0.672 | 0.638 | 0.803 | 0.779 | 0.664 |
| `me5_base` | 0.791 | 0.407 | 0.603 | 0.466 | 0.793 | 0.754 | 0.481 |
| `gte_ml_base` | 0.760 | 0.716 | 0.694 | 0.770 | 0.759 | 0.715 | 0.628 |
| `qwen3_0.6b_off` | 0.745 | 0.616 | 0.624 | 0.692 | 0.740 | 0.760 | 0.638 |
| `qwen3_0.6b` | 0.742 | 0.601 | 0.621 | 0.676 | 0.733 | 0.751 | 0.632 |
| `tfidf` | 0.736 | 0.734 | 0.734 | 0.736 | 0.736 | 0.686 | 0.685 |
| `gemma2_ret` | 0.729 | 0.679 | 0.665 | 0.719 | 0.742 | 0.757 | 0.695 |
| `gemma2` | 0.722 | 0.677 | 0.657 | 0.729 | 0.733 | 0.730 | 0.658 |
| `bm25` | 0.718 | 0.716 | 0.716 | 0.718 | 0.718 | 0.694 | 0.693 |
| `labse` | 0.704 | 0.615 | 0.646 | 0.628 | 0.699 | 0.717 | 0.670 |
| `gemma_300m` | 0.681 | 0.615 | 0.612 | 0.672 | 0.683 | 0.732 | 0.628 |
| `granite_278m` | 0.678 | 0.299 | 0.410 | 0.456 | 0.656 | 0.749 | 0.453 |
| `arctic_m` | 0.641 | 0.311 | 0.377 | 0.464 | 0.634 | 0.715 | 0.463 |
| `minilm_uz` | 0.488 | 0.280 | 0.279 | 0.366 | 0.492 | 0.623 | 0.370 |
| `minilm_uz_512` | 0.482 | 0.275 | 0.253 | 0.327 | 0.488 | 0.624 | 0.369 |

#### Variant − lat farqi (juftlangan, 95% CI); tanlangan modellar

| Model | Belebele cyrQ | Belebele cyrD | Belebele cyr | Belebele apostQ | WebFAQ cyrQ |
|---|---|---|---|---|---|
| `arctic` | −0.111 [−0.128, −0.093] | −0.035 [−0.046, −0.023] | −0.054 [−0.069, −0.039] | −0.002 [−0.005, +0.000] ⁿˢ | −0.045 [−0.055, −0.034] |
| `bge_m3` | −0.099 [−0.115, −0.084] | −0.060 [−0.073, −0.047] | −0.057 [−0.071, −0.044] | −0.001 [−0.003, +0.002] ⁿˢ | −0.039 [−0.050, −0.029] |
| `e5_instruct` | −0.140 [−0.160, −0.121] | −0.050 [−0.063, −0.038] | −0.101 [−0.119, −0.083] | −0.000 [−0.002, +0.002] ⁿˢ | −0.077 [−0.092, −0.063] |
| `nomic_v2_moe` | −0.217 [−0.239, −0.194] | −0.145 [−0.164, −0.126] | −0.120 [−0.138, −0.101] | −0.004 [−0.008, −0.000] ⁿˢ | −0.121 [−0.136, −0.105] |
| `jina_v3` | −0.335 [−0.363, −0.309] | −0.190 [−0.213, −0.168] | −0.289 [−0.315, −0.262] | +0.006 [+0.003, +0.011] | −0.260 [−0.280, −0.239] |
| `qwen3_4b` | −0.016 [−0.029, −0.003] ⁿˢ | −0.012 [−0.022, −0.003] ⁿˢ | −0.003 [−0.017, +0.010] ⁿˢ | +0.006 [+0.002, +0.010] ⁿˢ | −0.022 [−0.032, −0.013] |
| `qwen3_4b_off` | −0.021 [−0.033, −0.009] | −0.007 [−0.015, +0.002] ⁿˢ | −0.011 [−0.023, +0.002] ⁿˢ | +0.002 [−0.003, +0.007] ⁿˢ | −0.025 [−0.035, −0.016] |
| `me5_large` | −0.346 [−0.371, −0.320] | −0.090 [−0.108, −0.073] | −0.266 [−0.293, −0.240] | +0.010 [+0.006, +0.014] | −0.222 [−0.242, −0.203] |
| `e5_small_uz` | −0.182 [−0.203, −0.161] | −0.124 [−0.143, −0.105] | −0.159 [−0.180, −0.137] | +0.007 [+0.003, +0.011] | −0.115 [−0.131, −0.100] |
| `gemma2` | −0.045 [−0.063, −0.028] | −0.065 [−0.082, −0.050] | +0.007 [−0.011, +0.025] ⁿˢ | +0.010 [+0.003, +0.018] ⁿˢ | −0.072 [−0.085, −0.059] |
| `granite_278m` | −0.379 [−0.407, −0.350] | −0.267 [−0.294, −0.240] | −0.222 [−0.249, −0.195] | −0.021 [−0.029, −0.013] | −0.297 [−0.319, −0.275] |
| `bm25_stem` | −0.001 [−0.003, +0.000] ⁿˢ | −0.001 [−0.003, +0.000] ⁿˢ | 0.000 (bir xil) | 0.000 (bir xil) | −0.002 [−0.005, −0.000] ⁿˢ |

ⁿˢ: Holm bilan tuzatilgan p ≥ 0.05 (26 modelli oila ichida, sign-flip). qwen3_4b'ning cyrQ va cyrD CI'lari 0 ni o'z ichiga olmaydi, lekin Holm'dan keyin p 0.062 va 0.060 ga teng, shuning uchun ular ishonchli farq deb hisoblanmadi.

Qolgan 14 model uchun cyrQ, cyrD va cyr farqlari jadvalda yo'q. Ular orasida Holm'dan keyin ishonchli bo'lmaganlari:
- `tfidf` va `bm25` (hamma joyda |Δ| ≤ 0.0023);
- cyr variantida `gte_ml_base` (+0.010), `gemma2_ret`, `gemma_300m`.

Qolganlarining hammasi ishonchli pasaydi.

apostQ variantida jadvalda yo'q modellar orasidagi ishonchli farqlar: `e5_small_uz_512` +0.007, `gemma2_ret` +0.013, `qwen3_0.6b` −0.008 (Holm p 0.040). Jadvaldagilardan apostQ'da ishonchli farq qilganlar: `jina_v3`, `me5_large`, `e5_small_uz` (yaxshilangan) va `granite_278m` (yomonlashgan).

#### arctic + bge variantlarda

| To'plam / variant | arctic nDCG@10 | arctic R@1 | arctic top-20 qamrovi | **arctic + bge nDCG@10** | arctic + bge R@1 | Δ bge [95% CI] (yaxshi / yomon) | arctic + bge: lat'ga nisbatan Δ [95% CI] (yaxshi / yomon) | bge vaqti (s) | Xotira (GB) |
|---|---:|---:|---:|---:|---:|---|---|---:|---:|
| Belebele lat (asosiy) | 0.879 | 0.818 | 0.957 | **0.937** | 0.913 | +0.058 [+0.046, +0.071] (105 / 13) | — | 277.3 | 3.7 |
| Belebele cyrQ | 0.768 | 0.680 | 0.899 | **0.878** | 0.852 | +0.109 [+0.093, +0.126] (183 / 19) | −0.059 [−0.075, −0.043] (17 / 86) | 276.4 | 3.9 |
| Belebele cyrD | 0.844 | 0.761 | 0.943 | **0.920** | 0.892 | +0.077 [+0.063, +0.091] (151 / 16) | −0.016 [−0.026, −0.006] (20 / 38) | 385.7 | 3.9 |
| Belebele cyr | 0.825 | 0.746 | 0.933 | **0.906** | 0.874 | +0.082 [+0.067, +0.098] (152 / 27) | −0.030 [−0.044, −0.017] (22 / 64) | 398.1 | 3.6 |
| Belebele apostQ | 0.876 | 0.813 | 0.958 | **0.940** | 0.918 | +0.063 [+0.051, +0.077] (112 / 13) | +0.003 [+0.000, +0.007] (9 / 1) | 278.5 | 3.7 |
| WebFAQ lat (asosiy) | 0.887 | 0.813 | 0.982 | **0.897** | 0.819 | +0.010 [−0.000, +0.020] (130 / 117) | — | 242.2 | 3.3 |
| WebFAQ cyrQ | 0.842 | 0.749 | 0.954 | **0.868** | 0.796 | +0.026 [+0.015, +0.037] (180 / 104) | −0.029 [−0.038, −0.020] (65 / 132) | 273.1 | 3.5 |

**Variantlar ichida modellarni solishtirish** (nDCG@10, 95% CI):
- **Belebele cyrQ:**
  - eng yaxshi embedderlar: `bm25_stem` 0.854, `qwen3_4b_off` 0.851, `qwen3_4b` 0.840;
  - bm25_stem − qwen3_4b_off = +0.003 [−0.018, +0.024], ya'ni teng;
  - arctic + bge − qwen3_4b_off = +0.027 [+0.008, +0.047] (122 / 84);
  - qwen3_4b − arctic = +0.071 [+0.052, +0.091].
- **Belebele cyr:** arctic + bge − qwen3_4b_off = +0.045 [+0.028, +0.064].
- **Belebele cyrD:** arctic + bge − qwen3_4b_off = +0.056 [+0.038, +0.073]; qwen3_4b − arctic = −0.001 [−0.018, +0.017].
- **WebFAQ cyrQ:**
  - eng yaxshi embedderlar: `arctic` 0.842 va `bge_m3` 0.842 (bge_m3 − arctic = −0.001 [−0.013, +0.012]);
  - qwen3_4b − arctic = −0.023 [−0.036, −0.009];
  - arctic + bge − qwen3_4b_off = +0.038 [+0.026, +0.052].

### 2.6 Asosiy xulosalar (run_A)

1. **Embedderlar: g'olib to'plamga bog'liq.**
   - Belebele'da `bge_m3` 0.908, `e5_instruct` 0.907 va `e5_instruct_web` 0.906 bitta guruhni tashkil qiladi (bge_m3 − e5_instruct = +0.001 [−0.011, +0.013]). Uchalasi ham arctic'dan ishonchli yuqori, taxminan +0.03 (masalan, bge_m3 +0.030 [+0.019, +0.042]).
   - WebFAQ'da birinchi o'rinda `jina_v3`: 0.912, arctic'dan +0.025 [+0.015, +0.035]. Lekin Belebele'da jina_v3 arctic'dan past: −0.016 [−0.030, −0.003].
   - e5_instruct WebFAQ'da arctic'dan −0.051 [−0.063, −0.039] past.
   - Ikkala to'plamda ham yuqori guruhda turgan yagona model `bge_m3`. U Belebele'da arctic'dan +0.030 yuqori, WebFAQ'da arctic bilan teng (−0.006 [−0.016, +0.003]).
2. **Leksik baseline Belebele'da kuchli.** `bm25_stem` Belebele'da 0.855 (arctic'dan −0.024 [−0.042, −0.006]), WebFAQ'da esa atigi 0.757. O'zbekcha qo'shimchalarni kesish BM25'ga +0.137 va +0.063 qo'shadi.
3. **Katta Qwen3-Embedding-4B o'zini oqlamaydi.** U arctic'dan Belebele'da −0.023, WebFAQ'da −0.045 past, ~14–15 marta sekin (96.0 s va 6.5 s; 132.3 s va 9.1 s). Rasmiy prompt (`qwen3_4b_off`) uni +0.016 va +0.013 ga ko'taradi, lekin arctic darajasiga yetkazmaydi.
4. **O'zbekchaga moslangan kichik modellar ko'p tilli katta modellardan past.** `e5_small_uz` arctic'dan −0.083 va −0.108 past, `minilm_uz` −0.39 va −0.26 past. 512 tokenli kesish natijani ±0.007 dan ko'p o'zgartirmadi.
5. **Belebele'da 7 rerankerdan 5 tasi foyda beradi.**
   - Eng yaxshisi `bge`: +0.058 [+0.046, +0.071]. U R@1 bo'yicha 93 ta xatoni tuzatdi va 7 ta to'g'ri javobni buzdi.
   - `qwen3_4b` (+0.054) bge'dan farq qilmaydi: −0.004 [−0.010, +0.002]. Lekin u 17.5 marta sekin (4852.9 s va 277.3 s) va ~8 marta ko'proq xotira oladi (29.3 GB va 3.7 GB).
   - `jina_v2_ml` (+0.045) bge'dan biroz past (−0.013 [−0.019, −0.007]), lekin ~3 marta tez (93.3 s).
   - `mxbai_large` (−0.050) va `gte_ml_rerank` (−0.104) natijani ishonchli yomonlashtiradi.
6. **WebFAQ'da rerankerlar deyarli foyda bermaydi.**
   - Faqat `qwen3_4b` ishonchli: +0.014 [+0.003, +0.025], Holm p = 0.037.
   - `bge` chegarada: +0.010 [−0.000, +0.020], Holm p = 0.109.
   - qwen3_4b va bge orasida farq yo'q: +0.004 [−0.005, +0.013].
   - 127 savollik MTEB test qismida birorta reranker ishonchli foyda bermadi.
   - Qolgan 5 rerankerdan 4 tasi natijani ishonchli pasaytiradi: bge_gemma (−0.028), qwen3_0.6b (−0.039), mxbai_large (−0.062), gte_ml_rerank (−0.198). `jina_v2_ml` farqi ahamiyatsiz: −0.009 [−0.020, +0.002], Holm p = 0.113.
7. **Kirillcha savollar neyron modellarga qattiq zarba beradi.**
   - cyrQ'da arctic −0.111, e5_instruct −0.140, jina_v3 −0.335, me5_large −0.346 ga tushadi.
   - Neyron modellar ichida eng barqarori Qwen3-Embedding-4B: −0.016 (ns, `qwen3_4b`) va −0.021 (`qwen3_4b_off`).
   - Leksik modellar normallashtirish tufayli deyarli o'zgarmaydi (|Δ| ≤ 0.0023).
   - 23 neyron modeldan 17 tasida kirillcha korpus (cyrD) kirillcha savoldan (cyrQ) kamroq zarar qiladi, masalan arctic'da −0.035 va −0.111. Aksincha bo'lganlar: gemma2, gemma2_ret, gte_ml_base, gemma_300m, minilm_uz, minilm_uz_512.
   - Reranker yo'qotishning katta qismini tiklaydi. bge foydasi cyrQ'da qariyb ikki barobar ko'p: +0.109, lat'da +0.058. Shunga qaramay arctic + bge cyrQ'da lat'dan −0.059 [−0.075, −0.043] past qoladi. WebFAQ cyrQ'da esa −0.029 [−0.038, −0.020] past.
8. **Rasmiy apostrof (oʻ/gʻ) asosiy modellarga ta'sir qilmaydi.** arctic, bge_m3 va e5_instruct'da |Δ| ≤ 0.0023 va Holm'dan keyin ahamiyatsiz (CI'lar 0 ni o'z ichiga oladi). Ayrim modellar biroz yaxshilanadi (gemma2_ret +0.013, me5_large +0.010, e5_small_uz va e5_small_uz_512 +0.007, jina_v3 +0.006), granite_278m (−0.021) va qwen3_0.6b (−0.008) esa yomonlashadi. arctic + bge'dagi +0.003 [+0.000, +0.007] faqat 10 ta savolga tegishli (9 tasi yaxshilangan, 1 tasi yomonlashgan), shuning uchun uni ustunlik deb bo'lmaydi.

### 2.7 Batch hajmi, xotira, XATO va to'xtatilgan ishga tushirish

- **Embedding batch:** barcha 23 neyron embedderda standart `16` ishlatilgan. Jurnallarda `emb batch:` qatori yo'q, u faqat 16 dan boshqa qiymatda chiqadi. Hozirgi kod har neyron embedder uchun `emb_batch_size` maydonini yozadi, run_A JSON'larida esa bu maydon yo'q. Demak `--emb-batch-size` parametri run_A'dan keyin (kod izohiga ko'ra UzRAG uchun) qo'shilgan. run_A'da embedding batch'i kamaytirilgan model **yo'q**.
- **Reranker batch:** run_A'ning barcha reranker natijalarida va qwen3_4b'ning alohida ishga tushirishida `batch_size: 20`. Batch'i kamaytirilgan reranker **yo'q**. OOM bo'lganda nomzodlarni bo'lib hisoblash (`oom_splits`) mexanizmi run_A paytida kodda hali yo'q edi: hozirgi kod bu maydonni har doim yozadi, run_A JSON'larida esa u yo'q, OOM ham bo'lib hisoblash bilan emas, XATO bilan tugagan.
- **XATO, NaN, OGOHLANTIRISH:**
  - `run_A.log`, `run_A_qwen3_4b_webfaq.log` va `natija_A/*.txt` da **bitta** XATO bor. Bu WebFAQ'dagi `qwen3_4b` reranker.
  - 18:34:44–18:39:43 orasida allokatorning 4 ta "memory allocation failed with OOM" ogohlantirishi chiqdi, keyin `XATO: OutOfMemoryError: ... Tried to allocate 1.04 GiB ... 836.50 MiB is free ... 26.21 GiB is allocated by PyTorch, and 4.33 GiB is reserved by PyTorch but unallocated`. PyTorch zaxiralagan, lekin tensorlarga berilmagan 4.33 GiB xotira bo'linib ketganini (fragmentatsiya) ko'rsatadi; PyTorch xabarining o'zi ham shu holda `expandable_segments:True` ni tavsiya qiladi.
  - Natija faylida bu model yo'q. Qayta ishga tushirishda batch 20 qoldi va faqat `expandable_segments:True` qo'shildi (foydalanuvchi shu variantni tanlagan). Ish xatosiz tugadi: 4813.5 s, ~28.3 GB.
  - NaN yoki `[OGOHLANTIRISH]` qatorlari yo'q.
  - Natijaga ta'siri alohida tekshirilmagan ogohlantirishlar ham bor:
    - jina_v3 va jina_v2_ml tokenizer'i uchun `fix_mistral_regex` haqida (16 qator: 14 tasi jina_v3, 2 tasi jina_v2_ml; Mac jurnalida ham 16 ta). Ogohlantirish matni noto'g'ri tokenlash haqida ogohlantiradi;
    - gte_ml_base'da `classifier.*` UNEXPECTED;
    - bge_gemma'da `hidden_act="gelu"` haqida.
- **Sekin rerankerlarning xotirasi** (³-izohdagi o'lchov bilan, Belebele va WebFAQ): qwen3_4b 29.3 va 28.3 GB, bge_gemma 26.5 va 26.0 GB, mxbai_large 15.2 va 16.9 GB. 32 GB'lik V100'da qwen3_4b WebFAQ'da chegaraga yetdi. WebFAQ javoblari o'rtacha qisqaroq (o'rtacha 272 va 539 belgi), lekin eng uzun javob Belebele'dagi eng uzun matndan ikki barobardan ko'proq uzun (3478 va 1548 belgi). OOM aynan shunday uzun nomzodlarda bo'lganmi, tekshirilmagan.
- **To'xtatilgan ishga tushirish** (`loglar/run_A_toxtatilgan_1.log`):
  - run_A birinchi marta 12:38:08 da boshlangan va qwen3_4b embedderi yuklanayotganda, taxminan 40 soniyadan keyin to'xtatilgan (jurnalga oxirgi yozuv 12:38:47 da).
  - Sabab jurnalning o'zida yozilmagan. Sessiya transkriptiga ko'ra, jarayon uni ishga tushirgan vosita jarayoniga bog'lanib qolgan va vosita yopilsa uzilib qolishi mumkin edi. Shuning uchun u to'xtatilib, 12:39:14 da `setsid` bilan mustaqil sessiyada qayta ishga tushirilgan. Qisman `belebele_uzn_emb` fayllari oldin o'chirilgan.
  - O'sha qisqa ishga tushirishdagi raqamlar yakuniy ishga tushirishdagi bilan bir xil: tfidf 0.736, bm25 0.718, bm25_stem 0.855, arctic 0.879, e5_instruct 0.907 (ikkala `dtype:` qatori ham `torch.float32`).

### 2.8 Mac natijalari bilan solishtirish (faqat muhit tekshiruvi)

*Bu jadval faqat takrorlanuvchanlikni tekshirish uchun. Maqoladagi barcha raqamlar DGX'dan olingan.*

| Guruh (`natija_A/` va `natija_A_mac/` dagi bir xil fayl va model) | Juftliklar | max \|Δ nDCG@10\| (DGX − Mac'da) | To'g'ri hujjat o'rni bir xil bo'lgan savollar |
|---|---:|---|---:|
| Belebele lat, 26 embedder | 26 | < 0.00001 | 23 390 / 23 400 |
| WebFAQ lat, 26 embedder | 26 | < 0.00001 | 32 836 / 32 838 |
| Belebele cyrQ, cyrD, cyr, apostQ, 26 embedder | 104 | 0.00008 (me5_large, cyr: Mac'da 0.59007, DGX 0.59015) | 93 576 / 93 600 |
| WebFAQ cyrQ, 26 embedder | 26 | < 0.00001 | 32 829 / 32 838 |
| Rerankerlar: Belebele'da 4 tez, bge_gemma, qwen3_4b; WebFAQ'da 4 tez, mxbai_large | 11 | < 0.00001 | 11 715 / 11 715 |
| Variantlarda arctic + bge | 5 | < 0.00001 | 4 863 / 4 863 |

Jami 198 ta model-fayl juftligi bor. Ularning hammasi 3-xona aniqlikkacha mos keladi, eng katta farq 7.7·10⁻⁵. Rerankerlarda to'g'ri hujjatning o'rni hamma savolda bir xil. Embedderlarda 182 676 savoldan 45 tasida o'rin farq qiladi. Bu, ehtimol, CUDA va MPS yadrolari orasidagi suzuvchi nuqta yaxlitlash farqi (alohida tekshirilmagan).

Mac'da hisoblanmagani uchun solishtirib bo'lmaydiganlar:
- Belebele `mxbai_large` (Mac'da MPS OOM);
- WebFAQ `bge_gemma` va `qwen3_4b`.

Vaqt bo'yicha (Mac'da / DGX): qwen3_4b Belebele 6184.8 / 4852.9 s, bge_gemma 2838.6 / 2168.9 s, mxbai_large WebFAQ 2340.0 / 1870.3 s, bge Belebele 273.7 / 277.3 s.
---

## 3. Tarjima, ikki tilli indeks va RAG (run_B)

**Apparat va muhit:**
- Torch qismlari (NLLB, arctic, bge) DGX Station'ning GPU1'ida ishladi: Tesla V100-DGXS-32GB, torch 2.14.1+cu126, transformers 5.22.1, sentence-transformers 6.2.0.
- Torch modellarining aniqligi hamma joyda **float32**:
  - barcha `tarjima_*.txt` va `ikki_tilli_*.txt` fayllarida faqat `dtype: torch.float32` yozilgan (jami 13 qator, boshqa dtype yo'q);
  - NLLB tarjima meta'sida `dtype: float32`;
  - natija JSON'larining `env` maydonida `fp32_matmul: ieee` (TF32 o'chiq) va `bf16_used: False`.
  
  Torch qismida float16 ishlatilmagan. LLM'lar esa Ollama'da Q4_K_M kvantlangan og'irliklar va f16 KV kesh bilan ishlagan (`OLLAMA_KV_CACHE_TYPE=f16`, 3.7-bo'lim). Bu Ollama sozlamasi, torch dtype'i emas.
- LLM qismi `ollama-bench` konteynerida (GPU2) ishladi: Ollama 0.33.3.

**Ma'lumot:** Belebele `uzn_Latn`, 900 savol. Tillararo to'plamda 488 ta ruscha yoki inglizcha matn bor, ular `link` bo'yicha moslashtirilgan.

**Bajarilish tartibi:**
- run_B ikki marta ishga tushirilgan.
- 1-urinish 2026-11-08 14:47 da boshlangan (`loglar/run_B_rag_cpu.log`). Unda NLLB tarjimasi, tarjima bilan qidiruv va ikki tilli indeks GPU1 da to'liq bajarildi. Bu natijalar `natija_A/` da va ulardan foydalanish mumkin.
- Shu urinishning RAG qismi esa Ollama'da GPU'siz, CPU'da ishlagan. U oxirgi sozlamada to'xtatilgan (3.6-bo'lim).
- 2-urinish 2026-11-09 17:44 da boshlangan (`loglar/run_B.log`). U tayyor torch qadamlarini o'tkazib yuborib, faqat RAG'ni GPU'da qayta bajardi (`natija_rag/`).
- Ikkala jurnalda ham `XATO`, `NaN`, `OGOHLANTIRISH` yoki "qayta urinish" yo'q.

### 3.1 O'zbekcha savolni NLLB bilan tarjima qilib, ruscha (inglizcha) matnlarda qidirish

Tartib quyidagicha:
- 900 ta o'zbekcha savol NLLB-200 bilan ruschaga tarjima qilindi (`nllb_tarjima.py`, num_beams=4, GPU1, float32).
- So'ng 488 ta ruscha matnda arctic va arctic + bge (top-20) bilan qidirildi.
- Korpus va to'g'ri javoblar tarjimasiz o'zbek → rus to'plami bilan aynan bir xil. Shuning uchun hamma qatorlar savollar bo'yicha juftlab solishtiriladi.

Tarjima sifati chrF bilan o'lchandi:
- Etalon: Belebele'ning odam tarjima qilgan ruscha savoli, `(link, question_number)` bo'yicha moslashtirilgan (`data/raw_belebele/rus_Cyrl.jsonl`).
- Hisob: korpus darajasidagi chrF (belgi n-grammalari 1–6, β=2, bo'shliqlarsiz).
- run_B chrF'ni hisoblamaydi, sacrebleu ham o'rnatilmagan. Shuning uchun chrF shu fayllar ustida sacrebleu-CHRF hisobini qayta yozib olindi.
- Tekshiruv: bu hisob Mac'dagi gemma4 qiymatlarini (47.4 va 43.8) bir kasr xonasigacha aynan takrorladi.

| Usul (o'zbekcha savol → ruscha matn) | Tarjima chrF | Tarjima vaqti¹ | arctic nDCG@10 | **arctic + bge nDCG@10** | arctic + bge R@1 | Δ tarjimasiz qidiruvga nisbatan (arctic + bge) [95% CI; klaster CI²] | Yaxshi / yomon savollar |
|---|---:|---:|---:|---:|---:|---|---|
| Tarjimasiz (to'g'ridan-to'g'ri tillararo) | — | — | 0.808 | **0.817** | 0.753 | — | — |
| NLLB-200-distilled-600M | 40.1 | 22 s | 0.877 | **0.907** | 0.859 | +0.089 [+0.070, +0.109]; [+0.068, +0.111] | 166 / 45 |
| NLLB-200-distilled-1.3B | 42.0 | 39 s | 0.889 | **0.925** | 0.878 | +0.108 [+0.088, +0.128]; [+0.088, +0.131] | 178 / 40 |
| NLLB-200-3.3B | 42.6 | 75 s | 0.895 | **0.929** | 0.886 | +0.112 [+0.092, +0.132]; [+0.091, +0.134] | 179 / 39 |
| `gemma4:26b` tarjimasi³ | 47.4 | 220 s (Mac) | 0.897 | **0.928** | 0.883 | +0.111 [+0.092, +0.130]; [+0.091, +0.132] | 180 / 34 |
| `gemma4:e4b` tarjimasi³ | 43.8 | 198 s (Mac) | DGX'da o'tkazilmagan | — | — | — | — |
| Odam tarjimasi (Belebele ruscha savoli), yuqori chegara | 100 | — | DGX'da o'tkazilmagan⁴ | — | — | — | — |
| *Solishtirish uchun: o'zbekcha savol → o'zbekcha matn (link bo'yicha)* | — | — | *0.879* | *0.937* | *0.913* | — | — |

| Usul (o'zbekcha savol → inglizcha matn) | chrF | Tarjima vaqti¹ | arctic nDCG@10 | **arctic + bge nDCG@10** | arctic + bge R@1 | Δ tarjimasiz qidiruvga nisbatan [95% CI; klaster CI] | Yaxshi / yomon savollar |
|---|---:|---:|---:|---:|---:|---|---|
| Tarjimasiz | — | — | 0.779 | **0.790** | 0.718 | — | — |
| NLLB-200-3.3B (uzn → eng) | hisoblanmadi⁵ | 59 s | 0.924 | **0.942** | 0.907 | +0.152 [+0.129, +0.175]; [+0.128, +0.178] | 216 / 32 |

¹ 900 savol, V100 (GPU1), float32, num_beams=4. Model yuklash vaqti (5–8 s) bunga kirmaydi. gemma4 vaqtlari Mac'dagi tarjima faylidan olingan (M5 Max, Ollama'ga 4 ta parallel so'rov).
² Klaster CI matn bo'yicha hisoblangan (488 matn): bir matnning savollari birga qayta tanlanadi. Hamma CI'lar persentil bootstrap, seed 0. Savol bo'yicha 95% CI 10 000 qayta tanlash bilan (`rag_baho.bootstrap_ci`), klaster CI esa 2 000 qayta tanlash bilan olingan (`uzrag_tahlil.cluster_boot_ci`, standart `N_BOOT = 2000`).
³ `data/belebele_mt_uzn2rus_gemma4-*.json` DGX'da qayta yaratilmagan (DGX_KOCHIRISH.md 8-bosqich bajarilmagan). Fayllar arxivdan kelgan Mac tarjimalari:
- vaqtlari Mac bilan bir xil (220 s / 198 s);
- sanasi 2026-11-06 01:06 (e4b) va 01:09 (26b), ya'ni ollama-bench sozlanishidan oldin.

gemma4:26b qatoridagi qidiruv esa DGX'da hisoblangan (`ikki_tilli_rus_gemma26b.json`, `qmt` va `qmt + bge(qmt)` qatorlari). gemma4:e4b tarjimasi bilan qidiruv DGX'da o'tkazilmagan. Mac'da u arctic + bge bilan 0.909 bergan (natijalar.md 4.6).
⁴ run_B'da rus → rus (odam tarjimasi) qidiruvi yo'q. Mac'da bu yuqori chegara arctic + bge bilan 0.967 edi (natijalar.md 4.6).
⁵ Inglizcha xom Belebele fayli (`eng_Latn.jsonl`) loyihada yo'q. Shuning uchun etalon savollarni ishonchli moslashtirib bo'lmadi.

**Juftlab taqqoslashlar** (arctic + bge nDCG@10). Bitta Holm oilasida 20 ta taqqoslash bor: yuqoridagi jadvaldagi 5 ta Δ va quyidagi 15 ta. p klaster darajasidagi sign-flip testidan olingan (10 000):

| Taqqoslash | Δ nDCG@10 | 95% CI | Klaster CI | Holm p | Yaxshi / yomon savollar |
|---|---:|---|---|---:|---|
| NLLB 1.3B − NLLB 600M | +0.019 | [+0.008, +0.030] | [+0.008, +0.031] | 0.018 | 55 / 32 |
| NLLB 3.3B − NLLB 1.3B | +0.004 | [−0.005, +0.013] | [−0.005, +0.014] | 1.0 | 47 / 31 |
| NLLB 3.3B − NLLB 600M | +0.023 | [+0.011, +0.035] | [+0.011, +0.035] | 0.002 | 62 / 30 |
| gemma4:26b tarjimasi − NLLB 3.3B | −0.001 | [−0.011, +0.009] | [−0.011, +0.009] | 1.0 | 40 / 41 |
| bge foydasi: NLLB 600M (arctic + bge − arctic) | +0.030 | [+0.019, +0.042] | [+0.018, +0.041] | 0.002 | 96 / 36 |
| bge foydasi: NLLB 1.3B | +0.036 | [+0.025, +0.048] | [+0.025, +0.049] | 0.002 | 102 / 40 |
| bge foydasi: NLLB 3.3B | +0.035 | [+0.024, +0.046] | [+0.023, +0.047] | 0.002 | 94 / 34 |
| bge foydasi: gemma4:26b tarjimasi | +0.031 | [+0.020, +0.042] | [+0.019, +0.043] | 0.002 | 86 / 37 |
| bge foydasi: NLLB 3.3B, uzn → eng | +0.017 | [+0.007, +0.028] | [+0.006, +0.028] | 0.019 | 64 / 38 |
| bge foydasi: tarjimasiz o'zbek → rus | +0.009 | [−0.005, +0.024] | [−0.006, +0.023] | 1.0 | 111 / 91 |
| bge foydasi: tarjimasiz o'zbek → ingliz | +0.011 | [−0.006, +0.028] | [−0.008, +0.029] | 1.0 | 127 / 106 |
| NLLB 3.3B (→ rus) − o'zbek → o'zbek | −0.007 | [−0.021, +0.007] | [−0.023, +0.008] | 1.0 | 45 / 65 |
| gemma4:26b (→ rus) − o'zbek → o'zbek | −0.008 | [−0.022, +0.005] | [−0.023, +0.005] | 1.0 | 47 / 64 |
| NLLB 3.3B (→ eng) − o'zbek → o'zbek | +0.005 | [−0.009, +0.020] | [−0.011, +0.020] | 1.0 | 50 / 48 |
| NLLB 3.3B: → eng − → rus | +0.012 | [+0.002, +0.023] | [+0.002, +0.024] | 0.20 | 57 / 39 |

Oxirgi to'rtta qatordagi korpuslar turli tilda (o'zbek, rus, ingliz). Savollar va to'g'ri matn id'lari esa bir xil, shuning uchun juftlab solishtirish mumkin.

Kuzatuvlar:
- **Savolni tarjima qilish katta va ishonchli yordam beradi.** NLLB'ning uchala o'lchamida ham rus tili uchun +0.09 dan +0.11 gacha, ingliz tili uchun +0.15. Tarjimadan keyin ruscha (0.929) va inglizcha (0.942) matnlardagi natija o'zbek → o'zbek natijasidan (0.937) ishonchli farq qilmaydi.
- **NLLB o'lchami.** 600M dan 1.3B ga o'tish ishonchli foyda beradi (+0.019, Holm p = 0.018). 1.3B dan 3.3B ga o'tishdagi farq (+0.004) uchun CI 0 ni o'z ichiga oladi, ya'ni farq aniqlanmadi. 3.3B tarjimasi 1.3B dan taxminan 2 baravar sekinroq (75 s va 39 s).
- **chrF va qidiruv natijasi bir xil tartibda emas.** gemma4:26b tarjimasining chrF'i NLLB 3.3B nikidan ancha yuqori (47.4 va 42.6), lekin qidiruv natijasi amalda bir xil (Δ −0.001, CI [−0.011, +0.009]). Demak etalon tarjimaga yaqinlik qidiruv sifatini to'liq belgilamaydi.
- **bge tarjimadan keyin ham ishonchli yordam beradi:** ruschada +0.030 dan +0.036 gacha, inglizchada +0.017. Tarjimasiz tillararo qidiruvda esa foyda uchun CI 0 ni o'z ichiga oladi (+0.009 va +0.011). Bu Mac'dagi xulosani takrorlaydi: bge uchun qiyin holat o'zbekcha savolni boshqa tildagi matnga bog'lash.
- Mac bilan moslik: tarjimasiz qatorlar (0.808 / 0.817 va 0.779 / 0.790) hamda gemma4:26b qatori (0.897 / 0.928) Mac'dagi raqamlar bilan bir xil (natijalar.md 4.5–4.6).

### 3.2 Ikki tilli indeks (`ikki_tilli_indeks.py`, arctic + bge)

Usullar:
- `direct`: o'zbekcha savol va ruscha (inglizcha) matn.
- `qmt`: savol tarjima qilinadi (savol_MT · matn).
- `dmt`: korpus o'zbekchaga tarjima qilinadi (savol_uz · matn_uz_MT).
- `bi_max` = max(direct, dmt), `bi_rrf` = RRF(direct, dmt), `qmt_dmt` = RRF(qmt, dmt), `all_rrf` = RRF(direct, qmt, dmt).
- `+ bge(juft)`: top-20 bge bilan qayta tartiblanadi. Juftlar: orig = (savol_uz, matn_ru), qmt = (savol_MT, matn_ru), dmt = (savol_uz, matn_uz_MT).

Beshta konfiguratsiya sinaldi:
- `rus_nllb33b`: qmt va dmt NLLB 3.3B bilan;
- `rus_gemma26b`: qmt gemma4:26b bilan (Mac tarjimasi), dmt NLLB 3.3B bilan;
- `rus_human_dmt`: dmt odam tarjimasi, ya'ni Belebele'ning o'zbekcha FLORES matnlari. Bu korpus tarjimasi uchun yuqori chegara: bu holda `dmt` aslida o'zbek → o'zbek qidiruvi;
- `eng_nllb33b`;
- `eng_human_dmt`.

Jadvalda nDCG@10 va qavs ichida `direct + bge(orig)` ga nisbatan Δ [95% CI] berilgan. CI'larni skriptning o'zi hisoblagan: savollar bo'yicha juftlangan bootstrap, 10 000. Har bir taqqoslash turi alohida Holm oilasi; bu tur uchun oilada 20 ta taqqoslash bor.

| Usul | rus, NLLB 3.3B | rus, qmt = gemma4:26b | rus, dmt = odam (yuqori chegara) | eng, NLLB 3.3B | eng, dmt = odam (yuqori chegara) |
|---|---|---|---|---|---|
| direct | 0.808 | 0.808 | 0.808 | 0.779 | 0.779 |
| direct + bge(orig) | 0.817 | 0.817 | 0.817 | 0.790 | 0.790 |
| qmt (reranksiz) | 0.895 | 0.897 | 0.895 | 0.924 | 0.924 |
| dmt (reranksiz) | 0.839 | 0.839 | 0.879 | 0.841 | 0.879 |
| qmt + bge(orig) | 0.849 (+0.031 [+0.021, +0.042]) | 0.847 (+0.030) | 0.849 (+0.031) | 0.825 (+0.036 [+0.024, +0.048]) | 0.825 (+0.036) |
| **qmt + bge(qmt)** | **0.929** (+0.112 [+0.092, +0.132]) | **0.928** (+0.111 [+0.092, +0.130]) | 0.929 (+0.112) | **0.942** (+0.152 [+0.129, +0.175]) | 0.942 (+0.152) |
| dmt + bge(dmt) | 0.908 (+0.091 [+0.073, +0.109]) | 0.908 (+0.091) | 0.937 (+0.119 [+0.100, +0.139]) | 0.906 (+0.116 [+0.096, +0.137]) | 0.937 (+0.147 [+0.126, +0.168]) |
| bi_max + bge(dmt) | 0.909 (+0.092) | 0.909 (+0.092) | 0.937 (+0.120) | 0.906 (+0.116) | 0.937 (+0.147) |
| qmt + bge(dmt) | 0.929 (+0.111) | 0.926 (+0.109) | 0.946 (+0.129 [+0.109, +0.149]) | 0.935 (+0.145) | 0.950 (+0.160 [+0.138, +0.182]) |
| qmt_dmt + bge(dmt) | 0.928 (+0.111) | 0.925 (+0.107) | **0.950** (+0.132 [+0.113, +0.153]) | 0.926 (+0.136) | **0.953** (+0.163 [+0.141, +0.185]) |
| all_rrf + bge(dmt) | 0.920 (+0.103) | 0.916 (+0.099) | 0.941 (+0.124) | 0.925 (+0.135) | 0.941 (+0.151) |

Beshala konfiguratsiyada ham 20 ta reranklangan usulning hammasi `direct + bge(orig)` dan ishonchli yaxshi. Eng katta Holm p 0.015 (eng, `bi_rrf + bge(orig)`).

**Asosiy savol: korpusni tarjima qilish kerakmi yoki savolni?** Har bir qator `qmt + bge(qmt)` bilan solishtirilgan. Bitta oilada 12 ta taqqoslash bor. Klaster CI (2 000 qayta tanlash) va klaster sign-flip testi (10 000) ishlatilgan:

| Konfiguratsiya | Taqqoslash | Δ nDCG@10 | Klaster CI | Holm p | Yaxshi / yomon savollar |
|---|---|---:|---|---:|---|
| rus, NLLB | dmt + bge(dmt) − qmt + bge(qmt) | −0.021 | [−0.039, −0.005] | 0.074 | 50 / 73 |
| rus, NLLB | qmt_dmt + bge(dmt) − qmt + bge(qmt) | −0.001 | [−0.014, +0.012] | 1.0 | 53 / 56 |
| rus, NLLB | qmt + bge(dmt) − qmt + bge(qmt) | −0.001 | [−0.010, +0.010] | 1.0 | 47 / 51 |
| eng, NLLB | dmt + bge(dmt) − qmt + bge(qmt) | −0.036 | [−0.052, −0.019] | 0.001 | 38 / 79 |
| eng, NLLB | qmt_dmt + bge(dmt) − qmt + bge(qmt) | −0.015 | [−0.031, −0.000] | 0.26 | 43 / 64 |
| eng, NLLB | qmt + bge(dmt) − qmt + bge(qmt) | −0.007 | [−0.017, +0.003] | 0.89 | 39 / 55 |
| rus, dmt = odam | dmt + bge(dmt) − qmt + bge(qmt) | +0.007 | [−0.008, +0.023] | 1.0 | 65 / 45 |
| rus, dmt = odam | qmt_dmt + bge(dmt) − qmt + bge(qmt) | +0.020 | [+0.007, +0.034] | 0.028 | 69 / 34 |
| rus, dmt = odam | qmt + bge(dmt) − qmt + bge(qmt) | +0.017 | [+0.007, +0.028] | 0.008 | 62 / 28 |
| eng, dmt = odam | dmt + bge(dmt) − qmt + bge(qmt) | −0.005 | [−0.020, +0.011] | 1.0 | 48 / 50 |
| eng, dmt = odam | qmt_dmt + bge(dmt) − qmt + bge(qmt) | +0.011 | [−0.002, +0.025] | 0.59 | 49 / 33 |
| eng, dmt = odam | qmt + bge(dmt) − qmt + bge(qmt) | +0.008 | [−0.001, +0.017] | 0.59 | 42 / 30 |

Xulosa:
- **NLLB bilan eng oddiy va eng yaxshi yo'l savolni tarjima qilish (`qmt + bge(qmt)`).** `qmt_dmt` va `qmt + bge(dmt)` bunga ishonchli foyda qo'shmaydi. `bi_max` va `all_rrf` bilan juftlab taqqoslash qilinmagan, lekin ularning nDCG@10 qiymati `qmt + bge(qmt)` nikidan past (ruscha 0.909 va 0.920, 0.929 ga qarshi).
- Faqat korpus tarjimasi (`dmt`) inglizchada ishonchli yomonroq (−0.036). Ruschada ham yomonroq ko'rinadi (−0.021), lekin Holm'dan keyin p = 0.074.
- Reranker juftligini to'g'ri tanlash indeks turidan muhimroq. bge o'zbekcha savol va ruscha matn juftligida (orig) ishlatilsa, savol tarjimasi `direct + bge(orig)` ga atigi +0.031 (rus) / +0.036 (ingliz) qo'shadi (`qmt + bge(orig)`). bge tarjima qilingan juftlikda ishlatilsa, bu foyda +0.112 / +0.152 ga yetadi (`qmt + bge(qmt)`).
- Faqat korpusning **odam tarjimasi** bo'lsa, ruschada `qmt_dmt + bge(dmt)` (0.950) va `qmt + bge(dmt)` (0.946) savol tarjimasidan ishonchli yaxshi (+0.020 va +0.017). Bu yuqori chegara. NLLB korpus tarjimasi nuqtaviy baholarda bu chegaragacha yetmaydi (0.928 va 0.950).
- `rus_gemma26b` konfiguratsiyasi `rus_nllb33b` bilan deyarli bir xil (ko'rsatilgan qatorlarda farq ≤ 0.004): savol NLLB yoki gemma4 bilan tarjima qilinishi natijani o'zgartirmadi.

### 3.3 FLORES-200 va NLLB ustma-ustligi (cheklov)

Belebele matnlari FLORES-200 dev va devtest jumlalaridan olingan. `run_B.sh` izohiga ko'ra, NLLB-200 checkpoint va giperparametrlarini FLORES-200 dev bo'yicha tanlagan va natijalarini devtest'da e'lon qilgan. `rus_Cyrl→uzn_Latn` va `eng_Latn→uzn_Latn` ham FLORES yo'nalishlari. `nllb_tarjima.py` matnni jumlalarga bo'lib tarjima qiladi (`split: always`), ya'ni NLLB o'z baholash to'plamining jumla birliklarini ko'radi (`run_B.sh` izohi va `ikki_tilli_*.json` dagi `caveat` maydoni).

Shuning uchun:
- NLLB **korpus tarjimasi** (dmt, bi_*, qmt_dmt, all_rrf) natijalarini eng yaxshi holat bahosi deb qarash kerak. Ular FLORES'dan tashqari matnlarda takrorlanmaguncha umumlashtirilmasin.
- **Savol tarjimasi** (qmt) bundan kamroq ta'sirlanadi, chunki Belebele savollari FLORES jumlalari emas. Lekin u qidiradigan matnlar baribir FLORES.
- gemma4 bilan faqat savol tarjimasi bor, shuning uchun "NLLB va gemma4 dmt" taqqoslashi qilinmagan.

### 3.4 To'liq RAG: gemma4:26b va gemma4:e4b, 7 sozlamada

**Usul (`rag_baho.py`):**
- Ma'lumot: Belebele'ning 900 ta ko'p tanlovli savoli. Savol va variantlar o'zbekcha, system prompt inglizcha (prompt `v1`).
- LLM to'g'ri variant raqamini (1–4) tanlaydi.
- Ollama sozlamalari: `think=False`, `temperature=0`, `seed=0`, `num_predict=16`, `num_ctx=8192`, `--workers 4`.
- Sozlamalar:
  - `closed`: matnsiz, pastki chegara;
  - `oracle`: to'g'ri matn beriladi, yuqori chegara;
  - `bm25_k3`, `arctic_k3`, `me5_large_k3`: shu retrieverning top-3 matni (`natija_A/belebele_uzn_emb.json`);
  - `arctic_bge_k1` / `arctic_bge_k3`: arctic + bge'ning top-1 yoki top-3 matni (`natija_A/belebele_uzn_rr_fast.json`).

**Metrikalar (`rag_baho.summarize`):**
- **aniqlik** = `pred == gold` bo'lgan savollar ulushi. CI: persentil bootstrap, 10 000, seed 0.
- **tahlil qilinmadi** (`unparseable`) = javobdan 1–4 raqami ajratib olinmagan savollar. Ular **xato** deb sanaladi.
- **qat'iy emas** (`non_strict`) = javob faqat raqamdan iborat emas.
- **to'g'ri matn kontekstda** (`gold_in_context_rate`) = LLM'ga berilgan matnlar orasida to'g'ri matn bo'lgan savollar ulushi. Aniqlik bu ikki guruh uchun alohida ham beriladi.
- **server s/savol** (`mean_server_sec_per_q`) = Ollama'ning o'zi o'lchagan `prompt_eval + eval` vaqti. Unga navbatda kutish kirmaydi.

**Taqqoslashlar:**
- `taqqosla`: juftlangan farq, McNemar aniq testi, Holm. Model ichida 6 ta taqqoslash, generatorlar orasida 7 ta. Klaster CI 488 ta matn bo'yicha olingan.
- `farq`: farqlar farqi, DiD = (e4b foydasi) − (26b foydasi), bunda foyda = sozlama − closed. Unda ishora almashtirish p, 6 ta taqqoslash uchun Holm, bo'sh joyga nisbatan foyda (acc1 − acc0) / (1 − acc0) va o'tishlar beriladi.

Quyidagi raqamlar haqiqiy GPU natijalari (`natija_rag/`, 2026-11-09).

| Sozlama | gemma4:26b aniqlik [95% CI] | 26b: tahlil qilinmadi | gemma4:e4b aniqlik [95% CI] | e4b: tahlil qilinmadi | To'g'ri matn kontekstda | **26b − e4b** [klaster CI] | McNemar Holm p (7) | 26b to'g'ri / e4b to'g'ri |
|---|---|---:|---|---:|---:|---|---:|---|
| closed (matnsiz) | 0.474 [0.441, 0.507] | 40 | 0.413 [0.382, 0.446] | 0 | — | +0.061 [+0.023, +0.098] | 0.0016 | 175 / 120 |
| oracle (to'g'ri matn) | **0.874** [0.852, 0.896] | 0 | **0.749** [0.720, 0.777] | 0 | 1.000 | +0.126 [+0.097, +0.154] | 1.1e-17 | 145 / 32 |
| bm25 k=3 | 0.683 [0.652, 0.713] | 130 | 0.607 [0.574, 0.639] | 0 | 0.733 | +0.077 [+0.044, +0.109] | 1.9e-05 | 154 / 85 |
| arctic k=3 | 0.803 [0.777, 0.829] | 47 | 0.661 [0.630, 0.692] | 0 | 0.891 | +0.142 [+0.111, +0.173] | 4.1e-18 | 173 / 45 |
| me5_large k=3 | 0.783 [0.756, 0.810] | 71 | 0.664 [0.633, 0.696] | 0 | 0.874 | +0.119 [+0.086, +0.151] | 4.5e-13 | 160 / 53 |
| arctic + bge k=1 | **0.823** [0.798, 0.848] | 27 | **0.723** [0.693, 0.752] | 0 | 0.913 | +0.100 [+0.071, +0.128] | 3.6e-11 | 135 / 45 |
| arctic + bge k=3 | **0.822** [0.796, 0.847] | 25 | 0.680 [0.650, 0.710] | 0 | 0.943 | +0.142 [+0.112, +0.172] | 5.2e-19 | 168 / 40 |

Oxirgi ustunda: 26b to'g'ri va e4b xato javob bergan savollar soni / e4b to'g'ri va 26b xato javob bergan savollar soni.

| Sozlama | 26b: matn kontekstda bor (n) | 26b: matn yo'q (n) | e4b: matn bor | e4b: matn yo'q | O'rtacha prompt tokenlari (26b / e4b) | Server s/savol⁶ (26b / e4b) |
|---|---|---|---:|---:|---|---|
| closed | — | — | — | — | 155 / 151 | 0.229 / 0.125 |
| oracle | 0.874 (900) | — | 0.749 | — | 377 / 373 | 0.348 / 0.166 |
| bm25 k=3 | 0.876 (660) | 0.154 (240) | 0.709 | 0.325 | 768 / 764 | 0.565 / 0.251 |
| arctic k=3 | 0.870 (802) | 0.255 (98) | 0.707 | 0.286 | 772 / 768 | 0.557 / 0.247 |
| me5_large k=3 | 0.872 (787) | 0.168 (113) | 0.713 | 0.327 | 798 / 794 | 0.572 / 0.252 |
| arctic + bge k=1 | 0.882 (822) | 0.205 (78) | 0.760 | 0.333 | 379 / 375 | 0.354 / 0.168 |
| arctic + bge k=3 | 0.860 (849) | 0.196 (51) | 0.702 | 0.314 | 790 / 786 | 0.569 / 0.250 |

⁶ GPU2, V100. Ollama `NUM_PARALLEL=1`, mijoz esa bir vaqtda 4 ta so'rov yuboradi. Shuning uchun devor vaqti/savol (`throughput_sec_per_q`) biroz kattaroq chiqadi: masalan, 26b closed uchun 0.261 s.

**Har bir model ichida: arctic + bge k=3 boshqa sozlamalarga nisbatan** (`g26_taqqos.json`, `ge4_taqqos.json`; Holm 6 taqqoslash ichida):

| arctic + bge k=3 − … | 26b: Δ [klaster CI] | 26b Holm p | 26b yaxshi / yomon | e4b: Δ [klaster CI] | e4b Holm p | e4b yaxshi / yomon |
|---|---|---:|---|---|---:|---|
| oracle | −0.052 [−0.072, −0.033] | 8.4e-07 | 18 / 65 | −0.069 [−0.091, −0.047] | 7.6e-09 | 23 / 85 |
| closed | +0.348 [+0.309, +0.386] | 1.4e-58 | 364 / 51 | +0.267 [+0.226, +0.308] | 1.1e-34 | 318 / 78 |
| bm25 k=3 | +0.139 [+0.109, +0.169] | 1.4e-19 | 160 / 35 | +0.073 [+0.045, +0.101] | 2.1e-06 | 119 / 53 |
| arctic k=3 | +0.019 [+0.001, +0.037] | 0.107 | 43 / 26 | +0.019 [+0.000, +0.038] | 0.157 | 50 / 33 |
| me5_large k=3 | +0.039 [+0.018, +0.059] | 0.0009 | 63 / 28 | +0.016 [−0.007, +0.038] | 0.184 | 55 / 41 |
| arctic + bge k=1 | −0.001 [−0.020, +0.018] | 1.0 | 35 / 36 | **−0.043** [−0.065, −0.021] | 0.0005 | 32 / 71 |

**Farqlar farqi: qidiruv qaysi generatorga ko'proq yordam beradi?** (`farq_ge4_minus_g26.json`.) DiD manfiy bo'lsa, 26b ko'proq foyda oladi. Holm 6 taqqoslash ichida. O'tishlar ustunida "tuzatdi" = closed'da xato, sozlamada to'g'ri bo'lgan savollar (closed'da xato bo'lganlar ichidan); "buzdi" = closed'da to'g'ri, sozlamada xato bo'lganlar (closed'da to'g'ri bo'lganlar ichidan).

| Sozlama | 26b foydasi | e4b foydasi | DiD [klaster CI] | Holm p | Bo'sh joyga nisbatan foyda (26b / e4b) | Bo'sh joyga nisbatan DiD [95% CI]⁷ | O'tishlar 26b: tuzatdi, buzdi | O'tishlar e4b: tuzatdi, buzdi |
|---|---:|---:|---|---:|---|---|---|---|
| oracle | +0.400 | +0.336 | −0.064 [−0.110, −0.019] | 0.023 | 0.761 / 0.572 | −0.189 [−0.242, −0.137] | 385/473, 25/427 | 355/528, 53/372 |
| bm25 k=3 | +0.209 | +0.193 | −0.016 [−0.063, +0.033] | 0.55 | 0.397 / 0.330 | −0.068 [−0.138, +0.004] | 288/473, 100/427 | 280/528, 106/372 |
| arctic k=3 | +0.329 | +0.248 | −0.081 [−0.128, −0.033] | 0.0048 | 0.626 / 0.422 | −0.203 [−0.268, −0.140] | 354/473, 58/427 | 310/528, 87/372 |
| me5_large k=3 | +0.309 | +0.251 | −0.058 [−0.106, −0.008] | 0.050 | 0.588 / 0.428 | −0.160 [−0.224, −0.096] | 344/473, 66/427 | 311/528, 85/372 |
| arctic + bge k=1 | +0.349 | +0.310 | −0.039 [−0.084, +0.007] | 0.20 | 0.664 / 0.528 | −0.135 [−0.191, −0.080] | 360/473, 46/427 | 342/528, 63/372 |
| arctic + bge k=3 | +0.348 | +0.267 | −0.081 [−0.129, −0.032] | 0.0055 | 0.662 / 0.455 | −0.207 [−0.269, −0.147] | 364/473, 51/427 | 318/528, 78/372 |

⁷ Bo'sh joyga nisbatan DiD uchun CI savol bo'yicha bootstrap bilan olingan va Holm bilan tuzatilmagan.

Kuzatuvlar:
- **gemma4:26b hamma 7 sozlamada e4b'dan ishonchli yaxshi** (+0.06 dan +0.14 gacha, Holm p ≤ 0.0016). Ikkala model ham Q4_K_M. 26b MoE: jami 25.2B parametr, ~3.8B faol. e4b esa 7.5B. Shuning uchun bu hisob hajmi taqqoslashi emas, **sig'im** taqqoslashi.
- **Qidiruv sifati javob sifatiga bevosita o'tadi.** bm25 k=3 da to'g'ri matn 73 % hollarda kontekstda, arctic + bge k=3 da esa 94 % hollarda. bm25 k=3 ikkala modelda ham arctic + bge k=3 dan ishonchli past: 26b'da −0.139, e4b'da −0.073.
- arctic + bge va oddiy arctic farqi (+0.019) ikkala modelda ham Holm'dan keyin ishonchli emas.
- Eng yaxshi qidiruv bilan ham oracle'gacha 0.05–0.07 bo'shliq qoladi.
- **k tanlovi:** e4b uchun 3 ta matn 1 ta matndan ishonchli yomonroq (−0.043, 32 / 71), garchi 3 ta matnda to'g'ri matn kontekstda ko'proq bo'lsa ham (0.943 va 0.913). 26b'da farq yo'q (−0.001). Kichik model qo'shimcha matnlar bilan chalg'iyotganga o'xshaydi. Bu faqat kuzatuv, mexanizmi tekshirilmagan.
- **26b qidiruvdan e4b'ga qaraganda ko'proq foyda oladi** (DiD manfiy). arctic k=3, arctic + bge k=3 va oracle'da bu Holm'dan keyin ham ishonchli. bm25 va arctic + bge k=1 da farq aniqlanmadi. me5_large chegarada (Holm p = 0.050).
- Bo'sh joyga nisbatan foyda bilan hisoblaganda ham (shift effektini hisobga olib) 26b'ning ustunligi saqlanadi (bm25'dan tashqari; bu CI'lar Holm bilan tuzatilmagan). Lekin bu DiD qiymatlarining bir qismi 26b'ning javobdan bosh tortishiga sezgir (3.5-bo'lim).

### 3.5 gemma4:26b'ning "javobdan bosh tortishi" (abstention)

26b ba'zan raqam o'rniga inglizcha izoh yozadi. Masalan:
- retrieval sozlamalarida: *"The provided passages do not contain any information regarding…"*;
- closed sozlamada: *"Please provide the text (matn) referred to in the question…"*. Belebele savollari "Matnga ko'ra…" deb boshlanadi.

`num_predict=16` bo'lgani uchun bu javoblar 16 tokenda kesiladi (`finish_reason=length`, kesilgan javoblarning hammasida `eval_tokens = 16`) va raqam chiqmaydi. Natijada `rag_baho.py` ularni "tahlil qilinmadi" deb **xato** sanaydi. e4b'da bunday holat **umuman yo'q**: 7 sozlamaning hammasida 0, javoblarning hammasi qat'iy raqam. Bo'sh javob hech qaysi faylda yo'q.

Quyidagi sonlar `natija_rag/*.jsonl` dan hisoblangan:

| Sozlama (26b) | Tahlil qilinmadi | Shulardan to'g'ri matn kontekstda **yo'q** bo'lganlari | Kesilgan javoblar (`length`) | Raqam ajratilgan, lekin qat'iy emas⁸ | Faqat javob berilgan savollardagi aniqlik (n) | Hozirgi aniqlik → rad etilganlarning hammasi to'g'ri bo'lganda (yuqori chegara) |
|---|---:|---|---:|---:|---|---|
| closed | 40 | — | 40 | 0 | 0.497 (860) | 0.474 → 0.519 |
| oracle | 0 | — | 0 | 0 | 0.874 (900) | 0.874 |
| bm25 k=3 | **130** | 127 / 240 | 133 | 3 | 0.799 (770) | 0.683 → 0.828 |
| arctic k=3 | 47 | 44 / 98 | 52 | 5 | 0.848 (853) | 0.803 → 0.856 |
| me5_large k=3 | 71 | 69 / 113 | 75 | 4 | 0.850 (829) | 0.783 → 0.862 |
| arctic + bge k=1 | 27 | 27 / 78 | 28 | 1 | 0.849 (873) | 0.823 → 0.853 |
| arctic + bge k=3 | 25 | 23 / 51 | 28 | 3 | 0.846 (875) | 0.822 → 0.850 |

⁸ Bu 16 ta javob ham kesilgan izohlar. Ularning 9 tasi `"The provided passages discuss:\n1. …"` ko'rinishida: ro'yxatdagi "1." variant raqami deb olingan, ya'ni bu tahlil xatosi. Qolganlari `"… none of the options (1, 2, …"` (3 ta), `"1, 2, 3 (Note: …"` (2 ta) va boshqa izohlar (2 ta). Ulardan bir nechtasi tasodifan to'g'ri chiqqan: bm25'da 1 ta, arctic k=3 da 2 ta, arctic + bge k=1 da 1 ta. Bitta sozlamada ta'siri ko'pi bilan 2/900 ≈ 0.002.

**Ta'siri:**
- Bosh tortish deyarli faqat **to'g'ri matn kontekstda bo'lmaganda** yuz beradi: retrieval sozlamalarida tahlil qilinmagan javoblarning 92–100 % i shunday holatda. Masalan, bm25'da to'g'ri matn yo'q bo'lgan 240 savolning 127 tasida 26b javob bermagan.
- Shuning uchun 26b'ning "matn yo'q" guruhidagi aniqligi (0.15–0.26) e4b'nikidan (0.29–0.33) past. e4b bunday holda taxmin qiladi (prompt "choose the most likely option" deydi), 26b esa shu ko'rsatmaga qaramay javobdan bosh tortadi.
- To'g'ri matn kontekstda bo'lganda bosh tortish juda kam (har sozlamada 0–3 ta). U yerda 26b aniq ustun: 0.86–0.88, e4b'da 0.70–0.76.
- Bu hodisa 26b aniqligini faqat **pasaytiradi**. Qidiruv yomonlashgan sari jazo kattalashadi: bm25 k=3 da 900 savoldan 130 tasi (14 %). Demak 26b uchun retriever sifati aniqlikka ikki yo'l bilan ta'sir qiladi: to'g'ri matnning bor-yo'qligi va bosh tortish orqali.

**Sezgirlik tahlili.** Bu bizning qo'shimcha hisobimiz, o'lchov emas. Tahlil qilinmagan javoblar uchta qoida bilan baholandi:
1. xato (hozirgi qoida);
2. 0.25 (bir xil ehtimollikdagi tasodifiy taxminning kutilgan qiymati);
3. to'g'ri (26b uchun eng qulay chegara).

Klaster CI `uzrag_tahlil.cluster_boot_ci` bilan hisoblandi (2 000 qayta tanlash). Fayllarda saqlangan klaster CI'lar esa `rag_baho.boot_ci` bilan 10 000 qayta tanlash orqali olingan. Shuning uchun "xato" ustunidagi chegaralar fayldagilardan 0.002 gacha farq qiladi. p — savol bo'yicha ishora almashtirish testi, Holm 6 ta DiD ichida.

| Sozlama | 26b − e4b: xato / 0.25 / to'g'ri | DiD [klaster CI], Holm p: xato | DiD: 0.25 | DiD: to'g'ri |
|---|---|---|---|---|
| closed | +0.061 / +0.072 / +0.106 | — | — | — |
| oracle | +0.126 / +0.126 / +0.126 | −0.064 [−0.109, −0.019], 0.023 | −0.053 [−0.097, −0.009], 0.055 | −0.020 [−0.064, +0.026], 0.64 |
| bm25 k=3 | +0.077 / +0.113 / +0.221 | −0.016 [−0.063, +0.032], 0.55 | −0.041 [−0.087, +0.006], 0.18 | −0.116 [−0.165, −0.067], 0.0006 |
| arctic k=3 | +0.142 / +0.155 / +0.194 | −0.081 [−0.128, −0.032], 0.0048 | −0.083 [−0.129, −0.035], 0.0036 | −0.089 [−0.135, −0.042], 0.0015 |
| me5_large k=3 | +0.119 / +0.139 / +0.198 | −0.058 [−0.106, −0.009], 0.050 | −0.066 [−0.113, −0.017], 0.019 | −0.092 [−0.140, −0.041], 0.0015 |
| arctic + bge k=1 | +0.100 / +0.108 / +0.130 | −0.039 [−0.082, +0.007], 0.20 | −0.035 [−0.078, +0.010], 0.18 | −0.024 [−0.068, +0.021], 0.64 |
| arctic + bge k=3 | +0.142 / +0.149 / +0.170 | −0.081 [−0.129, −0.031], 0.0055 | −0.077 [−0.124, −0.027], 0.007 | −0.064 [−0.113, −0.015], 0.028 |

Xulosa:
- **26b > e4b xulosasi baholash qoidasiga bog'liq emas:** uchala qoidada ham hamma sozlamada klaster CI 0 dan yuqori. Bosh tortish 26b'ni faqat jazolaydi, ya'ni hozirgi jadval 26b uchun eng noqulay holat.
- DiD'ning ishorasi uchala qoidada ham manfiy (26b ko'proq foyda oladi).
- arctic k=3 va arctic + bge k=3 DiD'i uchala qoidada ham Holm'dan keyin ishonchli.
- oracle, bm25 va me5_large DiD'larining ishonchliligi esa bosh tortishni qanday baholashga bog'liq: oracle faqat "xato" qoidasida, bm25 faqat "to'g'ri" qoidasida Holm p < 0.05 beradi; me5_large esa "xato" qoidasida chegarada (0.050), qolgan ikkitasida ishonchli. arctic + bge k=1 hech qaysi qoidada ishonchli emas. Maqolada bu natijalarni ehtiyotkorlik bilan yozish va baholash qoidasini aniq ko'rsatish kerak.
- Kesilgan javoblar 16 tokendan keyin raqam bilan tugashi mumkin edimi, buni fayllardan aniqlab bo'lmaydi.

### 3.6 "CPU hodisasi": `natija_rag_cpu/` va `natija_rag/`

**Nima bo'ldi:**
- run_B'ning 1-urinishida (2026-11-08 17:27 dan 2026-11-09 ~17:43 gacha, `loglar/run_B_rag_cpu.log`) RAG qismi Ollama'da **GPU'siz, CPU'da** ishlagan.
- Fayllardagi dalil tezlik. Ollama'ning o'zi o'lchagan hisoblash vaqti (`mean_server_sec_per_q`) CPU urinishida 26b uchun 10.6–20.3 baravar, e4b uchun 14.9–33.7 baravar katta. Masalan, 26b closed uchun 2.424 s va 0.229 s, e4b bm25 k=3 uchun 8.366 s va 0.251 s.
- 13 ta umumiy sozlamaning devor vaqti yig'indisi CPU'da 85 113 s, GPU'da 4 699 s. 26b tutun sinovining 5 savoli CPU'da 13 s, GPU'da 2 s davom etgan.
- Jurnallarda `size_vram` yoki NVML xatosi yozilmagan. Sabab haqidagi ma'lumot (systemd qayta yuklanishidan keyin konteyner GPU'ga kirishni yo'qotgan, `size_vram: 0`) faqat sessiya xotira qaydida bor, fayllardan tasdiqlanmagan.
- `loglar/ollama_bench_muhit.txt` ga ko'ra, 2026-11-06 da (UTC 12:55) modellar GPU'ga to'liq yuklangan: 31/31 va 43/43 qatlam. (`loglar/ollama_sozla.log` da esa bu paytgacha modellar hali yuklanmagani yozilgan.)
- 1-urinish e4b `arctic_bge_k3` sozlamasida, 239/900 savoldan keyin to'xtagan. Natijalar `natija_rag_cpu/` ga ko'chirilgan va 2026-11-09 17:44 da RAG GPU'da qayta ishga tushirilgan.
- O'sha urinishdagi NLLB, qidiruv va ikki tilli indeks qadamlari Ollama'ga bog'liq emas. Ular torch bilan GPU1 da ishlagan (`qurilma: cuda`), ulardan foydalanish mumkin.

**Natijalar farq qiladimi?** Ikkala urinishda kontekst bir xil: har savolda `ctx_sha1` mos (900/900; e4b k=3 da 239/239). Javoblar esa bit-ma-bit bir xil emas. Buning sababi ehtimol CPU va GPU hisoblash yadrolarining farqi, lekin bu alohida tekshirilmagan.

| Sozlama | 26b: bir xil javob raqami | 26b aniqlik GPU / CPU | 26b Δ (GPU − CPU) [klaster CI] | e4b: bir xil javob raqami | e4b aniqlik GPU / CPU | e4b Δ [klaster CI] |
|---|---|---|---|---|---|---|
| closed | 816/900 | 0.474 / 0.471 | +0.003 [−0.011, +0.018] | 864/900 | 0.413 / 0.407 | +0.007 [−0.003, +0.018] |
| oracle | 885/900 | 0.874 / 0.877 | −0.002 [−0.011, +0.006] | 881/900 | 0.749 / 0.749 | 0.000 [−0.008, +0.008] |
| bm25 k=3 | 858/900 | 0.683 / 0.686 | −0.002 [−0.012, +0.008] | 869/900 | 0.607 / 0.602 | +0.004 [−0.005, +0.014] |
| arctic k=3 | 884/900 | 0.803 / 0.798 | +0.006 [0.000, +0.012] | 880/900 | 0.661 / 0.658 | +0.003 [−0.004, +0.011] |
| me5_large k=3 | 880/900 | 0.783 / 0.784 | −0.001 [−0.009, +0.006] | 877/900 | 0.664 / 0.663 | +0.001 [−0.007, +0.009] |
| arctic + bge k=1 | 881/900 | 0.823 / 0.827 | −0.003 [−0.012, +0.005] | 876/900 | 0.723 / 0.723 | 0.000 [−0.008, +0.009] |
| arctic + bge k=3 | 875/900 | 0.822 / 0.819 | +0.003 [−0.005, +0.012] | 231/239 (tugallanmagan) | — | — |

- Javob raqamining mosligi 90.7 % dan (26b closed) 98.3 % gacha. Aniqlik farqlarining hammasi CI ichida yoki uning chegarasida (McNemar p ≥ 0.125). 26b'ning bosh tortishlar soni ham yaqin: CPU'da 34 / 0 / 139 / 51 / 77 / 28 / 26, GPU'da 40 / 0 / 130 / 47 / 71 / 27 / 25.
- **Demak CPU urinishi xulosalarni o'zgartirmaydi. Lekin maqola uchun asosiy to'plam `natija_rag/` (GPU).** Sabablari:
  1. vaqt o'lchovlari faqat GPU urinishida to'g'ri;
  2. CPU to'plami to'liq emas: e4b `arctic_bge_k3` 239/900, `ge4_taqqos.json`, `g26_minus_ge4.json` va `farq_ge4_minus_g26.json` yo'q;
  3. barcha taqqoslashlar GPU to'plamida hisoblangan.
- CPU va GPU javoblarining farqi shuni ko'rsatadiki, greedy dekodlashda ham savollarning ~2–9 % ida javob o'zgarishi mumkin. Buni takrorlanuvchanlik izohiga yozish kerak.

### 3.7 Ollama versiyasi, model build'lari va sozlamalari

| | gemma4:26b | gemma4:e4b |
|---|---|---|
| Ollama server | 0.33.3 (`ollama/ollama:0.33.3` image, `natija_rag/ollama_*_version.json`) | 0.33.3 |
| Model digest | `001e5dafc3c77684c2307ebc6ab8e336e10c9b18eca52acf547d72fc83c3ca8c` | `dc35e8d9c6061baa6f0fa870975ab6932e2542b579b13ea0f199fa4bb7300c9c` |
| parent_model | `c4-targeted-20260929-26b/model-q4_K_M.gguf` | `gemma4-validation-20260929:e4b-imatrix-attention-q6-q8-draft2` |
| Parametrlar / kvantlash | 25.2B / Q4_K_M | 7.5B / Q4_K_M |
| Kontekst uzunligi (model) | 262 144 | 131 072 |

- **Build'lar Mac'dagi bilan bir xil ko'rinadi.** DGX_KOCHIRISH.md da Mac digest'lari `001e5dafc3c7…` (26b) va `dc35e8d9c606…` (e4b) deb berilgan. DGX'dagi digest'lar shu prefikslar bilan boshlanadi (to'liq digest'ni solishtirib bo'lmadi). Umumiy Ollama'dagi eski build'lar (5571076f3d70, c6eb396dbd59) ishlatilmagan.
- Ollama versiyasi Mac'dagi bilan bir xil: 0.33.3 (DGX_KOCHIRISH.md).
- `natija_rag/` va `natija_rag_cpu/` dagi digest va versiya fayllari ham aynan bir xil.
- ollama-bench muhiti (`loglar/ollama_bench_muhit.txt`, 2026-11-06): `OLLAMA_NUM_PARALLEL=1`, `OLLAMA_KEEP_ALIVE=5m`, `OLLAMA_CONTEXT_LENGTH=8192`, `OLLAMA_KV_CACHE_TYPE=f16`, `OLLAMA_SCHED_SPREAD=false`. Flash attention `auto`, jurnalga ko'ra yoqilgan ("Flash Attention enabled"). O'sha paytda qatlamlarning hammasi GPU'ga yuklangan.
- Shu jurnalda faqat bitta llama-server buyrug'i yozilgan. U gemma4:e4b'niki (`sha256-370c2879f176…` blob'i e4b manifestida bor) va unda `--spec-type draft-mtp --spec-draft-n-max 3` (draft model bilan spekulyativ dekodlash) ko'rinadi. gemma4:26b'ning buyrug'i jurnalda yo'q. Spekulyativ dekodlashning greedy javoblarga ta'siri alohida tekshirilmagan.
- So'rov sozlamalari (`rag_baho.py`): `think=False`, `temperature=0`, `seed=0`, `num_predict=16`, `num_ctx=8192`, mijozda 4 ta parallel so'rov. run_B har bir model uchun avval qizdirish so'rovini va 5 savollik tutun sinovini o'tkazgan: 26b 0.8, e4b 0.2 aniqlik, tahlil qilinmagan javob 0.
- **Mac bilan RAG taqqoslashi yo'q.** Loyiha fayllarida Mac'dagi RAG natijalari (`natija_rag` ning Mac nusxasi) topilmadi.

---

## 4. Xulosa: o'zbekcha RAG uchun nimani tanlash kerak?

*(UzRAG 1200 savol × 4 variant, Belebele 900, WebFAQ 1263 va RAG 900 savol asosida; raqamlar 1–3-bo'limlardan)*

**1. Tavsiya etilgan juftlik: `snowflake-arctic-embed-l-v2.0` + `bge-reranker-v2-m3`.**
- UzRAG `lat`'da 0.838 (1.4). Undan biroz yuqori turgan `arctic+qwen3_4b` (0.845) bilan farq ahamiyatsiz:
  +0.006 [−0.002, +0.015]. Lekin qwen3_4b reranker savolga ~23.6 s oladi, bge esa ~0.53 s, ya'ni ~45 marta sekin (1.9).
- Kirill variantlarining uchalasida ham `arctic+bge` birinchi: `cyrQ` 0.803, `cyrD` 0.757, `cyr` 0.781 (1.5).
- bge arctic ustiga **UzRAG'ning 4 variantining hammasida** ishonchli foyda beradi: +0.047 dan +0.077 gacha (1.8).
  Belebele'da ham foyda beradi: +0.058 [+0.046, +0.071]. WebFAQ'da esa chegarada: +0.010 [−0.000, +0.020] (2.4).

**2. Embedderlar: kuchli guruh bitta emas, g'olib to'plamga bog'liq.**
- UzRAG `lat`'da `arctic` ≈ `bge_m3` ≈ `qwen3_4b_off` (0.765–0.776, farqlar CI ichida).
- Belebele'da `bge_m3` ≈ `e5_instruct` (0.908 / 0.907), arctic'dan ~+0.03 yuqori.
- WebFAQ'da birinchi `jina_v3` (0.912), lekin u Belebele'da arctic'dan past.
- Uchala to'plamda ham yuqori guruhda turgan model: **`bge_m3`**.
- `Qwen3-Embedding-4B` o'zini oqlamaydi: arctic'dan teng yoki past, 14–15 marta sekin. Rasmiy prompt (`_off`) uni biroz
  ko'taradi (+0.011…+0.016). U faqat kirill yozuvida ustun (3-band).

**3. Kirill yozuvi ko'p modellarni keskin pasaytiradi.**
- UzRAG `cyr`'da: `jina_v3` −0.297, `me5_large` −0.208, `arctic` −0.051, `bge_m3` −0.042. Eng barqarori `qwen3_4b` va
  `qwen3_4b_off` (−0.028 / −0.033) (1.7). Belebele va WebFAQ'dagi transliteratsiya qilingan variantlarda ham manzara shunday (2.5).
- Pasayish condensed nDCG' da ham saqlanadi, ya'ni u pool artefakti emas.
- Leksik usullarda (`bm25`, `tfidf`) kirill→lotin normallash bor, ular deyarli o'zgarmaydi.
- Amaliy tavsiya: kirill matn yoki savollar bo'lsa, arctic + bge ishlatiladi (u ham pasayadi, lekin birinchi o'rinda
  qoladi), yoki indekslashdan oldin matn lotinga normallanadi. Bu oxirgi variant bu yerda **sinalmagan**.
- Rasmiy apostrof (oʻ/gʻ U+02BB) asosiy modellarga ta'sir qilmaydi (2.5).

**4. So'zlashuv savollari va qonun matnlari eng qiyin.**
- Hamma modelda so'zlashuv savollari rasmiysidan ishonchli past. Eng yaxshi modellarda farq ~0.12, leksik usullarda ~0.21 (1.6).
- lex.uz moddalari Wikipedia'dan ancha qiyin: eng yaxshi model 0.716 va 0.973.

**5. Leksik baseline: `bm25_stem` ni e'tiborsiz qoldirmang.**
- O'zbekcha qo'shimchalarni kesish BM25'ga katta foyda beradi: UzRAG +0.109, Belebele +0.137, WebFAQ +0.063.
- UzRAG'da `bm25_stem` (0.614) bir qator neyron modellardan, jumladan o'zbekchaga moslangan `e5_small_uz` dan ishonchli yuqori.

**6. Tavsiya etilmaydigan rerankerlar:** `gte_ml_rerank`, `mxbai_large`, `qwen3_0.6b`.
- UzRAG'da uchalasi ham arctic'ni sinalgan barcha variantlarda yomonlashtiradi.
- `gte_ml_rerank` va `mxbai_large` Belebele va WebFAQ'da ham yomonlashtiradi.
- `qwen3_0.6b` Belebele'da biroz foyda beradi (+0.032), WebFAQ'da esa zarar qiladi (−0.039).
- `jina_v2_ml` faqat lotin yozuvida foyda beradi (UzRAG `lat` +0.034, Belebele +0.045).
- `bge_gemma` UzRAG'da teng yoki salbiy, Belebele'da foydali (+0.038), WebFAQ'da zararli (−0.028). U bge'dan har joyda past.

**7. Ikki tilli bilim bazasi (3.1–3.2).**
- O'zbekcha savol bilan ruscha yoki inglizcha matnni to'g'ridan-to'g'ri qidirish zaif: 0.817 / 0.790.
- Savolni NLLB bilan tarjima qilish buni o'zbek → o'zbek darajasiga (0.937) olib chiqadi: NLLB-1.3B 0.925, NLLB-3.3B 0.929
  (rus), inglizchada 0.942. 1.3B dan 3.3B ga o'tish ishonchli foyda bermaydi.
- bge'ni **tarjima qilingan** savol bilan ishlatish kerak (`qmt + bge(qmt)`).
- Korpusni NLLB bilan tarjima qilish savol tarjimasidan yaxshi emas.

**8. To'liq RAG (3.4–3.5).**
- Qidiruv sifati javob sifatiga to'g'ridan-to'g'ri o'tadi. gemma4:26b bilan arctic + bge k=3 0.822, bm25 k=3 0.683,
  to'g'ri matn berilganda (oracle) 0.874.
- gemma4:26b hamma 7 sozlamada gemma4:e4b'dan ishonchli yaxshi (+0.06…+0.14). e4b uchun 1 ta matn 3 tadan yaxshiroq
  (−0.043 [−0.065, −0.021]).
- 26b kontekstda to'g'ri matn bo'lmasa, ko'pincha javobdan bosh tortadi (bm25 k=3 da 130/900). Baholash qoidasi
  natijalarning bir qismiga ta'sir qiladi (3.5).

**Cheklovlar va ochiq qarorlar:**
1. UzRAG qrels'i va savollari LLM'dan, inson tekshiruvi yo'q (1.11). Kichik inson tekshiruvi (masalan 200–300 juft) qrels
   ishonchliligini ancha mustahkamlagan bo'lardi.
2. Sekin rerankerlar (`qwen3_4b`, `bge_gemma`, `mxbai_large`) UzRAG kirill variantlarida sinalmagan. Bu har variantga
   ~7–8 soat GPU vaqti.
3. gemma4 savol tarjimalari Mac'da yaratilgan, DGX'da qayta yaratilmagan. Odam tarjimasi bilan rus → rus yuqori chegarasi
   DGX'da o'tkazilmagan (3.1).
4. LLM baholovchi (DGX_KOCHIRISH.md 11-bosqich) va Hugging Face'ga joylash bo'yicha qaror kutilmoqda.

---

## 5. Fayllar

| Fayl | Mazmuni |
|---|---|
| `natijalar_mac.md` | avvalgi Mac natijalari (20 savollik namuna, 7 til, tillararo qidiruv, gemma4 tarjimasi) |
| `DGX_KOCHIRISH.md` | DGX'ga ko'chirish hujjati: reja, qoidalar, bosqichlar |
| `muhit_dgx_freeze.txt`, `muhit.env`, `muhit_umumiy.sh`, `qurilma.py` | DGX muhiti, GPU ajratish, float32 / TF32 siyosati |
| `loglar/tutun.log`, `natija_tutun/tutun.json` | tutun sinovi (0.4) |
| `run_A.sh`, `natija_A/`, `loglar/run_A*.log` | Belebele va WebFAQ: embedderlar, rerankerlar, variantlar (2-bo'lim) |
| `run_B.sh`, `natija_A/tarjima_*`, `natija_A/ikki_tilli_*`, `natija_rag/`, `loglar/run_B*.log` | tarjima, ikki tilli indeks, RAG (3-bo'lim); `natija_rag_cpu/` = CPU urinishi, ishlatilmaydi |
| `data/uzrag/uzrag_v1_*.json`, `data/uzrag/uzrag_v2_*.json` | UzRAG to'plami: v1 (faqat manba hujjat), v2 (darajali qrels bilan) |
| `data/uzrag/pool.jsonl`, `data/uzrag/pool2.jsonl` | izohlash pool'lari: 1-tur (13 408) va 2-tur (11 255) |
| `izoh_llm/A_juftlik`, `B_juftlik`, `A2_juftlik`, `B2_juftlik`, `hakam`, `hakam2` | LLM izohlash: so'rovlar, xom javoblar, izoh fayllari, nazorat hisobotlari |
| `data/uzrag/qrels.json` | yakuniy qrels (24 663 juft) va turlar bo'yicha kelishuv (`agreement_by_round`) |
| `data/uzrag/r1_zaxira/`, `natija_uzrag_v2/r1_zaxira/` | faqat 1-tur qrels bilan olingan natijalar (faqat o'qish uchun) |
| `run_C.sh`, `natija_uzrag_v2/`, `loglar/run_C.log` | UzRAG v2 benchmark'i (top-20 reytinglar saqlangan) |
| `natija_uzrag_v2/tahlil.{md,json}` | UzRAG statistik tahlili: CI, Holm, Judged@10, condensed, yozuv barqarorligi |
| `uzrag_llm_izoh.py`, `uzrag_llm_hakam.py`, `uzrag_pool_kengaytir.py`, `uzrag_qrels_birlashtir.py`, `uzrag_qrels.py`, `uzrag_tahlil.py` | izohlash, hakamlik, pool kengaytmasi, qrels birlashtirish va tahlil skriptlari |

UzRAG tahlilini qayta hisoblash (GPU kerak emas):

```bash
.venv/bin/python uzrag_qrels_birlashtir.py --out data/uzrag/qrels.json
.venv/bin/python uzrag_qrels.py
.venv/bin/python uzrag_tahlil.py
```
