# DGX'ga ko'chirish: topshirish hujjati (2026-11-06)

Bu hujjat DGX'dagi yangi Claude Code sessiyasi (`embed_reranker_rag`) uchun yozilgan. U arxiv ichida yo'q (hujjatda
arxivning o'z sha256'i keltirilgan), shuning uchun alohida yetkaziladi va loyiha papkasiga saqlanadi. Bu sessiya oldingi suhbatni
eslamaydi, shuning uchun bu yerda ishni davom ettirish uchun kerak bo'lgan hamma narsa bor. Mac'dagi sessiya:
"O'zbek embedding va reranker taqqoslash (Maqola)" (Remote Control orqali xabar yuborish mumkin).

## 1. Loyiha va hozirgi holat

`uz-eval` - maqola uchun o'zbek tili embedding, reranker va RAG modellarini taqqoslash (benchmark). Foydalanuvchi
quyidagi 5 bandli rejani tasdiqlagan:
1. o'zbekcha mahalliy test to'plami: lex.uz + Wikipedia, lotin va kirill, rasmiy va so'zlashuv uslubi,
   2 izohlovchi + kappa, keyin Hugging Face;
2. 10-12 embedder va 4-5 reranker: pullik API va BM25 bilan;
3. kirill va so'zlashuv savollarini katta hajmda sinash;
4. NLLB tarjimasi va ikki tilli indeks;
5. to'liq RAG + LLM baholovchi + inson tekshiruvi.

**Qaror: barcha sinovlar DGX'da BOSHIDAN o'tkaziladi.** Maqoladagi barcha raqam va vaqt o'lchovlari bitta mashinadan
olinishi kerak. Mac (M5 Max, MPS, float32) natijalari faqat solishtirish uchun saqlangan:
- `natija_A_mac/`, `loglar_mac/`: Mac'dagi run_A. U WebFAQ'dagi sekin rerankerlar bosqichida to'xtatilgan.
  Belebele'da mxbai_large MPS xotirasi yetmagani (OOM) uchun yo'q. WebFAQ'da faqat mxbai_large bor (tuzatilgan kod
  bilan: 0.825). WebFAQ'da bge_gemma va qwen3_4b hisoblanmagan.
- ildizdagi `natija_*.json/.txt`: oldingi Mac tajribalari (natijalar.md 1-7-bo'limlar). `tests/test_rag_baho.py`
  `natija_katta_belebele_uzn.json` ga tayanadi.

Mac'dagi taqqoslash uchun asosiy raqamlar (nDCG@10, float32):
- Belebele (900 savol): bge_m3 0.908, e5_instruct 0.907, nomic 0.893, arctic 0.879, bm25_stem 0.855.
- Rerankerlar (arctic top-20 ustida): bge 0.937, jina_v2_ml 0.923, qwen3_0.6b 0.910, gte_ml_rerank 0.775,
  qwen3_4b 0.933 (6185 s), bge_gemma 0.916 (2839 s).
- WebFAQ: jina_v3 0.912, arctic 0.887, bge_m3 0.881. Rerankerlar: bge 0.897, mxbai_large 0.825.
- uz_eval_sample.json (20 savol): arctic 0.957, jina_v3 0.957, qwen3_0.6b 0.722.
  Rerankerlar: bge 0.982, qwen3_0.6b 0.736, mxbai_large 0.688.

float32 bo'lgani uchun DGX raqamlari bular bilan taxminan 3-xona aniqlikkacha mos kelishi kutiladi. Farq katta bo'lsa,
avval muhitni tekshiring.

**UzRAG mahalliy to'plami tayyor**, uni izohlash kerak:
- korpus: lex.uz'dagi 12 hujjat (4445 modda, haqiqiy lotin va kirill) va uz.wikipedia'dan 1440 bo'lak;
- `data/uzrag/uzrag_v1_{lat,cyrQ,cyrD,cyr}.json`: 5885 hujjat, 1200 savol (600 rasmiy, 600 so'zlashuv).

Savollarni Claude Code subagentlari yozgan: `uzrag_claude.py`, prompt v4, har 25 manbaga qoralama agenti va tanqidchi
agent. Tanqidchi taxminan 17 % manbani tuzatgan. Ko'r-ko'rona audit (80 manba, `data/uzrag/claude/audit_80.json`)
natijalari:
- javob matnda bor: 79/80;
- ikki uslub bir xil narsani so'raydi: 66/80, qolgan 14 tasida "deyarli";
- kirill imlosi to'g'ri: 80/80.

Hali bajarilmagan: pool, izohlash HTML'i, 2 izohlovchi, kappa va qrels. UzRAG benchmark'i (`uzrag_v1` bo'yicha
qidiruv) umuman o'tkazilmagan.

## 2. Qat'iy qoidalar (foydalanuvchi qarorlari)

- Foydalanuvchiga **doim o'zbek tilida** javob bering. natijalar.md va kod izohlari ham o'zbekcha.
- 1-2 savollik farqni "aniq g'alaba" demang. Doim juftlangan bootstrap 95 % CI va testlarni (McNemar, sign-flip,
  oila ichida Holm) keltiring.
- **float16 hech qachon ishlatilmaydi** (gemma2 va boshqalarda NaN beradi). Hamma model float32 da ishlaydi.
  V100 da bf16 apparat darajasida yo'q. `qurilma.py`: bf16 faqat `UZ_EVAL_BF16=1` bilan, V100 da baribir o'chiq.
- OpenRouter kaliti faqat `uz-eval/.env` da turadi (chmod 600). Uni foydalanuvchi o'zi yaratadi (hali yo'q).
  Kalitni hech qachon chiqarmang, ko'rsatmang va jurnalga yozmang.
- Hugging Face'ga joylash faqat foydalanuvchining aniq roziligi bilan, yuklashni foydalanuvchining o'zi qiladi.
- Yangilik saytlari to'plamga kiritilmaydi (litsenziya sababli).
- "gemma4:4b" yo'q, o'rniga gemma4:e4b ishlatiladi. gemma4:26b MoE (~3.8B faol parametr), shuning uchun
  e4b va 26b taqqoslashi hisob hajmi emas, sig'im taqqoslashi deb yoziladi.
- **Vaqt o'lchanayotgan sinov (run_A, run_B) paytida o'sha GPU'da boshqa ish bo'lmasin.** Pool run_A va run_B
  orasida ishga tushadi, parallel emas. Shu paytda yordamchi agentlar faqat o'qishi va faqat CPU ishlatishi kerak.
- Dizayn yoki matn tanlovida variantlarni taklif qiling va tasdiqni kuting.

## 3. DGX muhiti va himoyalar

Mashina: dgx-DGX-Station, Ubuntu 24.04, x86_64, 4x Tesla V100-DGXS-32GB (sm_70), drayver 580 (CUDA 13.0).
nvcc yo'q, Python 3.12.3.

| Resurs | Holat | Benchmark uchun |
|---|---|---|
| GPU0 | ishlab turgan STT/TTS servisi (stt-pipeline-api) | **TEGILMAYDI** |
| GPU3 | umumiy Ollama konteyneri (11434, boshqa servislar ishlatadi) | **TEGILMAYDI** |
| GPU1 | bo'sh | run_A, pool, run_B'ning torch qismlari (`UZ_GPU=1`) |
| GPU2 | bo'sh | `ollama-bench` konteyneri (RAG, 127.0.0.1:11435) |

- `muhit.env` (dgx_sozla.sh yaratadi, sir emas) quyidagilarni belgilaydi:
  `UZ_GPU=1`, `HF_HOME=<loyiha>/hf_cache` (umumiy `~/.cache`ga tegilmaydi), `OLLAMA_URL=http://127.0.0.1:11435`,
  `OLLAMA_GPU=2`, `OLLAMA_IMAGE=ollama/ollama:0.33.3` (Mac'dagi Ollama bilan bir xil versiya).
- `muhit_umumiy.sh` ni run_A.sh, run_B.sh va dgx_sozla.sh source qiladi. U quyidagilarni ta'minlaydi:
  - NVIDIA mashinasida `UZ_GPU` berilmasa, ishni to'xtatadi;
  - tanlangan GPU'da boshqa hisoblash jarayoni bo'lsa, ishni to'xtatadi (`UZ_GPU_FORCE=1` bundan mustasno);
  - `CUDA_DEVICE_ORDER=PCI_BUS_ID` qo'yadi, shunda CUDA raqamlari nvidia-smi raqamlari bilan bir xil bo'ladi;
  - TF32'ni o'chiradi.
- run_B Ollama'da **faqat o'z modellarini** (gemma4:26b va e4b) xotiradan chiqaradi va `--host $OLLAMA_URL` ni
  uzatadi. Umumiy Ollama'ga tegilmaydi.
- Mac va DGX turli tarmoqlarda, Mac'dan DGX'ga SSH ishlamaydi. Fayllar foydalanuvchi orqali RustDesk bilan uzatiladi.
  Shuning uchun `kochir.sh` hozir ishlatilmaydi.

## 4. Bajarish tartibi

Loyiha papkasi: `/raid/Projects/embedding_reranker_rag`. Uzoq buyruqlarni `nohup` yoki `tmux` ichida ishga tushiring.

0. **Arxiv** (2026-11-06 da bajarilgan). Tartib:
   - `cd /raid/Projects/embedding_reranker_rag`;
   - `sha256sum uz-eval-dgx.tar.gz` natijasi `178417b82d59e28ad0878ce3f6866568794ed6b1ec20d96c53adee1eef68835c`
     bo'lishi kerak;
   - papka egasi `dgx` bo'lishi kerak; root'niki bo'lsa, foydalanuvchi AVVAL `sudo chown -R dgx:dgx .` qiladi;
   - keyin `tar -xzf uz-eval-dgx.tar.gz`.

   Arxiv Mac'da yaratilgan. Shuning uchun `LIBARCHIVE.xattr.com.apple.provenance` haqidagi tar ogohlantirishlari
   zararsiz.

   Keyingi tuzatishlar alohida kichik arxivda keladi (`uz-eval-tuzatish-*.tar.gz`). Uni ham xuddi shunday tekshirib,
   loyiha papkasida oching: u faqat o'zgargan fayllarni ustidan yozadi.
1. **Muhit.** `./dgx_sozla.sh muhit` quyidagilarni qiladi:
   - `muhit.env` va `.venv` yaratadi;
   - torch 2.14.1+cu126 o'rnatadi (cu126 uchun eng yangisi; Mac'da 2.15.0) va `requirements.txt` ni (Mac'dagi
     versiyalar);
   - tekshiradi: sm_70 torch build'da bor, GPU matmul ishlaydi, flash-attn, xformers va megablocks o'rnatilmagan;
   - natijani `muhit_dgx_freeze.txt` ga yozadi.
2. **Testlar** (CPU, model yuklanmaydi): `.venv/bin/python -m unittest discover -s tests`. Hammasi o'tishi kerak.
   Mac'da 340 test o'tdi, 2 tasi o'tkazib yuborildi (NLLB_REAL_TEST). Linux'da osascript HTML testi ham o'tkazib
   yuboriladi. `test_openrouter` faqat discover orqali ishlaydi.
3. **HF modellar.** `./dgx_sozla.sh modellar` 30 ta repo'ni (~76 GB) aynan Mac'dagi commit SHA'larida va faqat
   Mac'dagi fayllar bilan yuklaydi (manba: `modellar_mac.json`). refs/main shu SHA'ga yoziladi va oxirida
   `modellar.py tekshir` ishlaydi.

   Bitta repo xato bersa ham qolganlari yuklanadi. Oxirida yuklanmaganlar ro'yxati chiqadi va skript xato kodi bilan
   tugaydi. Repo gated bo'lsa (Mac'da `google/embeddinggemma-2` tokensiz yuklangan, shuning uchun ehtimoli kam), kirishni
   foydalanuvchi O'ZI qiladi: `HF_HOME=/raid/Projects/embedding_reranker_rag/hf_cache .venv/bin/hf auth login`.
   Keyin `./dgx_sozla.sh modellar` qayta ishga tushiriladi. Tokenni hech qachon o'zingiz kiritmang.
4. **Ollama (RAG uchun).** `./dgx_sozla.sh ollama` `ollama-bench` konteynerini ochadi:
   - GPU2, 127.0.0.1:11435, modellar `ollama_models/` papkasida;
   - sozlamalar Mac'dagi Ollama 0.33.3 bilan bir xil: NUM_PARALLEL=1, KEEP_ALIVE=5m, KV kesh f16, flash attention
     standart "auto". Mac jurnalida u yoqilgan edi, shuning uchun `OLLAMA_FLASH_ATTENTION` ataylab berilmaydi.

   Ikkala model bo'lsa, skript ularni bir marta yuklaydi. Versiya, env va flash attention holatini
   `loglar/ollama_bench_muhit.txt` ga yozadi (maqola uchun).

   Docker konteyner ochishdan oldin foydalanuvchidan ruxsat so'rang.

   Modellar hali yo'q. `kochir.sh ollama` SSH sababli ishlamaydi, shuning uchun:
   `docker exec ollama-bench ollama pull gemma4:26b`, `docker exec ollama-bench ollama pull gemma4:e4b`, keyin
   `./dgx_sozla.sh ollama` ni qayta ishga tushiring: u digest'ni Mac bilan solishtiradi.

   Mac digest'lari: 26b `001e5dafc3c7...`, e4b `dc35e8d9c606...`. Umumiy Ollama'dagi eski build'lar (5571076f3d70,
   c6eb396dbd59) boshqa. Registrdagi build ham farq qilsa, **foydalanuvchiga ayting**. Ikki yo'l bor:
   - registr build'ini qabul qilib, maqolada qayd etish;
   - Mac build'ini (~25 GB) RustDesk bilan o'tkazish. Kerakli fayllar:
     - Mac'dagi `~/.ollama/models/manifests/registry.ollama.ai/library/gemma4/{26b,e4b}`;
     - shu manifestlarda ko'rsatilgan `~/.ollama/models/blobs/sha256-*` fayllari (ro'yxatni `kochir.sh` dagi
       `ollama()` funksiyasi chiqaradi).

     Ular `<loyiha>/ollama_models/models/` ostiga xuddi shu nisbiy yo'llar bilan qo'yiladi. Konteyner root sifatida
     ishlaydi, shuning uchun `ollama pull` dan keyin u papkalar root'niki bo'ladi. Ularga yozish yoki ularni o'chirish
     uchun foydalanuvchining `sudo`'si kerak. Keyin `./dgx_sozla.sh ollama` qayta ishga tushiriladi.
5. **Tutun sinovi.** `./dgx_sozla.sh tutun` 26 embedder va 7 rerankerni `uz_eval_sample.json` da offline, GPU1 da
   sinaydi. Hech qayerda XATO yoki NaN bo'lmasligi va hammasi `dtype: torch.float32` bo'lishi kerak. Raqamlarni
   1-bo'limdagi Mac namunasi bilan solishtiring.
6. **run_A** (vaqt o'lchanadi, GPU1 bo'sh bo'lsin):
   `mkdir -p loglar && nohup ./run_A.sh > loglar/run_A.log 2>&1 &`.
   - Kuzatish:
     - `./kuzat.sh` cheksiz to'liq ekranli sikl. Uni foydalanuvchi o'z terminalida ishga tushiradi, Claude'ning
       Bash vositasida emas.
     - Sessiyaning o'zi bir martalik tekshiruvlardan foydalanadi:
       `grep '^=== [0-9]' loglar/run_A.log | tail -1; tail -n 5 loglar/run_A.log; nvidia-smi -i 1 --query-gpu=utilization.gpu,memory.used --format=csv`.
   - Natijalar `natija_A/` ga yoziladi. Har bir model xatosi jurnalda XATO deb chiqadi va sinov keyingisiga o'tadi.
   - Xavf: V100'ning xotirasi 32 GB. qwen3_4b reranker Mac'da Belebele'da 24 GB ishlatgan, WebFAQ matnlari esa
     uzunroq. OOM bo'lsa, foydalanuvchi bilan kelishib, faqat o'sha modelni kichikroq `--rr-batch-size` bilan qayta
     ishga tushiring va buni jadvalda qayd eting.
7. **UzRAG pool** (GPU, run_A tugagach):
   `. ./muhit_umumiy.sh; HF_HUB_OFFLINE=1 .venv/bin/python uzrag_pool.py pool --data data/uzrag/uzrag_v1_lat.json --models bm25_stem bge_m3 e5_instruct arctic --k 5 --out data/uzrag/pool.jsonl`.
   uzrag_pool endi CUDA'ni o'zi tanlaydi.
8. **Ixtiyoriy, foydalanuvchidan so'rang.** run_B `data/belebele_mt_uzn2rus_gemma4-26b.json` faylidan foydalanadi,
   bu tarjima Mac Ollama'sida qilingan. Hamma narsa bitta mashinadan bo'lishi uchun uni ollama-bench'da qayta yaratish
   mumkin: `.venv/bin/python tarjima_qil_savollar.py --model gemma4:26b --host http://127.0.0.1:11435 --src data/belebele_cross_uzn_Latn__rus_Cyrl.json --out data/belebele_mt_uzn2rus_gemma4-26b.json`.
9. **run_B** (vaqt o'lchanadi; GPU1 bo'sh, ollama-bench ishlab turgan bo'lsin):
   `mkdir -p loglar && nohup ./run_B.sh > loglar/run_B.log 2>&1 &`. Bo'limlar:
   - 0: mxbai qayta sinovi. run_A'da mxbai hisoblangan bo'lsa, o'tkazib yuboriladi.
   - 1: NLLB tarjimalari `data/` ga.
   - 2: tarjima qilingan savollar bilan qidiruv.
   - 3: ikki tilli indeks.
   - 4: RAG gemma4:26b va gemma4:e4b uchun, 7 sozlamada. Har bir model uchun avval qizdirish va 5 savollik tutun
     sinovi bor. Keyin taqqoslash (Holm) va farqlar farqi (`natija_rag/farq_ge4_minus_g26.json`).

   Qadam natija fayli bo'lsa, o'tkazib yuboriladi. Yonidagi .txt'da XATO bo'lsa, qadam qayta ishlanadi.
10. **Izohlash** (CPU): `.venv/bin/python uzrag_annotatsiya.py html --pool data/uzrag/pool.jsonl --annotator A --out izoh_A.html`
    (B uchun ham xuddi shunday). 2 izohlovchini foydalanuvchi tanlaydi. Keyin
    `uzrag_annotatsiya.py kappa izoh_A.json izoh_B.json --out data/uzrag/qrels.json`.
11. **Keyin.** Quyidagilar hali yozilmagan:
    - qrels'ni `uzrag_v1_*.json` ga birlashtirish;
    - darajali nDCG (hozir `metrics_for_ranking` ikkilik);
    - UzRAG benchmark'i: 4 variant, uslub va soha bo'yicha;
    - LLM baholovchi skripti (OpenRouter kalitidan keyin).

    Shundan keyin natijalar.md'ni yangilash kerak: DGX apparat va dasturiy ta'minoti, float32, jadvallar, CI.
    TF-IDF namunasidagi tuzatish (0.347 -> 0.293) ham hali kiritilmagan.

## 5. 2026-11-06 da DGX uchun qilingan o'zgarishlar

Mac'da eski va yangi kod `uz_eval_sample` da har bir savolgacha bir xil natija berdi (arctic, jina_v3, qwen3_0.6b,
bge, qwen3_0.6b reranker, mxbai_large). Ya'ni o'zgarishlar Mac natijalarini o'zgartirmagan.

- `qurilma.py` (yangi):
  - `pick_device`: cuda > mps > cpu;
  - `bf16_enabled`: faqat `UZ_EVAL_BF16=1` va haqiqiy bf16 apparatida;
  - `set_fp32_policy`: CUDA'da TF32 o'chiq; `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1` bo'lsa ish to'xtaydi;
  - `env_info`: natija JSON'idagi `"env"` maydoni.
- `compare_uz_retrieval.py`:
  - pick_dtype, Qwen3Reranker va Mxbai doim float32 (oldin CUDA'da jimgina bf16 yoki "auto" edi);
  - mxbai `attn_implementation="sdpa"`;
  - bge CrossEncoder'da dtype aniq ko'rsatilgan va jurnalga chiqadi;
  - `device_mem_gb(device)`;
  - natijalarda `"env"`.
- `qoshimcha_yuklovchilar.py`: jina_v3 `use_flash_attn=False`; standart qurilma endi cpu.
- `uzrag_pool.py`: endi CUDA'ni tanlaydi (oldin DGX'da CPU'da ishlardi).
- `ikki_tilli_indeks.py`, `nllb_tarjima.py`: `pick_device` va `set_fp32_policy`; ikki_tilli meta'sida `env`.
- `tarjima_qil_savollar.py`: `num_ctx` 8192 aniq beriladi, `--host` standarti `OLLAMA_URL` dan olinadi.
  `rag_baho.py --host` ham `OLLAMA_URL` dan olinadi.
- `run_A.sh`, `run_B.sh`: `muhit_umumiy.sh` va `pipefail`; model ro'yxati `modellar_royxati.sh` da. run_B'da:
  - XATO'ni hisobga oladigan `done_or`;
  - 0-bo'lim ikkala to'plam uchun ham tekshiriladi;
  - faqat o'z Ollama modellari xotiradan chiqariladi;
  - model mavjudligi, versiyasi va digest'i `natija_rag/ollama_*` ga yoziladi;
  - qizdirish so'rovi `num_ctx` 8192 bilan.
- Mustaqil tekshiruvdan keyingi tuzatishlar (`uz-eval-tuzatish-1` arxivida):
  - `dgx_sozla.sh`: muhit bosqichi `loglar/`, `natija_A/` va `natija_rag/` ni yaratadi; ollama-bench'da flash attention
    "auto" (Mac kabi); flash attention holati `loglar/ollama_bench_muhit.txt` ga yoziladi; model yo'q bo'lsa,
    `pull` ko'rsatmasi chiqadi.
  - `modellar.py`: har bir repo xatosi alohida ushlanadi va oxirida ro'yxat chiqadi.
  - `tests/test_dgx.py`: nvidia-smi bor mashinada ham o'tadi.
- Yangi fayllar: `dgx_sozla.sh`, `modellar.py`, `modellar_mac.json`, `muhit_umumiy.sh`, `modellar_royxati.sh`,
  `requirements.txt`, `kochir.sh` (SSH bo'lganda), `tests/test_dgx.py` (15 test). `kuzat.sh` endi Linux'da ham ishlaydi.

## 6. Ma'lum xavf va eslatmalar

- Jurnallarni doim `XATO`, `NaN` va `OGOHLANTIRISH` so'zlari bo'yicha tekshiring. Jurnal atamalari:
  XATO = xato, OGOHLANTIRISH = ogohlantirish, TAYYOR = tugadi, "o'tkazildi (bor)" = o'tkazib yuborildi,
  tutun sinovi = smoke test, qizdirish = warm-up.
- arctic_m va gte_ml_base uchun `trust_remote_code=False` ataylab qo'yilgan, buni "tuzatmang". mxbai-rerank aynan
  0.1.6 bo'lishi shart.
- CUDA va Metal hisoblash yadrolari farq qiladi. SDPA va BLAS oxirgi xonalarda farq berishi mumkin. Ollama'ning
  greedy javoblari ham Mac'dagidan bitta-bitta farq qilishi mumkin. Bu takrorlanuvchanlik izohiga yoziladi.
- `mem_gb` CUDA'da `memory_reserved`, MPS'da `driver_allocated_memory` bilan o'lchanadi, ularning ma'nosi farq
  qiladi. Rerankerlar har 50 savolda `empty_cache` qiladi (Mac protokoli bilan bir xil).
- Belebele matnlari FLORES-200'dan olingan, NLLB ham shu ma'lumotda sozlangan. Bu cheklov run_B.sh'dagi izohda
  yozilgan va maqolada qayd etilishi kerak.
- WebFAQ taxminan 46 % qimor mavzusida, har savolga bitta javob. Belebele'da so'zlar ko'p mos keladi, shuning uchun
  u yerda BM25 kuchli.

## 7. Foydalanuvchidan kutilayotgan qarorlar

- 2 izohlovchi kim bo'ladi?
- Hugging Face'ga joylansinmi?
- OpenRouter kaliti: pullik modellar va LLM baholovchi uchun.
- gemma4 build'i registrdan olinsinmi yoki Mac'dagisi o'tkazilsinmi (4-bosqich)?
- gemma4 tarjimasi DGX'da qayta yaratilsinmi (8-bosqich)?
- Mac'dagi oldingi qo'shimcha tajribalar (natijalar.md 1-4.6: 7 til, tillararo qidiruv) ham DGX'da qayta
  o'tkazilsinmi?
