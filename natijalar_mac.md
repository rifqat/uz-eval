# O'zbekcha retrieval: embedding va reranker modellar taqqoslash natijalari

**Sana:** 2026-11-05  
**Apparat:** MacBook Pro (Mac17,6), Apple M5 Max (18 yadro), 48 GB RAM, macOS 26.6.2  
**Muhit:** Python 3.12.13 (uv), torch 2.15.0 (MPS), transformers 5.22.1, sentence-transformers 6.2.0, mxbai-rerank 0.1.6  
**Aniqlik (dtype):** barcha neyron modellar MPS'da **float32** (float16 hech qayerda ishlatilmagan; embeddinggemma-2 ham float32)  
**Ma'lumot:** `uz_eval_sample.json`: 30 hujjat, 20 savol (q04 va q10 kirillda), har savolga 1 ta to'g'ri hujjat  
**Kattaroq to'plamlar (4-bo'lim):** Belebele `uzn_Latn` (900 savol / 488 matn) va WebFAQ `uzb` (1263 savol / 1263 javob)

> ## ⚠️ Avval buni o'qing: test to'plami juda kichik
>
> Faqat 20 ta savol bor, shuning uchun **har bir savol nDCG@10 o'rtachasiga ko'pi bilan 0.05 (5 ball) qo'shadi**:
> - to'g'ri hujjat 1-o'rindan 2-o'ringa tushsa, nDCG@10 **−0.018** ga kamayadi;
> - 1-o'rindan 3-o'ringa tushsa, **−0.025** ga kamayadi;
> - top-10 dan butunlay chiqib ketsa, **−0.050** ga kamayadi.
>
> Shuning uchun quyida **1–2 savollik farqlar "aniq ustunlik" deb hisoblanmaydi**. Har bir taqqoslash uchun
> qaysi savollar farq qilgani va paired bootstrap 95% ishonch oralig'i (CI) berilgan. CI 0 ni o'z ichiga olsa,
> farqni statistik jihatdan ishonchli deb bo'lmaydi.
>
> **Yangilanish:** 1–3-bo'limlardagi xulosalar 900 va 1263 savollik ochiq to'plamlarda qayta tekshirildi
> (**4-bo'lim**). Yakuniy xulosa (**5-bo'lim**) ikkala natijaga asoslangan.

---

## 1. Embedding modellar (nDCG@10 bo'yicha saralangan)

| # | Model | HF repo | Parametr | R@1 | R@5 | R@10 | **nDCG@10** | MRR@10 | Vaqt¹ (50 matn) | Tezlik² (500 matn) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `arctic` | Snowflake/snowflake-arctic-embed-l-v2.0 | 568M | 0.90 | 1.00 | 1.00 | **0.957** | 0.942 | 124 ms | 493 matn/s |
| 2 | `e5_instruct` | intfloat/multilingual-e5-large-instruct | 560M | 0.85 | 1.00 | 1.00 | **0.945** | 0.925 | 143 ms | 461 matn/s |
| 3 | `qwen3_4b` | Qwen/Qwen3-Embedding-4B | 4 022M | 0.85 | 1.00 | 1.00 | **0.938** | 0.917 | 1 499 ms | 39 matn/s |
| 4 | `e5_small_uz` | sukhrobnurali/uzbek-e5-small | 118M | 0.75 | 0.95 | 0.95 | **0.876** | 0.850 | 52 ms | 1 531 matn/s |
| 5 | `gemma2` | google/embeddinggemma-2 (faqat matn qismi) | 271M | 0.30 | 0.85 | 0.85 | **0.608** | 0.527 | 140 ms | 417 matn/s |
| 6 | `tfidf` | — (leksik baseline, kirill→lotin) | — | 0.15 | 0.40 | 0.55 | **0.347** | 0.283 | 1 ms | — |

¹ Skript o'lchagan vaqt: 20 savol + 30 hujjatni kodlash, isitishdan (warm-up) keyin, model yuklash vaqti kirmaydi.
Matnlar juda qisqa va kam, shuning uchun bu ustunda 50–150 ms oralig'idagi farqlar deyarli ma'nosiz.  
² Qo'shimcha o'lchov (`loglar/tezlik_500_matn.json`): o'sha matnlar 10 marta takrorlangan (200 savol + 300 hujjat),
MPS, float32. Modellarning **nisbiy** tezligini shu ustun yaxshiroq ko'rsatadi.

**arctic'ga nisbatan juftlab taqqoslash** (nDCG@10 farqi):

| Model | Δ nDCG@10 | 95% CI | arctic'dan yaxshi savollar | arctic'dan yomon savollar | Xulosa |
|---|---:|---|---|---|---|
| e5_instruct | −0.012 | [−0.055, +0.020] | q04 | q14 | **teng** (1 ga 1) |
| qwen3_4b | −0.018 | [−0.093, +0.057] | q04 | q01, q05 | **teng** (1 ga 2) |
| e5_small_uz | −0.080 | [−0.155, −0.018] | — | q04, q05, q14, q18 | arctic'dan past (CI 0 ni o'z ichiga olmaydi) |
| gemma2 | −0.348 | [−0.482, −0.223] | — | 14 ta savol | ancha past |
| tfidf | −0.610 | [−0.761, −0.454] | — | 17 ta savol | ancha past |

**Xulosa:** arctic, e5_instruct va qwen3_4b bu to'plamda **amalda teng**: farq 1–2 savolga to'g'ri keladi.
qwen3_4b ulardan ~12 marta sekin va ~7 marta katta, lekin sifatda ustunlik bermadi.

---

## 2. Rerankerlar (arctic top-20 ustida qayta tartiblash)

| Juftlik | R@1 | R@5 | R@10 | **nDCG@10** | **Δ arctic'ga nisbatan** | 95% CI | Yaxshilagan | Yomonlashtirgan | MRR@10 | Vaqt³ (400 juft) | ≈1 savolga |
|---|---:|---:|---:|---:|---:|---|---|---|---:|---:|---:|
| `arctic` (rerankersiz) | 0.90 | 1.00 | 1.00 | 0.957 | — | — | — | — | 0.942 | — | — |
| `arctic + bge` (BAAI/bge-reranker-v2-m3) | 0.95 | 1.00 | 1.00 | **0.982** | **+0.025** | [0.000, +0.075] | q04 | — | 0.975 | 1.2 s | ~60 ms |
| `arctic + qwen3_4b` (Qwen3-Reranker-4B) | 0.90 | 1.00 | 1.00 | **0.957** | **0.000** | [−0.020, +0.020] | q04 | q11 | 0.942 | 36.9 s | ~1.8 s |
| `arctic + qwen3_0.6b` (Qwen3-Reranker-0.6B) | 0.55 | 0.80 | 0.95 | **0.736** | **−0.221** | [−0.358, −0.101] | — | 9 ta savol | 0.669 | 7.1 s | ~360 ms |
| `arctic + mxbai_large` (mxbai-rerank-large-v2) | 0.50 | 0.75 | 0.95 | **0.688** | **−0.269** | [−0.413, −0.134] | — | 9 ta savol | 0.608 | 15.9 s | ~800 ms |

³ 20 savol × 20 nomzod = 400 (savol, hujjat) jufti, MPS, float32, isitishdan keyin.

Izohlar:
- **bge**: eng yuqori raqamlar, lekin +0.025 **faqat bitta savol (q04) hisobiga**: to'g'ri hujjatni 3-o'rindan 1-o'ringa
  ko'tardi. Hech qaysi savolni yomonlashtirmadi. Bu ijobiy belgi, lekin 20 savolda **aniq ustunlik deb bo'lmaydi**
  (CI pastki chegarasi aynan 0).
- **qwen3_4b**: q04 ni yaxshiladi (3→2), q11 ni yomonlashtirdi (2→3). Ikki o'zgarish bir-birini to'liq muvozanatlagani
  uchun barcha metrikalar arctic bilan bir xil chiqdi. bge'dan ~30 marta sekin, foyda bermadi.
- **qwen3_0.6b** va **mxbai_large** natijani **ishonchli ravishda yomonlashtiradi** (CI 0 dan ancha past). Bu skriptdagi
  xato emasligi tekshirildi (6-bo'lim): ikkalasi ham inglizcha misolda to'g'ri ishlaydi, demak o'zbek tilini tushunmaydi.
  mxbai ko'p savollarda Navro'z hujjatini (d30) birinchi o'ringa qo'yadi, qwen3_0.6b esa ovqat hujjatlarini (d14, d15).

---

## 3. Har bir model qaysi savollarda xato qildi

To'g'ri hujjatning o'rni (1 = birinchi o'rinda; **qalin** = xato, ya'ni R@1 = 0):

| Savol | arctic | e5_instruct | qwen3_4b | e5_small_uz | gemma2 | tfidf | +bge | +qwen3_4b | +qwen3_0.6b | +mxbai |
|---|---|---|---|---|---|---|---|---|---|---|
| q01 Yillik dam olish necha kun | 1 | 1 | **3** | 1 | **2** | **6** | 1 | 1 | **2** | 1 |
| q02 Zararli ishda qo'shimcha dam | 1 | 1 | 1 | 1 | **2** | 1 | 1 | 1 | 1 | 1 |
| q03 Ishdan bo'shatish, ogohlantirish | 1 | 1 | 1 | 1 | **2** | **27** | 1 | 1 | **4** | 1 |
| **q04 Декретда пул тўланадими? (kirill)** | **3** | **2** | 1 | **15** | **21** | **26** | 1 | **2** | **7** | **3** |
| q05 Daromad hisoboti muddati | 1 | 1 | **2** | **2** | **13** | **25** | 1 | 1 | 1 | 1 |
| q06 Chet elga chiqish pasporti | 1 | 1 | 1 | 1 | **2** | **2** | 1 | 1 | 1 | 1 |
| q07 Haydashga ruxsatnoma | 1 | 1 | 1 | 1 | **2** | **22** | 1 | 1 | **6** | 1 |
| q08 Metroda naqd pulsiz to'lov | 1 | 1 | 1 | 1 | 1 | **20** | 1 | 1 | **2** | **18** |
| q09 Samarqandga eng tez | 1 | 1 | 1 | 1 | **2** | **2** | 1 | 1 | 1 | **6** |
| **q10 Самарқанддаги учта мадраса (kirill)** | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | **2** |
| q11 Osh qanday pishiriladi | **2** | **2** | **2** | **2** | **4** | **16** | **2** | **3** | **5** | **7** |
| q12 Isitma, bosh og'rig'i | 1 | 1 | 1 | 1 | **3** | **29** | 1 | 1 | 1 | **4** |
| q13 Bosim baland | 1 | 1 | 1 | 1 | 1 | **14** | 1 | 1 | 1 | 1 |
| q14 Universitetga kirish | 1 | **2** | 1 | **2** | **11** | **11** | 1 | 1 | **8** | **3** |
| q15 O'qish puli uchun qarz | 1 | 1 | 1 | 1 | 1 | **2** | 1 | 1 | **12** | **9** |
| q16 Uy uchun uzoq muddatli qarz | 1 | 1 | 1 | 1 | **2** | 1 | 1 | 1 | 1 | 1 |
| q17 Karta o'g'irlandi | 1 | 1 | 1 | 1 | **5** | **7** | 1 | 1 | **2** | **8** |
| q18 Model yodlab olmasligi | 1 | 1 | 1 | **2** | **4** | **7** | 1 | 1 | 1 | 1 |
| q19 Ma'no bo'yicha qidirish | 1 | 1 | 1 | 1 | 1 | **5** | 1 | 1 | 1 | **5** |
| q20 Sumalak qaysi bayramda | 1 | 1 | 1 | 1 | 1 | **2** | 1 | 1 | 1 | 1 |
| **Xatolar soni (R@1)** | **2** | **3** | **3** | **5** | **14** | **17** | **1** | **2** | **9** | **10** |

### Modellar bo'yicha qisqacha (birinchi o'ringa nima chiqqani)

- **arctic**: q04 → d18 (bolalarni emlash *bepul*), q11 → d15 (somsa).
- **e5_instruct**: q04 → d18, q11 → d15, q14 → d20 (magistraturaga kirish).
- **qwen3_4b**: q01 → d18 (emlash), q05 → d06 (yuridik shaxslar hisoboti: "hisobot" so'zi mos tushgan, lekin jismoniy
  shaxs emas), q11 → d15. Kirillcha q04 ni to'g'ri topgan yagona embedding modeli.
- **e5_small_uz**: q04 → d23 (15-o'rin, deyarli yo'qotdi), q05 → d03, q11 → d15, q14 → d20, q18 → d27 (embedding haqidagi hujjat).
- **gemma2**: 14 ta xato. Ko'pincha to'g'ri hujjat 2-o'rinda, birinchi o'rinda esa o'sha mavzudagi qo'shni hujjat
  (q02 → d03, q03 → d02, q06/q07 → d09). Mavzuni topadi, lekin aniq hujjatni ajrata olmaydi. q04 (21-o'rin) va q05 (13-o'rin) butunlay yo'qolgan.
- **tfidf**: 17 ta xato. Sinonim va parafrazlarni ("dam olish" ↔ "ta'til", "mashina" ↔ "avtomobil") umuman tushunmaydi.
- **+bge**: faqat q11.
- **+qwen3_4b**: q04 (2-o'rin, d05 daromad deklaratsiyasi), q11 (3-o'rin).
- **+qwen3_0.6b**: 9 ta xato. Ulardan 4 tasida top-1 = d14/d15 (ovqat), qolganlarida mavzuga aloqasiz hujjatlar (d26, d05, d20, d08, d09).
- **+mxbai**: 10 ta xato, ulardan 7 tasida top-1 = d30 (Navro'z).

### Kirillcha savollar: q04 va q10

- **q10** "Самарқанддаги учта мадраса қаерда жойлашган?": **muammo yo'q**. Barcha embedding modellar 1-o'rinda topadi,
  hatto tfidf ham (skriptdagi kirill→lotin normalizatsiyasi tufayli). Faqat mxbai buzadi (2-o'rin). So'zlar hujjatdagi
  bilan bir xil (Samarqand, uchta madrasa), faqat alifbo boshqa.
- **q04** "Декретда пул тўланадими?": **to'plamdagi eng qiyin savol**. 1-o'rinda faqat **qwen3_4b** (embedding) va
  **arctic + bge** topadi. Qolganlar: arctic 3, e5_instruct 2, e5_small_uz 15, gemma2 21, tfidf 26.

**Qo'shimcha tajriba: muammo alifbodami yoki so'zdami?** (`translit_test`, to'g'ri hujjatning o'rni)

| Model | q04 kirill | q04 lotin "Dekretda pul to'lanadimi?" | q04 rasmiy "Homiladorlik va tug'ish ta'tilida pul to'lanadimi?" | q10 kirill | q10 lotin |
|---|---:|---:|---:|---:|---:|
| arctic | 3 | 7 | 1 | 1 | 1 |
| e5_instruct | 2 | 15 | 1 | 1 | 1 |
| qwen3_4b | 1 | 2 | 1 | 1 | 1 |
| e5_small_uz | 15 | 17 | 1 | 1 | 1 |
| gemma2 | 21 | 20 | 1 | 1 | 1 |
| arctic + bge | 1 | 1 | 1 | 1 | 1 |
| arctic + qwen3_4b | 2 | 3 | 1 | 1 | 1 |

Bundan ko'rinadiki, q04 dagi muammo **alifboda emas, so'zda**: "декрет" so'zlashuvda ishlatiladigan ruscha so'z, hujjatda
esa rasmiy "homiladorlik va tug'ish ta'tili ... nafaqa" deyilgan. Lotinga o'girish **yordam bermaydi, aksincha
yomonlashtiradi** (arctic 3→7, e5_instruct 2→15). Ehtimol, kirillcha "Декрет" modelning ruscha bilimini ishga soladi.
Rasmiy so'zlar bilan qayta yozilgan savolni esa hamma topadi. (Eslatma: rasmiy variant hujjat so'zlariga juda yaqin,
shuning uchun u faqat yuqori chegarani ko'rsatadi. Kirillcha savollar atigi 2 ta, shuning uchun bu xulosa taxminiy.)

### Hamma model xato qilgan savol: q11 "Osh qanday pishiriladi?"

Barcha 10 konfiguratsiya q11 da xato qildi. To'g'ri hujjat d14 "**Palov** tayyorlash uchun..." deb boshlanadi, "osh" so'zi
umuman yo'q, d15 (somsa) esa "...tandirda **pishiriladi**" deydi. "Osh = palov" sinonimini birorta model bilmaydi va
hammasi leksik mos tushgan somsa hujjatini tanlaydi. Bu, aniqrog'i, o'zbekcha **madaniy va so'zlashuv lug'atidagi**
bo'shliq.

---

## 4. Kattaroq test to'plamlarida qayta sinov (Belebele 900 + WebFAQ 1263 savol)

20 savollik namunadagi xulosalarni tekshirish uchun ikkita ochiq, odamlar tuzgan o'zbekcha to'plam olindi
(`python tayyorla_katta_testlar.py` → `data/`):

| To'plam | Manba | Savollar | Hujjatlar | Xususiyati |
|---|---|---:|---:|---|
| **Belebele** | `facebook/belebele`, `uzn_Latn` (CC-BY-SA-4.0) | 900 | 488 | FLORES matnlari (Wikinews, Wikivoyage, Wikijunior), ingliz tilidan professional tarjima. Savol → u tuzilgan matn (MTEB BelebeleRetrieval yondashuvi). Matn uzunligining medianasi 63 so'z |
| **WebFAQ** | `PaDaS-Lab/webfaq-retrieval`, `uzb` (CC-BY-4.0) | 1263 (1136 train + 127 test) | 1263 | Saytlardagi tabiiy FAQ: savol → javob. Medianasi 29 so'z. Korpusning **~46% qimor/kazino**, ~8% kripto mavzusida |

Ikkalasida ham **kirillcha savol yo'q**. Bunday hajmda bitta savol nDCG@10 o'rtachasiga ko'pi bilan 0.001 qo'shadi
(20 savolda 0.05 edi). Hech narsa o'qitilmagani uchun WebFAQ'ning train savollari ham baholashga qo'shilgan.
MTEB'dagi 127 savollik test qismi alohida ko'rsatilgan. WebFAQ (2025) arctic, bge va e5'dan keyin chiqqan,
shuning uchun ular bu savollarni o'qitishda ko'rmagan.

### 4.1 Belebele (900 savol, 488 matn)

| Konfiguratsiya | R@1 | R@5 | R@10 | **nDCG@10** | MRR@10 | Vaqt¹ |
|---|---:|---:|---:|---:|---:|---:|
| e5_instruct + bge | 0.924 | 0.967 | 0.972 | **0.950** | 0.943 | 270 s (~0.30 s/savol) |
| **arctic + bge** | 0.913 | 0.951 | 0.956 | **0.937** | 0.930 | 278 s (~0.31 s/savol) |
| e5_instruct | 0.847 | 0.939 | 0.963 | **0.907** | 0.889 | 7.1 s |
| arctic | 0.818 | 0.914 | 0.937 | **0.879** | 0.860 | 6.4 s |
| qwen3_4b | 0.780 | 0.890 | 0.929 | **0.856** | 0.832 | 108.6 s |
| e5_small_uz | 0.708 | 0.847 | 0.881 | **0.796** | 0.769 | 0.9 s |
| tfidf | 0.643 | 0.788 | 0.832 | **0.736** | 0.706 | 0.2 s |

¹ Embedding: 900 savol + 488 matnni kodlash. Reranker: 900 × 20 = 18 000 (savol, matn) jufti. MPS, float32.

| Juftlab taqqoslash | Δ nDCG@10 | 95% CI | Yaxshi / yomon savollar |
|---|---:|---|---|
| **arctic + bge − arctic** | **+0.058** | [+0.045, +0.071] | 105 / 13 |
| e5 + bge − e5 | +0.043 | [+0.031, +0.054] | 98 / 21 |
| e5 + bge − arctic + bge | +0.014 | [+0.005, +0.023] | 26 / 7 |
| e5_instruct − arctic | +0.029 | [+0.016, +0.043] | 102 / 66 |
| qwen3_4b − arctic | −0.023 | [−0.039, −0.008] | 81 / 111 |
| e5_small_uz − arctic | −0.083 | [−0.101, −0.065] | 53 / 186 |

R@1 bo'yicha bge arctic'ning 93 ta xatosini tuzatdi va 7 ta to'g'ri javobini buzdi. 39 ta savolda to'g'ri matn
arctic'ning top-20 ga umuman kirmagan, bunday savollarda reranker yordam bera olmaydi. arctic + bge uchun yuqori chegara
arctic'ning top-20 qamrovi (0.957), e5'niki esa 0.972. e5 + bge ning ozgina ustunligi shundan.

### 4.2 WebFAQ (1263 savol, 1263 javob)

| Konfiguratsiya | R@1 | R@5 | R@10 | **nDCG@10** | MRR@10 | nDCG@10 (faqat MTEB test, 127) | Vaqt² |
|---|---:|---:|---:|---:|---:|---:|---:|
| **arctic + bge** | 0.819 | 0.946 | 0.971 | **0.897** | 0.873 | 0.857 | 241 s (~0.19 s/savol) |
| arctic | 0.813 | 0.933 | 0.959 | **0.887** | 0.864 | 0.855 | 8.8 s |
| e5_instruct + bge | 0.815 | 0.934 | 0.948 | **0.885** | 0.865 | 0.847 | 249 s |
| qwen3_4b | 0.746 | 0.899 | 0.933 | **0.842** | 0.813 | 0.820 | 142.0 s |
| e5_instruct | 0.749 | 0.885 | 0.917 | **0.836** | 0.810 | 0.814 | 9.5 s |
| e5_small_uz | 0.686 | 0.832 | 0.872 | **0.779** | 0.749 | 0.790 | 1.4 s |
| tfidf | 0.557 | 0.762 | 0.819 | **0.686** | 0.644 | 0.701 | 0.6 s |

² Reranker: 1263 × 20 = 25 260 juft.

| Juftlab taqqoslash (1263 savol) | Δ nDCG@10 | 95% CI | Yaxshi / yomon savollar |
|---|---:|---|---|
| **arctic + bge − arctic** | **+0.010** | [+0.000, +0.020] | 130 / 117 |
| e5 + bge − e5 | +0.049 | [+0.038, +0.061] | 190 / 68 |
| e5 + bge − arctic + bge | −0.011 | [−0.017, −0.006] | 29 / 43 |
| e5_instruct − arctic | −0.051 | [−0.063, −0.040] | 79 / 205 |
| qwen3_4b − arctic | −0.045 | [−0.057, −0.034] | 74 / 203 |
| e5_small_uz − arctic | −0.108 | [−0.124, −0.094] | 59 / 308 |

Faqat MTEB test qismida (127 savol) arctic + bge − arctic = +0.002 [−0.034, +0.039], ya'ni bu hajmda farq ko'rinmaydi.

**Nega WebFAQ'da arctic ustiga bge foydasi kichik?** bge R@1 bo'yicha 73 savolni tuzatdi, 65 tasini buzdi.
Buzilgan misollar ko'zdan kechirildi. Ko'pida bge tanlagan javob ham savolga mos keladi, masalan *"Ontario kazinolarida bepul
o'ynasa bo'ladimi?"* savoliga bge *"Ha, ro'yxatdagi kazinolardan birida bepul sinab ko'rishingiz mumkin"* javobini
tanlagan. Lekin har savolga **faqat bitta** javob to'g'ri deb belgilangan, korpusda esa bir mavzudagi o'xshash saytlar juda
ko'p (1win, Mostbet, Aviator...). Bunday belgilash reranker foydasini kamaytirib, shovqinli qilib ko'rsatadi. Bundan tashqari
arctic bu to'plamda allaqachon kuchli (R@1 0.81, top-20 qamrovi 0.982).

### 4.3 Kichik to'plam xulosalari tasdiqlandimi?

| 20 savollik namunadagi xulosa | Katta to'plamlarda |
|---|---|
| arctic + bge eng yaxshi, lekin ustunlik 1 savol hisobiga, ishonchsiz | ✅ **Tasdiqlandi va kuchaydi.** Belebele'da +0.058 (ishonchli), WebFAQ'da +0.010 (chegarada). bge hech qayerda ishonchli zarar bermadi |
| arctic ≈ e5_instruct ≈ qwen3_4b | ⚠️ **Qisman.** Farqlar endi ishonchli, lekin yo'nalishi to'plamga bog'liq: Belebele'da e5 > arctic (+0.029), WebFAQ'da arctic > e5 (+0.051). qwen3_4b ikkalasida ham arctic'dan past |
| qwen3_4b (embedding) o'zini oqlamaydi | ✅ Tasdiqlandi: ikkala to'plamda arctic'dan past, ~12–17 marta sekin |
| e5_small_uz arctic'dan past | ✅ Tasdiqlandi: −0.083 / −0.108 |

### 4.4 Boshqa tillarda: arctic + bge (Belebele, bir xil 900 savol)

Belebele'da aynan bir xil 900 savol va 488 matn 122 tilga tarjima qilingan. Shuning uchun tillar orasidagi farq asosan
modelning shu tilni qanchalik bilishini ko'rsatadi. Har bir tilda savol va matnlar bir tilda (monolingual), usul
o'zbekcha bilan bir xil: arctic top-20 → bge.

| Til | arctic R@1 | arctic nDCG@10 | arctic + bge R@1 | **arctic + bge nDCG@10** | Δ (bge) | 95% CI | Yaxshi / yomon | arctic top-20 qamrovi | bge vaqti |
|---|---:|---:|---:|---:|---:|---|---|---:|---:|
| Ingliz (eng_Latn) | 0.902 | 0.945 | 0.958 | **0.975** | +0.031 | [+0.022, +0.040] | 64 / 12 | 0.990 | 217 s |
| Rus (rus_Cyrl) | 0.891 | 0.937 | 0.947 | **0.967** | +0.031 | [+0.021, +0.040] | 71 / 13 | 0.986 | 274 s |
| Turk (tur_Latn) | 0.871 | 0.923 | 0.941 | **0.962** | +0.040 | [+0.029, +0.051] | 89 / 22 | 0.981 | 226 s |
| Qirg'iz (kir_Cyrl) | 0.828 | 0.894 | 0.919 | **0.944** | +0.050 | [+0.038, +0.062] | 110 / 15 | 0.969 | 253 s |
| **O'zbek (uzn_Latn)** | 0.818 | 0.879 | 0.913 | **0.937** | +0.058 | [+0.046, +0.071] | 105 / 13 | 0.957 | 278 s |
| Qozoq (kaz_Cyrl) | 0.828 | 0.892 | 0.907 | **0.936** | +0.044 | [+0.033, +0.056] | 106 / 24 | 0.963 | 249 s |
| Tojik (tgk_Cyrl) | 0.584 | 0.682 | 0.771 | **0.798** | +0.117 | [+0.100, +0.134] | 196 / 13 | 0.817 | 475 s |

- **bge barcha 7 tilda ishonchli foyda beradi** (+0.03 dan +0.12 gacha, hamma CI 0 dan yuqori). Til qanchalik kuchsiz
  qo'llab-quvvatlansa, foyda shuncha katta.
- **Ingliz, rus, turk** eng yaxshi (0.96–0.98). **O'zbek, qozoq, qirg'iz** bir guruhda (~0.94), inglizchadan ~4 ball past.
- **Tojik** eng zaif: arctic'ning o'zi 0.682, to'g'ri matn top-20 ga atigi 82% hollarda kiradi. bge buni 0.798 gacha
  ko'taradi, lekin bu boshqa tillardan ancha past. Tojik tili uchun boshqa embedding modelini alohida sinash kerak.
- Cheklovlar: Belebele matnlari asli inglizcha, shuning uchun ingliz tili ozgina ustunlikka ega bo'lishi mumkin. Faqat bitta
  soha (ensiklopedik matnlar) sinaldi va bu jadvalda faqat bir tilli qidiruv bor. Tillararo qidiruv (masalan, o'zbekcha
  savol → ruscha hujjatlar) alohida, 4.5-bo'limda sinaldi.

### 4.5 Tillararo qidiruv: arctic + bge (Belebele, savol bir tilda, matn boshqa tilda)

Savollar bir tilda, 488 ta matn boshqa tilda. Tillar orasida qatorlar tartibi har xil, shuning uchun savol va matn
**`link` bo'yicha** moslashtirildi. Tekshiruv: shu usulda yasalgan o'zbek → o'zbek to'plami avvalgi o'zbekcha natijani
raqamma-raqam takrorladi (arctic 0.818 / 0.879).

| Yo'nalish (savol → matn) | arctic R@1 | arctic nDCG@10 | arctic + bge R@1 | **arctic + bge nDCG@10** | Δ bge [95% CI] | Bir tilli asos (savol tilida) | Δ tillararo − bir tilli [95% CI] | arctic top-20 qamrovi |
|---|---:|---:|---:|---:|---|---|---|---:|
| o'zbek → rus | 0.728 | 0.808 | 0.753 | **0.817** | +0.009 [−0.005, +0.024] | o'zbek → o'zbek: 0.937 | −0.119 [−0.139, −0.100] | 0.910 |
| o'zbek → ingliz | 0.692 | 0.779 | 0.718 | **0.790** | +0.011 [−0.006, +0.027] | o'zbek → o'zbek: 0.937 | −0.147 [−0.168, −0.126] | 0.900 |
| rus → o'zbek | 0.788 | 0.865 | 0.876 | **0.918** | +0.053 [+0.040, +0.066] | rus → rus: 0.967 | −0.050 [−0.063, −0.036] | 0.966 |
| ingliz → o'zbek | 0.776 | 0.863 | 0.864 | **0.915** | +0.052 [+0.037, +0.066] | ingliz → ingliz: 0.975 | −0.060 [−0.074, −0.047] | 0.976 |

Asosiy kuzatuv **assimetriya**:
- **Ruscha yoki inglizcha savol → o'zbekcha hujjatlar: yaxshi ishlaydi** (0.92). bge ishonchli +0.05 qo'shadi, bir tilli
  natijadan atigi 5–6 ball past.
- **O'zbekcha savol → ruscha yoki inglizcha hujjatlar: ancha yomon** (0.79–0.82), o'zbek → o'zbek'dan 12–15 ball past.
  Eng muhimi, **bge bu yo'nalishda deyarli yordam bermaydi** (+0.01, CI 0 ni o'z ichiga oladi). arctic ham bu yo'nalishda
  kuchsizroq: o'zbek → rus 0.808, rus → o'zbek 0.865.
- Taxminiy izoh (tekshirilmagan): qisqa o'zbekcha savolni boshqa tildagi matnga bog'lash modellar uchun eng qiyin holat.
  Teskari yo'nalishda esa savol modellar yaxshi biladigan tilda, uzun o'zbekcha matn esa ko'proq kontekst beradi.

**Amaliy xulosa (ikki tilli bilim bazasi uchun):**
- Bilim bazasi **o'zbekcha** bo'lsa, ruscha yoki inglizcha so'ragan foydalanuvchilarga ham arctic + bge yaxshi xizmat qiladi.
- Bilim bazasi **ruscha yoki inglizcha** bo'lsa-yu, foydalanuvchilar o'zbekcha so'rasa, to'g'ridan-to'g'ri tillararo qidiruv
  yetarli emas. Ikki variant bor: (a) o'zbekcha savolni qidiruvdan oldin rus yoki ingliz tiliga tarjima qilish, (b) hujjatlarni
  o'zbekchaga tarjima qilib, ikkala tilda indekslash. Yuqori chegara sifatida, Belebele'ning odam tarjima qilgan ruscha savoli
  bilan rus → rus natijasi 0.967. Mashina tarjimasi bilan natija shundan past bo'ladi, u 4.6-bo'limda sinaldi.

### 4.6 O'zbekcha savolni tarjima qilib, ruscha matnlarda qidirish

900 ta o'zbekcha Belebele savoli mahalliy LLM (Ollama, `temperature=0`) bilan ruschaga tarjima qilindi
(`tarjima_qil_savollar.py`), so'ng 488 ta ruscha matnda arctic + bge bilan qidirildi. Korpus va to'g'ri javoblar 4.5-bo'limdagi
o'zbek → rus to'plami bilan aynan bir xil, shuning uchun natijalarni juftlab solishtirish mumkin. Tarjima sifati Belebele'ning
odam tarjima qilgan ruscha savollariga nisbatan chrF bilan o'lchandi.

| Usul | Tarjima chrF | Tarjima vaqti³ | arctic nDCG@10 | **arctic + bge nDCG@10** | arctic + bge R@1 | Δ tarjimasiz qidiruvga nisbatan [95% CI] (yaxshi / yomon) |
|---|---:|---:|---:|---:|---:|---|
| O'zbekcha savol → ruscha matn (tarjimasiz, 4.5-bo'lim) | — | — | 0.808 | **0.817** | 0.753 | — |
| `gemma4:e4b` tarjimasi → ruscha matn | 43.8 | 198 s | 0.862 | **0.909** | 0.863 | +0.092 [+0.072, +0.112] (168 / 47) |
| `gemma4:26b` tarjimasi → ruscha matn | 47.4 | 220 s | 0.897 | **0.928** | 0.883 | +0.111 [+0.092, +0.131] (180 / 34) |
| Odam tarjimasi (Belebele ruscha savoli) → ruscha matn, yuqori chegara | 100 | — | 0.937 | **0.967** | 0.947 | — |
| *Solishtirish uchun: o'zbekcha savol → o'zbekcha matn* | — | — | 0.879 | *0.937* | 0.913 | — |

³ 900 savol, Ollama'ga 4 ta parallel so'rov bilan, M5 Max. Bu bitta savolning kechikishi emas, umumiy o'tkazuvchanlik.

- **Savolni tarjima qilish katta yordam beradi:** tarjimasiz qidiruvga nisbatan +0.09 (e4b) va +0.11 (26b). Tarjimasiz va
  odam tarjimasi orasidagi bo'shliqning 60–75% yopiladi.
- **gemma4:26b e4b'dan ishonchli yaxshi:** +0.019 [+0.007, +0.033]. Tezligi deyarli bir xil (MoE arxitekturasi), lekin
  ko'proq xotira oladi (18 GB va 6.6 GB). Tarjima xatolari bevosita qidiruvga ta'sir qiladi. Masalan, e4b "yo'lbars"ni
  "леопард" deb tarjima qilgan.
- **bge tarjimadan keyin yana foydali bo'ladi:** e4b'da +0.047, 26b'da +0.031 (ikkalasi ham ishonchli). Tarjimasiz
  o'zbek → rus'da esa +0.009 edi. Bu bge'ning asosiy qiyinchiligi aynan o'zbekcha savolni boshqa tildagi matnga bog'lash
  ekanini tasdiqlaydi.
- gemma4:26b tarjimasi bilan ruscha matnlardagi natija (0.928) o'zbekcha savolni o'zbekcha matnlarda qidirish natijasiga
  (0.937) deyarli teng.

---

## 5. Xulosa: o'zbekcha RAG uchun qaysi juftlik?

*(20 savollik namuna va katta to'plamlar (900 + 1263 savol) asosida)*

**1. bge-reranker-v2-m3 ni albatta qo'shing.** Bu eng ishonchli natija. bge Belebele'da arctic ustiga +0.058, e5 ustiga
+0.043 qo'shdi, WebFAQ'da e5 ustiga +0.049, arctic ustiga +0.010 qo'shdi. Hech qaysi to'plamda ishonchli zarar bermadi.

**2. Tavsiya etilgan juftlik: `snowflake-arctic-embed-l-v2.0` + `bge-reranker-v2-m3`.** Teng kuchli muqobil:
`multilingual-e5-large-instruct` + `bge-reranker-v2-m3`.

| | arctic + bge | e5_instruct + bge |
|---|---:|---:|
| 20 savollik namuna | **0.982** | sinalmagan |
| Belebele (900) | 0.937 | **0.950** (+0.014) |
| WebFAQ (1263) | **0.897** (+0.011) | 0.885 |
| Rerankersiz embedding (Belebele / WebFAQ) | 0.879 / **0.887** | **0.907** / 0.836 |
| Kontekst uzunligi | 8192 token | 512 token |

Ochig'ini aytganda, bge qo'shilgandan keyin ikkala juftlik orasidagi farq **~1 ball** va yo'nalishi ma'lumotga bog'liq.
Uzun ensiklopedik yoki yangilik matnlarida (Belebele) e5 biroz yaxshiroq, qisqa savol-javob uslubidagi matnlarda (WebFAQ)
arctic. arctic'ni standart tanlov qilishimning sabablari:
- rerankersiz ham barqaror: e5 WebFAQ'da arctic'dan 5 ball orqada qoldi, arctic Belebele'da e5'dan 3 ball orqada;
- uzun hujjatlarni (8192 token) kesmasdan kodlaydi;
- 20 savollik namunada va WebFAQ'da birinchi o'rinda.

Hujjatlaringiz Belebele'ga o'xshasa (uzun, adabiy yoki rasmiy matnlar), e5 + bge ni ham sinang. Bu ikkisini ajratish
uchun o'z ma'lumotingizdan **bir necha yuz savol** kerak, chunki farq ~1 ball.

**3. Tezlik.** Asosiy xarajat reranker. M5 Max'da float32 bilan top-20 nomzodni qayta tartiblash 30–60 so'zli hujjatlarda
**~0.2–0.3 s/savol** oladi (20 savollik namunaning qisqa hujjatlarida ~60 ms edi). Embedding esa savol boshiga bir necha
millisekund. Kechikish muhim bo'lsa, nomzodlar sonini 20 dan 10 ga tushirish mumkin (arctic R@10 0.94–0.96, R@20
0.96–0.98) yoki CUDA'da bf16 ishlatish mumkin. Bu variantlar bu yerda **sinalmagan**.

**4. Boshqa tillar va ikki tilli tizim (4.4–4.6-bo'limlar).** arctic + bge ingliz, rus va turk tillarida o'zbekchadan ham
yaxshi ishlaydi (0.96–0.98), qozoq va qirg'izda o'zbekcha darajasida (~0.94), tojikchada zaif (0.80). Ruscha yoki
inglizcha savol bilan o'zbekcha hujjatlarni qidirish yaxshi ishlaydi (0.92). **O'zbekcha savol bilan ruscha yoki inglizcha
hujjatlarni to'g'ridan-to'g'ri qidirish esa zaif** (0.79–0.82). Bunday holatda savolni avval ruschaga tarjima qiling:
`gemma4:26b` bilan natija 0.817 dan **0.928** gacha ko'tariladi.

**Tavsiya etilmaydi (o'zbekchada):**
- `Qwen3-Embedding-4B`: ikkala katta to'plamda arctic'dan ishonchli past, ~12–17 marta sekin.
- `embeddinggemma-2` (0.608), `Qwen3-Reranker-0.6B` (−0.22), `mxbai-rerank-large-v2` (−0.27): 20 savollik namunada ham
  ishonchli past chiqqan (CI 0 dan ancha uzoq), shuning uchun katta to'plamlarda qayta sinalmadi.
- `Qwen3-Reranker-4B`: namunada foyda bermadi, bge'dan ~30 marta sekin. Katta to'plamlarda sinalmadi (18 000 juft uchun
  taxminan 30+ daqiqa).
- `e5_small_uz` faqat resurs juda cheklangan bo'lsa (CPU, kichik server): arctic'dan 8–11 ball past, ~3 marta tez.

**Cheklovlar va keyingi qadamlar:**
1. **Kirillcha savollar katta hajmda sinalmagan.** Ikkala katta to'plam ham lotincha, namunada esa atigi 2 ta kirillcha savol
   bor edi. Namunadagi q04 tajribasiga ko'ra muammo alifboda emas, so'zlashuv va rus tilidan o'zlashgan so'zlarda
   ("декрет", "osh"). Lotinga o'girish yordam bermadi. Savolni qayta yozish (LLM bilan) yoki sinonimlar lug'ati
   samaraliroq bo'lishi mumkin.
2. Belebele ingliz tilidan tarjima qilingan va o'qib tushunish uchun tuzilgan savollardan iborat. WebFAQ'da qimor mavzusi
   ustun va har savolga bitta javob belgilangan. Ikkalasi ham haqiqiy o'zbekcha RAG (qonunlar, davlat xizmatlari, ichki
   hujjatlar) holatini to'liq aks ettirmaydi. **Yakuniy tanlov uchun o'z sohangizdan 200–300 savollik test to'plami eng
   ishonchli yo'l.**
3. Belebele (2023) va FLORES ochiq to'plamlar. Modellar ularni o'qitishda ko'rmaganini kafolatlab bo'lmaydi.

---

## 6. Skript va muhitdagi o'zgarishlar

### Topilgan xatolar va sabablari

| # | Belgi | Sabab | Tuzatish |
|---|---|---|---|
| 1 | `e5_small_uz`, `gemma2`: `ModuleNotFoundError: No module named 'sentence_transformers.base'` | macOS'dagi `python3` = 3.9.6. Yangi torch/transformers ≥ 3.11 talab qiladi, shuning uchun pip **eski** versiyalarni o'rnatgan (torch 2.8, transformers 4.57.6, ST 5.1.2). Modellar ST 5.5/6.1 bilan saqlangan | `run.sh`: uv orqali Python 3.12, `sentence-transformers>=6.1`, `transformers>=5.18` |
| 2 | Asl run.sh'da `arctic + qwen3_0.6b` metrikalari arctic bilan **raqamma-raqam bir xil** (0.957) | **Jim xato**: torch 2.8 + MPS'da chap padding'li batch **NaN** beradi (tekshirildi: CPU'da to'g'ri, MPS batch=1 da to'g'ri, batch=5 da 4/5 NaN). NaN bilan saralash tartibni o'zgartirmagan | torch 2.15 da muammo yo'q. Skriptga reranker NaN tekshiruvi qo'shildi |
| 3 | `gemma2`: `Could not load any image processor ... Missing: torchvision, Pillow`, keyin `VideoProcessor requires Torchvision` | embeddinggemma-2 multimodal (Gemma4). Faqat matn kodlansa ham ST image va video protsessorlarini yuklaydi | `run.sh`: `torchvision`, `pillow` qo'shildi |
| 4 | `mxbai_large`: `AttributeError: Qwen2Tokenizer has no attribute prepare_for_model` | mxbai-rerank 0.1.6 transformers v5 da olib tashlangan metodni chaqiradi | Skriptda kichik "shim" (faqat metod yo'q bo'lsa): ikki token ro'yxatini ulaydi, `only_second` kesish |
| 5 | uv: `Failed to download transformers ... network timeout (30s)` | Fonda modellar yuklanayotganda tarmoq band edi | `run.sh`: `UV_HTTP_TIMEOUT=300` |
| 6 | Vaqt o'lchovi adolatsiz: asl run'da arctic 2.3 s, keyingi chaqiriqda 0.1–0.3 s | Birinchi model MPS'ni "isitish" vaqtini ham to'lagan | Vaqt o'lchashdan oldin warm-up (embedding va reranker) |

### `compare_uz_retrieval.py` o'zgarishlari
1. **`pick_dtype()`**: dtype endi aniq beriladi. CUDA + bf16 bayrog'i bo'lsa bfloat16, **qolgan hamma holatda float32**,
   float16 hech qachon. Sabab: transformers v5 da standart `dtype="auto"`, ya'ni checkpoint'dagi dtype olinadi. Har bir model uchun
   yuklangan dtype chiqariladi (`dtype: torch.float32`). gemma2 ham shunday float32 da ishladi.
2. Embedding va reranker vaqtini o'lchashdan oldin **warm-up**.
3. `np.errstate` bilan macOS Accelerate'ning soxta `divide by zero / overflow in matmul` ogohlantirishlari o'chirildi
   (NaN tekshiruvi saqlangan).
4. `free_memory()`: MPS uchun `torch.mps.empty_cache()`.
5. `Qwen3Reranker`: `torch_dtype=` → `dtype=` (transformers v5).
6. `MxbaiReranker`: MPS/CPU da float32 aniq beriladi, transformers v5 uchun `prepare_for_model` shim qo'shildi.
7. Rerankerlar uchun **NaN tekshiruvi** va ogohlantirish.
8. `--show-failures` endi rerankerlar uchun ham ishlaydi. JSON natijalarga har bir savol bo'yicha tafsilot
   (`per_query`: to'g'ri hujjat o'rni, top3, nDCG@10, R@1) qo'shildi.

Model konfiguratsiyalari, prompt'lar, metrikalar va baholash mantiqi **o'zgartirilmadi**.

### `run.sh` o'zgarishlari
- Python ≥ 3.11 talab qilinadi: uv bo'lsa `uv venv --python 3.12`, bo'lmasa `python3.13/3.12/3.11`. Eski (3.9) `.venv`
  avtomatik qayta yaratiladi.
- Paketlar: `torch torchvision "sentence-transformers>=6.1" "transformers>=5.18" numpy pillow` (uv bo'lsa `uv pip`).
- `UV_HTTP_TIMEOUT=300`, `PYTHONUNBUFFERED=1`, ishga tushishda kutubxona versiyalari chiqariladi.
- 2-qadamga `--show-failures` qo'shildi.

### Implementatsiya to'g'riligi qanday tekshirildi
- **Qwen3-Reranker-0.6B**: rasmiy inglizcha misolda to'g'ri hujjat 0.998, noto'g'ri 0.000 ball oladi. Maxsus tokenlar
  to'g'ri tokenlanadi, MPS = CPU, batch=1 = batch=5, `lm_head` embedding bilan to'g'ri bog'langan. O'zbekcha to'g'ri
  hujjatga ham "No" (67%) deydi.
- **mxbai-rerank-large-v2** (shim bilan): inglizcha misolda to'g'ri hujjat +11.7, aloqasiz −5.2, batch = yakka.
- **embeddinggemma-2**: MPS va CPU, batch 16 va 1, faqat matn va to'liq model (vision+audio) farqi ≤ 5e-7.
  Inglizcha misol to'g'ri (0.87 va 0.54). Prompt'lar: QuestionAnswering 0.608, SearchQuery/Retrieval 0.645, prompt'siz 0.664.

---

## 7. Fayllar

| Fayl | Mazmuni |
|---|---|
| `natija_embedding.{json,txt}` | `run.sh` 1-qadam: tfidf, arctic, e5_instruct, e5_small_uz, gemma2 |
| `natija_reranker.{json,txt}` | `run.sh` 2-qadam: arctic + bge, qwen3_0.6b |
| `natija_qwen4b.{json,txt}` | Qwen3-Embedding-4B (`--show-failures`) |
| `natija_reranker_katta.{json,txt}` | arctic + Qwen3-Reranker-4B, mxbai-rerank-large-v2 |
| `loglar/run_log_5_yakuniy.txt` | yakuniy `run.sh` ning to'liq logi |
| `loglar/run_log_2_uv_timeout.txt`, `loglar/run_log_3_gemma2_pillow_xato.txt` | oraliq xatolar logi |
| `loglar/tezlik_500_matn.json` | qo'shimcha tezlik o'lchovi (500 matn) |
| `eski_py39/` | asl `run.sh` (`run.sh.asl`) va uning Python 3.9 dagi natijalari (gemma2 / e5_small_uz xatosi, qwen3_0.6b NaN) |
| `tayyorla_katta_testlar.py` | Belebele va WebFAQ'ni yuklab, skript formatiga o'giradi → `data/` |
| `data/belebele_uzn.json`, `data/webfaq_uzb.json` | katta test to'plamlari (WebFAQ savollarida `split`: `test` = MTEB qismi) |
| `natija_katta_belebele_uzn.{json,txt}`, `natija_katta_webfaq_uzb.{json,txt}` | tfidf, arctic, e5_instruct, e5_small_uz, qwen3_4b + arctic + bge |
| `natija_katta_*_e5bge.{json,txt}` | e5_instruct + bge |
| `data/belebele_<til>.json`, `natija_tillar_<til>.{json,txt}` | boshqa tillarda arctic + bge (eng, rus, kaz, kir, tgk, tur) |
| `data/belebele_cross_<savol>__<matn>.json`, `natija_tillararo_<savol>__<matn>.{json,txt}` | tillararo arctic + bge (uz↔ru, uz↔en). `uzn_Latn__uzn_Latn` nazorat uchun |
| `tarjima_qil_savollar.py` | savollarni Ollama modeli bilan tarjima qiladi (4.6-bo'lim) |
| `data/belebele_mt_uzn2rus_<model>.json`, `natija_tarjima_uzn2rus_<model>.{json,txt}` | tarjima qilingan savollar (asl matn `orig` maydonida) va ularning qidiruv natijalari |

Katta to'plamlardagi sinovni qayta ishga tushirish:

```bash
python tayyorla_katta_testlar.py
for ds in belebele_uzn webfaq_uzb; do
  python compare_uz_retrieval.py --data data/$ds.json --models tfidf arctic e5_instruct e5_small_uz qwen3_4b \
    --rerank --rerank-base arctic --rerankers bge --out natija_katta_$ds.json
  python compare_uz_retrieval.py --data data/$ds.json --models e5_instruct \
    --rerank --rerank-base e5_instruct --rerankers bge --out natija_katta_${ds}_e5bge.json
done
```
