#!/usr/bin/env bash
# B bosqich (mahalliy, API kalitisiz): NLLB tarjimasi, ikki tilli indeksatsiya va to'liq RAG
# (gemma4:26b va gemma4:e4b, Ollama).
# run_A.sh tugagandan keyin ishga tushiring (GPU band bo'lmasin - vaqt o'lchovlari toza qolsin).
# Jurnal: loglar/run_B.log
set -u -o pipefail
cd "$(dirname "$0")"
unset VIRTUAL_ENV
PY=.venv/bin/python
# muhit.env, GPU tanlovi (DGX: UZ_GPU), TF32 o'chirish, OLLAMA_URL - muhit_umumiy.sh da (Mac'da hech narsa o'zgarmaydi)
. ./muhit_umumiy.sh
export HF_HUB_OFFLINE=1
mkdir -p natija_A natija_rag loglar
muhit_sarlavha
# --line-buffered: grep quvurga yozganda blok-buferlaydi, aks holda .txt va jurnal qadam tugaguncha bo'sh qoladi
F="grep --line-buffered -v Warning\|warn(\|Could.not.reach\|Loading.weights"
step() { echo; echo "=== $(date '+%H:%M:%S') $*"; }

# Har bir qadam o'z natija fayli bo'lsa o'tkazib yuboriladi: qayta ishga tushirganda (masalan RAG bosqichida uzilsa)
# tayyor GPU qadamlari qayta hisoblanmaydi va ularning vaqt o'lchovlari ustidan yozilmaydi.
# compare_uz_retrieval / ikki_tilli_indeks model xato bersa ham (XATO) natija faylini yozadi - shuning uchun yonidagi
# .txt da "XATO" bo'lsa qadam tayyor hisoblanmaydi va qayta ishga tushadi.
done_or() {
  [ -f "$1" ] || return 1
  local t="${1%.json}.txt"
  if [ -f "$t" ] && grep -q "XATO" "$t"; then echo "=== qayta ishlanadi (oldingi urinishda XATO bor): $1"; return 1; fi
  echo "=== o'tkazildi (bor): $1"; return 0
}

# ---------------------------------------------------------------------------
# 0) mxbai_large ni qayta sinash: Mac'dagi run_A da (belebele, rr slow) MPS OOM bergan - kutubxona forward'i to'liq
#    lug'at logitlarini hisoblardi; compare_uz_retrieval.patch_mxbai_forward bilan tuzatilgan. Xato bergan model
#    natija JSON iga yozilmaydi, shuning uchun rr_slow.json da "mxbai_large" bo'lsa (DGX da tuzatilgan kod bilan
#    run_A dayoq hisoblangan) qayta hisoblanmaydi. Alohida --out: rr_slow.json dagi qatorlar ustidan yozilmasin.
# ---------------------------------------------------------------------------
for ds in belebele_uzn webfaq_uzb; do
  out=natija_A/${ds}_rr_mxbai.json
  if grep -q '"mxbai_large"' natija_A/${ds}_rr_slow.json 2>/dev/null; then
    echo "=== o'tkazildi: mxbai_large ${ds}_rr_slow.json da bor (run_A dayoq hisoblangan)"; continue
  fi
  done_or "$out" || { step "mxbai_large qayta: $ds"; $PY compare_uz_retrieval.py --data data/$ds.json --models arctic \
      --rerank --rerank-base arctic --rerankers mxbai_large --rr-batch-size 20 --out "$out" 2>&1 | $F \
      | tee natija_A/${ds}_rr_mxbai.txt; }
done

# ---------------------------------------------------------------------------
# 1) NLLB: savollarni tarjima qilish (uz -> ru, uz -> en) va korpusni o'zbekchaga tarjima qilish
# ---------------------------------------------------------------------------
# OGOHLANTIRISH (FLORES-200 / NLLB ustma-ustligi, maqoladagi "threats to validity" uchun):
#   Belebele matnlari FLORES-200 dev va devtest jumlalaridan iborat. NLLB-200 checkpoint va giperparametrlarini
#   FLORES-200 dev (chrF++) bo'yicha tanlagan va natijalarini devtest da e'lon qilgan; rus_Cyrl->uzn_Latn va
#   eng_Latn->uzn_Latn FLORES yo'nalishlari. nllb_tarjima.py matnni jumlalarga bo'lib, har birini alohida tarjima
#   qiladi - ya'ni NLLB aynan o'z baholash to'plamining jumla birliklarini ko'radi. O'zbekcha Belebele savollari ham
#   inson tarjimasi bo'lgan FLORES o'zbekcha matnlari asosida yozilgan. Shuning uchun NLLB korpus tarjimasi (dmt)
#   va unga tayangan bi_max, bi_rrf, qmt_dmt, all_rrf foydalari eng yaxshi holat bahosi; FLORES'dan tashqari
#   ru/en matnlarda takrorlanmaguncha bu foyda umumlashtirilmasin. Savol tarjimasi (qmt) kamroq ta'sirlanadi
#   (Belebele savollari FLORES jumlalari emas), lekin u qidiradigan matnlar baribir FLORES. gemma4 bilan faqat
#   savol tarjimasi (qmt) bor, korpus tarjimasi (dmt) yo'q - "NLLB vs gemma4 dmt" taqqoslashi qilinmaydi.
#   Yuqori chegara sifatida 3-bo'limda dmt inson tarjimasi (FLORES o'zbekcha matnlari) bilan ham ishlatiladi.
for m in 600M 1.3B 3.3B; do
  tag=$(echo "$m" | tr -d '.' | tr 'A-Z' 'a-z')   # 600m, 13b, 33b
  out=data/belebele_mt_uzn2rus_nllb$tag.json
  [ -f "$out" ] || { step "NLLB $m savollar uz->ru"; $PY nllb_tarjima.py --model "$m" --field queries \
      --from uzn_Latn --to rus_Cyrl --src data/belebele_cross_uzn_Latn__rus_Cyrl.json --out "$out"; }
done
[ -f data/belebele_mt_uzn2eng_nllb33b.json ] || { step "NLLB 3.3B savollar uz->en"; $PY nllb_tarjima.py --model 3.3B \
    --field queries --from uzn_Latn --to eng_Latn --src data/belebele_cross_uzn_Latn__eng_Latn.json \
    --out data/belebele_mt_uzn2eng_nllb33b.json; }
[ -f data/belebele_dmt_rus2uzn_nllb33b.json ] || { step "NLLB 3.3B korpus ru->uz"; $PY nllb_tarjima.py --model 3.3B \
    --field corpus --from rus_Cyrl --to uzn_Latn --src data/belebele_cross_uzn_Latn__rus_Cyrl.json \
    --out data/belebele_dmt_rus2uzn_nllb33b.json; }
[ -f data/belebele_dmt_eng2uzn_nllb33b.json ] || { step "NLLB 3.3B korpus en->uz"; $PY nllb_tarjima.py --model 3.3B \
    --field corpus --from eng_Latn --to uzn_Latn --src data/belebele_cross_uzn_Latn__eng_Latn.json \
    --out data/belebele_dmt_eng2uzn_nllb33b.json; }

# ---------------------------------------------------------------------------
# 2) Tarjima qilingan savollar bilan qidiruv (arctic + bge) - gemma4 tarjimalari bilan bir xil sharoit
# ---------------------------------------------------------------------------
for tag in 600m 13b 33b; do
  done_or natija_A/tarjima_uzn2rus_nllb$tag.json || { step "qidiruv: NLLB $tag tarjimasi (uz->ru)"
  $PY compare_uz_retrieval.py --data data/belebele_mt_uzn2rus_nllb$tag.json --models arctic --rerank \
      --rerank-base arctic --rerankers bge --out natija_A/tarjima_uzn2rus_nllb$tag.json 2>&1 | $F \
      | tee natija_A/tarjima_uzn2rus_nllb$tag.txt; }
done
done_or natija_A/tarjima_uzn2eng_nllb33b.json || { step "qidiruv: NLLB 3.3B tarjimasi (uz->en)"
$PY compare_uz_retrieval.py --data data/belebele_mt_uzn2eng_nllb33b.json --models arctic --rerank \
    --rerank-base arctic --rerankers bge --out natija_A/tarjima_uzn2eng_nllb33b.json 2>&1 | $F \
    | tee natija_A/tarjima_uzn2eng_nllb33b.txt; }

# ---------------------------------------------------------------------------
# 3) Ikki tilli indeksatsiya (ru va en bilimlar bazasi), arctic + bge, uchala reranker juftligi
# ---------------------------------------------------------------------------
bil() {  # $1 = chiqish nomi (natija_A/ikki_tilli_<nom>), $2 = qadam nomi, qolganlari = ikki_tilli_indeks.py argumentlari
  local name=$1 title=$2; shift 2
  done_or natija_A/ikki_tilli_$name.json && return 0
  step "ikki tilli indeks: $title"
  $PY ikki_tilli_indeks.py "$@" --model arctic --reranker bge --rr-pairs orig qmt dmt \
      --out natija_A/ikki_tilli_$name.json 2>&1 | $F | tee natija_A/ikki_tilli_$name.txt
}
bil rus_nllb33b "uz savol -> ru korpus" --base data/belebele_cross_uzn_Latn__rus_Cyrl.json \
    --qmt data/belebele_mt_uzn2rus_nllb33b.json --dmt data/belebele_dmt_rus2uzn_nllb33b.json
bil rus_gemma26b "uz savol -> ru korpus (savol tarjimasi gemma4:26b)" --base data/belebele_cross_uzn_Latn__rus_Cyrl.json \
    --qmt data/belebele_mt_uzn2rus_gemma4-26b.json --dmt data/belebele_dmt_rus2uzn_nllb33b.json
bil eng_nllb33b "uz savol -> en korpus" --base data/belebele_cross_uzn_Latn__eng_Latn.json \
    --qmt data/belebele_mt_uzn2eng_nllb33b.json --dmt data/belebele_dmt_eng2uzn_nllb33b.json
# Yuqori chegara: dmt = korpusning INSON tarjimasi (Belebele'ning o'zbekcha FLORES matnlari). Korpus link bo'yicha
# moslashtirilgan: tayyorla_katta_testlar.belebele_cross p000.. id'larini saralangan linklar bo'yicha beradi, shuning
# uchun belebele_cross_uzn_Latn__uzn_Latn.json korpusi ru va en tillararo fayllar bilan id/tartib bo'yicha mos, savollar
# va 'relevant' ro'yxatlari aynan bir xil ("orig" maydoni yo'q - check_aligned eslatma chiqaradi). NLLB dmt foydasining
# qancha qismi inson tarjimasi foydasiga yetishini ko'rsatadi.
bil rus_human_dmt "uz savol -> ru korpus (dmt = inson tarjimasi, yuqori chegara)" \
    --base data/belebele_cross_uzn_Latn__rus_Cyrl.json \
    --qmt data/belebele_mt_uzn2rus_nllb33b.json --dmt data/belebele_cross_uzn_Latn__uzn_Latn.json
bil eng_human_dmt "uz savol -> en korpus (dmt = inson tarjimasi, yuqori chegara)" \
    --base data/belebele_cross_uzn_Latn__eng_Latn.json \
    --qmt data/belebele_mt_uzn2eng_nllb33b.json --dmt data/belebele_cross_uzn_Latn__uzn_Latn.json

# ---------------------------------------------------------------------------
# 4) To'liq RAG: Belebele ko'p tanlovli savollar, 900 savol, ikki generator (Ollama; think=False, temperature=0,
#    seed=0, num_predict=16). Ollama'da "gemma4:4b" nomli model yo'q - eng yaqini gemma4:e4b:
#      gemma4:26b - MoE, jami 25.2B parametr, 128 ekspertdan 8 tasi faol (~3.8B faol), 30 blok;
#      gemma4:e4b - 7.5B (qatlam bo'yicha embedding'lar bilan; ~4B "samarali"), 42 blok.
#    Ikkalasi Ollama'ning standart aralash "Q4_K_M" yig'masi. Ya'ni bu "katta va kichik HISOB" emas (har tokenga faol
#    parametrlar o'xshash), balki umumiy SIG'IM taqqoslashi. Savol: qidiruv foydasi (sozlama - closed) ikki
#    generatorda bir xilmi? Mutlaq farq shift effektiga sezgir (26b closed aniqligi yuqori -> o'sishga joy kam),
#    shuning uchun rag_baho.py farq bo'sh joyga nisbatan foyda va o'tishlarni ham beradi.
#    Vaqt uchun server_sec (Ollama hisoblash vaqti) ishlatiladi; sec/throughput --workers 4 navbatiga bog'liq.
# ---------------------------------------------------------------------------
RAG_CFG=(closed oracle bm25_k3 arctic_k3 me5_large_k3 arctic_bge_k1 arctic_bge_k3)
RAG_MODELS=(gemma4:26b gemma4:e4b)
NUM_CTX=8192   # rag_baho.py --num-ctx standarti bilan bir xil (qizdirishda boshqa kontekst bilan yuklanib, qayta yuklanmasin)
OLLAMA=$OLLAMA_URL   # DGX: muhit.env da benchmark uchun alohida Ollama (umumiy Ollama'ga tegilmaydi)
ollama_ps() { curl -sf --max-time 30 "$OLLAMA/api/ps" | $PY -c "import sys,json; print(' '.join(m['name'] for m in json.load(sys.stdin).get('models',[])))"; }
ollama_unload_ours() {  # FAQAT shu skript modellarini xotiradan chiqaradi (umumiy serverda boshqalarnikiga tegmaydi)
  local loaded mm r
  loaded=$(ollama_ps) || { echo "=== OGOHLANTIRISH: $OLLAMA/api/ps javob bermadi"; return 0; }
  for mm in $loaded; do
    for r in "${RAG_MODELS[@]}"; do
      [ "$mm" = "$r" ] && curl -sf --max-time 120 "$OLLAMA/api/generate" -d "{\"model\": \"$mm\", \"keep_alive\": 0}" > /dev/null
    done
  done
  loaded=$(ollama_ps)
  [ -n "$loaded" ] && echo "=== OGOHLANTIRISH: Ollama'da boshqa modellar yuklangan (vaqt o'lchoviga ta'sir qilishi mumkin): $loaded"
  return 0
}
rag_set() {  # $1 = Ollama modeli, $2 = fayl prefiksi (natija_rag/<prefiks>_<sozlama>.jsonl)
  local m=$1 p=$2 G="--model $1 --workers 4 --host $OLLAMA --num-ctx $NUM_CTX"
  # model serverda bormi + server versiyasi va model digest'i (maqoladagi takrorlanuvchanlik uchun)
  if ! curl -sf --max-time 30 "$OLLAMA/api/tags" | $PY -c "
import sys, json
tags = json.load(sys.stdin)['models']; m = sys.argv[1]
hit = [t for t in tags if t['name'] == m or t['model'] == m]
if not hit:
    sys.exit(1)
json.dump({'model': m, 'digest': hit[0].get('digest'), 'details': hit[0].get('details')},
          open(sys.argv[2], 'w'), indent=1)" "$m" natija_rag/ollama_${p}_model.json; then
    echo "=== XATO: $m modeli $OLLAMA da yo'q yoki server javob bermadi (DGX: docker exec ollama-bench ollama pull $m)"
    return 1
  fi
  curl -sf --max-time 30 "$OLLAMA/api/version" > natija_rag/ollama_${p}_version.json || true
  ollama_unload_ours
  # qizdirish (hisobga olinmaydi): model yuklanishi birinchi sozlamaning vaqtiga tushmasin
  if ! curl -sf --max-time 900 "$OLLAMA/api/generate" -d "{\"model\": \"$m\", \"prompt\": \"salom\", \"stream\": false, \"think\": false, \"options\": {\"num_predict\": 1, \"num_ctx\": $NUM_CTX}}" > /dev/null; then
    echo "=== XATO: $m qizdirish so'rovi muvaffaqiyatsiz ($OLLAMA)"; return 1
  fi
  # tutun sinovi: 5 savol, javob tahlil qilinishi va bo'sh/fikrlash javobi yo'qligi (think=False ishlayaptimi)
  step "RAG $m tutun sinovi (5 savol)"
  rm -f natija_rag/tutun_${p}.jsonl natija_rag/tutun_${p}_summary.json
  $PY rag_baho.py --mode closed $G --limit 5 --out natija_rag/tutun_${p}.jsonl
  if ! $PY -c "import json,sys; s=json.load(open('natija_rag/tutun_${p}_summary.json')); \
sys.exit(0 if s['n']==5 and s['unparseable']==0 and s.get('errors_this_run',0)==0 else 1)"; then
    echo "=== XATO: $m tutun sinovidan o'tmadi (natija_rag/tutun_${p}*.json) - bu model uchun RAG o'tkazib yuborildi"
    return 1
  fi
  step "RAG $m closed";  $PY rag_baho.py --mode closed $G --out natija_rag/${p}_closed.jsonl
  step "RAG $m oracle";  $PY rag_baho.py --mode oracle --dataset data/belebele_uzn.json $G \
      --out natija_rag/${p}_oracle.jsonl
  for e in bm25 arctic me5_large; do
    step "RAG $m retrieval $e k=3"
    $PY rag_baho.py --mode retrieval --dataset data/belebele_uzn.json --results natija_A/belebele_uzn_emb.json \
        --entry embedders/$e --k 3 $G --out natija_rag/${p}_${e}_k3.jsonl
  done
  for k in 1 3; do
    step "RAG $m retrieval arctic+bge k=$k"
    $PY rag_baho.py --mode retrieval --dataset data/belebele_uzn.json --results natija_A/belebele_uzn_rr_fast.json \
        --entry rerankers/bge --k $k $G --out natija_rag/${p}_arctic_bge_k$k.jsonl
  done
  step "RAG $m juftlab solishtirish (har biri arctic+bge k=3 bilan; Holm shu 6 taqqoslash bo'yicha)"
  $PY rag_baho.py taqqosla natija_rag/${p}_arctic_bge_k3.jsonl natija_rag/${p}_oracle.jsonl \
      natija_rag/${p}_closed.jsonl natija_rag/${p}_bm25_k3.jsonl natija_rag/${p}_arctic_k3.jsonl \
      natija_rag/${p}_me5_large_k3.jsonl natija_rag/${p}_arctic_bge_k1.jsonl --clusters data/belebele_uzn.json \
      --out natija_rag/${p}_taqqos.json
}
rag_set gemma4:26b g26; ok26=$?
rag_set gemma4:e4b ge4; ok4=$?
ollama_unload_ours
if [ $ok26 -eq 0 ] && [ $ok4 -eq 0 ]; then
  # Generatorlar taqqosi: har bir sozlamada 26b va e4b bir xil 900 savolda; 7 taqqoslash bitta Holm oilasi.
  # Ishora: diff_a_minus_b = aniqlik(26b) - aniqlik(e4b).
  step "RAG generatorlar taqqosi: gemma4:26b - gemma4:e4b (7 sozlama, Holm)"
  pairs=(); for c in "${RAG_CFG[@]}"; do pairs+=(--pair natija_rag/g26_$c.jsonl natija_rag/ge4_$c.jsonl); done
  $PY rag_baho.py taqqosla "${pairs[@]}" --clusters data/belebele_uzn.json --out natija_rag/g26_minus_ge4.json
  # Farqlar farqi: DiD = foyda_e4b - foyda_26b (foyda = sozlama - closed), 6 sozlama bitta Holm oilasi.
  step "RAG farqlar farqi: (e4b foydasi) - (26b foydasi), 6 sozlama, Holm"
  pairs=(); for c in "${RAG_CFG[@]}"; do [ "$c" = closed ] && continue
    pairs+=(--pair natija_rag/g26_$c.jsonl natija_rag/ge4_$c.jsonl); done
  $PY rag_baho.py farq --a0 natija_rag/g26_closed.jsonl --b0 natija_rag/ge4_closed.jsonl "${pairs[@]}" \
      --clusters data/belebele_uzn.json --out natija_rag/farq_ge4_minus_g26.json
else
  echo "=== generatorlar taqqosi o'tkazib yuborildi (tutun sinovi: 26b=$ok26, e4b=$ok4)"
fi
echo "=== $(date '+%H:%M:%S') TAYYOR"
