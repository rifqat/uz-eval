#!/usr/bin/env bash
# C bosqich: UzRAG v2 (LLM izohlangan darajali qrels) benchmark'i - barcha embedder va rerankerlar.
# Natijalar: natija_uzrag_v2/uzrag_v2_<variant>_{emb,emb_bs2,rr_fast,rr_slow}.{json,txt}; jurnal: loglar/run_C.log
# per_query'da top-20 reyting saqlanadi -> v1 (faqat manba hujjat) metrikalarini ham qayta ishga tushirmasdan hisoblash mumkin.
#
# Tartib (eng muhimi oldin):
#   1) lat: barcha embedderlar, bs2 dagi 3 model, tez va sekin rerankerlar (arctic top-20 ustida);
#   2) cyrQ, cyrD, cyr: embedderlar, bs2, tez rerankerlar;
#   3) faqat RUN_C_SLOW_CYR=1 bo'lsa: kirill variantlarida sekin rerankerlar (har variant ~7 soat).
# Ishga tushirish:  ./run_C.sh    (GPU1 bo'sh bo'lsin; xato bo'lsa keyingi qadamga o'tadi)
set -u -o pipefail
cd "$(dirname "$0")"
unset VIRTUAL_ENV
PY=.venv/bin/python
. ./muhit_umumiy.sh
export HF_HUB_OFFLINE=1
OUT=natija_uzrag_v2
mkdir -p "$OUT" loglar
muhit_sarlavha

. ./modellar_royxati.sh   # EMB, RR_FAST, RR_SLOW
# float32 da batch 16 bilan OOM beradigan 3 model (dastlabki UzRAG ishida aniqlangan) batch 2 bilan alohida
EMB_BS2=(qwen3_4b qwen3_4b_off jina_v3)
EMB_MAIN=()
for m in "${EMB[@]}"; do
  skip=0; for b in "${EMB_BS2[@]}"; do [ "$m" = "$b" ] && skip=1; done
  [ $skip = 0 ] && EMB_MAIN+=("$m")
done
RR_BS=20
FILTER=(grep --line-buffered -v "Warning\|warn(\|Could not reach\|Loading weights")

for v in lat cyrQ cyrD cyr; do
  [ -f "data/uzrag/uzrag_v2_$v.json" ] || { echo "XATO: data/uzrag/uzrag_v2_$v.json yo'q (uzrag_qrels.py)"; exit 1; }
done
echo "UzRAG v2 benchmark: darajali qrels (LLM izohlovchilar + hakam), nDCG@10 darajali, top-20 saqlanadi"
echo "EMB_MAIN (${#EMB_MAIN[@]}): ${EMB_MAIN[*]}"
echo "EMB_BS2: ${EMB_BS2[*]} | RR_FAST: ${RR_FAST[*]} | RR_SLOW: ${RR_SLOW[*]}"

emb() {  # $1 = variant
  local ds="uzrag_v2_$1"
  echo "=== $(date '+%H:%M:%S') embedding: $ds"
  $PY compare_uz_retrieval.py --data "data/uzrag/$ds.json" --models "${EMB_MAIN[@]}" \
      --out "$OUT/${ds}_emb.json" 2>&1 | "${FILTER[@]}" | tee "$OUT/${ds}_emb.txt"
}
emb_bs2() {
  local ds="uzrag_v2_$1"
  echo "=== $(date '+%H:%M:%S') embedding (bs2): $ds"
  $PY compare_uz_retrieval.py --data "data/uzrag/$ds.json" --models "${EMB_BS2[@]}" --emb-batch-size 2 \
      --out "$OUT/${ds}_emb_bs2.json" 2>&1 | "${FILTER[@]}" | tee "$OUT/${ds}_emb_bs2.txt"
}
rr() {   # $1 = variant, $2 = teg, qolganlari = rerankerlar
  local ds="uzrag_v2_$1" tag=$2; shift 2
  echo "=== $(date '+%H:%M:%S') reranker ($tag): $ds"
  $PY compare_uz_retrieval.py --data "data/uzrag/$ds.json" --models arctic --rerank --rerank-base arctic \
      --rerankers "$@" --rr-batch-size "$RR_BS" --out "$OUT/${ds}_rr_${tag}.json" 2>&1 \
      | "${FILTER[@]}" | tee "$OUT/${ds}_rr_${tag}.txt"
}

# 1) lat: hammasi
emb lat
emb_bs2 lat
rr lat fast "${RR_FAST[@]}"
rr lat slow "${RR_SLOW[@]}"
# 2) kirill variantlari
for v in cyrQ cyrD cyr; do
  emb "$v"
  emb_bs2 "$v"
  rr "$v" fast "${RR_FAST[@]}"
done
# 3) ixtiyoriy: kirill variantlarida sekin rerankerlar
if [ "${RUN_C_SLOW_CYR:-0}" = 1 ]; then
  for v in cyrQ cyrD cyr; do rr "$v" slow "${RR_SLOW[@]}"; done
fi
echo "=== $(date '+%H:%M:%S') TAYYOR"
