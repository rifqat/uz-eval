#!/usr/bin/env bash
# A bosqich: barcha mahalliy (ochiq) modellarni katta to'plamlarda ketma-ket sinash.
# Natijalar: natija_A/<to'plam>_{emb,rr}.{json,txt}; jurnal: loglar/run_A.log
# Ishga tushirish:  ./run_A.sh   (bir necha soat; har bir qadam alohida, xato bo'lsa keyingisiga o'tadi)
set -u -o pipefail
cd "$(dirname "$0")"
unset VIRTUAL_ENV
PY=.venv/bin/python
# muhit.env, GPU tanlovi (DGX: UZ_GPU), TF32 o'chirish, OLLAMA_URL - muhit_umumiy.sh da (Mac'da hech narsa o'zgarmaydi)
. ./muhit_umumiy.sh
export HF_HUB_OFFLINE=1   # barcha modellar keshda; tarmoqqa chiqmaslik
# PYTORCH_MPS_HIGH_WATERMARK_RATIO ataylab o'rnatilmaydi (0 yoki juda katta qiymat tizimni qulatishi mumkin);
# o'rniga compare_uz_retrieval.py rerank siklida har 50 savolda free_memory() (MPS/CUDA empty_cache) chaqiradi.
mkdir -p natija_A loglar
muhit_sarlavha

. ./modellar_royxati.sh   # EMB, RR_FAST, RR_SLOW (dgx_sozla.sh tutun ham shu ro'yxatni ishlatadi)
RR_BS=20   # barcha rerankerlar uchun bitta batch hajmi (= top-k: har savolga bitta forward)
# grep --line-buffered: pipe'ga yozganda grep blok-bufer qiladi -> .txt va jurnal qadam oxirigacha bo'sh qolardi.
FILTER=(grep --line-buffered -v "Warning\|warn(\|Could not reach\|Loading weights")

emb() {  # $1 = to'plam nomi (data/<nom>.json)
  echo "=== $(date '+%H:%M:%S') embedding: $1"
  $PY compare_uz_retrieval.py --data "data/$1.json" --models "${EMB[@]}" \
      --out "natija_A/$1_emb.json" 2>&1 | "${FILTER[@]}" | tee "natija_A/$1_emb.txt"
}
rr() {   # $1 = to'plam, $2 = chiqish qo'shimchasi, qolganlari = rerankerlar (arctic top-20 ustida)
  local ds=$1 tag=$2; shift 2
  echo "=== $(date '+%H:%M:%S') reranker ($tag): $ds"
  $PY compare_uz_retrieval.py --data "data/$ds.json" --models arctic --rerank --rerank-base arctic \
      --rerankers "$@" --rr-batch-size "$RR_BS" --out "natija_A/${ds}_rr_${tag}.json" 2>&1 \
      | "${FILTER[@]}" | tee "natija_A/${ds}_rr_${tag}.txt"
}

# 1) Asosiy to'plamlar: embeddinglar
emb belebele_uzn
emb webfaq_uzb
# 2) Tez rerankerlar
rr belebele_uzn fast "${RR_FAST[@]}"
rr webfaq_uzb fast "${RR_FAST[@]}"
# 3) Yozuv (kirill) va apostrof variantlari: embeddinglar + bge
for ds in belebele_uzn_cyrQ belebele_uzn_cyrD belebele_uzn_cyr belebele_uzn_apostQ webfaq_uzb_cyrQ; do
  emb "$ds"
  rr "$ds" bge bge
done
# 4) Sekin rerankerlar (LLM asosidagi)
rr belebele_uzn slow "${RR_SLOW[@]}"
rr webfaq_uzb slow "${RR_SLOW[@]}"
echo "=== $(date '+%H:%M:%S') TAYYOR"
