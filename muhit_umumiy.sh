# run_A.sh, run_B.sh va dgx_sozla.sh tomonidan `source` qilinadi (alohida ishga tushirilmaydi).
# Mac'da (nvidia-smi yo'q, muhit.env yo'q) xatti-harakat oldingidek qoladi.
#
# muhit.env (ixtiyoriy, mahalliy sozlamalar, SIR EMAS; dgx_sozla.sh yaratadi), masalan DGX uchun:
#   UZ_GPU=1                                    # benchmark GPU'si (nvidia-smi raqami); GPU0 va GPU3 band
#   HF_HOME=/raid/Projects/embedding_reranker_rag/hf_cache   # loyihaning alohida HF keshi (boshqa servislarnikiga tegmaydi)
#   OLLAMA_URL=http://127.0.0.1:11435           # benchmark uchun alohida Ollama (umumiy Ollama'ga tegilmaydi)
# shellcheck disable=SC1091
[ -f ./muhit.env ] && . ./muhit.env

export PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
# fp32 = haqiqiy IEEE fp32 (Mac bilan solishtirish uchun): TF32 ni kutubxona darajasida ham o'chiramiz
export NVIDIA_TF32_OVERRIDE=0
unset TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
[ -n "${HF_HOME:-}" ] && export HF_HOME
export OLLAMA_URL=${OLLAMA_URL:-http://127.0.0.1:11434}

if command -v nvidia-smi >/dev/null 2>&1; then
  if [ -z "${UZ_GPU:-}" ]; then
    echo "XATO: NVIDIA mashinasida benchmark GPU'sini bering: muhit.env da UZ_GPU=1 (yoki UZ_GPU=1 ./run_A.sh)." >&2
    echo "      Standart 'cuda' = GPU0, u ishlab turgan servislar bilan band bo'lishi mumkin." >&2
    exit 2
  fi
  # CUDA raqamlari nvidia-smi raqamlari bilan bir xil bo'lsin (standart FASTEST_FIRST tartibi farq qilishi mumkin)
  export CUDA_DEVICE_ORDER=PCI_BUS_ID
  export CUDA_VISIBLE_DEVICES=$UZ_GPU
  _busy=$(nvidia-smi -i "$UZ_GPU" --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null || true)
  if [ -n "$_busy" ] && [ "${UZ_GPU_FORCE:-0}" != 1 ]; then
    echo "XATO: GPU $UZ_GPU da boshqa hisoblash jarayonlari bor (vaqt o'lchovlari buziladi):" >&2
    echo "$_busy" >&2
    echo "      Bo'sh GPU tanlang yoki ataylab UZ_GPU_FORCE=1 bering." >&2
    exit 3
  fi
fi

muhit_sarlavha() {  # jurnal boshiga: qayerda va qanday muhitda ishlagani
  echo "=== muhit: $(hostname) | $(date '+%F %T') | GPU=${CUDA_VISIBLE_DEVICES:-mps/cpu} | HF_HOME=${HF_HOME:-standart} | OLLAMA_URL=$OLLAMA_URL"
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi -i "$UZ_GPU" --query-gpu=index,name,driver_version,memory.total,memory.used --format=csv,noheader
  fi
  "$PY" -c "import torch, transformers, sentence_transformers as st; print('torch', torch.__version__, '| cuda', torch.version.cuda, '| transformers', transformers.__version__, '| sentence-transformers', st.__version__)" 2>/dev/null || true
}
