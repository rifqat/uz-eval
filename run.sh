#!/bin/bash
# O'zbekcha embedding/reranker sinovi (macOS, Apple Silicon)
#
# Python >= 3.11 kerak: transformers 5.x va torch 2.15 shuni talab qiladi,
# embeddinggemma-2 esa transformers>=5.18 va sentence-transformers>=6.1 ni talab qiladi.
# macOS'dagi /usr/bin/python3 (3.9) bilan pip eski versiyalarni o'rnatadi va
# e5_small_uz hamda gemma2 "No module named 'sentence_transformers.base'" xatosini beradi.
set -e
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1   # tee orqali chiqish darhol ko'rinsin
export UV_HTTP_TIMEOUT=${UV_HTTP_TIMEOUT:-300}   # sekin tarmoqda 30 s standart yetmaydi

PY_VER=3.12
UV=$(command -v uv || { [ -x "$HOME/.local/bin/uv" ] && echo "$HOME/.local/bin/uv"; } || true)

# Eski (Python < 3.11) .venv bo'lsa, qayta yaratamiz
if [ -x .venv/bin/python ] && ! .venv/bin/python -c 'import sys; sys.exit(sys.version_info < (3, 11))'; then
  echo "Eski .venv ($(.venv/bin/python -V 2>&1)) o'chirilib, qayta yaratiladi"
  rm -rf .venv
fi

if [ ! -x .venv/bin/python ]; then
  if [ -n "$UV" ]; then
    "$UV" venv -q --python "$PY_VER" .venv
  else
    PY=$(command -v python3.13 || command -v python3.12 || command -v python3.11 || true)
    if [ -z "$PY" ]; then
      echo "XATO: Python >= 3.11 topilmadi. uv (https://docs.astral.sh/uv/) yoki 'brew install python@3.12' o'rnating."
      exit 1
    fi
    "$PY" -m venv .venv
  fi
fi
source .venv/bin/activate

# torchvision + pillow: embeddinggemma-2 multimodal (Gemma4 asosida), faqat matn kodlansa ham
# sentence-transformers uning image va video protsessorlarini yuklaydi. Ularsiz:
#   "Could not load any image processor ... Missing optional dependencies: torchvision, Pillow"
#   "EmbeddingGemma2VideoProcessor requires the Torchvision library"
PKGS=(torch torchvision "sentence-transformers>=6.1" "transformers>=5.18" numpy pillow)
if [ -n "$UV" ]; then
  "$UV" pip install -q -U "${PKGS[@]}"
else
  pip install -q -U pip
  pip install -q -U "${PKGS[@]}"
fi
python -c "import sys, torch, transformers, sentence_transformers as st; print(f'Python {sys.version.split()[0]} | torch {torch.__version__} (MPS: {torch.backends.mps.is_available()}) | transformers {transformers.__version__} | sentence-transformers {st.__version__}')"

echo "=== 1) Yengil embedding modellar ==="
python compare_uz_retrieval.py --models tfidf arctic e5_instruct e5_small_uz gemma2 \
  --show-failures --out natija_embedding.json 2>&1 | tee natija_embedding.txt

echo "=== 2) Rerankerlar (arctic top-20 ustida) ==="
python compare_uz_retrieval.py --models arctic --rerank --rerankers bge qwen3_0.6b \
  --show-failures --out natija_reranker.json 2>&1 | tee natija_reranker.txt

echo "Tayyor. Natijalar: natija_embedding.txt, natija_reranker.txt"
