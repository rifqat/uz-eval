#!/bin/bash
# O'zbekcha embedding/reranker sinovi (macOS, Apple Silicon)
set -e
cd "$(dirname "$0")"
python3 -m venv .venv
source .venv/bin/activate
pip install -q -U pip
pip install -q -U torch sentence-transformers transformers numpy

echo "=== 1) Yengil embedding modellar ==="
python compare_uz_retrieval.py --models tfidf arctic e5_instruct e5_small_uz gemma2 \
  --show-failures --out natija_embedding.json 2>&1 | tee natija_embedding.txt

echo "=== 2) Rerankerlar (arctic top-20 ustida) ==="
python compare_uz_retrieval.py --models arctic --rerank --rerankers bge qwen3_0.6b \
  --out natija_reranker.json 2>&1 | tee natija_reranker.txt

echo "Tayyor. Natijalar: natija_embedding.txt, natija_reranker.txt"
