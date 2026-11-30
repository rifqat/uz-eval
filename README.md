# uz-eval: Uzbek retrieval, reranking and RAG benchmark

`uz-eval` compares embedding models, rerankers and retrieval-augmented generation (RAG) setups for **Uzbek**.
It includes **UzRAG**, a new Uzbek retrieval dataset. All numbers were measured on a single DGX Station
(4 × Tesla V100 32 GB) in **float32**.

The full report, in Uzbek, is [`natijalar.md`](natijalar.md). It gives 95% bootstrap CIs and Holm-corrected p-values throughout.

## Datasets

| Dataset | Queries | Documents | Notes |
|---|---:|---:|---|
| **UzRAG** (this work) | 1,200 | 5,885 | lex.uz legal articles (4,445) + uz.wikipedia chunks (1,440); formal and colloquial questions; 4 script variants: `lat`, `cyrQ` (Cyrillic queries), `cyrD` (Cyrillic documents), `cyr` (both); graded qrels 0/1/2 (24,663 judged pairs) |
| Belebele `uzn_Latn` | 900 | 488 | FLORES-200 passages; Cyrillic and apostrophe (U+02BB) variants |
| WebFAQ `uzb` | 1,263 | 1,263 | one answer per question |

**How UzRAG was made.** The pipeline is fully LLM-based. There was **no human verification**.

- **Questions:** written by `claude-opus-5-5`.
- **Relevance labels (qrels):** produced by two LLM annotators, `claude-opus-5` and `claude-sonnet-5-5`, in pairwise mode.
  - Large disagreements were adjudicated by `claude-fable-5`.
  - Linear-weighted Cohen's κ = 0.860.
  - The pool was built in two rounds.
- **Quality controls:** source documents, random negatives and retest pairs. See `natijalar.md` §1.2.

## Main results (nDCG@10)

| System | UzRAG `lat` | UzRAG `cyr` | Belebele | WebFAQ |
|---|---:|---:|---:|---:|
| arctic (snowflake-arctic-embed-l-v2.0) | 0.776 | 0.726 | 0.879 | 0.887 |
| bge-m3 | 0.775 | 0.733 | 0.908 | 0.881 |
| arctic + bge-reranker-v2-m3 | **0.838** | **0.781** | 0.937 | 0.897 |
| bm25 + Uzbek stemming | 0.614 | — | 0.855 | 0.757 |

See `natijalar.md` for all 26 embedders, 7 rerankers, the script-robustness analysis, NLLB query translation, bilingual
indexing and full RAG with gemma4 (26b and e4b).

## Layout

| Path | Contents |
|---|---|
| `data/uzrag/uzrag_v2_{lat,cyrQ,cyrD,cyr}.json` | UzRAG: `corpus`, `queries` (with graded `qrels`), `meta` |
| `data/uzrag/qrels.json` | final qrels with agreement statistics per round |
| `data/uzrag/pool*.jsonl`, `izoh_llm/` | annotation pools, LLM labels, control reports |
| `data/belebele_*.json`, `data/webfaq_*.json` | Belebele / WebFAQ in benchmark format, incl. script variants and translations |
| `natija_A/`, `natija_uzrag_v2/`, `natija_rag/` | raw results (JSON) and analysis (`natija_uzrag_v2/tahlil.md`) |
| `compare_uz_retrieval.py` | main retrieval / reranking benchmark |
| `uzrag_*.py` | UzRAG construction, LLM annotation, qrels and statistics |
| `rag_baho.py`, `nllb_tarjima.py`, `ikki_tilli_indeks.py` | RAG, translation, bilingual index |
| `run_A.sh`, `run_B.sh`, `run_C.sh` | the exact runs behind the report |
| `tests/` | unit tests |

## Reproduce the UzRAG analysis (no GPU needed)

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt   # torch is installed separately, see requirements.txt
.venv/bin/python uzrag_qrels_birlashtir.py --out data/uzrag/qrels.json
.venv/bin/python uzrag_qrels.py
.venv/bin/python uzrag_tahlil.py
```

Full GPU runs: `run_A.sh`, `run_B.sh`, `run_C.sh`. The environment is set up by `dgx_sozla.sh`, and exact versions are in
`muhit_dgx_freeze.txt`.

## Limitations

- UzRAG questions and qrels come only from Claude-family models, with no human check.
- Belebele passages come from FLORES-200, which NLLB was tuned on.
- About 46% of WebFAQ `uzb` is gambling-related.

`natijalar.md` §1.11 and §3.3 give the details.

## License

- **Code:** MIT, see [`LICENSE`](LICENSE).
- **Data:** CC BY-SA 4.0, with source attributions, see [`DATA_LICENSE.md`](DATA_LICENSE.md).

---

**O'zbekcha:** bu o'zbek tili uchun embedding, reranker va RAG benchmarki. To'liq hisobot: [`natijalar.md`](natijalar.md).
