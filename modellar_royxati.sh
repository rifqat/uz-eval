# run_A.sh va dgx_sozla.sh (tutun sinovi) uchun yagona model ro'yxati. `source` qilinadi.
# shellcheck disable=SC2034
EMB=(tfidf bm25 bm25_stem arctic e5_instruct qwen3_4b qwen3_0.6b e5_small_uz gemma2
     bge_m3 labse me5_large me5_base gte_ml_base granite_278m jina_v3 gemma_300m minilm_uz nomic_v2_moe arctic_m
     # nazorat: 512 tokenli kesish (192 o'rniga) va rasmiy/umumiy promptlar (sezgirlik jadvali uchun)
     e5_small_uz_512 minilm_uz_512 qwen3_4b_off qwen3_0.6b_off gemma2_ret e5_instruct_web)
RR_FAST=(bge jina_v2_ml gte_ml_rerank qwen3_0.6b)
RR_SLOW=(mxbai_large bge_gemma qwen3_4b)
