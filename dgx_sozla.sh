#!/usr/bin/env bash
# DGX (Linux + NVIDIA) da uz-eval muhitini tayyorlash. Loyiha papkasida, oddiy foydalanuvchi (dgx) sifatida ishga
# tushiriladi (root emas). Bosqichlar alohida va qayta ishga tushirsa bo'ladi:
#
#   ./dgx_sozla.sh muhit      # muhit.env, .venv (Python 3.12), torch 2.14.1+cu126, requirements.txt, GPU tekshiruvi
#   ./dgx_sozla.sh modellar   # HF modellar Mac'dagi commit'larda (modellar_mac.json) -> loyiha HF_HOME'i (~76 GB)
#   ./dgx_sozla.sh ollama     # benchmark uchun ALOHIDA Ollama konteyneri (GPU2, 127.0.0.1:11435) + gemma4 modellari
#   ./dgx_sozla.sh tutun      # har bir embedder/rerankerni kichik to'plamda sinash (offline, UZ_GPU da, ~10-20 daq)
#   ./dgx_sozla.sh hammasi    # yuqoridagilarning hammasi ketma-ket
#
# Oldindan (bir marta, sudo bilan - foydalanuvchi o'zi):  sudo chown -R dgx:dgx /raid/Projects/embedding_reranker_rag
# Umumiy (prod) Ollama, GPU0 (STT/TTS servisi) va GPU3 ga TEGILMAYDI.
set -euo pipefail
cd "$(dirname "$0")"
PROJ=$(pwd)
PY=.venv/bin/python
TORCH_INDEX=https://download.pytorch.org/whl/cu126   # V100 (sm_70): cu128/cu130 build'larda sm_70 yo'q
TORCH_PIN="torch==2.14.1 torchvision==0.29.1"        # cu126 uchun eng yangi juftlik (Mac: 2.15.0)
# Mac'dagi Ollama modellari (ollama list ID = manifest sha256) - DGX'da aynan shu build bo'lishi kerak
MAC_26B=001e5dafc3c77684c2307ebc6ab8e336e10c9b18eca52acf547d72fc83c3ca8c
MAC_E4B=dc35e8d9c6061baa6f0fa870975ab6932e2542b579b13ea0f199fa4bb7300c9c

say() { echo; echo "=== $*"; }
die() { echo "XATO: $*" >&2; exit 1; }

muhit_env() {
  if [ ! -f muhit.env ]; then
    cat > muhit.env <<EOF
# Mahalliy sozlamalar (sir emas). run_A.sh / run_B.sh / kuzat.sh / dgx_sozla.sh o'qiydi.
UZ_GPU=1                                  # benchmark GPU'si (nvidia-smi raqami). GPU0 = STT/TTS servisi, GPU3 = umumiy Ollama
HF_HOME=$PROJ/hf_cache                    # loyihaning alohida HF keshi (umumiy ~/.cache ga tegilmaydi)
OLLAMA_URL=http://127.0.0.1:11435         # benchmark Ollama'si (umumiy Ollama 11434 da - unga tegilmaydi)
OLLAMA_GPU=2                              # benchmark Ollama konteyneri shu GPU'da
OLLAMA_IMAGE=ollama/ollama:0.33.3         # Mac'dagi Ollama versiyasi bilan bir xil
EOF
    echo "muhit.env yaratildi (kerak bo'lsa tahrirlang)"
  fi
  # shellcheck disable=SC1091
  . ./muhit.env
}

muhit() {
  [ "$(id -u)" != 0 ] || die "root sifatida emas, oddiy foydalanuvchi sifatida ishga tushiring"
  [ -w . ] || die "$PROJ ga yozib bo'lmaydi: sudo chown -R $(id -un):$(id -gn) $PROJ"
  command -v nvidia-smi >/dev/null || die "nvidia-smi yo'q"
  command -v python3.12 >/dev/null || die "python3.12 yo'q (sudo apt install python3.12 python3.12-venv)"
  muhit_env
  mkdir -p loglar natija_A natija_rag   # `nohup ./run_A.sh > loglar/run_A.log` uchun papka oldindan bo'lishi kerak
  say "GPU'lar"
  nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader
  say "Python muhiti (.venv)"
  [ -x "$PY" ] || python3.12 -m venv .venv
  $PY -m pip install -q -U pip
  # shellcheck disable=SC2086
  $PY -m pip install -q $TORCH_PIN --index-url "$TORCH_INDEX"
  $PY -m pip install -q -r requirements.txt
  say "Tekshiruvlar"
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$UZ_GPU $PY - <<'EOF'
import importlib.util, os, sys, torch
ok = True
print("torch", torch.__version__, "| CUDA runtime", torch.version.cuda, "| cuda.is_available", torch.cuda.is_available())
if not torch.cuda.is_available():
    sys.exit("CUDA ko'rinmayapti")
cap = "sm_%d%d" % torch.cuda.get_device_capability(0)
print("GPU:", torch.cuda.get_device_name(0), cap, "| torch arch list:", torch.cuda.get_arch_list())
if cap not in torch.cuda.get_arch_list():
    print(f"XATO: bu torch build'da {cap} yo'q"); ok = False
a = torch.randn(512, 512, device="cuda"); b = a @ a.T
print("GPU matmul OK, fp32:", b.dtype, "| bf16 apparatda:", torch.cuda.is_bf16_supported(including_emulation=False))
import transformers, sentence_transformers, importlib.metadata as md
print("transformers", transformers.__version__, "| sentence-transformers", sentence_transformers.__version__,
      "| mxbai-rerank", md.version("mxbai-rerank"))
for bad in ("flash_attn", "xformers", "megablocks", "kernels"):
    if importlib.util.find_spec(bad):
        print(f"XATO: {bad} o'rnatilgan - u hisoblash yo'lini o'zgartiradi, o'chiring: pip uninstall {bad}"); ok = False
for v in ("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE",):
    if os.environ.get(v) == "1":
        print(f"XATO: {v}=1 (TF32 ni majburlaydi)"); ok = False
sys.exit(0 if ok else 1)
EOF
  $PY -m pip freeze > muhit_dgx_freeze.txt
  echo "muhit tayyor; paketlar ro'yxati: muhit_dgx_freeze.txt"
}

modellar() {
  muhit_env
  [ -n "${HF_HOME:-}" ] || die "muhit.env da HF_HOME yo'q"
  export HF_HOME
  mkdir -p "$HF_HOME"
  say "HF modellar Mac'dagi commit'larda -> $HF_HOME"
  env -u HF_HUB_OFFLINE $PY modellar.py yukla --manifest modellar_mac.json
  HF_HUB_OFFLINE=1 $PY modellar.py tekshir --manifest modellar_mac.json
}

ollama_digest() {  # $1 = model tegi -> manifest sha256 (bo'sh = yo'q)
  curl -sf --max-time 30 "$OLLAMA_URL/api/tags" | $PY -c "
import sys, json
m = sys.argv[1]
for t in json.load(sys.stdin)['models']:
    if t['name'] == m or t['model'] == m:
        print(t['digest']); break" "$1"
}

ollama() {
  muhit_env
  command -v docker >/dev/null || die "docker yo'q"
  local port=${OLLAMA_URL##*:}
  mkdir -p "$PROJ/ollama_models"
  if docker ps -a --format '{{.Names}}' | grep -qx ollama-bench; then
    say "ollama-bench konteyneri bor - ishga tushiraman"
    docker start ollama-bench >/dev/null
  else
    say "ollama-bench konteyneri: GPU$OLLAMA_GPU, 127.0.0.1:$port, modellar $PROJ/ollama_models, $OLLAMA_IMAGE"
    # Sozlamalar Mac'dagi Ollama 0.33.3 bilan bir xil: NUM_PARALLEL=1, KEEP_ALIVE=5m, KV kesh f16, flash attention
    # standart ("auto": Mac jurnalida llama-server --flash-attn auto -> "Flash Attention enabled"; shuning uchun
    # OLLAMA_FLASH_ATTENTION ataylab berilmaydi). num_ctx har so'rovda aniq (8192). Faqat 127.0.0.1 ga ochiladi.
    docker run -d --name ollama-bench --gpus "device=$OLLAMA_GPU" -p "127.0.0.1:$port:11434" \
      -v "$PROJ/ollama_models:/root/.ollama" \
      -e OLLAMA_NUM_PARALLEL=1 -e OLLAMA_KEEP_ALIVE=5m \
      -e OLLAMA_CONTEXT_LENGTH=8192 -e OLLAMA_SCHED_SPREAD=false -e OLLAMA_KV_CACHE_TYPE=f16 \
      "$OLLAMA_IMAGE" >/dev/null
  fi
  for _ in $(seq 60); do curl -sf --max-time 5 "$OLLAMA_URL/api/version" >/dev/null && break; sleep 2; done
  curl -sf "$OLLAMA_URL/api/version" || die "ollama-bench javob bermadi ($OLLAMA_URL); docker logs ollama-bench"
  echo
  local tag want got n_ok=0
  for tag in gemma4:26b gemma4:e4b; do
    [ "$tag" = gemma4:26b ] && want=$MAC_26B || want=$MAC_E4B
    got=$(ollama_digest "$tag" || true)
    if [ -z "$got" ]; then
      echo "$tag yo'q. Registrdan olish:  docker exec ollama-bench ollama pull $tag   (keyin ./dgx_sozla.sh ollama ni"
      echo "  qayta ishga tushiring - digest Mac bilan solishtiriladi). Registr Mac'dagidan boshqa build berishi mumkin;"
      echo "  Mac build'ini o'tkazish yo'li DGX_KOCHIRISH.md 4-bosqichida."
      continue
    fi
    n_ok=$((n_ok + 1))
    if [ "$got" = "$want" ]; then echo "$tag: digest Mac bilan BIR XIL ($got)"
    else echo "OGOHLANTIRISH: $tag digest Mac'dagidan farq qiladi: $got (Mac: $want) - foydalanuvchiga ayting"; fi
  done
  if [ "$n_ok" = 2 ]; then
    # Har bir modelni bir marta yuklab, flash attention qanday hal bo'lganini jurnalga yozamiz (maqola uchun)
    for tag in gemma4:26b gemma4:e4b; do
      curl -sf --max-time 900 "$OLLAMA_URL/api/generate" -d "{\"model\": \"$tag\", \"prompt\": \"salom\", \"stream\": false, \"think\": false, \"keep_alive\": 0, \"options\": {\"num_predict\": 1, \"num_ctx\": 8192}}" >/dev/null || echo "OGOHLANTIRISH: $tag qizdirilmadi"
    done
    mkdir -p loglar
    { curl -sf "$OLLAMA_URL/api/version"; echo; docker inspect ollama-bench --format '{{.Config.Image}} {{json .Config.Env}}';
      docker logs ollama-bench 2>&1 | grep -iE "flash.?attn|flash attention|llama-server|inference compute|offload" | tail -40; } \
      > loglar/ollama_bench_muhit.txt || true
    echo "ollama-bench muhiti (versiya, env, flash attention): loglar/ollama_bench_muhit.txt"
    grep -i "flash attention" loglar/ollama_bench_muhit.txt | tail -2 || true
  fi
}

tutun() {
  muhit_env
  # shellcheck disable=SC1091
  . ./muhit_umumiy.sh
  export HF_HUB_OFFLINE=1
  # shellcheck disable=SC1091
  . ./modellar_royxati.sh   # run_A.sh bilan bir xil ro'yxat: EMB, RR_FAST, RR_SLOW
  mkdir -p natija_tutun
  say "Tutun sinovi: ${#EMB[@]} embedder + $(( ${#RR_FAST[@]} + ${#RR_SLOW[@]} )) reranker, uz_eval_sample.json, GPU $UZ_GPU"
  muhit_sarlavha
  local bad=0
  $PY compare_uz_retrieval.py --data uz_eval_sample.json --models "${EMB[@]}" --rerank --rerank-base arctic \
      --rerankers "${RR_FAST[@]}" "${RR_SLOW[@]}" --rr-batch-size 20 --out natija_tutun/tutun.json 2>&1 \
      | tee natija_tutun/tutun.txt || { echo "XATO: compare_uz_retrieval.py xato bilan tugadi"; bad=1; }
  if grep -n "XATO\|NaN" natija_tutun/tutun.txt; then echo "XATO: yuqoridagi modellar ishlamadi"; bad=1; fi
  if grep "dtype:" natija_tutun/tutun.txt | grep -v "torch.float32"; then echo "XATO: float32 bo'lmagan model bor"; bad=1; fi
  [ $bad = 0 ] && echo "Tutun sinovi o'tdi: hamma model ishladi, hammasi float32."
  return $bad
}

case "${1:-}" in
  muhit) muhit ;;
  modellar) modellar ;;
  ollama) ollama ;;
  tutun) tutun ;;
  hammasi) muhit; modellar; ollama; tutun ;;
  *) sed -n '2,12p' "$0"; exit 2 ;;
esac
