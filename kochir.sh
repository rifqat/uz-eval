#!/usr/bin/env bash
# Mac -> DGX nusxalash. MAC'DA ishga tushiriladi; DGX'ga parolsiz SSH (kalit bilan) kerak.
#
#   ./kochir.sh loyiha   # kod + data/ (~400 MB). Mac natijalari natija_A_mac/, natija_rag_mac/, loglar_mac/ ga
#                        # (DGX'dagi run_A/run_B ularni ko'rmaydi va ustidan yozmaydi)
#   ./kochir.sh ollama   # gemma4:26b va gemma4:e4b ning Mac'dagi AYNAN o'sha build'lari (~24 GB) -> DGX ollama_models/
#   ./kochir.sh hf       # (ixtiyoriy) HF keshidan modellar_mac.json dagi fayllar (~76 GB) -> DGX hf_cache/hub/
#                        # (DGX'da `./dgx_sozla.sh modellar` o'rniga; internetdan yuklash sekin bo'lsa)
#   ./kochir.sh hammasi  # loyiha + ollama
#
# Manzilni berish (majburiy):  DGX=user@host DEST=/raid/Projects/embedding_reranker_rag ./kochir.sh loyiha
# Hech narsa o'chirilmaydi (--delete yo'q): DGX'dagi .venv, muhit.env, natija_A/ va boshqalar saqlanadi.
set -euo pipefail
cd "$(dirname "$0")"
DGX=${DGX:?DGX=user@host ni bering}
DEST=${DEST:-/raid/Projects/embedding_reranker_rag}
SCRATCH=$(mktemp -d)
trap 'rm -rf "$SCRATCH"' EXIT

die() { echo "XATO: $*" >&2; exit 1; }

tekshir_ssh() {
  ssh -o BatchMode=yes -o ConnectTimeout=8 "$DGX" true 2>/dev/null || die "SSH ishlamayapti ($DGX). DGX'da:
    sudo apt install openssh-server && sudo systemctl enable --now ssh
  Mac'da:  ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519 -N '' && ssh-copy-id -i ~/.ssh/id_ed25519.pub $DGX"
  ssh "$DGX" "test -d '$DEST' && test -w '$DEST'" || die "$DEST yo'q yoki yozib bo'lmaydi. DGX'da:
    sudo chown -R dgx:dgx $DEST"
}

loyiha() {
  echo "=== loyiha -> $DGX:$DEST"
  rsync -a --stats \
    --exclude=.venv --exclude=__pycache__ --exclude=.DS_Store --exclude='._*' \
    --exclude=/natija_A --exclude=/natija_rag --exclude=/loglar --exclude=/natija_tutun \
    --exclude=.api_cache --exclude=.env --exclude=/muhit.env --exclude=/hf_cache --exclude=/ollama_models \
    ./ "$DGX:$DEST/"
  # Mac (MPS) natijalari - faqat solishtirish uchun, alohida papkalarda
  [ -d natija_A ] && rsync -a natija_A/ "$DGX:$DEST/natija_A_mac/"
  [ -d natija_rag ] && rsync -a natija_rag/ "$DGX:$DEST/natija_rag_mac/"
  [ -d loglar ] && rsync -a loglar/ "$DGX:$DEST/loglar_mac/"
  echo "loyiha nusxalandi"
}

ollama() {
  local base=~/.ollama/models list=$SCRATCH/ollama.txt
  python3 - "$base" > "$list" <<'EOF'
import json, os, sys
base = sys.argv[1]
for tag in ("26b", "e4b"):
    rel = f"manifests/registry.ollama.ai/library/gemma4/{tag}"
    m = json.load(open(os.path.join(base, rel)))
    print(rel)
    for layer in [m["config"]] + m["layers"]:
        blob = "blobs/" + layer["digest"].replace(":", "-")
        if not os.path.exists(os.path.join(base, blob)):
            sys.exit(f"yo'q: {blob}")
        print(blob)
EOF
  echo "=== Ollama gemma4:26b + gemma4:e4b ($(wc -l < "$list") fayl) -> $DGX:$DEST/ollama_models/models/"
  ssh "$DGX" "mkdir -p '$DEST/ollama_models/models'"
  rsync -a --stats --files-from="$list" "$base/" "$DGX:$DEST/ollama_models/models/"
  echo "nusxalandi. DGX'da: ./dgx_sozla.sh ollama (digest Mac bilan bir xilligini tekshiradi)"
}

hf() {
  local hub=~/.cache/huggingface/hub list=$SCRATCH/hf.txt
  python3 - "$hub" modellar_mac.json > "$list" <<'EOF'
import json, os, sys
hub, man = sys.argv[1], sys.argv[2]
for e in json.load(open(man))["entries"]:
    d = "models--" + e["repo"].replace("/", "--")
    if e["set_refs_main"]:
        print(f"{d}/refs/main")
    for f in e["files"]:
        snap = f"{d}/snapshots/{e['revision']}/{f}"
        print(snap)
        p = os.path.join(hub, snap)
        if os.path.islink(p):  # snapshot -> ../../blobs/<hash>: blob'ni ham olamiz
            print(os.path.normpath(os.path.join(os.path.dirname(snap), os.readlink(p))))
EOF
  echo "=== HF kesh ($(wc -l < "$list") yozuv, ~76 GB) -> $DGX:$DEST/hf_cache/hub/"
  ssh "$DGX" "mkdir -p '$DEST/hf_cache/hub'"
  rsync -a --stats --files-from="$list" "$hub/" "$DGX:$DEST/hf_cache/hub/"
  echo "nusxalandi. DGX'da: HF_HOME=$DEST/hf_cache HF_HUB_OFFLINE=1 .venv/bin/python modellar.py tekshir"
}

case "${1:-}" in
  loyiha) tekshir_ssh; loyiha ;;
  ollama) tekshir_ssh; ollama ;;
  hf) tekshir_ssh; hf ;;
  hammasi) tekshir_ssh; loyiha; ollama ;;
  *) sed -n '2,13p' "$0"; exit 2 ;;
esac
