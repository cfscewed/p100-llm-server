#!/usr/bin/env bash
# p100-llm-setup.sh - set up a dual Tesla P100 local LLM server on Ubuntu 24.04.
#
# Installs, in order: NVIDIA 580 driver + CUDA 12.9 (held), the p100-power service, llama.cpp
# built for the P100 (sm_60), two models (Qwen 3.8 27B dense and Qwen4 35B-A3B MoE) with vision
# projectors, llama-server as a service with llm-switch to swap models, SearXNG and Open WebUI.
# MTP (multi-token prediction) is on by default. Optional: the llm-dashboard and ARCTIC fan control.
#
# llama.cpp comes from a fork tuned for two P100s (github.com/Kmic-68/llama.cpp), pinned to the
# commit the reference build runs, in ~/llama.cpp-p100. An existing ~/llama.cpp is not touched.
# --upstream builds plain llama.cpp instead (slower on P100s).
#
# Usage (as a normal user with sudo, NOT as root):
#   bash p100-llm-setup.sh                      # core setup (Steps 1-6), both models
#   bash p100-llm-setup.sh --models qwen4       # only Qwen4
#   bash p100-llm-setup.sh --dashboard --fans   # also Steps 7 and 8
#   bash p100-llm-setup.sh --help
#
# Safe to run again: every step checks whether it is already done. After the driver is first
# installed the script asks you to reboot; run it again afterwards and it carries on.
# Upgrading a Qwen 3.8-only install? Run it on the same machine: it adds Qwen4 and llm-switch
# and saves the old service file in /etc/llm-models/backup-*.
#
# Repos used by the optional steps:
#   https://github.com/cfscewed/llm-dashboard
#   https://github.com/cfscewed/arctic-fan-control
set -euo pipefail

# ---------------------------------------------------------------- settings (override with flags or env)
POWER_LIMIT="${POWER_LIMIT:-175}"                       # watts per card
MODEL_DIR="${MODEL_DIR:-$HOME/models}"
MODEL_REPO="${MODEL_REPO:-bartowski/Qwen3.8-27B-GGUF}"
MODEL_FILE="${MODEL_FILE:-Qwen3.8-27B-Q6_K.gguf}"
MMPROJ_REPO="${MMPROJ_REPO:-bowmanslayer/Qwen3.8-27B-GGUF}"
MMPROJ_FILE="${MMPROJ_FILE:-mmproj-Qwen3.8-27B-f16.gguf}"
MODELS="${MODELS:-both}"                                # qwen38, qwen4 or both
DEFAULT_MODEL="${DEFAULT_MODEL:-}"                      # which one runs after setup; empty = qwen38 if installed
Q4_REPO="${Q4_REPO:-unsloth/Qwen4-35B-A3B-GGUF}"
Q4_QUANT="${Q4_QUANT:-UD-Q4_K_XL}"
Q4_DIR="${Q4_DIR:-$HOME/models/Qwen4-35B-A3B}"
Q4_MMPROJ="${Q4_MMPROJ:-mmproj-F16.gguf}"
CTX="${CTX:-131072}"
KV_TYPE=q4_0                                            # what lets 131,072 tokens fit in 2x 16 GB
UPSTREAM="${UPSTREAM:-0}"                               # 1 = plain llama.cpp instead of the P100 fork
LLAMA_PORT=8090
WEBUI_PORT=3000
SEARXNG_PORT=8888
DASH_REPO="https://github.com/cfscewed/llm-dashboard"
FANS_REPO="https://github.com/cfscewed/arctic-fan-control"
MTP_DRAFT="${MTP_DRAFT:-}"                              # Qwen 3.8: tokens drafted per step; empty = 4 (fork) or 3 (upstream); 0 = off
Q4_MTP_DRAFT="${Q4_MTP_DRAFT:-2}"                       # Qwen4: 2 is the fastest on P100s; 0 = off
MTP_P_MIN=0.2                                           # stop drafting below 20% confidence
CACHE_RAM=2048                                          # MiB of system RAM for llama-server's prompt cache
WITH_DASHBOARD=0
WITH_FANS=0

usage() {
  sed -n '2,26p' "$0" | sed 's/^# \{0,1\}//'
  cat <<EOF

Options:
  --dashboard          also install llm-dashboard on port 8080 (Step 7)
  --fans               also install the ARCTIC fan controller driver and fanctl (Step 8)
  --power WATTS        GPU power limit per card (default $POWER_LIMIT)
  --models WHICH       qwen38, qwen4 or both (default $MODELS)
  --default MODEL      model that runs after setup: qwen38 or qwen4 (switch any time with llm-switch)
  --model-repo REPO    Hugging Face repo for Qwen 3.8 (default $MODEL_REPO)
  --model-file FILE    Qwen 3.8 file in that repo (default $MODEL_FILE)
  --qwen4-repo REPO    Hugging Face repo for Qwen4 (default $Q4_REPO)
  --qwen4-quant QUANT  Qwen4 quant (default $Q4_QUANT)
  --ctx N              context length (default $CTX)
  --mtp-draft N        MTP tokens drafted per step for Qwen 3.8 (default 4; 3 with --upstream)
  --qwen4-mtp-draft N  MTP tokens drafted per step for Qwen4 (default $Q4_MTP_DRAFT)
  --no-mtp             run both models without MTP speculative decoding
  --upstream           build plain llama.cpp in ~/llama.cpp instead of the P100 fork (layer split)
  -h, --help           show this help
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --dashboard) WITH_DASHBOARD=1 ;;
    --fans) WITH_FANS=1 ;;
    --power) POWER_LIMIT="$2"; shift ;;
    --model-repo) MODEL_REPO="$2"; shift ;;
    --model-file) MODEL_FILE="$2"; shift ;;
    --models) MODELS="$2"; shift ;;
    --default) DEFAULT_MODEL="$2"; shift ;;
    --qwen4-repo) Q4_REPO="$2"; shift ;;
    --qwen4-quant) Q4_QUANT="$2"; shift ;;
    --ctx) CTX="$2"; shift ;;
    --mtp-draft) MTP_DRAFT="$2"; shift ;;
    --qwen4-mtp-draft) Q4_MTP_DRAFT="$2"; shift ;;
    --no-mtp) MTP_DRAFT=0; Q4_MTP_DRAFT=0 ;;
    --upstream) UPSTREAM=1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1"; usage; exit 2 ;;
  esac
  shift
done
if [ "$UPSTREAM" = 1 ]; then
  LLAMA_REPO="${LLAMA_REPO:-https://github.com/ggml-org/llama.cpp}"
  LLAMA_DIR="${LLAMA_DIR:-$HOME/llama.cpp}"
  LLAMA_REF="${LLAMA_REF:-}"
  SPLIT_MODE=layer                                      # upstream's tensor split can't use a q4_0 KV cache
  : "${MTP_DRAFT:=3}"
else
  LLAMA_REPO="${LLAMA_REPO:-https://github.com/Kmic-68/llama.cpp}"
  LLAMA_DIR="${LLAMA_DIR:-$HOME/llama.cpp-p100}"
  LLAMA_REF="${LLAMA_REF:-4990369e6e52b362b6e4011d7d9c856bb8d04e20}"   # branch p100-optimizations, Dec 4 2026
  SPLIT_MODE=tensor                                     # both cards work on every layer
  : "${MTP_DRAFT:=4}"
fi

# ---------------------------------------------------------------- helpers
step() { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
ok()   { printf '    \033[32mok\033[0m  %s\n' "$*"; }
warn() { printf '    \033[33m!!\033[0m  %s\n' "$*"; }
die()  { printf '\n\033[31mERROR:\033[0m %s\n' "$*" >&2; exit 1; }

[ "$(id -u)" -ne 0 ] || die "Run this as your normal user (it uses sudo where needed), not as root."
. /etc/os-release
[ "${ID:-}" = ubuntu ] && [ "${VERSION_ID:-}" = "24.04" ] || warn "Written for Ubuntu 24.04; this is ${PRETTY_NAME:-unknown}. Continuing."
sudo -v || die "sudo is needed."
case "$POWER_LIMIT" in ''|*[!0-9]*) die "--power must be a whole number of watts" ;; esac
case "$CTX" in ''|*[!0-9]*) die "--ctx must be a whole number" ;; esac
case "$MTP_DRAFT$Q4_MTP_DRAFT" in *[!0-9]*) die "--mtp-draft and --qwen4-mtp-draft must be whole numbers" ;; esac
case "$MODELS" in qwen38|qwen4|both) ;; *) die "--models must be qwen38, qwen4 or both" ;; esac
want() { [ "$MODELS" = both ] || [ "$MODELS" = "$1" ]; }
if [ -z "$DEFAULT_MODEL" ]; then if want qwen38; then DEFAULT_MODEL=qwen38; else DEFAULT_MODEL=qwen4; fi; fi
want "$DEFAULT_MODEL" || die "--default $DEFAULT_MODEL is not in --models $MODELS"

# ---------------------------------------------------------------- preflight
step "Checking the hardware"
GPUS=$(lspci | grep -ci 'nvidia' || true)
P100S=$(lspci -nn | grep -ci '10de:15f[789]' || true)      # Tesla P100 (PCIe 16 GB, PCIe 12 GB, SXM2)
[ "$GPUS" -gt 0 ] || die "No NVIDIA device on the PCIe bus. Check the cards are seated and powered (EPS 8-pin)."
ok "$GPUS NVIDIA PCI function(s), $P100S Tesla P100"
[ "$P100S" -ge 2 ] || warn "Expected two Tesla P100 cards. The script continues, but the settings assume two."

# ---------------------------------------------------------------- Step 1: driver and CUDA
step "Step 1: packages, NVIDIA driver and CUDA 12.9"
sudo apt-get update -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
  build-essential cmake git curl wget python3-pip python3-venv pipx jq >/dev/null
ok "base packages"

if ! nvidia-smi -L >/dev/null 2>&1; then
  if dpkg -l | grep '^ii  nvidia-driver-580-server' >/dev/null; then
    die "The driver is installed but nvidia-smi fails. Reboot first. If it still fails, check that Above 4G Decoding is enabled in the BIOS."
  fi
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq nvidia-driver-580-server >/dev/null
  echo
  echo "NVIDIA driver installed. Reboot, then run this script again to continue:"
  echo "  sudo reboot"
  exit 0
fi
CARDS=$(nvidia-smi -L | grep -c 'GPU ' || true)
ok "driver loaded: $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1), $CARDS GPU(s)"
[ "$CARDS" -ge 2 ] || warn "nvidia-smi shows $CARDS card(s). Check Above 4G Decoding in the BIOS and the EPS power adapters."

if [ ! -x /usr/local/cuda-12.9/bin/nvcc ]; then
  tmp=$(mktemp -d)
  wget -q -O "$tmp/cuda-keyring.deb" https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
  sudo dpkg -i "$tmp/cuda-keyring.deb" >/dev/null
  rm -rf "$tmp"
  sudo apt-get update -qq
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq cuda-toolkit-12-9 >/dev/null
fi
export PATH=/usr/local/cuda-12.9/bin:$PATH
grep -q 'cuda-12.9/bin' ~/.bashrc || echo 'export PATH=/usr/local/cuda-12.9/bin:$PATH' >> ~/.bashrc
ok "CUDA $(nvcc --version | sed -n 's/.*release \([0-9.]*\).*/\1/p')"

# keep apt from replacing the driver or CUDA during later upgrades
mapfile -t HOLD < <(dpkg -l | awk '/^ii/ && /nvidia|cuda/ {print $2}')
[ "${#HOLD[@]}" -eq 0 ] || sudo apt-mark hold "${HOLD[@]}" >/dev/null
ok "${#HOLD[@]} NVIDIA/CUDA packages held"

# ---------------------------------------------------------------- Step 2: power service
step "Step 2: GPU power limit (${POWER_LIMIT} W) and persistence mode"
sudo tee /etc/systemd/system/p100-power.service >/dev/null <<EOF
[Unit]
Description=P100 persistence mode and power limit
After=multi-user.target

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=/usr/bin/nvidia-smi -pm 1
ExecStart=/usr/bin/nvidia-smi -pl ${POWER_LIMIT}

[Install]
WantedBy=multi-user.target
EOF
sudo systemctl daemon-reload
sudo systemctl enable p100-power >/dev/null 2>&1
sudo systemctl restart p100-power
ok "$(nvidia-smi --query-gpu=persistence_mode,power.limit --format=csv,noheader | paste -sd ';' -)"

# ---------------------------------------------------------------- Step 3: llama.cpp
step "Step 3: build llama.cpp for the P100 (sm_60)"
if [ ! -d "$LLAMA_DIR/.git" ]; then
  git clone -q --filter=blob:none "$LLAMA_REPO" "$LLAMA_DIR"
  [ -z "$LLAMA_REF" ] || git -C "$LLAMA_DIR" checkout -q "$LLAMA_REF"
elif [ -n "$LLAMA_REF" ] && [ "$(git -C "$LLAMA_DIR" rev-parse HEAD)" != "$(git -C "$LLAMA_DIR" rev-parse -q --verify "$LLAMA_REF^{commit}" || true)" ]; then
  warn "$LLAMA_DIR is not at the tested commit (${LLAMA_REF:0:9}); using it as it is"
fi
# sm_60 alone: the fork's Pascal kernels switch themselves off if a second architecture is added
CMAKE_ARGS=(-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=60 -DCMAKE_BUILD_TYPE=Release)
[ "$UPSTREAM" = 1 ] || CMAKE_ARGS+=(-DGGML_CUDA_NCCL=OFF -DGGML_CUDA_FA_QUANTS=all)
build_llama() {
  cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" "${CMAKE_ARGS[@]}" >"$LLAMA_DIR/build.log" 2>&1 \
    || die "cmake failed. See $LLAMA_DIR/build.log"
  # -j 4: a bare -j starts too many compilers and runs out of memory
  if ! cmake --build "$LLAMA_DIR/build" --config Release -j 4 >>"$LLAMA_DIR/build.log" 2>&1; then
    warn "build failed; removing empty object files from an interrupted build and retrying"
    find "$LLAMA_DIR/build" -name '*.o' -size 0 -delete
    cmake --build "$LLAMA_DIR/build" --config Release -j 4 >>"$LLAMA_DIR/build.log" 2>&1 \
      || die "llama.cpp build failed. See $LLAMA_DIR/build.log"
  fi
}
if [ ! -x "$LLAMA_DIR/build/bin/llama-server" ]; then
  ok "building $(git -C "$LLAMA_DIR" rev-parse --short HEAD) from $LLAMA_REPO (this can take well over half an hour)"
  build_llama
fi
# read the whole help text first: "| grep -q" closes the pipe early, which pipefail reports as "not found"
has_flag() { local h; h=$("$LLAMA_DIR/build/bin/llama-server" --help 2>/dev/null || true); grep -q -- "$1" <<<"$h"; }
if [ "$MTP_DRAFT$Q4_MTP_DRAFT" != 00 ] && ! has_flag draft-mtp; then
  if [ "$UPSTREAM" = 1 ]; then
    warn "this llama.cpp build has no MTP support; updating and rebuilding"
    git -C "$LLAMA_DIR" pull -q
    build_llama
  fi
  has_flag draft-mtp || { warn "no MTP support in this llama.cpp; continuing without it"; MTP_DRAFT=0; Q4_MTP_DRAFT=0; }
fi
ok "llama-server built at $LLAMA_DIR/build/bin/llama-server"

# ---------------------------------------------------------------- Step 4: model
step "Step 4: download the models ($MODELS)"
pipx ensurepath >/dev/null 2>&1 || true
export PATH="$HOME/.local/bin:$PATH"
command -v hf >/dev/null || pipx install -q 'huggingface_hub[cli]' >/dev/null
mkdir -p "$MODEL_DIR" "$Q4_DIR"
# Every Qwen4 quant is two files: part 1 the weights, part 2 the n-gram (engram) table. llama.cpp
# is given part 1 and finds part 2 beside it, so a half-finished download must not count as done.
q4_find() { find "$Q4_DIR" -name "*-${1}[-.]*gguf" ! -name 'mmproj*' 2>/dev/null | sort | head -1; }
q4_complete() {
  local f n; f=$(q4_find "$1"); [ -n "$f" ] || return 1
  case "$f" in *-00001-of-*.gguf) ;; *-of-*.gguf) return 1 ;; *) return 0 ;; esac
  n=${f##*-of-}; n=$((10#${n%.gguf}))
  [ "$(find "$(dirname "$f")" -maxdepth 1 -name "$(basename "${f%-00001-of-*}")-*-of-*.gguf" | wc -l)" -eq "$n" ]
}
# room for what is still to be downloaded (GB, with the vision projectors)
NEED=0
if want qwen38 && [ ! -s "$MODEL_DIR/$MODEL_FILE" ]; then case "$MODEL_FILE" in *Q8_0*) NEED=$((NEED+31)) ;; *) NEED=$((NEED+25)) ;; esac; fi
if want qwen4 && ! q4_complete "$Q4_QUANT"; then case "$Q4_QUANT" in *Q6_K*) NEED=$((NEED+54)) ;; *Q8_*) NEED=$((NEED+64)) ;; *) NEED=$((NEED+38)) ;; esac; fi
FREE=$(df -BG --output=avail "$MODEL_DIR" | tail -1 | tr -dc 0-9)
[ "$NEED" -eq 0 ] || [ "$FREE" -ge $((NEED+5)) ] || die "The models need about $NEED GB and $MODEL_DIR has $FREE GB free. Free some space, or install one model with --models."
[ "$NEED" -eq 0 ] || ok "about $NEED GB to download, $FREE GB free"
if want qwen38; then
  [ -s "$MODEL_DIR/$MODEL_FILE" ] || hf download "$MODEL_REPO" --include "$MODEL_FILE" --local-dir "$MODEL_DIR"
  [ -s "$MODEL_DIR/$MMPROJ_FILE" ] || hf download "$MMPROJ_REPO" "$MMPROJ_FILE" --local-dir "$MODEL_DIR"
  [ -s "$MODEL_DIR/$MODEL_FILE" ] || die "$MODEL_FILE was not downloaded. Check the name in $MODEL_REPO on Hugging Face (--model-file)."
  ok "Qwen 3.8: $(du -h "$MODEL_DIR/$MODEL_FILE" | cut -f1)  $MODEL_FILE"
  ok "Qwen 3.8: $(du -h "$MODEL_DIR/$MMPROJ_FILE" | cut -f1)  $MMPROJ_FILE"
fi
Q4_FILE=""
if want qwen4; then
  q4_complete "$Q4_QUANT" || hf download "$Q4_REPO" --include "*-${Q4_QUANT}[-.]*" --local-dir "$Q4_DIR" || true
  if ! q4_complete "$Q4_QUANT" && [ -z "$(q4_find "$Q4_QUANT")" ] && [ "$Q4_QUANT" != UD-Q4_K_XL ]; then
    warn "$Q4_QUANT not found in $Q4_REPO; falling back to UD-Q4_K_XL"
    Q4_QUANT=UD-Q4_K_XL
    q4_complete "$Q4_QUANT" || hf download "$Q4_REPO" --include "*-${Q4_QUANT}[-.]*" --local-dir "$Q4_DIR" || true
  fi
  Q4_FILE=$(q4_find "$Q4_QUANT")
  [ -n "$Q4_FILE" ] || die "No $Q4_QUANT file came down from $Q4_REPO. Check the repo and quant names on Hugging Face (--qwen4-repo, --qwen4-quant)."
  q4_complete "$Q4_QUANT" || die "The $Q4_QUANT download is incomplete (Qwen4 needs every part). Run this script again to carry on."
  [ -s "$Q4_DIR/$Q4_MMPROJ" ] || hf download "$Q4_REPO" "$Q4_MMPROJ" --local-dir "$Q4_DIR" \
    || warn "no $Q4_MMPROJ in $Q4_REPO: Qwen4 will run without image input"
  ok "Qwen4: $(du -ch "$(dirname "$Q4_FILE")"/*"-${Q4_QUANT}"[-.]*gguf | tail -1 | cut -f1)  ${Q4_FILE#"$MODEL_DIR"/}"
fi

# ---------------------------------------------------------------- Step 5: llama-server service
# Each model's full command lives in /etc/llm-models/<name>.service. The live
# llama-server.service is a copy of one of them; llm-switch swaps it.
step "Step 5: llama-server service on 127.0.0.1:${LLAMA_PORT}"
if ! sudo test -s /etc/llama-server.env; then
  echo "LLAMA_API_KEY=$(openssl rand -hex 32)" | sudo tee /etc/llama-server.env >/dev/null
  ok "new API key written to /etc/llama-server.env (root-only; never share it)"
fi
sudo chmod 600 /etc/llama-server.env
sudo mkdir -p /etc/llm-models
# keep the unit files from an earlier install (they may have been tuned by hand)
if compgen -G '/etc/llm-models/*.service' >/dev/null || [ -f /etc/systemd/system/llama-server.service ]; then
  BK="/etc/llm-models/backup-$(date +%Y%m%d-%H%M%S)"
  sudo mkdir -p "$BK"
  for f in /etc/llm-models/*.service /etc/systemd/system/llama-server.service; do [ ! -f "$f" ] || sudo cp -p "$f" "$BK/"; done
  ok "earlier unit files saved in $BK"
fi
# a drop-in with its own ExecStart wins over the unit file, so every "switch" would run the same model
for f in /etc/systemd/system/llama-server.service.d/*.conf; do
  if [ -f "$f" ] && sudo grep -qE '^ExecStart=.' "$f"; then
    sudo mv "$f" "$f.disabled"
    warn "$f overrode the model command; renamed it to $(basename "$f").disabled"
  fi
done
MTP_qwen38=$MTP_DRAFT
MTP_qwen4=$Q4_MTP_DRAFT
model_args() {   # everything after "llama-server" in the service file
  local n model mm="" extra="" spec="" sampling=""
  if [ "$1" = qwen38 ]; then
    n=$MTP_qwen38; model="$MODEL_DIR/$MODEL_FILE"; mm="$MODEL_DIR/$MMPROJ_FILE"
    # the 24 GB file is bigger than 16 GB of RAM: read it straight to the cards instead of mapping it
    if has_flag --load-mode; then extra=" --load-mode none"; fi
    sampling=" --jinja"
  else
    n=$MTP_qwen4; model="$Q4_FILE"
    if [ -s "$Q4_DIR/$Q4_MMPROJ" ]; then mm="$Q4_DIR/$Q4_MMPROJ"; fi
    # the 11.5 GB n-gram (engram) table stays off the cards; its rows are read from the SSD as needed
    extra=" -ot per_layer_token_embd=CPU"
    if has_flag --lazy-mode; then extra="$extra --load-mode mmap --lazy-mode on"; fi
    sampling=" --jinja --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0"
  fi
  if has_flag --cache-ram; then sampling="$sampling --cache-ram $CACHE_RAM"; fi
  if [ "$n" != 0 ]; then
    spec=" --spec-type draft-mtp --spec-draft-n-max $n"
    if has_flag --spec-draft-p-min; then spec="$spec --spec-draft-p-min $MTP_P_MIN"; fi
    # the draft head on the cards too, with its own small batch and a q4_0 cache (fork only)
    if [ "$UPSTREAM" != 1 ]; then spec="$spec -ngld 99 -ubd 64 -ctkd $KV_TYPE -ctvd $KV_TYPE"; fi
  fi
  printf '%s' "-m $model \\
  ${mm:+--mmproj $mm }-ngl 99 -sm $SPLIT_MODE$extra \\
  -fa 1 -ctk $KV_TYPE -ctv $KV_TYPE -c $CTX -b 32768 -ub 2048 -np 1 --metrics$sampling \\
  --host 127.0.0.1 --port $LLAMA_PORT --api-key \${LLAMA_API_KEY}$spec"
}
model_title() { if [ "$1" = qwen38 ]; then echo "${MODEL_FILE%.gguf}"; else echo "Qwen4-35B-A3B ${Q4_QUANT}"; fi; }
write_model_unit() {
  sudo tee "/etc/llm-models/$1.service" >/dev/null <<UNIT
[Unit]
Description=llama.cpp server ($(model_title "$1"))
After=network-online.target p100-power.service

[Service]
User=${USER}
EnvironmentFile=/etc/llama-server.env
ExecStart=${LLAMA_DIR}/build/bin/llama-server \\
  $(model_args "$1")
Restart=on-failure
RestartSec=10

[Install]
WantedBy=multi-user.target
UNIT
}
start_model() {
  write_model_unit "$1"
  sudo cp "/etc/llm-models/$1.service" /etc/systemd/system/llama-server.service
  echo "$1" | sudo tee /etc/llm-models/active >/dev/null
  sudo systemctl daemon-reload
  sudo systemctl enable llama-server >/dev/null 2>&1
  sudo systemctl restart llama-server
  printf '    waiting for %s to load (about 2 minutes) ' "$1"
  for _ in $(seq 1 60); do
    code=$(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $KEY" "http://127.0.0.1:${LLAMA_PORT}/v1/models" || true)
    [ "$code" = 200 ] && break
    printf '.'; sleep 5
  done
  echo
  [ "${code:-}" = 200 ]
}
bring_up() {   # start one model, falling back step by step until it answers
  local m=$1 mv="MTP_$1"
  start_model "$m" && return 0
  if [ "$m" = qwen4 ] && sudo journalctl -u llama-server -n 80 --no-pager 2>/dev/null | grep -iE 'unknown (model )?architecture|unknown pre-tokenizer' >/dev/null; then
    [ "$UPSTREAM" = 1 ] || die "the llama.cpp in $LLAMA_DIR is too old for Qwen4. Move that folder aside and run this script again."
    warn "this llama.cpp is too old for Qwen4; updating and rebuilding"
    git -C "$LLAMA_DIR" pull -q
    build_llama
    start_model "$m" && return 0
  fi
  if [ "$SPLIT_MODE" != layer ]; then
    warn "$m did not start with -sm $SPLIT_MODE; trying the default layer split"
    SPLIT_MODE=layer
    start_model "$m" && return 0
  fi
  [ "${!mv}" != 0 ] || die "$m did not come up. Look at: journalctl -u llama-server -n 50"
  warn "$m did not start with MTP (the model file may lack the nextn heads); trying without it"
  printf -v "$mv" '%s' 0
  start_model "$m" || die "$m did not come up. Look at: journalctl -u llama-server -n 50"
}
KEY=$(sudo grep -oP '^LLAMA_API_KEY=\K.*' /etc/llama-server.env)
# load-test every installed model once, ending on the default so that is what keeps running
for m in qwen38 qwen4; do
  want "$m" || continue
  [ "$m" = "$DEFAULT_MODEL" ] && continue
  bring_up "$m"
  mv="MTP_$m"; ok "$m answers (-sm $SPLIT_MODE, MTP draft ${!mv})"
done
bring_up "$DEFAULT_MODEL"
mv="MTP_$DEFAULT_MODEL"; ok "$DEFAULT_MODEL answers and stays running (-sm $SPLIT_MODE, MTP draft ${!mv})"
# rewrite every unit with the settings that worked (a split fallback applies to all)
for m in qwen38 qwen4; do if want "$m"; then write_model_unit "$m"; fi; done
sudo cp "/etc/llm-models/$DEFAULT_MODEL.service" /etc/systemd/system/llama-server.service
sudo systemctl daemon-reload

# llm-switch: swap the live model
sudo tee /usr/local/sbin/llm-switch >/dev/null <<'SWITCH'
#!/usr/bin/env bash
# llm-switch [MODEL] - switch llama-server to another installed model (qwen38, qwen4).
# With no argument, lists the installed models and the active one.
set -euo pipefail
M=/etc/llm-models
if [ $# -eq 0 ]; then
  echo "installed: $(find "$M" -maxdepth 1 -name '*.service' -printf '%f\n' | sed 's/\.service$//' | sort | paste -sd' ')"
  echo "active:    $(cat "$M/active" 2>/dev/null || echo unknown)"
  exit 0
fi
[ -f "$M/$1.service" ] || { echo "no such model: $1 (run llm-switch to list them)"; exit 1; }
[ "$(id -u)" -eq 0 ] || exec sudo "$0" "$@"
over=$(grep -lE '^ExecStart=.' /etc/systemd/system/llama-server.service.d/*.conf 2>/dev/null || true)
[ -z "$over" ] || { echo "not switching: $over sets its own ExecStart, which overrides every model. Remove that line first."; exit 1; }
cp "$M/$1.service" /etc/systemd/system/llama-server.service
echo "$1" > "$M/active"
if [ -f /etc/llm-dashboard.env ]; then
  name=$(sed -n 's/^Description=llama.cpp server (\(.*\))$/\1/p' "$M/$1.service")
  sed -i "s|^MODEL_NAME=.*|MODEL_NAME=${name}|" /etc/llm-dashboard.env
fi
systemctl daemon-reload
systemctl restart llama-server
echo "switched to $1; the model takes about 2 minutes to load (journalctl -u llama-server -f)"
SWITCH
sudo chmod 755 /usr/local/sbin/llm-switch
ok "llm-switch installed: 'llm-switch' lists the models, 'llm-switch qwen4' switches"

# ---------------------------------------------------------------- Step 6: SearXNG and Open WebUI
step "Step 6: Docker, SearXNG and Open WebUI"
command -v docker >/dev/null || sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq docker.io >/dev/null
sudo systemctl enable --now docker >/dev/null 2>&1
id -nG "$USER" | grep -qw docker || { sudo usermod -aG docker "$USER"; warn "added you to the docker group (takes effect at next login)"; }

mkdir -p "$HOME/searxng"
if ! sudo docker ps -a --format '{{.Names}}' | grep -qx searxng; then
  sudo docker run -d --name searxng --restart always -p 127.0.0.1:${SEARXNG_PORT}:8080 \
    -v "$HOME/searxng:/etc/searxng" searxng/searxng >/dev/null
fi
for _ in $(seq 1 30); do [ -s "$HOME/searxng/settings.yml" ] && break; sleep 2; done
[ -s "$HOME/searxng/settings.yml" ] || die "SearXNG did not create settings.yml. Look at: sudo docker logs searxng"
sudo chown -R "$USER:$USER" "$HOME/searxng"
S="$HOME/searxng/settings.yml"
grep -q 'ultrasecretkey' "$S" && sed -i "s/ultrasecretkey/$(openssl rand -hex 32)/" "$S"
if ! grep -qE '^\s+- json\s*$' "$S"; then
  sed -i -E '/^\s+formats:/,/^\s*[a-z_]+:/ s/^(\s+)- html\s*$/\1- html\n\1- json/' "$S"
fi
sudo docker restart searxng >/dev/null
sleep 5
if curl -s "http://127.0.0.1:${SEARXNG_PORT}/search?q=test&format=json" | jq -e .results >/dev/null 2>&1; then
  ok "SearXNG answering JSON on 127.0.0.1:${SEARXNG_PORT}"
else
  warn "SearXNG is not returning JSON. Under search: in $S set  formats: [html, json]  then: sudo docker restart searxng"
fi

# Open WebUI reads these on first start: llama-server as an OpenAI connection, SearXNG for web search.
sudo tee /etc/open-webui.env >/dev/null <<EOF
OPENAI_API_BASE_URL=http://127.0.0.1:${LLAMA_PORT}/v1
OPENAI_API_KEY=${KEY}
ENABLE_OLLAMA_API=False
ENABLE_WEB_SEARCH=True
ENABLE_RAG_WEB_SEARCH=True
WEB_SEARCH_ENGINE=searxng
RAG_WEB_SEARCH_ENGINE=searxng
SEARXNG_QUERY_URL=http://127.0.0.1:${SEARXNG_PORT}/search?q=<query>
PORT=${WEBUI_PORT}
EOF
sudo chmod 600 /etc/open-webui.env
if ! sudo docker ps -a --format '{{.Names}}' | grep -qx open-webui; then
  sudo docker run -d --name open-webui --network host --restart always --env-file /etc/open-webui.env \
    -v open-webui:/app/backend/data ghcr.io/open-webui/open-webui:main >/dev/null
fi
ok "Open WebUI on port ${WEBUI_PORT}"

# ---------------------------------------------------------------- Step 7 (optional): llm-dashboard
if [ "$WITH_DASHBOARD" = 1 ]; then
  step "Step 7: llm-dashboard on port 8080"
  D="$HOME/llm-dashboard"
  if [ -d "$D/.git" ]; then git -C "$D" pull -q --ff-only || warn "could not update $D (edited files?); using it as it is"
  elif [ -f "$D/app.py" ]; then warn "$D was not installed with git; leaving its files as they are"
  else git clone -q "$DASH_REPO" "$D"; fi
  [ -x "$D/.venv/bin/uvicorn" ] || { python3 -m venv "$D/.venv"; "$D/.venv/bin/pip" install -q fastapi uvicorn httpx psutil pypdf python-multipart; }
  if ! sudo test -s /etc/llm-dashboard.env; then
    UNITS="llama-server,llm-dashboard,p100-power"; [ "$WITH_FANS" = 1 ] && UNITS="$UNITS,fanctl"
    sudo tee /etc/llm-dashboard.env >/dev/null <<EOF
LLAMA_API_KEY=${KEY}
LLAMA_URL=http://127.0.0.1:${LLAMA_PORT}
SEARXNG_URL=http://127.0.0.1:${SEARXNG_PORT}
MODEL_NAME=$(model_title "$DEFAULT_MODEL")
SERVICE_UNITS=${UNITS}
# optional energy plug (also: ${D}/.venv/bin/pip install python-kasa) and price per kWh:
# PLUG_IP=<plug-ip>
# TAPO_EMAIL=<your-tapo-login>
# TAPO_PASSWORD=<your-tapo-password>
# ENERGY_RATE=0.12
EOF
  fi
  sudo chmod 600 /etc/llm-dashboard.env
  sudo tee /etc/systemd/system/llm-dashboard.service >/dev/null <<EOF
[Unit]
Description=LLM dashboard
After=llama-server.service

[Service]
User=${USER}
WorkingDirectory=${D}
EnvironmentFile=/etc/llm-dashboard.env
ExecStart=${D}/.venv/bin/uvicorn app:app --host 0.0.0.0 --port 8080
Restart=on-failure

[Install]
WantedBy=multi-user.target
EOF
  echo "${USER} ALL=(root) NOPASSWD: /usr/bin/systemctl poweroff, /usr/bin/systemctl reboot, /usr/local/bin/llm-fans, /usr/local/bin/fanctl, /usr/local/sbin/llm-switch" \
    | sudo tee /etc/sudoers.d/llm-dashboard >/dev/null
  sudo chmod 440 /etc/sudoers.d/llm-dashboard
  sudo visudo -cq || { sudo rm -f /etc/sudoers.d/llm-dashboard; die "sudoers rule failed validation and was removed."; }
  sudo systemctl daemon-reload
  sudo systemctl enable llm-dashboard >/dev/null 2>&1
  sudo systemctl restart llm-dashboard
  ok "llm-dashboard running (access key = your LLAMA_API_KEY)"
fi

# ---------------------------------------------------------------- Step 8 (optional): ARCTIC fan control
if [ "$WITH_FANS" = 1 ]; then
  step "Step 8: ARCTIC fan controller driver and fanctl"
  F="$HOME/arctic-fan-control"
  if [ -d "$F/.git" ]; then git -C "$F" pull -q; else git clone -q "$FANS_REPO" "$F"; fi
  if ! modinfo arctic_fan_controller >/dev/null 2>&1; then
    sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq dkms "linux-headers-$(uname -r)" >/dev/null
    sudo rm -rf /usr/src/arctic-fan-controller-1.0
    sudo cp -r "$F/arctic-driver" /usr/src/arctic-fan-controller-1.0
    sudo dkms add -m arctic-fan-controller -v 1.0 >/dev/null 2>&1 || true
    sudo dkms install -m arctic-fan-controller -v 1.0 >/dev/null
  fi
  sudo modprobe arctic_fan_controller
  echo arctic_fan_controller | sudo tee /etc/modules-load.d/arctic.conf >/dev/null
  sudo install -m 755 "$F/fanctl" "$F/llm-fans" /usr/local/bin/
  sudo cp "$F/fanctl.service" /etc/systemd/system/
  sudo systemctl daemon-reload
  sudo systemctl enable fanctl >/dev/null 2>&1
  sudo systemctl restart fanctl
  fanctl detect || warn "controller not found: check its USB cable"
  ok "fanctl running. Name channels with: sudo fanctl name 1 \"GPU intake\"  (name unused ones Unused)"
fi

# ---------------------------------------------------------------- check it works
step "Checking everything"
UNITS=(p100-power llama-server docker)
[ "$WITH_DASHBOARD" = 1 ] && UNITS+=(llm-dashboard)
[ "$WITH_FANS" = 1 ] && UNITS+=(fanctl)
for u in "${UNITS[@]}"; do
  s=$(systemctl is-active "$u" || true)
  if [ "$s" = active ]; then ok "$u active"; else warn "$u is $s (journalctl -u $u -n 50)"; fi
done
nvidia-smi --query-gpu=index,name,temperature.gpu,power.limit --format=csv,noheader | sed 's/^/    gpu  /'
reply=$(curl -s "http://127.0.0.1:${LLAMA_PORT}/v1/chat/completions" -H "Authorization: Bearer $KEY" \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say hello in five words."}],"max_tokens":40}' \
  | jq -r '.choices[0].message.content // empty' 2>/dev/null || true)
if [ -n "$reply" ]; then ok "test chat: $reply"; else warn "test chat returned nothing (journalctl -u llama-server -n 50)"; fi

IP=$(hostname -I | awk '{print $1}')
cat <<EOF

Done.
  Open WebUI:   http://${IP}:${WEBUI_PORT}   (create the admin account on first visit)
EOF
[ "$WITH_DASHBOARD" = 1 ] && echo "  Dashboard:    http://${IP}:8080"
cat <<EOF
  API key:      sudo cat /etc/llama-server.env   (keep it private)
  Models:       llm-switch   (list)   llm-switch qwen4 / llm-switch qwen38   (switch)
  Speed test:   bash mtp-bench.sh   (in the p100-llm-server repo)

If Open WebUI has no model listed: Admin Panel > Settings > Connections, add
http://127.0.0.1:${LLAMA_PORT}/v1 with the API key. Log out and back in once so
'docker' works without sudo.
EOF
