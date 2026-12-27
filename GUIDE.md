# Dual Tesla P100 Local LLM Server: Setup Guide

A step-by-step guide to running Qwen 3.8 27B and Qwen4 35B-A3B on two Tesla P100 16 GB cards with llama.cpp, Open WebUI and local web search, on Ubuntu 24.04.

## What you end up with

One Ubuntu box with two local models, each with a 131,072-token context, image input, web search and a ChatGPT-style web UI on your LAN. The reference build generates about 38 tokens/s on prose with Qwen 3.8, and about 46 on prose and 58 on code with Qwen4. `p100-llm-setup.sh` does all of this for you; this guide explains each step.

| Service | Port | What it does |
| --- | --- | --- |
| `llama-server` (llama.cpp) | 8090 (localhost only) | Runs the model; OpenAI-compatible API protected by an API key |
| Open WebUI | 3000 | Chat UI for everyone on the LAN |
| SearXNG | 8888 (localhost only) | Private meta search engine used for web answers |
| Custom dashboard (optional) | 8080 | Chat plus live GPU, system, power and fan stats, with ARCTIC fan control |
| `p100-power` | none | Sets the GPU power limit and persistence mode at boot |

Replace `<server-ip>` in the commands below with your machine's LAN address, and run everything as a normal user with sudo.

## Get the files

The optional dashboard (Step 7) and fan control (Step 8) each live in their own GitHub repository. Clone only the ones you need:

| Repository | What it holds | Clone to | Step |
| --- | --- | --- | --- |
| [llm-dashboard](https://github.com/cfscewed/llm-dashboard) | the dashboard and a sudoers example | `~/llm-dashboard` | 7 |
| [arctic-fan-control](https://github.com/cfscewed/arctic-fan-control) | ARCTIC driver with DKMS config, `fanctl`, `fanctl.service`, `llm-fans` | `~/arctic-fan-control` | 8 |

```bash
sudo apt install -y git
git clone https://github.com/cfscewed/llm-dashboard ~/llm-dashboard
git clone https://github.com/cfscewed/arctic-fan-control ~/arctic-fan-control
```

Steps 1 to 6 need neither repository.

## Hardware

The key requirement is two PCIe slots that can each run at x8 or better; the CPU barely matters because the GPUs do the generating.

### Reference build

| Part | Used here | Notes |
| --- | --- | --- |
| GPUs | 2x NVIDIA Tesla P100 16 GB (PCIe) | 32 GB VRAM total; passive datacenter cards |
| Motherboard | ASUS ROG Strix Z390-E Gaming | Two x16 slots that split to x8/x8. Avoid boards whose second slot runs at x4 |
| CPU | LGA1151 8th/9th gen, 4 threads | Any supported chip works |
| RAM | 16 GB plus 4 GB swap | The model sits in VRAM, so RAM has little effect on speed |
| Disk | 250 GB SSD | Both models take about 62 GB |
| PSU | 650 W 80+ Gold | Enough for two cards at 175 W plus the system |
| Power adapters | 2x PCIe 8-pin to EPS 8-pin | The P100 takes a CPU-style 8-pin EPS plug, not a PCIe 8-pin |
| Cooling | Case fans driven by a PWM fan hub | The cards have no fans of their own (see Step 8) |

The two cards talk over PCIe Gen3 x8 through the CPU; that is fine for this setup. A third, slower card (for example a GTX 1050) would drag every token down to its memory speed, so don't mix one in.

### BIOS settings

- **Above 4G Decoding: Enabled.** Each P100 needs a 16 GB memory window (BAR1); without this the cards do not show up properly.
- Re-Size BAR: leave as is. Pascal cards don't use it.
- After boot, `sudo lspci -vv | grep -i 'region 1'` should show `[size=16G]` for each card.

### Power

- Idle draw of the whole machine is about 95 to 112 W, of which about 70 W is the two GPUs.
- At 175 W per card the 650 W supply has headroom; the cards accept limits from 125 W up.

## Step 1: Ubuntu, NVIDIA driver and CUDA

Install Ubuntu 24.04 (the reference build runs the HWE kernel), then the NVIDIA 580 server driver and the CUDA 12.9 toolkit, and pin them so an update can't break the build.

```bash
sudo apt update && sudo apt full-upgrade -y
sudo apt install -y build-essential cmake git curl python3-pip python3-venv

# NVIDIA driver (reference build: 580.178.04)
sudo apt install -y nvidia-driver-580-server
sudo reboot
```

After the reboot, `nvidia-smi` should list both Tesla P100 cards. Then add NVIDIA's CUDA repository and the 12.9 toolkit:

```bash
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt update
sudo apt install -y cuda-toolkit-12-9
echo 'export PATH=/usr/local/cuda-12.9/bin:$PATH' >> ~/.bashrc && source ~/.bashrc
nvcc --version     # should report release 12.9

# stop apt from swapping the driver or CUDA underneath you
sudo apt-mark hold $(dpkg -l | awk '/^ii/ && /nvidia|cuda/ {print $2}')
```

The CUDA version printed by `nvidia-smi` follows the driver, not the toolkit; that's normal.

## Step 2: GPU power limit and persistence

A small boot-time service turns on persistence mode (so the cards don't drop to idle clocks between requests) and caps each card at 175 W.

```bash
sudo tee /etc/systemd/system/p100-power.service >/dev/null <<'EOF'
[Unit]
Description=P100 persistence mode and power limit
After=multi-user.target

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=/usr/bin/nvidia-smi -pm 1
ExecStart=/usr/bin/nvidia-smi -pl 175

[Install]
WantedBy=multi-user.target
EOF
sudo systemctl daemon-reload
sudo systemctl enable --now p100-power
nvidia-smi --query-gpu=index,persistence_mode,power.limit --format=csv
```

You should see both cards with persistence `Enabled` and a 175 W limit. Generation speed is limited by memory bandwidth, not power, so a lower cap mostly slows long prompts.

## Step 3: Build llama.cpp for the P100

The script builds a [llama.cpp fork tuned for two P100s](https://github.com/Kmic-68/llama.cpp) (branch `p100-optimizations`), pinned to the commit the reference build runs. It knows Qwen4, and its tensor split works with a 4-bit KV cache, which plain llama.cpp doesn't support. Use `-j 4`: a bare `-j` starts too many compilers and runs out of memory.

```bash
cd ~
git clone --filter=blob:none https://github.com/Kmic-68/llama.cpp llama.cpp-p100
cd llama.cpp-p100
git checkout 4990369e6e52b362b6e4011d7d9c856bb8d04e20
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=60 \
  -DGGML_CUDA_NCCL=OFF -DGGML_CUDA_FA_QUANTS=all -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j 4
ls build/bin/llama-server && echo built
```

Build for `60` only: the fork's P100 kernels switch themselves off if a second architecture is added.

**Prefer plain llama.cpp?** Run the script with `--upstream`, or clone `https://github.com/ggml-org/llama.cpp` and leave out the `NCCL` and `FA_QUANTS` options. Then use `-sm layer` in Step 5 and drop `-ngld 99 -ubd 64 -ctkd q4_0 -ctvd q4_0`.

**If linking fails** with undefined `ggml_vec_dot_*` symbols, an interrupted build left empty object files behind. Delete them and build again:

```bash
find build -name '*.o' -size 0 -delete
cmake --build build --config Release -j 4
```

## Step 4: Download the models

**Qwen 3.8 27B.** You need two files in `~/models`: the Q6_K quant of Qwen 3.8 27B (23.9 GB) and its vision projector (under 1 GB), which lets the model read images.

| File | Hugging Face source |
| --- | --- |
| `Qwen3.8-27B-Q6_K.gguf` | `bartowski/Qwen3.8-27B-GGUF` |
| `mmproj-Qwen3.8-27B-f16.gguf` | `bowmanslayer/Qwen3.8-27B-GGUF` |

```bash
sudo apt install -y pipx && pipx ensurepath && source ~/.bashrc
pipx install 'huggingface_hub[cli]'
mkdir -p ~/models

hf download bartowski/Qwen3.8-27B-GGUF Qwen3.8-27B-Q6_K.gguf --local-dir ~/models
hf download bowmanslayer/Qwen3.8-27B-GGUF mmproj-Qwen3.8-27B-f16.gguf --local-dir ~/models
ls -lh ~/models
```

Q6_K fits both cards with room for the full context once the KV cache is quantised (Step 5). A larger quant will not fit in 32 GB with a long context.

**Qwen4 35B-A3B.** Unsloth's `UD-Q4_K_XL` quant is two files, and both are needed: part 1 holds the weights (24.7 GB) and part 2 the n-gram lookup table (11.5 GB). With the vision projector it is about 37 GB.

```bash
mkdir -p ~/models/Qwen4-35B-A3B
hf download unsloth/Qwen4-35B-A3B-GGUF --include '*-UD-Q4_K_XL-*' --local-dir ~/models/Qwen4-35B-A3B
hf download unsloth/Qwen4-35B-A3B-GGUF mmproj-F16.gguf --local-dir ~/models/Qwen4-35B-A3B
ls -lh ~/models/Qwen4-35B-A3B/UD-Q4_K_XL/     # two .gguf files
```

## Step 5: Run llama-server as a service

llama-server listens only on localhost with an API key, and systemd starts it at boot. Make the key on the server and keep it there; never paste it into Discord.

```bash
# 1. API key, readable by root only
echo "LLAMA_API_KEY=$(openssl rand -hex 32)" | sudo tee /etc/llama-server.env >/dev/null
sudo chmod 600 /etc/llama-server.env

# 2. service (runs as you; paths use your home folder)
sudo tee /etc/systemd/system/llama-server.service >/dev/null <<EOF
[Unit]
Description=llama.cpp server (Qwen3.8-27B)
After=network-online.target p100-power.service

[Service]
User=$USER
EnvironmentFile=/etc/llama-server.env
ExecStart=$HOME/llama.cpp-p100/build/bin/llama-server \\
  -m $HOME/models/Qwen3.8-27B-Q6_K.gguf \\
  --mmproj $HOME/models/mmproj-Qwen3.8-27B-f16.gguf \\
  -ngl 99 -sm tensor --load-mode none -fa 1 -ctk q4_0 -ctv q4_0 \\
  -c 131072 -b 32768 -ub 2048 -np 1 --metrics --jinja --cache-ram 2048 \\
  --host 127.0.0.1 --port 8090 --api-key \${LLAMA_API_KEY} \\
  --spec-type draft-mtp --spec-draft-n-max 4 --spec-draft-p-min 0.2 \\
  -ngld 99 -ubd 64 -ctkd q4_0 -ctvd q4_0
Restart=on-failure
RestartSec=10

[Install]
WantedBy=multi-user.target
EOF
sudo systemctl daemon-reload
sudo systemctl enable --now llama-server
journalctl -u llama-server -f     # wait for the model to finish loading, then Ctrl+C
```

| Flag | Why |
| --- | --- |
| `-ngl 99` | Put every layer on the GPUs |
| `-sm tensor` | Split every layer across both cards, so they work at the same time instead of taking turns. Needs the P100 fork with this KV cache |
| `--load-mode none` | Read the model straight to the cards; the file is bigger than 16 GB of system RAM |
| `-fa 1` | Flash attention, needed for the quantised KV cache |
| `-ctk q4_0 -ctv q4_0` | 4-bit KV cache, so the full 131,072-token context fits |
| `-c 131072 -b 32768 -ub 2048` | Context size and prompt batch sizes |
| `-np 1` | One request at a time, so the whole context goes to it |
| `--metrics` | Lets the dashboard count tokens and speed per model |
| `--cache-ram 2048` | Caps the prompt cache at 2 GB of system RAM |
| `--mmproj` | Vision projector, so the model can read images |
| `--spec-type draft-mtp --spec-draft-n-max 4 --spec-draft-p-min 0.2` | MTP: the model's built-in heads draft up to 4 tokens ahead and stop when unsure (see below) |
| `-ngld 99 -ubd 64 -ctkd q4_0 -ctvd q4_0` | The MTP draft on the cards, with its own small batch and 4-bit cache |

The model takes about 1 min 45 s to load. Until then the API answers 503 "Loading model". If the service won't start, check that your llama.cpp build knows MTP (next section); to run without it, delete the last two lines (`--spec-type …` and `-ngld …`) and the backslash before them.

## Step 5b: Add Qwen4 and switch between models

Qwen4 35B-A3B is a mixture-of-experts model: 35B weights, but only about 3B are used per token, so it generates faster than the dense Qwen 3.8 27B. Both run on port 8090, one at a time.

**One unit file per model.** Keep each model's full command in `/etc/llm-models`, and copy the one you want over `llama-server.service`:

```bash
sudo mkdir -p /etc/llm-models
sudo cp /etc/systemd/system/llama-server.service /etc/llm-models/qwen38.service

sudo tee /etc/llm-models/qwen4.service >/dev/null <<EOF
[Unit]
Description=llama.cpp server (Qwen4-35B-A3B UD-Q4_K_XL)
After=network-online.target p100-power.service

[Service]
User=$USER
EnvironmentFile=/etc/llama-server.env
ExecStart=$HOME/llama.cpp-p100/build/bin/llama-server \\
  -m $HOME/models/Qwen4-35B-A3B/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \\
  --mmproj $HOME/models/Qwen4-35B-A3B/mmproj-F16.gguf \\
  -ngl 99 -sm tensor -ot per_layer_token_embd=CPU --load-mode mmap --lazy-mode on \\
  -fa 1 -ctk q4_0 -ctv q4_0 -c 131072 -b 32768 -ub 2048 -np 1 --metrics \\
  --jinja --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --cache-ram 2048 \\
  --host 127.0.0.1 --port 8090 --api-key \${LLAMA_API_KEY} \\
  --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-p-min 0.2 \\
  -ngld 99 -ubd 64 -ctkd q4_0 -ctvd q4_0
Restart=on-failure
RestartSec=10

[Install]
WantedBy=multi-user.target
EOF
```

| Flag | Why |
| --- | --- |
| `-ot per_layer_token_embd=CPU` | Keeps the 11.5 GB n-gram table off the cards |
| `--load-mode mmap --lazy-mode on` | Reads that table's rows from the SSD as they are needed, so it doesn't have to fit in RAM |
| `-b 32768 -ub 2048` | The fork reads table rows ahead during long prompts, which needs `-b` larger than `-ub`. `-ub 4096` runs out of memory |
| `--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0` | Qwen's recommended sampling for thinking mode |
| `--spec-draft-n-max 2` | The fastest MTP draft count for Qwen4 on P100s; 3 and 4 are slower |

Memory use is about 13.7 GB per card.

**Switch** with `llm-switch`, which the setup script installs to `/usr/local/sbin`. By hand it is just:

```bash
echo qwen4 | sudo tee /etc/llm-models/active
sudo cp /etc/llm-models/qwen4.service /etc/systemd/system/llama-server.service
sudo systemctl daemon-reload && sudo systemctl restart llama-server
ps -o args= -C llama-server | grep -o -- '-m [^ ]*'      # which model is really running
```

If that last line keeps showing the other model, look in `/etc/systemd/system/llama-server.service.d/`: a drop-in there with its own `ExecStart` overrides whatever you copy.

Open WebUI needs no change: it talks to port 8090 whichever model is behind it. The dashboard (Step 7) reads `/etc/llm-models` and shows a model picker next to Send, which runs `sudo -n /usr/local/sbin/llm-switch <model>`.

## Faster generation with MTP

Both models were trained with **multi-token prediction (MTP)** heads, and the GGUFs keep them: they are the `nextn` tensors in the load log. Without the MTP flags llama-server loads them and ignores them; with the flags above it uses them. No extra download, and nothing changes in Open WebUI, the dashboard or anything else that calls the API.

**How it works:** every token normally takes one full pass over the active weights, and on the P100 that pass is limited by memory bandwidth. With MTP the small heads guess the next few tokens and the full model checks all the guesses in one pass, which costs about the same as generating one token. Every correct guess is a free token. A wrong guess is thrown away, so the answers are the same as without MTP.

**Check your build supports it.** MTP needs a recent llama.cpp. You want `draft-mtp` in the first command's output and a non-zero count from the second:

```bash
~/llama.cpp-p100/build/bin/llama-server --help | grep -o 'draft-mtp'
sudo journalctl -u llama-server -b | grep -ci nextn
```

The pinned fork has it. If you built plain llama.cpp and `draft-mtp` is missing, pull, rebuild and restart.

**Qwen4:** draft 2 is the fastest. The fork's author measured 70.8 t/s on code and 58.2 on chat at draft 2, against 52.5 and 42.8 at draft 4 (two P100s, 16k context). The reference build here gets 57.8 on code and 45.7 on prose with the full context reserved.

**Qwen 3.8:** draft 4 with the fork gives about 38 t/s on prose. The older numbers below are for layer split without the fork's tuning, which is what `--upstream` gives you.

**Qwen 3.8 with layer split** (tokens/s, 400-token answers):

| Prompt | MTP off | Draft 2 | **Draft 3** | Draft 4 | Accepted at 3 |
| --- | --- | --- | --- | --- | --- |
| Code | 20.0 | 35.6 | **37.2** | 35.4 | 71% |
| JSON | 20.0 | 40.8 | **44.4** | 49.0 | 88% |
| Prose | 20.0 | 34.4 | **33.8** | 30.8 | 62% |

With layer split, draft 3 is the best all-round value. Draft 4 wins on JSON but wastes too many guesses on code and prose. Prompt processing drops about 5%, and VRAM barely moves (about 14.8 and 15.1 GB used of 16 GB at the full context). MTP only pays off for one request at a time, which is another reason for `-np 1`.

**Measure it yourself** with `mtp-bench.sh` from the p100-llm-server repo:

```bash
curl -fsSL https://raw.githubusercontent.com/cfscewed/p100-llm-server/main/mtp-bench.sh -o mtp-bench.sh
bash mtp-bench.sh                 # speed and acceptance as it runs now
bash mtp-bench.sh --off           # compare with MTP off
bash mtp-bench.sh --sweep 2 3 4   # try several draft counts
```

It prints a line per prompt like `json gen 44.4 t/s  prompt 43.1 t/s  accepted 253/288 88%`. `--off` and `--sweep` put the service file back when they finish. They measure whichever model is running. To keep a different draft count, change it in that model's file and switch to it again:

```bash
sudo sed -i -E 's/--spec-draft-n-max [0-9]+/--spec-draft-n-max 3/' /etc/llm-models/qwen38.service
llm-switch qwen38
```

If a model runs out of memory at start, change `-c 131072` to `-c 65536` in its file and switch to it again.

## Step 6: Web search (SearXNG) and Open WebUI

Both run in Docker. SearXNG stays on localhost; Open WebUI uses the host network so it can reach llama-server and SearXNG on 127.0.0.1, and serves the chat UI on port 3000.

**Docker**

```bash
sudo apt install -y docker.io
sudo usermod -aG docker $USER     # log out and back in after this
```

**SearXNG**

```bash
mkdir -p ~/searxng
docker run -d --name searxng --restart always -p 127.0.0.1:8888:8080 \
  -v ~/searxng:/etc/searxng searxng/searxng
sleep 10 && sudo chown -R $USER:$USER ~/searxng    # the container creates settings.yml as root
sed -i "s/ultrasecretkey/$(openssl rand -hex 32)/" ~/searxng/settings.yml
nano ~/searxng/settings.yml       # under search:, set   formats: [html, json]
docker restart searxng
curl -s 'http://127.0.0.1:8888/search?q=test&format=json' | head -c 200; echo
```

The last command should print JSON. A 403 means the `json` format isn't enabled yet.

**Open WebUI**

```bash
docker run -d --name open-webui --network host --restart always -e PORT=3000 \
  -v open-webui:/app/backend/data ghcr.io/open-webui/open-webui:main
```

Open `http://<server-ip>:3000`, create the admin account, then in **Admin Panel → Settings**:

1. **Connections:** add an OpenAI API connection with URL `http://127.0.0.1:8090/v1` and the key from `sudo cat /etc/llama-server.env`. Turn the Ollama connection off; otherwise it logs harmless connection errors.
2. **Web Search:** enable it, engine `searxng`, query URL `http://127.0.0.1:8888/search?q=<query>`.
3. **Models:** open the Qwen model and turn on Web Search as a default feature if you want it on for every chat.

## Step 7 (optional): Custom dashboard

The reference build also runs a small dashboard on port 8080: a chat page plus a live status panel. It lives in the `llm-dashboard` repository (see Get the files): `app.py` (FastAPI), `index.html` and a few helper files. Open WebUI alone is enough if you don't want it.

| Feature | Detail |
| --- | --- |
| Chat | Server-side chat history, Markdown answers, live tokens/s while it writes, file and image attachments (PDF text extracted on the server) |
| Web search | The model decides per message whether it needs the web, then searches SearXNG and reads the top pages; sources shown under each answer |
| GPU and system | Temperature, power and VRAM per card; CPU, RAM, disk, uptime and how the last shutdown happened; model status and context in use |
| Services | `systemctl` state of the units you list in `SERVICE_UNITS` |
| Fans | ARCTIC controller channels (name, Auto or a fixed %) when `fanctl` is running (Step 8), motherboard fan speeds, Max/Auto for all fans |
| Power and cost | Optional: wall power from a TP-Link Tapo/Kasa energy plug, priced at your `ENERGY_RATE` per kWh |
| Model switch | Model picker next to Send (runs `llm-switch`), plus tokens and speed per model |
| Controls | Restart and shutdown buttons |

With the repository cloned into `~/llm-dashboard`, set it up:

```bash
cd ~/llm-dashboard
python3 -m venv .venv
.venv/bin/pip install fastapi uvicorn httpx psutil pypdf python-multipart
# only for an energy plug:  .venv/bin/pip install python-kasa

KEY=$(sudo grep -oP '^LLAMA_API_KEY=\K.*' /etc/llama-server.env)
sudo tee /etc/llm-dashboard.env >/dev/null <<EOF
LLAMA_API_KEY=$KEY
LLAMA_URL=http://127.0.0.1:8090
MODEL_NAME=Qwen3.8-27B Q6_K
SERVICE_UNITS=llama-server,llm-dashboard,p100-power,fanctl
# optional energy plug and price per kWh:
# PLUG_IP=<plug-ip>
# TAPO_EMAIL=<your-tapo-login>
# TAPO_PASSWORD=<your-tapo-password>
# ENERGY_RATE=0.12
EOF
sudo chmod 600 /etc/llm-dashboard.env

sudo tee /etc/systemd/system/llm-dashboard.service >/dev/null <<EOF
[Unit]
Description=LLM dashboard
After=llama-server.service

[Service]
User=$USER
WorkingDirectory=$HOME/llm-dashboard
EnvironmentFile=/etc/llm-dashboard.env
ExecStart=$HOME/llm-dashboard/.venv/bin/uvicorn app:app --host 0.0.0.0 --port 8080
Restart=on-failure

[Install]
WantedBy=multi-user.target
EOF
sudo systemctl daemon-reload && sudo systemctl enable --now llm-dashboard
```

Open `http://<server-ip>:8080`; the page asks once for an access key, which is your `LLAMA_API_KEY` (set `DASH_KEY` in the env file to use a different one).

The restart, shutdown, fan and model buttons run commands with `sudo`, so they need a rule that allows exactly those commands without a password:

```bash
echo "$USER ALL=(root) NOPASSWD: /usr/bin/systemctl poweroff, /usr/bin/systemctl reboot, /usr/local/bin/llm-fans, /usr/local/bin/fanctl, /usr/local/sbin/llm-switch" \
  | sudo tee /etc/sudoers.d/llm-dashboard
sudo chmod 440 /etc/sudoers.d/llm-dashboard && sudo visudo -c
```

## Step 8 (optional): Fan control with an ARCTIC controller

P100s have no fans and are built for server airflow, so a desktop case needs fans pushing air straight through the cards' heatsinks. The reference build drives them from an ARCTIC 10-port PWM fan controller (USB ID `3904:f001`), which speeds the fans up as the hottest GPU warms. The files are in the `arctic-fan-control` repository (see Get the files).

| File | What it is |
| --- | --- |
| `arctic-driver/` (`arctic_fan_controller.c`, `Makefile`, `dkms.conf`) | Linux driver: exposes each channel's RPM and PWM under `/sys/class/hwmon` |
| `fanctl` | Control script and daemon: GPU temperature curve, channel names, manual speeds |
| `fanctl.service` | Runs `fanctl daemon` at boot |
| `llm-fans` | Sets the motherboard fans to Max or Auto (skips the ARCTIC controller) |

No ARCTIC controller? Run case fans at a fixed high speed and skip to the temperature check at the end.

**1. Install the driver with DKMS** (rebuilt automatically on every kernel update). If `modinfo arctic_fan_controller` already finds a driver, skip this.

```bash
sudo apt install -y dkms linux-headers-$(uname -r)
sudo cp -r ~/arctic-fan-control/arctic-driver /usr/src/arctic-fan-controller-1.0
sudo dkms add -m arctic-fan-controller -v 1.0
sudo dkms install -m arctic-fan-controller -v 1.0
sudo modprobe arctic_fan_controller
echo arctic_fan_controller | sudo tee /etc/modules-load.d/arctic.conf
```

**2. Install `fanctl`, `llm-fans` and the service.**

```bash
sudo install -m 755 ~/arctic-fan-control/fanctl ~/arctic-fan-control/llm-fans /usr/local/bin/
sudo cp ~/arctic-fan-control/fanctl.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now fanctl
fanctl detect                     # lists the 10 channels and their RPM
```

**3. Name your channels** so the dashboard shows them; channels named `Unused` are hidden.

```bash
sudo fanctl name 1 "GPU intake"
sudo fanctl name 2 "GPU exhaust"
sudo fanctl name 3 Unused
sudo fanctl set 2 80             # hold channel 2 at 80 %;  sudo fanctl set 2 auto  to undo
```

**How auto works:** every 2 s `fanctl` reads the hottest GPU and sets every Auto channel from 25 % at 45 °C or below up to 100 % at 75 °C, ramping up fast and down slowly. With no GPU reading it runs the fans at 100 %. Change the curve in `/etc/fanctl.json`; the daemon reloads it on its own:

```json
{"min_pct": 25, "max_pct": 100, "temp_low": 45, "temp_high": 75}
```

**Check the temperatures** during a long answer; keeping the cards under about 80 °C is a good target:

```bash
watch -n 2 nvidia-smi --query-gpu=index,temperature.gpu,power.draw,utilization.gpu --format=csv
```

## Check it works

Run these after setup and after every reboot or update.

```bash
systemctl is-active p100-power llama-server docker
nvidia-smi --query-gpu=index,name,power.limit,pcie.link.gen.current,pcie.link.width.current --format=csv
KEY=$(sudo grep -oP '^LLAMA_API_KEY=\K.*' /etc/llama-server.env)
curl -s http://127.0.0.1:8090/v1/models -H "Authorization: Bearer $KEY" | head -c 300; echo
curl -s http://127.0.0.1:8090/v1/chat/completions -H "Authorization: Bearer $KEY" \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say hello in five words."}],"max_tokens":40}' | head -c 400; echo
docker ps --format '{{.Names}}  {{.Status}}'
```

| Check | Healthy result |
| --- | --- |
| Services | three lines of `active` (four with the dashboard) |
| GPUs | two Tesla P100 rows at 175 W; PCIe gen 3 under load (idle cards drop lower), width 8 or 16 |
| Models | JSON listing the running model file (a 503 means it is still loading); `llm-switch` shows which is active |
| Chat | JSON with a short reply in `choices` |
| Containers | `searxng` and `open-webui` both `Up` |

Then open `http://<server-ip>:3000`, ask a question that needs the web (for example today's weather), and check that sources appear under the answer.

## Tips and known issues

| Symptom | Cause and fix |
| --- | --- |
| A card is missing or `nvidia-smi` errors at boot | Above 4G Decoding is off in the BIOS; turn it on |
| Card won't power on | It was given a PCIe 8-pin plug; the P100 needs EPS 8-pin through an adapter |
| Build killed partway | `-j` without a number; use `-j 4` |
| Undefined `ggml_vec_dot_*` at link time | Empty object files from an interrupted build; delete them (Step 3) and rebuild |
| API returns 503 | The model is still loading; wait about 2 minutes after a restart |
| Service fails with an unknown `--spec-type` option | llama.cpp is too old for MTP; use the commit in Step 3 |
| `mtp-bench.sh` shows `accepted 0/0` | The MTP flags aren't in the service file, or the model has no `nextn` heads |
| `-sm tensor` fails with `simultaneous use of SPLIT_MODE_TENSOR and KV cache quantization` | That is plain llama.cpp: tensor split with a `q4_0` cache needs the P100 fork. Use `-sm layer` |
| Qwen4 fails with `unknown model architecture` or `unknown pre-tokenizer` | llama.cpp is too old for Qwen4; use the commit in Step 3 |
| Switching models always runs the same one | A drop-in in `/etc/systemd/system/llama-server.service.d/` sets its own `ExecStart`; remove it (Step 5b) |
| Open WebUI log full of Ollama errors | Its default Ollama connection; turn it off in Connections |
| SearXNG returns 403 | `json` missing from `search.formats` in `settings.yml` |
| Dashboard chat returns 404 | `LLAMA_URL` not set in `/etc/llm-dashboard.env` |
| Driver or CUDA changed after an update | Packages weren't held; re-run the `apt-mark hold` line from Step 1 |

**Speed:** MTP and tensor split are the biggest gains. With layer split the two cards take turns; with tensor split both work on every layer. The fork can also copy directly between the cards: add `Environment=GGML_CUDA_P2P=1` under `[Service]` in a model's file if `nvidia-smi topo -p2p r` shows `OK`. The numbers above are without it, and on some boards (AMD with IOMMU on, or cards behind a PCIe switch) it hangs or garbles the output, so check the answers. Calling llama-server directly is also faster than going through Open WebUI.

**Security:** keep llama-server and SearXNG on `127.0.0.1`, keep the API key in the root-only env files, and don't port-forward these services to the internet.
