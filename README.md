# p100-llm-server

Run two local models on two used **NVIDIA Tesla P100 16 GB** cards: **Qwen 3.8 27B** (dense) and **Qwen4 35B-A3B** (mixture of experts), each with a 131,072-token context, image input, private web search and a ChatGPT-style web UI on your LAN. One script sets it all up on Ubuntu 24.04, and one command switches between the models.

On the reference build, Qwen4 writes about **46 tokens/s on prose and 58 on code**, and Qwen 3.8 about **38 on prose**. The whole machine draws about 95 to 112 W at idle.

> Have V100s? Use [v100-llm-server](https://github.com/cfscewed/v100-llm-server) instead.

![Setup flow](P100-LLM-Setup-Flowchart.png)

## Quick start

On a fresh Ubuntu 24.04 install, as your normal user (not root):

```bash
curl -fsSL https://raw.githubusercontent.com/cfscewed/p100-llm-server/main/p100-llm-setup.sh -o p100-llm-setup.sh
bash p100-llm-setup.sh
```

The first run installs the NVIDIA driver and asks you to reboot. Run the same command again afterwards and it carries on. The two models are about 62 GB to download, and a model takes about 2 minutes to load each time it starts. The script load-tests both, then leaves Qwen 3.8 running.

When it finishes, open `http://<server-ip>:3000` and create the Open WebUI admin account.

## Two models: Qwen 3.8 and Qwen4

| | Qwen 3.8 27B | Qwen4 35B-A3B |
| --- | --- | --- |
| Type | Dense: all 27B weights used for every token | Mixture of experts: about 3B of its 35B weights active per token |
| Strength | Steadier on hard reasoning and long answers | Faster; good for chat, code and agents |
| File | Q6_K, 23.9 GB (`bartowski/Qwen3.8-27B-GGUF`) | UD-Q4_K_XL, 36.2 GB in two parts (`unsloth/Qwen4-35B-A3B-GGUF`) |
| Split across the cards | tensor | tensor |
| MTP draft | 4 | 2 |
| Speed on the reference build | 38 t/s prose | 45.7 t/s prose, 57.8 t/s code |

Only one runs at a time. Both use port 8090, so Open WebUI and the dashboard follow whichever is live.

```bash
llm-switch            # list installed models and the active one
llm-switch qwen4      # switch to Qwen4 (about 2 minutes to load)
llm-switch qwen38     # back to Qwen 3.8
```

With `--dashboard` you can also pick the model in the drop-down next to Send.

Each model's full command line is kept in `/etc/llm-models/qwen38.service` and `/etc/llm-models/qwen4.service`. `llm-switch` copies one over `llama-server.service` and restarts it.

**How 36 GB fits on 32 GB of cards:** 11.5 GB of the Qwen4 download is an n-gram lookup table (the second file). `-ot per_layer_token_embd=CPU --lazy-mode on` keeps it off the cards and reads rows from the SSD as they are needed, so keep the models on an SSD. The rest uses about 13.7 GB per card with the full context.

**Already running the older, Qwen 3.8-only version?** Pull this repo and run the script again. It builds the P100 fork next to your existing `~/llama.cpp`, downloads Qwen4, adds `llm-switch`, and saves your old service file in `/etc/llm-models/backup-*`.

## Options

```bash
bash p100-llm-setup.sh --dashboard --fans
```

| Option | What it does |
| --- | --- |
| `--dashboard` | Also installs [llm-dashboard](https://github.com/cfscewed/llm-dashboard) on port 8080: chat plus live GPU, power and fan stats |
| `--fans` | Also installs [arctic-fan-control](https://github.com/cfscewed/arctic-fan-control): driver and daemon for an ARCTIC 10-port PWM fan controller, speeding the fans up with GPU temperature |
| `--power WATTS` | GPU power limit per card (default `175`) |
| `--models WHICH` | `qwen38`, `qwen4` or `both` (default `both`) |
| `--default MODEL` | Model that runs after setup: `qwen38` (default) or `qwen4` |
| `--model-repo REPO` | Hugging Face repo for Qwen 3.8 (default `bartowski/Qwen3.8-27B-GGUF`) |
| `--model-file FILE` | Qwen 3.8 file in that repo (default `Qwen3.8-27B-Q6_K.gguf`) |
| `--qwen4-repo REPO` | Hugging Face repo for Qwen4 (default `unsloth/Qwen4-35B-A3B-GGUF`) |
| `--qwen4-quant QUANT` | Qwen4 quant (default `UD-Q4_K_XL`) |
| `--ctx N` | Context length (default `131072`) |
| `--mtp-draft N` | MTP tokens drafted per step for Qwen 3.8 (default `4`; `3` with `--upstream`) |
| `--qwen4-mtp-draft N` | MTP tokens drafted per step for Qwen4 (default `2`) |
| `--no-mtp` | Run both models without MTP |
| `--upstream` | Build plain llama.cpp in `~/llama.cpp` instead of the P100 fork. Uses layer split and is slower on P100s |
| `-h`, `--help` | Show help |

The script is safe to run again: each step checks whether it is already done, so it also works for adding `--dashboard` or `--fans` later.

## What it installs

| Step | What | Where |
| --- | --- | --- |
| 1 | NVIDIA 580 server driver and CUDA 12.9, held against upgrades | system |
| 2 | `p100-power` service: persistence mode and power limit at boot | systemd |
| 3 | [llama.cpp fork tuned for two P100s](https://github.com/Kmic-68/llama.cpp), built for `sm_60` at a pinned commit | `~/llama.cpp-p100` |
| 4 | Qwen 3.8 27B Q6_K and Qwen4 35B-A3B UD-Q4_K_XL, each with its vision projector | `~/models`, `~/models/Qwen4-35B-A3B` |
| 5 | `llama-server` service with an API key and MTP, a unit per model, and `llm-switch` | `127.0.0.1:8090`, `/etc/llm-models` |
| 6 | SearXNG (web search) and Open WebUI (chat), in Docker | `127.0.0.1:8888`, port `3000` |
| 7 | llm-dashboard (with `--dashboard`) | port `8080` |
| 8 | ARCTIC fan driver via DKMS, `fanctl`, `llm-fans` (with `--fans`) | `/usr/local/bin` |

## Faster generation with MTP

Both models were trained with built-in **multi-token prediction (MTP)** heads, and the GGUFs keep them (the `nextn` tensors in the load log). The script turns them on with `--spec-type draft-mtp`. No extra model download, and no change needed in Open WebUI, the dashboard or anything else that calls the API.

**How it works:** each token normally needs one full pass over the active weights, and on the P100 that pass is limited by memory bandwidth. With MTP, the small heads guess the next few tokens and the full model checks all the guesses in a single pass. Every correct guess is a token for free; a wrong one is thrown away. `--spec-draft-p-min 0.2` stops drafting early when the heads are unsure.

**Qwen4: draft 2.** The fork's author swept the draft count on two P100s with a 16k context (tokens/s, [OPTLOG §356](https://github.com/Kmic-68/llama.cpp/blob/p100-optimizations/OPTLOG.md)):

| Prompt | Draft 1 | **Draft 2** | Draft 3 | Draft 4 |
| --- | --- | --- | --- | --- |
| Code | 62.3 | **70.8** | 62.2 | 52.5 |
| Chat | 56.5 | **58.2** | 51.7 | 42.8 |

The reference build here measures 57.8 on code and 45.7 on prose, with its own prompts and the 131,072-token context reserved.

**Qwen 3.8: draft 4 with the fork.** It measures about 38 t/s on prose. The table below is from the earlier version of this repo (layer split, no fork), and is what to expect from `--upstream`:

| Prompt | MTP off | Draft 2 | **Draft 3** | Draft 4 | Accepted at 3 |
| --- | --- | --- | --- | --- | --- |
| Code | 20.0 | 35.6 | **37.2** | 35.4 | 71% |
| JSON | 20.0 | 40.8 | **44.4** | 49.0 | 88% |
| Prose | 20.0 | 34.4 | **33.8** | 30.8 | 62% |

MTP helps only one request at a time, which is why the service runs `-np 1`.

**Check or tune it on your machine:**

```bash
bash mtp-bench.sh                  # speed and acceptance as it runs now
bash mtp-bench.sh --off            # compare with MTP off
bash mtp-bench.sh --sweep 2 3 4    # try several draft counts
```

It measures whichever model is running, so run `llm-switch qwen4` first to test Qwen4. `--off` and `--sweep` restore the service file when they finish. To change the draft count for good, re-run the setup script with `--mtp-draft N` or `--qwen4-mtp-draft N`.

If a model won't start with tensor split, the script falls back to layer split; if it won't start with MTP (for example, a model file without the `nextn` heads), it falls back to running without it.

## Hardware

| Part | Reference build | Notes |
| --- | --- | --- |
| GPUs | 2x Tesla P100 16 GB (PCIe) | 32 GB VRAM total, passive cooling |
| Motherboard | ASUS ROG Strix Z390-E Gaming | Needs two slots that run at x8/x8 or better |
| CPU | LGA1151 8th/9th gen, 4 threads | Barely matters; the GPUs do the work |
| RAM | 16 GB + 4 GB swap | |
| Disk | 250 GB SSD | Both models take about 62 GB. Qwen4 reads its n-gram table from here while it runs |
| PSU | 650 W 80+ Gold | Two cards at 175 W plus the system |
| Power adapters | 2x PCIe 8-pin to **EPS** 8-pin | The P100 takes a CPU-style EPS plug, not PCIe 8-pin |
| Cooling | Case fans through the cards' heatsinks | The cards have no fans of their own |

**BIOS:** turn on **Above 4G Decoding**. Each P100 needs a 16 GB memory window; without it the cards don't show up.

## After installing

| | |
| --- | --- |
| Open WebUI | `http://<server-ip>:3000` |
| Dashboard (if installed) | `http://<server-ip>:8080`, access key = your API key |
| API key | `sudo cat /etc/llama-server.env` |
| OpenAI-compatible API | `http://127.0.0.1:8090/v1` on the server |
| Logs | `journalctl -u llama-server -f` |
| Fan channels (if installed) | `sudo fanctl name 1 "GPU intake"`, `sudo fanctl set 1 auto` |

Log out and back in once so `docker` works without `sudo`.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| A card is missing in `nvidia-smi` | Turn on Above 4G Decoding in the BIOS; check the EPS power adapters |
| API answers 503 | The model is still loading; wait about 2 minutes |
| `mtp-bench.sh` shows `accepted 0/0` | MTP is off: check `grep -o -- '--spec[^$]*' /etc/systemd/system/llama-server.service`, then re-run the setup script |
| Out of memory at start | Re-run the script with `--ctx 65536` |
| Qwen4 fails with `unknown model architecture` or `unknown pre-tokenizer` | The llama.cpp build is too old for Qwen4. Move `~/llama.cpp-p100` aside and run the script again |
| `llm-switch` refuses, or always runs the same model | A file in `/etc/systemd/system/llama-server.service.d/` sets its own `ExecStart`, which wins over every model. Remove that line |
| A switched model never finishes loading | `journalctl -u llama-server -n 50`; switch back with `llm-switch qwen38` |
| Build fails with undefined `ggml_vec_dot_*` | The script retries after deleting empty object files; if it still fails, see `~/llama.cpp-p100/build.log` |
| No model in Open WebUI | Admin Panel → Settings → Connections: add `http://127.0.0.1:8090/v1` with the API key |
| SearXNG returns 403 | Set `formats: [html, json]` under `search:` in `~/searxng/settings.yml`, then `sudo docker restart searxng` |
| Driver changed after an update | Re-run the script; it holds the NVIDIA and CUDA packages again |

More detail, every command explained, and checks to run after a reboot: [GUIDE.md](GUIDE.md).

## Security

- llama-server and SearXNG listen on `127.0.0.1` only; Open WebUI and the dashboard are on your LAN.
- The API key lives in root-only files (`/etc/llama-server.env`, `/etc/open-webui.env`, `/etc/llm-dashboard.env`). Never post it.
- Don't port-forward these services to the internet.

## Related repositories

- [Kmic-68/llama.cpp](https://github.com/Kmic-68/llama.cpp) (branch `p100-optimizations`): the P100 fork the script builds
- [v100-llm-server](https://github.com/cfscewed/v100-llm-server): the same server for Tesla V100 cards
- [llm-dashboard](https://github.com/cfscewed/llm-dashboard): the optional web dashboard
- [arctic-fan-control](https://github.com/cfscewed/arctic-fan-control): ARCTIC fan controller driver and daemon
