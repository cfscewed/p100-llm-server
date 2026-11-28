# p100-llm-server

Run a 27B model on two used **NVIDIA Tesla P100 16 GB** cards: Qwen 3.8 27B fully on GPU with a 131,072-token context, image input, private web search and a ChatGPT-style web UI on your LAN. One script sets it all up on Ubuntu 24.04.

About **34 to 44 tokens/s** on the reference build with MTP turned on (20 without it), with the whole machine drawing about 95 to 112 W at idle.

![Setup flow](P100-LLM-Setup-Flowchart.png)

## Quick start

On a fresh Ubuntu 24.04 install, as your normal user (not root):

```bash
curl -fsSL https://raw.githubusercontent.com/cfscewed/p100-llm-server/main/p100-llm-setup.sh -o p100-llm-setup.sh
bash p100-llm-setup.sh
```

The first run installs the NVIDIA driver and asks you to reboot. Run the same command again afterwards and it carries on. The model download is about 25 GB, and the model takes about 2 minutes to load each time it starts.

When it finishes, open `http://<server-ip>:3000` and create the Open WebUI admin account.

## Options

```bash
bash p100-llm-setup.sh --dashboard --fans
```

| Option | What it does |
| --- | --- |
| `--dashboard` | Also installs [llm-dashboard](https://github.com/cfscewed/llm-dashboard) on port 8080: chat plus live GPU, power and fan stats |
| `--fans` | Also installs [arctic-fan-control](https://github.com/cfscewed/arctic-fan-control): driver and daemon for an ARCTIC 10-port PWM fan controller, speeding the fans up with GPU temperature |
| `--power WATTS` | GPU power limit per card (default `175`) |
| `--model-repo REPO` | Hugging Face repo for the model (default `bartowski/Qwen3.8-27B-GGUF`) |
| `--model-file FILE` | Model file in that repo (default `Qwen3.8-27B-Q6_K.gguf`) |
| `--mtp-draft N` | MTP tokens drafted per step (default `3`, the best value on P100s) |
| `--no-mtp` | Run without MTP |
| `-h`, `--help` | Show help |

The script is safe to run again: each step checks whether it is already done, so it also works for adding `--dashboard` or `--fans` later.

## What it installs

| Step | What | Where |
| --- | --- | --- |
| 1 | NVIDIA 580 server driver and CUDA 12.9, held against upgrades | system |
| 2 | `p100-power` service: persistence mode and power limit at boot | systemd |
| 3 | llama.cpp built with CUDA for the P100 (`sm_60`) | `~/llama.cpp` |
| 4 | Qwen 3.8 27B Q6_K (23.9 GB) and its vision projector | `~/models` |
| 5 | `llama-server` service with an API key and MTP | `127.0.0.1:8090` |
| 6 | SearXNG (web search) and Open WebUI (chat), in Docker | `127.0.0.1:8888`, port `3000` |
| 7 | llm-dashboard (with `--dashboard`) | port `8080` |
| 8 | ARCTIC fan driver via DKMS, `fanctl`, `llm-fans` (with `--fans`) | `/usr/local/bin` |

## Faster generation with MTP

Qwen 3.8 was trained with built-in **multi-token prediction (MTP)** heads, and the GGUF keeps them (the `nextn` tensors in the load log). The script turns them on with `--spec-type draft-mtp --spec-draft-n-max 3`. No extra model download, and no change needed in Open WebUI, the dashboard or anything else that calls the API.

**How it works:** each token normally needs one full pass over all 27B weights, and on the P100 that pass is limited by memory bandwidth. With MTP, the small heads guess the next few tokens and the full model checks all the guesses in a single pass. Every correct guess is a token for free; a wrong one is thrown away, so the answers are exactly what you'd get without MTP.

Measured on the reference build (tokens/s, 400-token answers):

| Prompt | MTP off | Draft 2 | **Draft 3** | Draft 4 | Accepted at 3 |
| --- | --- | --- | --- | --- | --- |
| Code | 20.0 | 35.6 | **37.2** | 35.4 | 71% |
| JSON | 20.0 | 40.8 | **44.4** | 49.0 | 88% |
| Prose | 20.0 | 34.4 | **33.8** | 30.8 | 62% |

Draft 3 is the best all-round value: draft 4 is fastest for JSON but drafts too many tokens that get thrown away on code and prose. Prompt processing drops about 5%, and VRAM rises by under 0.2 GB (about 14.8 and 15.1 GB used of 16 GB with the full 131,072-token context).

MTP helps only one request at a time, which is why the service runs `-np 1`.

**Check or tune it on your machine:**

```bash
bash mtp-bench.sh                  # speed and acceptance as it runs now
bash mtp-bench.sh --off            # compare with MTP off
bash mtp-bench.sh --sweep 2 3 4    # try several draft counts
```

`--off` and `--sweep` restore the service file when they finish. To change the draft count for good, re-run the setup script with `--mtp-draft N`.

**Already installed with an older version of this script?** Pull the repo and run the script again: it rebuilds llama.cpp if your build is too old for MTP and rewrites the service with the MTP flags. If the server won't start with MTP (for example, a model file without the `nextn` heads), the script falls back to running without it.

## Hardware

| Part | Reference build | Notes |
| --- | --- | --- |
| GPUs | 2x Tesla P100 16 GB (PCIe) | 32 GB VRAM total, passive cooling |
| Motherboard | ASUS ROG Strix Z390-E Gaming | Needs two slots that run at x8/x8 or better |
| CPU | LGA1151 8th/9th gen, 4 threads | Barely matters; the GPUs do the work |
| RAM | 16 GB + 4 GB swap | |
| Disk | 250 GB SSD | Model files take about 25 GB |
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
| Out of memory at start with MTP | Lower the context: edit `-c 131072` to `-c 65536` in the service file, then `sudo systemctl daemon-reload && sudo systemctl restart llama-server` |
| Build fails with undefined `ggml_vec_dot_*` | The script retries after deleting empty object files; if it still fails, see `~/llama.cpp/build.log` |
| No model in Open WebUI | Admin Panel → Settings → Connections: add `http://127.0.0.1:8090/v1` with the API key |
| SearXNG returns 403 | Set `formats: [html, json]` under `search:` in `~/searxng/settings.yml`, then `sudo docker restart searxng` |
| Driver changed after an update | Re-run the script; it holds the NVIDIA and CUDA packages again |

More detail, every command explained, and checks to run after a reboot: [GUIDE.md](GUIDE.md).

## Security

- llama-server and SearXNG listen on `127.0.0.1` only; Open WebUI and the dashboard are on your LAN.
- The API key lives in root-only files (`/etc/llama-server.env`, `/etc/open-webui.env`, `/etc/llm-dashboard.env`). Never post it.
- Don't port-forward these services to the internet.

## Related repositories

- [llm-dashboard](https://github.com/cfscewed/llm-dashboard): the optional web dashboard
- [arctic-fan-control](https://github.com/cfscewed/arctic-fan-control): ARCTIC fan controller driver and daemon
