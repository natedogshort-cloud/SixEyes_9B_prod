# SixEyes 9B5.1 Private Chat Web App (RunPod All-in-One)

A self-contained, single-user chat web app for **`EthanShort/SixEyes-9B5.1-sparse-distill`** running the exact `SixEyes_9B5.1.py` sparse-distilled inference setup (SixEyes-only, base Qwen3.5-9B MLPs and vision encoder freed to minimize VRAM).

## Features
- **All-in-one RunPod Pod app:** FastAPI + SSE streaming backend and sleek dark-mode chat UI served together on port `8000` (`https://<pod-id>-8000.proxy.runpod.net`).
- **Boots immediately:** Web server starts right away while `Qwen/Qwen3.5-9B` and `EthanShort/SixEyes-9B5.1-sparse-distill` download/load in the background with a live progress bar in the UI.
- **Single-user auth:** Username + salted `scrypt` password hash, HMAC-SHA256 signed `HttpOnly` cookie (`SameSite=Lax`, auto `Secure` behind RunPod HTTPS proxy), and brute-force rate limiting.
- **Persistent SQLite chat history:** Stored at `/workspace/data/chats.db` (WAL mode) with search across titles & messages, rename/delete, edit & resend, regenerate, and **one-click Export / Import JSON**.
- **SixEyes 5.1 controls:** Collapsible settings drawer for system prompt, temperature, top-p, top-k, max tokens, repetition penalty, `gen_state_stream` (0–7), `enable_thinking`, `block_size`, and `kv_refill`.

---

## 1. Generate Your Login Hash & Session Secret

Run locally (nothing is sent anywhere):

```bash
python3 scripts/hash_password.py
```

Copy the printed `APP_PASSWORD_HASH` and `SESSION_SECRET`.

---

## 2. Deploy on RunPod (Two Options)

### Option A: No Docker Build Needed (Standard RunPod PyTorch Pod + Network Volume)

1. Attach a **RunPod Network Volume** (recommended: 60–100 GB so `Qwen3.5-9B`, `SixEyes-9B5.1-sparse-distill`, the venv, and `chats.db` persist on `/workspace`).
2. Copy this `webapp/` folder to `/workspace/sixeyes-webapp` (via `scp`/`rsync` or `git clone`).
3. Create a RunPod Pod using a CUDA **devel** PyTorch template (e.g. `runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04` or newer PyTorch/CUDA devel image):
   - **Expose HTTP Ports:** `8000`
   - **Container Start Command (Docker Command):**
     ```bash
     bash /workspace/sixeyes-webapp/scripts/start_runpod.sh
     ```
   - **Environment Variables (use RunPod Secrets for tokens/hashes):**
     - `HF_TOKEN` — your Hugging Face Read token for `EthanShort/SixEyes-9B5.1-sparse-distill`
     - `APP_USERNAME` — e.g. `ethan`
     - `APP_PASSWORD_HASH` — output from `scripts/hash_password.py`
     - `SESSION_SECRET` — output from `scripts/hash_password.py`
     - *(Optional for 48 GB GPUs)* `COMPACT_FROZEN=1`
4. Open the RunPod **Connect -> HTTP Service [Port 8000]** link, sign in, and watch the live download/load bar finish.

### Option B: Custom Docker Image (Fastest Cold Boots)

```bash
docker build -t <your-dockerhub>/sixeyes-9b51-webapp:latest .
docker push <your-dockerhub>/sixeyes-9b51-webapp:latest
```

Create a RunPod Template pointing to `<your-dockerhub>/sixeyes-9b51-webapp:latest`, expose HTTP port `8000`, attach your `/workspace` volume, and set `HF_TOKEN`, `APP_USERNAME`, `APP_PASSWORD_HASH`, and `SESSION_SECRET`.

---

## 3. Local Dev / UI Testing (No GPU Required)

```bash
MOCK_MODEL=1 APP_USERNAME=ethan APP_PASSWORD=devpass uvicorn app.main:app --port 8000
```

Then open `http://127.0.0.1:8000`.
