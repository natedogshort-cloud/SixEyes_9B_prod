# SixEyes 9B5.1 Autonomous Research Agent & Private Web App (RunPod All-in-One)

A self-contained, single-user web app and autonomous continual-learning research harness for **`EthanShort/SixEyes-9B5.1-sparse-distill`** running the `SixEyes_9B5.1_prod.py` 1-stream split-precision continual RL runtime (frozen `bf16` general half + trainable `fp32` gated half with 8-bit AdamW, base Qwen3.5-9B MLPs and vision encoder freed).

## Features
- **Autonomous Research & Continual Specialization Agent:** Switch from `Chat` to **`Research Agent`** in the topbar (or run `scripts/run_research_loop.py` headlessly) to run a closed-loop Curiosity → Research → Verify → Consolidate RL loop without a static training dataset:
  - **All 5 external sources:** Wikipedia API, arXiv Atom API, DuckDuckGo Web Search, sandboxed Local Docs (`RESEARCH_LOCAL_DOCS_DIR`), and a hardened subprocess Python verification sandbox.
  - **6 compact specialized field packs** (5 focused questions each) with curiosity-driven frontier scoring and field-constrained branching.
  - **Extrinsic verifier shaping (`r_ext`):** Rewards concise, evidence-grounded direct results, objective held-out conclusion $\Delta\text{NLL}$ prediction gains, and passing Python verification assertions while penalizing chatbot filler, repetition, and reward hacking.
  - **Option 2 → Option 3 auto-graduation & Coherence Watchdog:** Automatically graduates to Option 3 gate-slot protection once verified findings accumulate, monitors fixed anchor probes for NLL drift, pins verified healthy snapshots, and rolls back automatically on drift.
  - See [docs/AUTONOMOUS_RESEARCH_AGENT.md](docs/AUTONOMOUS_RESEARCH_AGENT.md) for the complete mathematical specification, security model, API reference, and usage guide.
- **All-in-one RunPod Pod app:** FastAPI + SSE streaming backend and dark-mode workspace served on port `8000` (`https://<pod-id>-8000.proxy.runpod.net`).
- **Boots immediately:** Web server starts right away while `Qwen/Qwen3.5-9B` and `EthanShort/SixEyes-9B5.1-sparse-distill` download/load in the background with a live progress bar in the UI.
- **Single-user auth:** Username + salted `scrypt` password hash, HMAC-SHA256 signed `HttpOnly` cookie (`SameSite=Lax`, auto `Secure` behind RunPod HTTPS proxy), and brute-force rate limiting.
- **Persistent SQLite storage:** Chat history at `/workspace/data/chats.db` and research frontier/findings/episodes/watchdog logs at `/workspace/data/research.db` (WAL mode) with one-click JSON export.
- **Live SixEyes 5.1 controls:** Dynamic NMDA/DEXAT hyperparameters, Option 2/3 Online RL & Signal-Gated NTP tuning, snapshot rollback, and Qwen3.5 thinking stage controls.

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

## 3. Local Dev / UI Testing & Autonomous Research CLI (No GPU Required)

```bash
# Run webapp in mock mode
MOCK_MODEL=1 APP_USERNAME=ethan APP_PASSWORD=devpass uvicorn app.main:app --port 8000

# Run unit & integration tests
python3 -W default -m unittest discover -s tests -v

# Run headless autonomous research loop (real GPU or MOCK_MODEL=1)
python3 scripts/run_research_loop.py --pack bio-continual-learning --episodes 10
```

Then open `http://127.0.0.1:8000` and switch to the **Research Agent** tab.
