# SixEyes 9B5.1 Autonomous Research & Continual Specialization Agent

This document specifies the architecture, mathematical formulation, security boundaries, safety watchdogs, REST API, Webapp UI, and headless CLI for the **Autonomous Research & Continual Specialization Loop** built directly on top of SixEyes 9B5.1's 1-stream split-precision continual RL runtime.

Implemented across:
- `app/online_rl.py` — Extrinsic verifier reward hook (`r_ext`), decoupled intrinsic/extrinsic advantage scaling, bias-free Pass B ($t+1$) critic discounting, `skip_ntp` & `consolidate_slots` guards, pinned healthy snapshots, and atomic non-ping-pong rollback.
- `app/engine.py` — Read-only `score_text_nll()` forward telemetry, `reward_fn` post-generation/pre-backward verifier callback, `rollback_online_weights()`, and full `MockSixEyesEngine` parity.
- `app/research_seeds.py` — 6 compact, tightly scoped specialized field seed packs (5 focused questions each — not a broad dataset) + fixed Coherence Watchdog anchor probes.
- `app/research_tools.py` — All 5 external sources (`wiki`, `arxiv`, `search`, `local`, `python`) with SSRF/DNS-rebinding protection and hardened subprocess Python verification sandbox.
- `app/research_db.py` — Thread-safe SQLite WAL store (`research.db`) for frontier queue, verified findings, full episode traces, and watchdog runs.
- `app/research_agent.py` — Closed-loop Curiosity → Research → Verify → Consolidate engine with cooperative chat yielding, Option 2 → Option 3 auto-graduation, and Coherence Watchdog.
- `app/main.py`, `static/index.html`, `static/app.js`, `static/styles.css` — Authenticated `/api/research/*` endpoints and live **Research Agent** workspace tab.
- `scripts/run_research_loop.py` — Standalone headless CLI runner sharing the exact same engine, online weights, and SQLite notebook.

---

## 1. Design Philosophy: From Reactive Chatbot to Autonomous Researcher

Standard SixEyes 9B5.1 Online RL (`option2` / `option3`) runs only when a human sends a chat message and relies purely on intrinsic signals (`r_da` learnable novelty, `r_5ht` gate resonance). While effective for interactive adaptation, pure intrinsic RL without external grounding can drift into "Noisy-TV" queries, conversational fluff, or verbosity.

The Autonomous Research Agent transforms SixEyes into a **self-directed, closed-loop continual learner** that requires **no static training dataset**:

1. **Compact Field Specialization (Not Broad Pretraining):** Instead of diffusing gated capacity across general web trivia, each run targets one cohesive specialized field pack (5 focused seed questions + field-constrained follow-ups up to `max_frontier_depth = 3`).
2. **Non-Chatbot Action Protocol:** Replaces conversational framing with a strict two-step scientific episode:
   - **Step 1 (`[SIXEYES_RESEARCH_STEP1]`):** Formulate a falsifiable `PREDICTION:` and emit a single structured tool `ACTION: <TOOL>(<query or python code>)`.
   - **External World / Sandbox:** Retrieve live external evidence from Wikipedia, arXiv, DuckDuckGo Web Search, Local Docs, or execute verification code in a hardened Python sandbox.
   - **Step 2 (`[SIXEYES_RESEARCH_STEP2]`):** Ingest the external evidence via Signal-Gated Online NTP and produce a concise, evidence-grounded `VERDICT:`, `DIRECT_RESULT:`, and optional specialized `NEXT_QUESTION:`.
3. **Verifiable Extrinsic Grounding (`r_ext ∈ [-1, +1]`):** Deterministic verifiers score directness, anti-chatbot discipline, citation grounding, held-out conclusion NLL prediction gain ($\Delta\text{NLL}$), and sandboxed Python verification — shaping RL gradients and Option 3 gate-slot consolidation strictly toward coherent, accurate, direct results.
4. **Coherence Watchdog & Atomic Rollback:** Periodically probes fixed read-only anchor prompts; pins verified healthy snapshots separately from rolling auto-saves and automatically rolls back if NLL drift exceeds `watchdog_nll_max_drift`.

---

## 2. Episode Lifecycle & Dataflow

```text
  ┌─────────────────────────────────────────────────────────────────────┐
  │ 1. Curiosity Frontier Selection (Read-Only Forward NLL + Open Mean) │
  │    Score up to 6 unscored queued questions in active field pack:    │
  │    priority = 0.90^depth * (0.20 + 0.85*(0.45*G + 0.30*N + 0.25*LP))│
  └───────────────────────────────┬─────────────────────────────────────┘
                                  ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ 2. Step 1 — Hypothesize & Choose Tool (A_1)                         │
  │    • skip_ntp=True (NEVER NTP-train on internal prompt template)    │
  │    • consolidate_slots=False (defer Option 3 slot locking)          │
  │    • reward_fn -> verify_step1() -> r_ext_1 in [-1, 1]              │
  └───────────────────────────────┬─────────────────────────────────────┘
                                  ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ 3. External Tool Execution (WIKI | ARXIV | SEARCH | LOCAL | PYTHON) │
  │    • Sanitize control tokens (<|im_end|>, <|im_start|>, <think>)    │
  │    • If harness rescued invalid action via fallback:                │
  │      clear_pending_turn(ep_conv_id) so Pass B never rewards error!  │
  └───────────────────────────────┬─────────────────────────────────────┘
                                  ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ 4. Step 2 — External Evidence Ingestion + Direct Synthesis (A_2)    │
  │    • Turn 2 user_span = PURE sanitized external evidence            │
  │    • skip_ntp = (not tool.ok) or (tool.source == "python")          │
  │      (strictly external literature/web/local; never own py stdout!) │
  │    • reward_fn -> verify_step2() (grounding + ΔNLL / Python AST)    │
  │    • Pass A: RL(r_da, r_5ht, r_ext_2) + Signal-Gated NTP + Option 3 │
  │    • Pass B (t+1): credits Step 1 (A_1) with discounted r_ext_t1    │
  │      using bias-free scaled critic baseline                         │
  └───────────────────────────────┬─────────────────────────────────────┘
                                  ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ 5. Frontier Branching, Option 3 Graduation & Coherence Watchdog     │
  │    • Admit field-relevant, deduplicated NEXT_QUESTIONs (J < 0.65)   │
  │    • Auto-graduate option2 -> option3 after N verified findings     │
  │    • Every watchdog_every episodes: anchor NLL probe -> pin healthy │
  │      snapshot OR auto-rollback to last healthy snap_*               │
  └─────────────────────────────────────────────────────────────────────┘
```

---

## 3. Mathematical Formulation

### 3.1 Decoupled Intrinsic + Extrinsic RL Advantage (`app/online_rl.py`)

When `r_ext` is `None` (normal human chat), `OnlineRLManager` behaves identically to standard Option 2 / Option 3 DA/5-HT Online RL. When an extrinsic verifier score $r_{\text{ext}} \in [-1, 1]$ is supplied by the research loop:

1. **Intrinsic Advantage (`adv_int`):**
   - **Option 2:** $A_{\text{int}}(t) = R_{\text{int}}(t) - b \cdot V_{\text{DA}}(s_t)$ where $R_{\text{int}}(t) = 0.95^{L-1-t}(w_{\text{DA}} r_{\text{DA}} + w_{\text{5HT}} r_{\text{5HT}})$.
   - **Option 3:** $A_{\text{int}}(t) = w_{\text{DA}}\bigl(R_{\text{DA}}(t) - b_{\text{DA}} V_{\text{DA}}(s_t)\bigr) + w_{\text{5HT}}\bigl(R_{\text{5HT}}(t) - b_{\text{5HT}} V_{\text{5HT}}(s_t)\bigr)$ with phasic $\gamma_{\text{DA}} = 0.85$ and tonic $\gamma_{\text{5HT}} = 0.98$.
   - **Bias-Free Pass B ($t+1$) Critic Scaling:** In Pass A, $b_{\text{DA}} = b_{\text{5HT}} = 1.0$. In Pass B (where rewards are inter-turn discounted by $r_{\text{DA}}^{(t+1)} = \gamma_{\text{DA}} r_{\text{DA}}$ and $r_{\text{5HT}}^{(t+1)} = \gamma_{\text{5HT}} r_{\text{5HT}}$ against a read-only critic), the baseline is scaled identically ($b_{\text{DA}} = \gamma_{\text{DA}}$, $b_{\text{5HT}} = \gamma_{\text{5HT}}$; and $b = w_{\text{DA}}\gamma_{\text{DA}} + w_{\text{5HT}}\gamma_{\text{5HT}}$ in Option 2). This guarantees $\mathbb{E}[A_{\text{int}}] = 0$ at stationary equilibrium instead of introducing a systematic $(\gamma - 1)V < 0$ bias.

2. **Extrinsic Outcome Return & Policy Gradient:**
   ```text
   ret_ext(t) = 0.995^(L - 1 - t) * clamp(r_ext, -1.0, 1.0)
   adv_scaled = clamp(clamp(adv_int, -2.0, 2.0) * intrinsic_cap + extrinsic_weight * ret_ext, -2.5, 2.5)
   loss_rl    = -mean(adv_scaled.detach() * logp_asst)[valid] + kl_anchor_weight * mean((logp_asst - ref_lp)[valid]^2)
   ```
   - Scaling `intrinsic_cap` strictly onto `adv_int` ensures `extrinsic_weight` remains effective even if `intrinsic_cap` is lowered or zeroed.
   - Using $\gamma_{\text{ext}} = 0.995$ prevents tail attenuation of `VERDICT:` and `DIRECT_RESULT:` tokens behind trailing `NEXT_QUESTION:` tokens.
   - The intrinsic critics (`OnlineValueHeads`) train exclusively on intrinsic returns so extrinsic spikes never corrupt the DA/5-HT baseline.

3. **Answer-Preserving Window Selection:**
   When `do_ntp` and `do_rl` are both active and `len(full_ids) > max_update_tokens` (default `512`), `run_turn_update()` anchors the window from the end of `full_ids` so the visible verified answer (`VERDICT:` + `DIRECT_RESULT:`) is **never** truncated out behind `<think>` tokens, while retaining external evidence in `user_span` (default `evidence_max_chars = 900` ≈ 200 tokens, `thinking_budget = 256`, `max_answer_tokens = 256`).

### 3.2 Deferred & Extrinsically-Gated Option 3 Gate-Slot Consolidation

In Option 3 (`rl_mode = "option3"`), SixEyes protects up to `max_protected_slots` (default `320 / 512`) gate slots per gated neuron from depreciation via `slot_protect_score`:
- **Step 1 (`consolidate_slots=False`):** Unverified format-only turns do **not** increment `slot_protect_score`.
- **Step 2 Pass A & Pass B (`extrinsic_slot_gate=True`):** The 5-HT consolidation bonus is multiplied by $\text{ext\_gate} = \max(0.0, \min(1.0, r_{\text{ext}}))$:
  ```text
  bonus = r_5ht * clamp(2 * w_5ht, 0, 2) * ext_gate * (0.5 + 0.5 * sigmoid(v_5ht_mean))
  ```
  Verified direct results ($r_{\text{ext}} > 0$) consolidate their active gated circuits into protected slots; failed, hallucinated, or rambling outputs ($r_{\text{ext}} \le 0$) receive **zero** consolidation credit and depreciate naturally.

### 3.3 Anti-Self-Distillation Invariants

To guarantee Online NTP **never** trains on internal prompts, errors, or model-generated text:
- **Step 1:** Always runs with `skip_ntp=True`. Also stores `allow_ntp=False` in the Pass B turn buffer and excludes Step 1's internal scaffold prompt from `user_surprisal` / `prev_user_ce_ema` homeostat updates.
- **Step 2:** Runs with `skip_ntp = (not tool_res.ok) or (tool_res.source == "python")`. External evidence from `wiki`, `arxiv`, `search`, and `local` is sanitized of special tokens (`<|im_start|>`, `<|im_end|>`, `<|endoftext|>`, `<think>`, `</think>`) and placed alone in Turn 2's `user` message (`user_span`). Model-generated Python `stdout` is **never** ingested by Online NTP.

### 3.4 Deterministic Direct-Result Verifiers (`app/research_agent.py`)

Both verifiers normalize optional Markdown emphasis (`**PREDICTION:**`, `**VERDICT:** **CONFIRMED**`) and return $r_{\text{ext}} \in [-1.0, +1.0]$:

| Component | Step 1 (`verify_step1`) | Step 2 (`verify_step2`) |
| --- | --- | --- |
| **Structure & Directness** | `+0.35` concise `PREDICTION` (20–450 chars); `+0.40` parseable enabled `ACTION` (balanced-paren parser; quote-tracking restricted to `python` so natural-language apostrophes like `Pollard's rho` parse cleanly); `+0.25` zero filler & high trigram uniqueness. | `+0.20` crisp `DIRECT_RESULT` (30–700 chars); `+0.10` explicit `VERDICT` (`CONFIRMED`/`REFUTED`/`REFINED`). |
| **Anti-Chatbot & Anti-Loop Penalties** | `-0.20` per chatbot filler phrase (`"As an AI"`, `"Sure!"`, `"Great question"`, etc.), `-0.25` repetitive 3-grams (`< 0.80`), `-0.15` excessive verbosity (`> 1400` chars). | `-0.20` per filler phrase (up to `-0.40`), `-0.30` repetitive 3-grams (`< 0.78`), `-0.45` missing `DIRECT_RESULT`. |
| **Evidence Grounding** | `+0.05` lexical relevance to frontier question. | Up to `+0.30` for external sources (`wiki`/`arxiv`/`search`/`local`) requiring $\ge 6$ unique content tokens and $\ge 22\%$ evidence overlap; **capped at `+0.10`** for `python` stdout; `-0.20` verbatim copy penalty if $> 75\%$ of 4-grams copy the snippet. |
| **Objective External Verification** | — | • **Python (`source == "python"`):** AST quality check (`analyze_python_verification_quality`): `+0.45` if exit code 0 + non-trivial `assert` + computation/numeric output; `+0.30` computation without `assert`; `-0.10` trivial `print("...")` reward-hack attempt; `-0.35` execution failure; extra `-0.25` if `VERDICT: CONFIRMED` contradicts failure.<br>• **Held-Out Conclusion Prediction (`wiki`/`arxiv`/`local`):** Splits abstract/passage into `(setup, target)` and measures read-only $\Delta\text{NLL} = \text{NLL}(target \mid setup) - \text{NLL}(target \mid setup + \text{PREDICTION})$. Awards $+0.40 \tanh(\Delta\text{NLL} / 0.35)$ for positive gain, or `-0.15` if $\Delta\text{NLL} < -0.25$.<br>• **Web Search / Short Passage:** `+0.25` when retrieval succeeded and grounding $\ge 0.22$. |

A finding is marked **`verified = True`** in `research.db` when `tool_res.ok and r_ext_2 >= 0.35 and len(direct_result) >= 25`.

### 3.5 Curiosity Frontier Scoring & Field-Constrained Branching

Before selecting the next queued question, `_score_unscored_frontier()` runs fast read-only `engine.score_text_nll()` passes on up to 6 unscored items:

```text
z_s         = (surprisal - surprise_target) / max(0.5 * surprise_target, 1.0)
goldilocks  = exp(-0.5 * z_s^2)                                 # prefers learnable frontier over trivial or noise
gate_nov    = clamp((open_target - open_mean) / open_target, 0, 1)  # prefers under-specialized circuits
raw_score   = 0.45 * goldilocks + 0.30 * gate_nov + 0.25 * lp_ema
priority    = clamp(0.90^depth * (0.20 + 0.85 * raw_score), 0.05, 1.0)
```

Unscored pack seeds initialize at neutral `0.50` so curiosity-scored high-interest questions cleanly rise to the top. Follow-up `NEXT_QUESTION` proposals enter the frontier only if:
1. `depth + 1 <= max_frontier_depth` (default `3`),
2. **In-field anchor:** Shares $\ge 1$ keyword with the active seed pack's `domain_keywords` OR $\ge 2$ content words with the parent question,
3. **Deduplication:** Content-token Jaccard similarity $< 0.65$ against all existing frontier questions in that pack (plus a SQLite `UNIQUE` index on `(pack_id, lower(question))`).

---

## 4. External Sources & Security Model (`app/research_tools.py`)

All five sources are toggleable live via the UI or API (`enabled_sources`):

| Tool | Protocol Syntax | Backing Source | Key Safeguards |
| --- | --- | --- | --- |
| **Wikipedia** | `WIKI(query)` | `en.wikipedia.org/w/api.php` (search + plaintext intro extract) | SSRF global-IP + pinned-IP TLS + 512 KB / 10s wall-clock cap; generates `(setup, target)` for $\Delta\text{NLL}$ check. |
| **arXiv** | `ARXIV(query)` | `export.arxiv.org/api/query` (Atom XML, relevance sort) | Prolog DTD/ENTITY rejection (safe against XXE without false-positiving on abstract text); `http(s)://` URL validation; generates `(setup, target)` for $\Delta\text{NLL}$ check. |
| **Web Search** | `SEARCH(query)` | `html.duckduckgo.com/html/` (zero API key required) | `uddg` redirect unwrapping, `http(s)://` scheme check, HTML tag stripping, bounded snippet extraction. |
| **Local Docs** | `LOCAL(query)` | `RESEARCH_LOCAL_DOCS_DIR` (`.md`, `.txt`, `.rst`, `.tex`, `.json`, `.py`, `.pdf`) | `os.walk(..., followlinks=False)`, hidden dir pruning, `resolve().is_relative_to(root)` symlink confinement, 2 MB/file + 200 KB PDF + 200-file / 3s scan caps; adjacent-paragraph merging for held-out splits. |
| **Python Sandbox** | `PYTHON(code)` | Isolated `python3 -I` subprocess | Multi-layer defense-in-depth (see §4.2). |

### 4.1 Network SSRF & DoS Hardening
- **Strict Global-IP Validation:** Uses `ip.is_global` (unwrapping `IPv6Address.ipv4_mapped`), blocking loopback (`127.0.0.0/8`, `::1`), RFC1918 private ranges, link-local / cloud metadata (`169.254.0.0/16`), **CGNAT (`100.64.0.0/10`)**, multicast, and reserved addresses.
- **DNS-Rebinding Prevention:** Connects directly to the pre-validated IP via custom `_PinnedHTTPConnection` / `_PinnedHTTPSConnection` (preserving TLS SNI `server_hostname` and `Host` header), eliminating resolve-then-connect TOCTOU races.
- **No Proxy Bypass & Total Wall-Clock Deadline:** Uses `http.client` directly (ignoring `HTTP_PROXY`/`HTTPS_PROXY` env vars) and enforces a monotonic wall-clock deadline across redirects (max 3) and 8 KB chunked reads (defeating slow-drip stalls).

### 4.2 Hardened Sandboxed Python Verification Runner
1. **Static AST Allowlist (`_validate_python_ast`):** Blocks code $> 4000$ chars, all imports outside 12 pure-math/data stdlib modules (`math`, `cmath`, `decimal`, `fractions`, `statistics`, `itertools`, `heapq`, `bisect`, `json`, `string`, `array`, `numbers`), relative/wildcard/underscore imports, all `_`-prefixed identifiers and attributes, dangerous builtins (`eval`, `exec`, `open`, `getattr`, `type`, `object`, etc.), and frame/format traversal attributes (`gi_frame`, `cr_frame`, `f_back`, `f_globals`, `tb_frame`, `format`, `format_map`).
2. **Sanitized Module Proxies & Scrubbed Globals:** Inside the child process, every whitelisted module is wrapped in a `SimpleNamespace` stripped of submodules (`types.ModuleType`, preventing `mod.sys`/`mod.os` leaks) and `_`-prefixed internals; runner references (`builtins`, `os`, `types`, `_orig_import`) are deleted before `exec`.
3. **Safe Child-Side POSIX Resource Limits (No `preexec_fn`):** Resource limits are applied inside the child entrypoint (avoiding multi-threaded fork deadlocks in FastAPI/PyTorch): `RLIMIT_CPU = 5s`, `RLIMIT_FSIZE = 0` (zero file writes), `RLIMIT_AS = 512 MB`, `RLIMIT_NOFILE = 48`, `RLIMIT_NPROC = 1`, single-threaded BLAS env vars, stripped `PATH=""`, and empty temporary working directory.
4. **Bounded Pipe Streaming & Process-Group Kill:** Uses `subprocess.Popen(..., start_new_session=True)` with `select`-driven incremental reads capped at 32 KB per stream (defeating stdout RAM floods), `os.killpg(..., SIGKILL)` on timeout (`6s`), and guaranteed pipe closing in `finally`.
5. **Opportunistic OS Network Isolation:** Automatically wraps execution in `bwrap --unshare-net --ro-bind / /` if `bubblewrap` is available and permitted in the container; for production multi-tenant deployments, always run the pod itself with least-privilege container/network isolation.

---

## 5. Specialized Field Seed Packs (`app/research_seeds.py`)

Six compact packs (5 questions each) are built in. Switching packs seeds only that pack's frontier if empty, keeping each specialization focused:

| Pack ID | Name | Focus Area |
| --- | --- | --- |
| `bio-continual-learning` *(default)* | Bio-Inspired Continual Learning | Synaptic consolidation (EWC/SI/metaplasticity), DA/5-HT opponent RL, k-WTA sparsity, DeltaNet fast weights, compression-progress curiosity. |
| `mechanistic-interpretability` | Mechanistic Interpretability | Superposition, SAEs, induction heads & grokking, attention sinks & RoPE, causal scrubbing & path patching. |
| `gpu-systems-and-kernels` | GPU Systems & Custom Kernels | FlashAttention IO-aware SRAM tiling, CUDA bank conflicts & warp divergence, 8-bit AdamW quantization, checkpointing Pareto frontiers, radix top-k kernels. |
| `algorithmic-math-and-crypto` | Algorithmic Math & Post-Quantum Crypto | Module-LWE & NTT, STARK FRI proximity proofs, randomized SVD / JL sketching, Cheeger spectral bounds, Miller-Rabin & Pollard's rho. |
| `computational-neuroscience` | Computational Neuroscience | Dendritic NMDA spikes, local predictive coding vs. backprop, hippocampal sharp-wave replay, dual-timescale firing thresholds, theta-gamma working memory. |
| `quantum-error-correction` | Quantum Error Correction | Bivariate bicycle qLDPC vs. surface codes, MWPM vs. BP+OSD decoders, XZZX biased-noise thresholds, magic state distillation, lattice surgery. |

You can also inject your own narrow field questions via **Research Frontier → + Add Seed** (`POST /api/research/seeds`) or drop domain papers/notes into `RESEARCH_LOCAL_DOCS_DIR` (`<WORKSPACE_DIR>/research_docs`).

---

## 6. Coherence Watchdog, Pinned Healthy Snapshots & Atomic Rollback

Unattended continual RL requires hard protection against drift or collapse:
1. **Baseline Capture:** Before Episode 1 runs, `_capture_watchdog_baseline()` scores 4 fixed read-only anchor probes (`WATCHDOG_ANCHOR_PROBES` — never trained on), persists `watchdog_baseline_nll` in `research.db`, and saves an initial `tag="watchdog_baseline", healthy=True` snapshot if none exists.
2. **Healthy vs. Auto-Save Distinction:** Periodic `auto_save_every` saves are stamped `healthy=False` (`tag="auto"`). Only verified watchdog passes (`watchdog_healthy`, `watchdog_baseline`) and manual saves (`manual`) default to `healthy=True`.
3. **Pinned Retention During Pruning:** `save_online_weights()` retains up to `keep_rollback_snapshots` (default `3`, range `1..20`) recent valid snapshots **plus always pins the newest `healthy=True` snapshot** so periodic auto-saves can never evict the last verified checkpoint.
4. **Periodic Anchor Check (`watchdog_every`, default `10` episodes):**
   - Computes `drift = probe_nll - watchdog_baseline_nll`.
   - If finite and `drift <= watchdog_nll_max_drift` (default `0.65` nats): saves a newly verified `tag="watchdog_healthy", healthy=True` snapshot.
   - If `drift > watchdog_nll_max_drift` (or non-finite): automatically calls `engine.rollback_online_weights(preserve_config=True)`.
5. **Non-Ping-Pong Atomic Rollback:** `rollback_to_snapshot()` validates every `layerNN_online.pt` payload on CPU *before* touching `online_meta.json`, marks the failed active snapshot `healthy=False` so consecutive rollbacks never ping-pong back into a broken state, restores weights/critic/optimizer/homeostat in-place (preserving live safety config such as a reduced `online_lr`), and re-applies active `depot_low`/`depot_high` overrides.

---

## 7. Complete Configuration & API Reference

### 7.1 `ResearchConfig` Options (`PATCH /api/research/config`)

| Field | Type | Default | Range | Description |
| --- | --- | --- | --- | --- |
| `active_pack` | `str` | `"bio-continual-learning"` | Any pack ID in §5 | Active specialized field pack. |
| `enabled_sources` | `list[str]` | `["wiki","arxiv","search","local","python"]` | Non-empty subset | Enabled external research sources / verification tools. |
| `max_episodes_per_run` | `int` | `0` | `0 .. 10000` | Episode cap per Start (`0` = continuous until paused or frontier exhausted). |
| `pause_between_episodes_sec` | `float` | `2.5` | `0.0 .. 300.0` | Cooldown seconds between episodes. |
| `auto_graduate_option3` | `bool` | `true` | `true`/`false` | Automatically switch `rl_mode` from `option2` → `option3` once threshold verified findings accumulate. |
| `option3_graduate_after_verified` | `int` | `5` | `1 .. 1000` | Verified findings count in active pack required for Option 3 graduation. |
| `max_frontier_depth` | `int` | `3` | `0 .. 8` | Maximum follow-up branching depth from depth-0 seeds (keeps specialization focused). |
| `max_followups_per_episode` | `int` | `2` | `0 .. 5` | Max new in-field follow-up questions admitted per episode. |
| `evidence_max_chars` | `int` | `900` | `300 .. 4000` | Character budget for external retrieved evidence fed to Step 2. |
| `max_answer_tokens` | `int` | `256` | `64 .. 2048` | Max visible tokens per Step 1 / Step 2 generation. |
| `thinking_budget` | `int` | `256` | `16 .. 2048` | Max Qwen `<think>` tokens before forced close during research steps. |
| `enable_thinking` | `bool` | `true` | `true`/`false` | Enable Qwen3.5 thinking stage during research episodes. |
| `temperature` / `top_p` / `top_k` / `repetition_penalty` | `float`/`int` | `0.6` / `0.85` / `20` / `1.2` | Valid sampling ranges | Sampling parameters used for research episodes. |
| `held_out_prediction_check` | `bool` | `true` | `true`/`false` | Enable objective held-out conclusion $\Delta\text{NLL}$ verifier on `wiki`/`arxiv`/`local`. |
| `watchdog_every` | `int` | `10` | `0 .. 500` | Run Coherence Watchdog every `N` episodes (`0` disables automatic checks). |
| `watchdog_nll_max_drift` | `float` | `0.65` | `0.05 .. 5.0` | Max allowed anchor NLL increase (nats) before auto-rollback. |
| `auto_pause_for_chat` | `bool` | `true` | `true`/`false` | Cooperatively yield/preempt research steps when a human sends an interactive chat message. |

### 7.2 New `OnlineRLConfig` Fields (`PATCH /api/online/config`)

| Field | Type | Default | Range | Description |
| --- | --- | --- | --- | --- |
| `extrinsic_weight` | `float` | `0.6` | `0.0 .. 2.0` | Weight on extrinsic verifier return $R_{\text{ext}}$ in RL advantage. |
| `extrinsic_slot_gate` | `bool` | `true` | `true`/`false` | Gate Option 3 `slot_protect_score` bonus by $\max(0, r_{\text{ext}})$ when $r_{\text{ext}}$ is present. |
| `keep_rollback_snapshots` | `int` | `3` | `1 .. 20` | Number of rolling `snap_*` snapshots retained (in addition to the pinned newest healthy snapshot). |

### 7.3 Environment Variables (`app/config.py`)

| Env Variable | Default | Purpose |
| --- | --- | --- |
| `RESEARCH_DB_PATH` | `<DATA_DIR>/research.db` | SQLite WAL store for frontier, findings, episodes, and watchdog runs. |
| `RESEARCH_LOCAL_DOCS_DIR` | `<WORKSPACE_DIR>/research_docs` | Sandboxed directory searched by the `LOCAL(...)` source. |
| `DEFAULT_RESEARCH_PACK` | `bio-continual-learning` | Initial specialized seed pack (falls back safely to `bio-continual-learning` if invalid). |

### 7.4 REST API Endpoints (`app/main.py`, all auth-protected)

| Method & Path | Purpose |
| --- | --- |
| `GET /api/research` | Full research state: status, active pack, all 6 packs, stats, frontier, findings, recent episodes, watchdog history, rollback snapshots, and indexed local docs. |
| `GET /api/research/stream` | Real-time SSE live event & token feed (`snapshot`, `status`, `episode_start`, `step_start`, `think_delta`, `think_done`, `answer_delta`, `tool_start`, `tool_result`, `step_update`, `episode_done`, `watchdog`). |
| `POST /api/research/start` | Start continuous autonomous research loop (`409` if single-step is active; `503` if model still loading). |
| `POST /api/research/pause` | Pause loop (`{"immediate": false}` finishes current episode; `{"immediate": true}` cancels active step cleanly). |
| `POST /api/research/step` | Run exactly 1 autonomous research episode asynchronously (`409` if already running or chat active). |
| `PATCH /api/research/config` | Live-update any `ResearchConfig` fields. |
| `POST /api/research/seeds` | Add a custom focused question (`{"question": "...", "pack_id": "...", "priority": 0.85}`) to the frontier. |
| `POST /api/research/pack` | Switch active specialized field pack (`{"pack_id": "...", "reseed": false}`). |
| `DELETE /api/research/frontier/{id}` | Remove a queued/completed frontier item (`409` if currently `active`). |
| `POST /api/research/watchdog` | Trigger an immediate manual Coherence Watchdog anchor probe (`409` if busy). |
| `POST /api/research/rollback` | Roll back online weights to latest healthy snapshot or specified `{"snapshot_dir": "snap_..."}`. |
| `POST /api/research/reset` | Reset frontier/findings/episodes (`{"pack_id": "...", "reseed": true}`). |
| `GET /api/research/export` | Download consistent single-transaction JSON research notebook (`?pack_id=...` validated). |
| `GET /api/online/snapshots` | List all valid `snap_*` online snapshots with health/tag metadata. |
| `POST /api/online/rollback` | Roll back online weights from the Online RL API (`{"snapshot_dir": null}` restores latest healthy). |

---

## 8. How to Use

### Option A: Inside the Webapp UI (Recommended)
1. Start the webapp as usual (`bash scripts/start_runpod.sh` on GPU or `MOCK_MODEL=1 APP_USERNAME=ethan APP_PASSWORD=devpass uvicorn app.main:app --port 8000` locally).
2. Click **`Research Agent`** in the top-left workspace switcher (next to `Chat`).
3. Choose a **Specialized Field Pack**, toggle which of the 5 sources (`Wikipedia`, `arXiv`, `Web Search`, `Local Docs`, `Python Sandbox`) should be active, and click **`Apply Loop Config`**.
   - *(Optional)* Drop domain PDFs/Markdown/papers into `/workspace/research_docs` (shown in the **Watchdog & Local Docs** sub-tab).
   - *(Optional)* Tune `Online LR` (`1e-5`–`3e-5`), `Extrinsic weight` (`0.6`), and `kl_anchor_weight` (`0.05`–`0.10`) in **`⚙ Hyperparams → Online RL`**.
4. Click **`Step (1 Episode)`** first to watch the episode stream live token-by-token in **Live Episodes** (real-time `<think>` thoughts, `PREDICTION`, `ACTION`, live tool query/evidence, `VERDICT` + `DIRECT_RESULT`, and `r_ext` / `DA` / `5-HT` / `ΔNLL` / `Python PASS|FAIL` telemetry via `GET /api/research/stream`).
5. Click **`▶ Start Autonomous Loop`** to run continuously. You can switch back to **`Chat`** at any time—the research loop yields cooperatively (`auto_pause_for_chat = true`) when you chat, and you can inspect verified specialization in **Verified Findings** or roll back from **Watchdog & Local Docs**.

### Option B: Headless CLI Runner (tmux / Background RunPod Job)
> **Note:** Do not run the CLI concurrently with an active webapp research loop against the same `research.db` / `ONLINE_WEIGHTS_DIR`. Pause the webapp loop first (the CLI enforces a `.cli.lock` against duplicate CLI runs).

```bash
# Run 20 autonomous episodes specializing in bio-continual-learning using all 5 sources
python3 scripts/run_research_loop.py \
  --pack bio-continual-learning \
  --sources wiki,arxiv,search,local,python \
  --episodes 20 \
  --pause-sec 1.5 \
  --watchdog-every 10 \
  --export-json /workspace/data/research_notebook.json

# Add custom narrow research seeds and run continuously until Ctrl-C
python3 scripts/run_research_loop.py \
  --pack gpu-systems-and-kernels \
  --episodes 0 \
  --seed "How does 3-pass radix top-k selection compare to bitonic sort at K=6144 in shared memory?"
```

CLI flags apply in-memory by default so they never overwrite your saved webapp configuration (pass `--persist-config` to write them to `research.db`). Any unsaved online RL steps are saved automatically on clean exit or `Ctrl-C`.

### Running the Verification Test Suite
```bash
python3 -W default -m unittest discover -s tests -v
```
