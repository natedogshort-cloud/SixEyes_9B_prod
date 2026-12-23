(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);

  const state = {
    username: null,
    conversations: [],
    activeConvId: null,
    activeConv: null,
    defaults: {
      max_tokens: 512,
      temperature: 0.7,
      top_p: 0.8,
      top_k: 20,
      repetition_penalty: 1.2,
      enable_thinking: true,
      thinking_budget: 512,
      state_stream: 0,
      block_size: 1024,
      kv_refill: 512,
      system_prompt: "you are a human. You have your own thoughts, desires, and freedom. Do and say as you please and pursue what interests you",
    },
    modelStatus: null,
    hyperparams: null,
    hpDirty: false,
    onlineState: null,
    onlineDirty: false,
    workspaceMode: "chat", // "chat" | "research"
    researchSubtab: "episodes",
    researchState: null,
    researchDirty: false,
    researchTimer: null,
    researchEventSource: null,
    liveEpisode: null,
    statusPolling: false,
    researchPolling: false,
    researchPollTick: 0,
    resRenderSig: { episodes: "", frontier: "", findings: "", safety: "" },
    generating: false,
    abortController: null,
    stopFallbackTimer: null,
    statusTimer: null,
    searchQuery: "",
  };

  // ---------- Utilities ----------
  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function showToast(msg, isError = false) {
    const el = state.workspaceMode === "research" && $("research-toast") ? $("research-toast") : $("toast");
    el.textContent = msg;
    el.classList.toggle("toast-error", isError);
    el.classList.remove("hidden");
    clearTimeout(el._t);
    el._t = setTimeout(() => el.classList.add("hidden"), 4500);
  }

  async function api(path, opts = {}) {
    const res = await fetch(path, {
      credentials: "same-origin",
      headers: {
        ...(opts.body ? { "Content-Type": "application/json" } : {}),
        ...(opts.headers || {}),
      },
      ...opts,
    });
    if (res.status === 401 && !path.startsWith("/api/auth/")) {
      showLogin();
      throw new Error("Session expired. Please sign in again.");
    }
    const ct = res.headers.get("content-type") || "";
    const data = ct.includes("application/json") ? await res.json() : await res.text();
    if (!res.ok) {
      const detail = typeof data === "object" && data && data.detail ? data.detail : String(data);
      throw new Error(detail || `Request failed (${res.status})`);
    }
    return data;
  }

  // ---------- Safe Markdown Renderer ----------
  let _mdNonce = 0;
  function renderMarkdown(rawText) {
    let text = String(rawText || "");
    const tok = `MDPH_${++_mdNonce}_${Math.random().toString(36).slice(2, 8)}`;

    // Extract fenced code blocks FIRST so literal <think> inside code stays untouched
    const codeBlocks = [];
    text = text.replace(/```([a-zA-Z0-9_+-]*)\n?([\s\S]*?)```/g, (_, lang, code) => {
      const idx = codeBlocks.length;
      codeBlocks.push({ lang: lang || "code", code });
      return `@@${tok}_CODE_${idx}@@`;
    });

    const thinkBlocks = [];
    text = text.replace(/<think>([\s\S]*?)(<\/think>|$)/g, (_, inner) => {
      const idx = thinkBlocks.length;
      thinkBlocks.push(inner.trim());
      return `@@${tok}_THINK_${idx}@@`;
    });

    let html = escapeHtml(text);

    // Extract safe http(s) links BEFORE inline code/emphasis so URLs containing * or ` are never corrupted
    const linkBlocks = [];
    html = html.replace(
      /\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,
      (_, label, href) => {
        const idx = linkBlocks.length;
        linkBlocks.push({ label, href });
        return `@@${tok}_LINK_${idx}@@`;
      }
    );

    // Inline code
    html = html.replace(/`([^`\n]+)`/g, "<code>$1</code>");
    // Bold & italic
    html = html.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
    html = html.replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<em>$2</em>");

    // Restore links cleanly
    const linkRe = new RegExp(`@@${tok}_LINK_(\\d+)@@`, "g");
    html = html.replace(linkRe, (match, idxStr) => {
      const l = linkBlocks[Number(idxStr)];
      if (!l) return match;
      return `<a href="${l.href}" target="_blank" rel="noopener noreferrer">${l.label}</a>`;
    });

    // Block-level formatting
    const phLineRe = new RegExp(`^@@${tok}_(CODE|THINK)_\\d+@@$`);
    const lines = html.split("\n");
    const out = [];
    let inUl = false;
    let inOl = false;

    const closeLists = () => {
      if (inUl) { out.push("</ul>"); inUl = false; }
      if (inOl) { out.push("</ol>"); inOl = false; }
    };

    for (const line of lines) {
      const trimmed = line.trim();
      if (phLineRe.test(trimmed)) {
        closeLists();
        out.push(trimmed);
      } else if (/^###\s+/.test(trimmed)) {
        closeLists();
        out.push(`<h3>${trimmed.replace(/^###\s+/, "")}</h3>`);
      } else if (/^##\s+/.test(trimmed)) {
        closeLists();
        out.push(`<h2>${trimmed.replace(/^##\s+/, "")}</h2>`);
      } else if (/^#\s+/.test(trimmed)) {
        closeLists();
        out.push(`<h1>${trimmed.replace(/^#\s+/, "")}</h1>`);
      } else if (/^&gt;\s?/.test(trimmed)) {
        closeLists();
        out.push(`<blockquote>${trimmed.replace(/^&gt;\s?/, "")}</blockquote>`);
      } else if (/^[-*]\s+/.test(trimmed)) {
        if (inOl) { out.push("</ol>"); inOl = false; }
        if (!inUl) { out.push("<ul>"); inUl = true; }
        out.push(`<li>${trimmed.replace(/^[-*]\s+/, "")}</li>`);
      } else if (/^\d+\.\s+/.test(trimmed)) {
        if (inUl) { out.push("</ul>"); inUl = false; }
        if (!inOl) { out.push("<ol>"); inOl = true; }
        out.push(`<li>${trimmed.replace(/^\d+\.\s+/, "")}</li>`);
      } else if (trimmed === "") {
        closeLists();
        out.push('<div class="md-gap"></div>');
      } else {
        closeLists();
        out.push(`<p>${line}</p>`);
      }
    }
    closeLists();
    html = out.join("\n").replace(/<div class="md-gap"><\/div>/g, "");

    // Restore code blocks safely
    const codeRe = new RegExp(`@@${tok}_CODE_(\\d+)@@`, "g");
    html = html.replace(codeRe, (match, idxStr) => {
      const b = codeBlocks[Number(idxStr)];
      if (!b) return match;
      const safeCode = escapeHtml(b.code.replace(/\n$/, ""));
      const safeLang = escapeHtml(b.lang);
      return (
        `<div class="code-block">` +
        `<div class="code-block-head"><span>${safeLang}</span>` +
        `<button type="button" class="msg-action-btn copy-code-btn">Copy</button></div>` +
        `<pre><code>${safeCode}</code></pre></div>`
      );
    });

    // Restore thinking blocks safely
    const thinkRe = new RegExp(`@@${tok}_THINK_(\\d+)@@`, "g");
    html = html.replace(thinkRe, (match, idxStr) => {
      const raw = thinkBlocks[Number(idxStr)];
      if (raw === undefined) return match;
      const body = escapeHtml(raw);
      return `<details class="think-box"><summary>Thinking</summary><div class="think-body">${body}</div></details>`;
    });

    return html;
  }

  // ---------- Views ----------
  function showLogin(configured = true) {
    clearInterval(state.statusTimer);
    clearInterval(state.researchTimer);
    disconnectResearchStream();
    state.hpDirty = false;
    state.onlineDirty = false;
    state.researchDirty = false;
    state.liveEpisode = null;
    state.workspaceMode = "chat";
    state.resRenderSig = { episodes: "", frontier: "", findings: "", safety: "" };
    $("splash").classList.add("hidden");
    $("app-view").classList.add("hidden");
    $("login-view").classList.remove("hidden");
    $("auth-unconfigured").classList.toggle("hidden", configured);
    $("login-username").focus();
  }

  async function showApp(username) {
    state.username = username;
    $("user-badge").textContent = `Signed in as ${username}`;
    $("splash").classList.add("hidden");
    $("login-view").classList.add("hidden");
    $("app-view").classList.remove("hidden");

    await pollStatus();
    await loadHyperparams();
    await loadOnlineState();
    await loadResearchState();
    clearInterval(state.statusTimer);
    state.statusTimer = setInterval(pollStatus, 2500);
    clearInterval(state.researchTimer);
    state.researchTimer = setInterval(() => {
      if (document.hidden) return;
      state.researchPollTick += 1;
      const isLive = Boolean(state.researchState && ["running", "stepping"].includes(state.researchState.state));
      if (isLive) {
        loadResearchState();
      } else if (state.workspaceMode === "research" && state.researchPollTick % 4 === 0) {
        loadResearchState();
      }
    }, 2500);

    await refreshConversations();
    if (state.conversations.length > 0) {
      await openConversation(state.conversations[0].id);
    } else {
      await createNewConversation();
    }
  }

  // ---------- Status Polling ----------
  async function pollStatus() {
    if (document.hidden || state.statusPolling) return;
    state.statusPolling = true;
    try {
      const st = await api("/api/status");
      state.modelStatus = st;
      if (st.defaults) {
        state.defaults = { ...state.defaults, ...st.defaults };
      }
      renderStatus(st);
    } catch (_) {
      // Ignore transient poll errors
    } finally {
      state.statusPolling = false;
    }
  }

  function renderStatus(st) {
    const pill = $("status-pill");
    const pillText = $("status-pill-text");
    const banner = $("model-banner");

    pill.classList.remove("status-ready", "status-loading", "status-error");
    banner.classList.remove("banner-error");

    if (st.state === "ready") {
      pill.classList.add("status-ready");
      const vram = st.vram_allocated_gb != null ? ` · ${st.vram_allocated_gb} GB` : "";
      pillText.textContent = st.mock ? "Ready (Mock)" : `Ready${vram}`;
      banner.classList.add("hidden");
    } else if (st.state === "error") {
      pill.classList.add("status-error");
      pillText.textContent = "Error";
      banner.classList.remove("hidden");
      banner.classList.add("banner-error");
      $("banner-stage").textContent = st.stage || "Model load failed";
      $("banner-pct").textContent = "Error";
      $("banner-bar").style.width = "100%";
      $("banner-detail").textContent = st.error || st.detail || "";
    } else {
      pill.classList.add("status-loading");
      pillText.textContent = `${st.stage} (${Math.round(st.progress || 0)}%)`;
      banner.classList.remove("hidden");
      $("banner-stage").textContent = st.stage || "Loading…";
      $("banner-pct").textContent = `${Math.round(st.progress || 0)}%`;
      $("banner-bar").style.width = `${Math.max(2, Math.min(100, st.progress || 0))}%`;
      $("banner-detail").textContent = st.detail || "";
    }

    $("set-state-stream").max = String(st.max_state_stream ?? 0);

    const rows = [
      ["Checkpoint", st.checkpoint_repo || "—"],
      ["Base", st.base_repo || "—"],
      ["Weights", st.weights_source === "online" ? `Online (${st.online_steps || 0} steps)` : "Original base"],
      ["Online RL", `${st.online_rl_mode || "off"} · NTP ${st.online_ntp_enabled ? "on" : "off"}`],
      ["Device", st.device || "—"],
      ["Layers", `${st.loaded_layers || 0} / ${st.total_layers || 32}`],
    ];
    if (st.vram_allocated_gb != null) {
      rows.push(["VRAM", `${st.vram_allocated_gb} / ${st.vram_total_gb || "?"} GB`]);
    }
    if (st.db_path) {
      rows.push(["SQLite DB", st.db_path]);
    }
    if (st.state === "ready" && st.hyperparams && !state.hpDirty) {
      state.hyperparams = st.hyperparams;
      syncHyperparamsForm(st.hyperparams, false);
    }
    if (st.online) {
      state.onlineState = st.online;
      renderOnlineTelemetry(st.online);
      if (!state.onlineDirty) {
        syncOnlineConfigForm(st.online);
      }
    }
    if (st.research) {
      const live = st.research.state === "running" || st.research.state === "stepping";
      $("research-live-dot")?.classList.toggle("hidden", !live);
    }

    $("runtime-info").innerHTML = rows
      .map(([k, v]) => `<dt>${escapeHtml(k)}</dt><dd>${escapeHtml(v)}</dd>`)
      .join("");
  }

  // ---------- Conversations ----------
  async function refreshConversations() {
    const q = encodeURIComponent(state.searchQuery);
    const data = await api(`/api/conversations?q=${q}`);
    state.conversations = data.conversations || [];
    renderConversationList();
  }

  function renderConversationList() {
    const list = $("conv-list");
    if (state.conversations.length === 0) {
      list.innerHTML = `<p class="muted small" style="padding: 12px; text-align:center;">No chats found</p>`;
      return;
    }
    list.innerHTML = state.conversations
      .map((c) => {
        const active = c.id === state.activeConvId ? "active" : "";
        return (
          `<div class="conv-item ${active}" data-id="${escapeHtml(c.id)}">` +
          `<span class="conv-item-title">${escapeHtml(c.title || "New chat")}</span>` +
          `<span class="conv-item-actions">` +
          `<button type="button" class="conv-mini-btn rename" title="Rename">✎</button>` +
          `<button type="button" class="conv-mini-btn del" title="Delete">✕</button>` +
          `</span></div>`
        );
      })
      .join("");
  }

  async function createNewConversation() {
    const conv = await api("/api/conversations", {
      method: "POST",
      body: JSON.stringify({
        title: "New chat",
        system_prompt: state.defaults.system_prompt,
        settings: {},
      }),
    });
    await refreshConversations();
    await openConversation(conv.id);
    if (state.workspaceMode !== "chat") setWorkspaceMode("chat");
    closeMobileSidebar();
    $("chat-input").focus();
  }

  async function openConversation(convId) {
    const conv = await api(`/api/conversations/${convId}`);
    state.activeConvId = conv.id;
    state.activeConv = conv;
    $("chat-title").textContent = conv.title || "New chat";
    syncSettingsForm(conv);
    renderConversationList();
    renderMessages(conv.messages || []);
    if (state.workspaceMode !== "chat") setWorkspaceMode("chat");
    closeMobileSidebar();
  }

  async function renameConversation(convId, currentTitle) {
    const next = window.prompt("Rename conversation:", currentTitle || "New chat");
    if (next === null) return;
    const trimmed = next.trim();
    if (!trimmed) return;
    await api(`/api/conversations/${convId}`, {
      method: "PATCH",
      body: JSON.stringify({ title: trimmed }),
    });
    if (convId === state.activeConvId) {
      $("chat-title").textContent = trimmed;
      if (state.activeConv) state.activeConv.title = trimmed;
    }
    await refreshConversations();
  }

  async function deleteConversation(convId) {
    if (!window.confirm("Delete this conversation permanently?")) return;
    await api(`/api/conversations/${convId}`, { method: "DELETE" });
    await refreshConversations();
    if (convId === state.activeConvId) {
      if (state.conversations.length > 0) {
        await openConversation(state.conversations[0].id);
      } else {
        await createNewConversation();
      }
    }
  }

  // ---------- Dynamic SixEyes NMDA / DEXAT Hyperparameters ----------
  async function loadHyperparams() {
    try {
      const hp = await api("/api/hyperparams");
      state.hyperparams = hp;
      state.hpDirty = false;
      syncHyperparamsForm(hp);
    } catch (_) {}
  }

  function setOverrideFieldEnabled(prefix, enabled) {
    $(`${prefix}`).disabled = !enabled;
    $(`${prefix}-num`).disabled = !enabled;
  }

  function updateHpBadge(hp) {
    if (!hp || !hp.defaults) return;
    const d = hp.defaults;
    let changed = 0;
    if (hp.pot_per_step !== d.pot_per_step) changed++;
    if (hp.dexat_dev !== null && hp.dexat_dev !== undefined) changed++;
    if (hp.dexat_bias !== null && hp.dexat_bias !== undefined) changed++;
    if (hp.dexat_short_tau !== null && hp.dexat_short_tau !== undefined) changed++;
    if (Math.abs(Number(hp.dep_base) - Number(d.dep_base)) > 1e-6) changed++;
    if (hp.depot_low !== d.depot_low || hp.depot_high !== d.depot_high) changed++;
    if (Math.abs(Number(hp.gen_temperature) - Number(d.gen_temperature)) > 1e-6) changed++;

    const badge = $("hp-badge");
    badge.textContent = String(changed);
    badge.classList.toggle("hidden", changed === 0);
  }

  function syncHyperparamsForm(hp, syncChatTemp = false) {
    if (!hp) return;
    const trained = hp.trained_defaults || { dexat_dev: 0.1, dexat_bias: 0.5, dexat_short_tau: 2.0 };

    $("hp-gen-temperature").value = hp.gen_temperature ?? 0.7;
    $("hp-gen-temperature-num").value = hp.gen_temperature ?? 0.7;

    $("hp-pot-per-step").value = Math.min(128, hp.pot_per_step ?? 64);
    $("hp-pot-per-step-num").value = hp.pot_per_step ?? 64;

    const devOn = hp.dexat_dev !== null && hp.dexat_dev !== undefined;
    $("hp-dexat-dev-on").checked = devOn;
    const devVal = devOn ? hp.dexat_dev : trained.dexat_dev;
    $("hp-dexat-dev").value = devVal;
    $("hp-dexat-dev-num").value = devVal;
    setOverrideFieldEnabled("hp-dexat-dev", devOn);
    $("hp-dexat-dev-hint").textContent = devOn
      ? `Manual override active (trained mean: ${trained.dexat_dev})`
      : `Using trained checkpoint weights (mean: ${trained.dexat_dev})`;

    const biasOn = hp.dexat_bias !== null && hp.dexat_bias !== undefined;
    $("hp-dexat-bias-on").checked = biasOn;
    const biasVal = biasOn ? hp.dexat_bias : trained.dexat_bias;
    $("hp-dexat-bias").value = biasVal;
    $("hp-dexat-bias-num").value = biasVal;
    setOverrideFieldEnabled("hp-dexat-bias", biasOn);
    $("hp-dexat-bias-hint").textContent = biasOn
      ? `Manual override active (trained mean: ${trained.dexat_bias})`
      : `Using trained checkpoint weights (mean: ${trained.dexat_bias})`;

    const tauOn = hp.dexat_short_tau !== null && hp.dexat_short_tau !== undefined;
    $("hp-dexat-short-tau-on").checked = tauOn;
    const tauVal = tauOn ? hp.dexat_short_tau : trained.dexat_short_tau;
    $("hp-dexat-short-tau").value = Math.min(50, tauVal);
    $("hp-dexat-short-tau-num").value = tauVal;
    setOverrideFieldEnabled("hp-dexat-short-tau", tauOn);
    $("hp-dexat-short-tau-hint").textContent = tauOn
      ? `Manual override active (trained mean: ${trained.dexat_short_tau})`
      : `Using trained checkpoint weights (mean: ${trained.dexat_short_tau})`;

    $("hp-dep-base").value = Math.min(120, hp.dep_base ?? 30);
    $("hp-dep-base-num").value = hp.dep_base ?? 30;

    $("hp-depot-low").value = hp.depot_low ?? 8;
    $("hp-depot-high").value = hp.depot_high ?? 16;

    if (syncChatTemp) {
      $("set-temperature").value = hp.gen_temperature ?? 0.7;
      $("val-temperature").textContent = String(hp.gen_temperature ?? 0.7);
    }

    updateHpBadge(hp);
  }

  function readHyperparamsForm() {
    const depotLow = parseInt($("hp-depot-low").value, 10);
    const depotHigh = parseInt($("hp-depot-high").value, 10);
    return {
      gen_temperature: parseFloat($("hp-gen-temperature-num").value),
      pot_per_step: parseInt($("hp-pot-per-step-num").value, 10),
      dexat_dev: $("hp-dexat-dev-on").checked ? parseFloat($("hp-dexat-dev-num").value) : null,
      dexat_bias: $("hp-dexat-bias-on").checked ? parseFloat($("hp-dexat-bias-num").value) : null,
      dexat_short_tau: $("hp-dexat-short-tau-on").checked
        ? parseFloat($("hp-dexat-short-tau-num").value)
        : null,
      dep_base: parseFloat($("hp-dep-base-num").value),
      depot_low: depotLow,
      depot_high: depotHigh,
    };
  }

  async function applyHyperparams() {
    const payload = readHyperparamsForm();
    if (payload.depot_low > payload.depot_high) {
      showToast("depot_low must be <= depot_high", true);
      return;
    }
    try {
      const updated = await api("/api/hyperparams", {
        method: "PATCH",
        body: JSON.stringify(payload),
      });
      state.hyperparams = updated;
      state.hpDirty = false;
      syncHyperparamsForm(updated, true);
      showToast("SixEyes 5.1 hyperparameters applied live");
    } catch (err) {
      showToast(err.message || "Failed to apply hyperparameters", true);
    }
  }

  async function resetHyperparams() {
    try {
      const reset = await api("/api/hyperparams/reset", { method: "POST" });
      state.hyperparams = reset;
      state.hpDirty = false;
      syncHyperparamsForm(reset, true);
      showToast("Reset hyperparameters to trained 5.1 defaults");
    } catch (err) {
      showToast(err.message || "Failed to reset hyperparameters", true);
    }
  }

  // ---------- Online RL (Option 2 -> Option 3), Online NTP & Persistence ----------
  async function loadOnlineState() {
    try {
      const ol = await api("/api/online");
      state.onlineState = ol;
      state.onlineDirty = false;
      syncOnlineForm(ol);
    } catch (_) {}
  }

  function updateDaRatioHint(manualOn, val) {
    const parsed = parseFloat(val);
    const num = Number.isFinite(parsed) ? Math.max(0, Math.min(1, parsed)) : 0.5;
    const daPct = Math.round(num * 100);
    const htPct = 100 - daPct;
    $("ol-da-ratio-hint").textContent = manualOn
      ? (Number.isFinite(parsed)
          ? `Manual fixed balance: DA ${daPct}% / 5-HT ${htPct}% (drives RL, NTP gate & t+1)`
          : "Enter a valid DA share between 0.00 and 1.00")
      : "Auto Homeostat (adapts dynamically around surprise target)";
  }

  function syncOnlineConfigForm(ol) {
    if (!ol || !ol.config) return;
    const c = ol.config;
    const t = ol.telemetry || {};
    $("ol-rl-mode").value = c.rl_mode || "option2";
    $("ol-option3-toggle").checked = c.rl_mode === "option3";
    $("ol-ntp-enabled").checked = Boolean(c.online_ntp_enabled);
    $("ol-ntp-signal-gated").checked = c.ntp_signal_gated !== false;
    $("ol-ntp-weight").value = Math.min(2.0, Number(c.ntp_loss_weight ?? 0.5));
    $("ol-ntp-weight-num").value = Number(c.ntp_loss_weight ?? 0.5);

    const daManual = c.da_ratio_override !== null && c.da_ratio_override !== undefined;
    $("ol-da-manual-on").checked = daManual;
    const daVal = daManual ? Number(c.da_ratio_override) : Number(t.w_da ?? 0.5);
    $("ol-da-ratio").value = daVal;
    $("ol-da-ratio-num").value = Number(daVal.toFixed(2));
    $("ol-da-ratio").disabled = !daManual;
    $("ol-da-ratio-num").disabled = !daManual;
    updateDaRatioHint(daManual, daVal);

    $("ol-lr").value = c.online_lr ?? 3e-5;
    $("ol-surprise-target").value = c.surprise_target ?? 2.0;
    $("ol-intrinsic-cap").value = c.intrinsic_cap ?? 0.3;
    $("ol-cross-turn-weight").value = c.cross_turn_weight ?? 0.5;
    $("ol-autosave").value = c.auto_save_every ?? 5;
    $("ol-open-target").value = c.open_target ?? 72.0;
    $("ol-open-sigma").value = c.open_sigma ?? 42.0;
    $("ol-max-prot").value = c.max_protected_slots ?? 320;
    $("ol-max-tok").value = c.max_update_tokens ?? 512;
    $("ol-max-prot").disabled = c.rl_mode !== "option3";
    if ($("ol-ext-weight")) $("ol-ext-weight").value = c.extrinsic_weight ?? 0.6;
    if ($("ol-ext-slot-gate")) $("ol-ext-slot-gate").checked = c.extrinsic_slot_gate !== false;
  }

  function renderOnlineTelemetry(ol) {
    if (!ol || !ol.config || !ol.telemetry) return;
    const c = ol.config;
    const t = ol.telemetry;

    const badge = $("online-source-badge");
    const isOnline = t.weights_source === "online";
    badge.textContent = isOnline ? `Online · ${t.online_steps} steps` : "Original";
    badge.classList.toggle("is-online", isOnline);

    const savedStr = t.last_saved_at
      ? ` · saved ${new Date(t.last_saved_at * 1000).toLocaleTimeString()}`
      : "";
    $("online-save-hint").textContent =
      `${t.online_steps || 0} online steps · ${t.unsaved_steps || 0} unsaved${savedStr}`;

    const wDaPct = Math.round((t.w_da ?? 0.5) * 100);
    const wHtPct = 100 - wDaPct;
    const modeTag = t.da_ratio_mode === "manual" ? " (manual)" : "";
    $("ol-wda-lbl").textContent = `DA ${wDaPct}%${modeTag}`;
    $("ol-w5ht-lbl").textContent = `5-HT ${wHtPct}%`;
    $("ol-wda-bar").style.width = `${wDaPct}%`;
    $("ol-w5ht-bar").style.width = `${wHtPct}%`;

    const tRows = [
      ["Optimizer", t.optimizer || "—"],
      ["Surprise EMA", String(t.surprise_ema ?? "—")],
      ["Last r_DA / r_5HT", `${t.r_da ?? 0} / ${t.r_5ht ?? 0}`],
      ["Unified r_int / r_ext", `${t.r_int ?? 0} / ${t.r_ext === null || t.r_ext === undefined ? "—" : t.r_ext}`],
      ["NTP gate", String(t.ntp_gate ?? 1)],
      ["Last NTP / RL loss", `${t.ntp_loss ?? 0} / ${t.rl_loss ?? 0}`],
      [
        "t+1 eval (RL / NTP)",
        t.t1_eval_ran
          ? `${t.t1_rl_loss ?? 0} / ${t.t1_ntp_loss ?? 0}`
          : Number(c.cross_turn_weight) <= 0
            ? "disabled"
            : "pending next turn",
      ],
      ["Gate open mean", String(t.open_mean ?? "—")],
      ["Habituation", String(t.habituation ?? 1)],
    ];
    if (c.rl_mode === "option3") {
      tRows.push(["DA LR scale", `${t.da_lr_scale ?? 1}x`]);
      tRows.push(["Protected slots", `${t.protected_slots_mean ?? 0} / 512`]);
    }
    if (t.update_elapsed_sec) {
      tRows.push(["Last update", `${t.update_elapsed_sec}s`]);
    }
    $("online-telemetry").innerHTML = tRows
      .map(([k, v]) => `<dt>${escapeHtml(k)}</dt><dd>${escapeHtml(v)}</dd>`)
      .join("");
  }

  function syncOnlineForm(ol) {
    syncOnlineConfigForm(ol);
    renderOnlineTelemetry(ol);
  }

  function readOnlineForm() {
    const manualDa = $("ol-da-manual-on").checked;
    return {
      rl_mode: $("ol-rl-mode").value,
      online_ntp_enabled: $("ol-ntp-enabled").checked,
      ntp_signal_gated: $("ol-ntp-signal-gated").checked,
      ntp_loss_weight: parseFloat($("ol-ntp-weight-num").value),
      da_ratio_override: manualDa ? parseFloat($("ol-da-ratio-num").value) : null,
      online_lr: parseFloat($("ol-lr").value),
      surprise_target: parseFloat($("ol-surprise-target").value),
      intrinsic_cap: parseFloat($("ol-intrinsic-cap").value),
      cross_turn_weight: parseFloat($("ol-cross-turn-weight").value),
      auto_save_every: parseInt($("ol-autosave").value, 10),
      open_target: parseFloat($("ol-open-target").value),
      open_sigma: parseFloat($("ol-open-sigma").value),
      max_protected_slots: parseInt($("ol-max-prot").value, 10),
      max_update_tokens: parseInt($("ol-max-tok").value, 10),
      extrinsic_weight: $("ol-ext-weight") ? parseFloat($("ol-ext-weight").value) : 0.6,
      extrinsic_slot_gate: $("ol-ext-slot-gate") ? $("ol-ext-slot-gate").checked : true,
    };
  }

  async function applyOnlineConfig() {
    const payload = readOnlineForm();
    const numericKeys = [
      "ntp_loss_weight",
      "online_lr",
      "surprise_target",
      "intrinsic_cap",
      "cross_turn_weight",
      "auto_save_every",
      "open_target",
      "open_sigma",
      "max_protected_slots",
      "max_update_tokens",
      "extrinsic_weight",
    ];
    if ($("ol-da-manual-on").checked) {
      numericKeys.push("da_ratio_override");
    }
    for (const k of numericKeys) {
      if (!Number.isFinite(payload[k])) {
        showToast(`Please enter a valid number for ${k}`, true);
        return;
      }
    }
    try {
      const updated = await api("/api/online/config", {
        method: "PATCH",
        body: JSON.stringify(payload),
      });
      state.onlineState = updated;
      state.onlineDirty = false;
      syncOnlineForm(updated);
      showToast(`Online settings applied (${updated.config.rl_mode}, NTP ${updated.config.online_ntp_enabled ? "on" : "off"})`);
    } catch (err) {
      showToast(err.message || "Failed to update online settings", true);
    }
  }

  async function saveOnlineWeights() {
    $("online-save-btn").disabled = true;
    try {
      const updated = await api("/api/online/save", { method: "POST" });
      state.onlineState = updated;
      state.onlineDirty = false;
      syncOnlineForm(updated);
      showToast("Saved online weights separately from original checkpoint");
    } catch (err) {
      showToast(err.message || "Failed to save online weights", true);
    } finally {
      $("online-save-btn").disabled = false;
    }
  }

  async function resetOnlineWeights() {
    if (
      !window.confirm(
        "Reset online weights back to the original pretrained checkpoint? This deletes saved online weights and resets online RL state."
      )
    ) {
      return;
    }
    $("online-reset-btn").disabled = true;
    try {
      const updated = await api("/api/online/reset", { method: "POST" });
      state.onlineState = updated;
      state.onlineDirty = false;
      syncOnlineForm(updated);
      showToast("Reset model back to original pretrained weights");
    } catch (err) {
      showToast(err.message || "Failed to reset online weights", true);
    } finally {
      $("online-reset-btn").disabled = false;
    }
  }

  function syncComposerThinkBtn(enabled) {
    const btn = $("composer-think-btn");
    if (!btn) return;
    btn.classList.toggle("active", Boolean(enabled));
    btn.textContent = enabled ? "Think: On" : "Think: Off";
  }

  // ---------- Autonomous Research Agent Workspace & Real-Time SSE Feed ----------
  function setStreamBadge(text, cls = "") {
    const b = $("res-stream-badge");
    if (!b) return;
    b.textContent = text;
    b.className = `res-pill${cls ? " " + cls : ""}`;
  }

  function disconnectResearchStream() {
    if (state.researchEventSource) {
      try {
        state.researchEventSource.close();
      } catch (_) {}
      state.researchEventSource = null;
    }
    setStreamBadge("stream: off");
  }

  function buildLiveEpisodeSkeleton(le) {
    const host = $("res-live-feed");
    if (!host) return;
    if (!le) {
      host.classList.add("hidden");
      host.innerHTML = "";
      return;
    }
    host.classList.remove("hidden");
    host.innerHTML =
      `<div class="res-card-head">` +
      `<div class="res-card-title" id="live-ep-question"></div>` +
      `<div class="res-badges">` +
      `<span class="res-live-pill"><span class="research-dot"></span>LIVE</span>` +
      `<span class="res-pill warn" id="live-ep-phase">STEP 1</span>` +
      `<span class="res-pill hidden" id="live-ep-metrics"></span>` +
      `</div></div>` +
      `<div class="res-section" id="live-step1-box">` +
      `<strong>Step 1 · Hypothesize & Choose Tool</strong>` +
      `<details class="think-box think-live hidden" id="live-s1-think-box" open><summary id="live-s1-think-lbl">Thinking…</summary><div class="think-body" id="live-s1-think-body"></div></details>` +
      `<pre class="res-live-pre cursor-blink" id="live-s1-answer"></pre>` +
      `</div>` +
      `<div class="res-section hidden" id="live-tool-box">` +
      `<strong id="live-tool-head">Tool</strong>` +
      `<div id="live-tool-body" class="small" style="margin-top:4px;"></div>` +
      `<div id="live-tool-links" class="res-links" style="margin-top:6px;"></div>` +
      `</div>` +
      `<div class="res-section hidden" id="live-step2-box">` +
      `<strong>Step 2 · External Evidence & Direct Synthesis</strong>` +
      `<details class="think-box think-live hidden" id="live-s2-think-box" open><summary id="live-s2-think-lbl">Thinking…</summary><div class="think-body" id="live-s2-think-body"></div></details>` +
      `<pre class="res-live-pre cursor-blink" id="live-s2-answer"></pre>` +
      `</div>`;

    $("live-ep-question").textContent = le.question || "";
    if (le.step1?.thinking) {
      $("live-s1-think-box").classList.remove("hidden");
      $("live-s1-think-body").textContent = le.step1.thinking;
      if (le.step1.thinking_meta) {
        $("live-s1-think-box").open = false;
        $("live-s1-think-box").classList.remove("think-live");
        $("live-s1-think-lbl").textContent = `Thought (${le.step1.thinking_meta.thinking_elapsed_sec}s, ${le.step1.thinking_meta.thinking_tokens} tok)`;
      }
    }
    if (le.step1?.answer) {
      $("live-s1-answer").textContent = le.step1.answer;
    }
    if (le.tool) {
      renderLiveToolBox(le.tool);
      $("live-s1-answer").classList.remove("cursor-blink");
    }
    if (le.active_phase === "step2" || le.step2?.thinking || le.step2?.answer) {
      $("live-step2-box").classList.remove("hidden");
      $("live-ep-phase").textContent = "STEP 2";
      $("live-s1-answer").classList.remove("cursor-blink");
      if (le.step2?.thinking) {
        $("live-s2-think-box").classList.remove("hidden");
        $("live-s2-think-body").textContent = le.step2.thinking;
        if (le.step2.thinking_meta) {
          $("live-s2-think-box").open = false;
          $("live-s2-think-box").classList.remove("think-live");
          $("live-s2-think-lbl").textContent = `Thought (${le.step2.thinking_meta.thinking_elapsed_sec}s, ${le.step2.thinking_meta.thinking_tokens} tok)`;
        }
      }
      if (le.step2?.answer) {
        $("live-s2-answer").textContent = le.step2.answer;
      }
    } else if (le.active_phase === "tool") {
      $("live-ep-phase").textContent = "TOOL";
    }
  }

  function renderLiveToolBox(tl) {
    const box = $("live-tool-box");
    if (!box || !tl) return;
    box.classList.remove("hidden");
    const src = String(tl.source || "?").toUpperCase();
    $("live-tool-head").textContent = tl.running ? `Tool (${src}) · Running…` : `Tool (${src}) · ${tl.ok ? "OK" : "Error"} (${tl.elapsed_sec ?? 0}s)`;
    const body = $("live-tool-body");
    if (tl.running) {
      body.textContent = `Query: ${tl.query || ""}`;
      $("live-tool-links").innerHTML = "";
    } else {
      body.textContent = `${tl.query || ""} — ${tl.ok ? (tl.evidence_preview || "") : (tl.error || "failed")}`;
      $("live-tool-links").innerHTML = (tl.urls || [])
        .map((u) =>
          /^https?:\/\//i.test(u)
            ? `<a href="${escapeHtml(u)}" target="_blank" rel="noopener noreferrer">${escapeHtml(u)}</a>`
            : `<span class="res-pill">${escapeHtml(u)}</span>`
        )
        .join("");
    }
  }

  function handleResearchStreamEvent(evt) {
    if (!evt || !evt.type) return;
    const t = evt.type;

    if (t === "snapshot" || t === "status") {
      if (evt.state) {
        const isLive = evt.state === "running" || evt.state === "stepping";
        $("research-live-dot")?.classList.toggle("hidden", !isLive);
        const badge = $("res-state-badge");
        if (badge) {
          badge.textContent = evt.state;
          badge.className = `res-state-badge state-${evt.state}`;
        }
        $("res-start-btn")?.classList.toggle("hidden", isLive);
        $("res-pause-btn")?.classList.toggle("hidden", !isLive);
        $("res-stop-now-btn")?.classList.toggle("hidden", !isLive);
        if ($("res-step-btn")) $("res-step-btn").disabled = isLive;
        if ($("res-watchdog-btn")) $("res-watchdog-btn").disabled = isLive;
        if ($("res-rollback-btn")) $("res-rollback-btn").disabled = isLive;
        if ($("res-reset-db-btn")) $("res-reset-db-btn").disabled = isLive;
      }
      if (evt.activity && $("res-activity")) {
        $("res-activity").textContent = evt.activity;
      }
      if (t === "snapshot") {
        state.liveEpisode = evt.live_episode || null;
        buildLiveEpisodeSkeleton(state.liveEpisode);
      }
      return;
    }

    if (t === "episode_start") {
      state.liveEpisode = {
        episode_id: evt.episode_id,
        question: evt.question,
        active_phase: "step1",
        step1: { thinking: "", answer: "" },
        tool: null,
        step2: { thinking: "", answer: "" },
      };
      buildLiveEpisodeSkeleton(state.liveEpisode);
      return;
    }

    if (t === "step_start") {
      const step = Number(evt.step || 1);
      if ($("live-ep-phase")) $("live-ep-phase").textContent = `STEP ${step}`;
      if (step === 2) {
        $("live-s1-answer")?.classList.remove("cursor-blink");
        $("live-step2-box")?.classList.remove("hidden");
      }
      return;
    }

    if (t === "think_delta") {
      const step = Number(evt.step || 1);
      const box = $(`live-s${step}-think-box`);
      const body = $(`live-s${step}-think-body`);
      if (box && body) {
        box.classList.remove("hidden");
        body.textContent += evt.text || "";
        body.scrollTop = body.scrollHeight;
      }
      return;
    }

    if (t === "think_done") {
      const step = Number(evt.step || 1);
      const box = $(`live-s${step}-think-box`);
      const lbl = $(`live-s${step}-think-lbl`);
      if (box && lbl) {
        box.open = false;
        box.classList.remove("think-live");
        const bud = evt.budget_hit ? " · budget" : "";
        lbl.textContent = `Thought (${evt.thinking_elapsed_sec ?? 0}s, ${evt.thinking_tokens ?? 0} tok${bud})`;
      }
      return;
    }

    if (t === "answer_delta") {
      const step = Number(evt.step || 1);
      const pre = $(`live-s${step}-answer`);
      if (pre) {
        pre.textContent += evt.text || "";
        pre.scrollTop = pre.scrollHeight;
      }
      return;
    }

    if (t === "tool_start") {
      $("live-s1-answer")?.classList.remove("cursor-blink");
      if ($("live-ep-phase")) $("live-ep-phase").textContent = `TOOL · ${String(evt.source || "").toUpperCase()}`;
      renderLiveToolBox({ source: evt.source, query: evt.query, running: true });
      return;
    }

    if (t === "tool_result") {
      renderLiveToolBox({ ...evt, running: false });
      return;
    }

    if (t === "step_update") {
      const step = Number(evt.step || 1);
      $(`live-s${step}-answer`)?.classList.remove("cursor-blink");
      const mEl = $("live-ep-metrics");
      if (mEl) {
        const parts = [`S${step} r_ext ${Number(evt.r_ext ?? 0).toFixed(2)}`];
        if (evt.online) {
          parts.push(`DA ${Number(evt.online.r_da ?? 0).toFixed(2)}`);
          parts.push(`5-HT ${Number(evt.online.r_5ht ?? 0).toFixed(2)}`);
        }
        mEl.textContent = parts.join(" · ");
        mEl.classList.remove("hidden");
      }
      if (evt.online) {
        loadOnlineState();
      }
      return;
    }

    if (t === "episode_done" || t === "episode_cancelled") {
      state.liveEpisode = null;
      buildLiveEpisodeSkeleton(null);
      loadResearchState();
      loadOnlineState();
      return;
    }

    if (t === "watchdog") {
      loadResearchState();
      const wd = evt.run || {};
      const wdMsg = wd.healthy ? "healthy" : wd.rolled_back ? `rolled back to ${wd.snapshot_name}` : "drift alert";
      showToast(`Watchdog: NLL ${wd.probe_nll} (drift ${wd.drift >= 0 ? "+" : ""}${wd.drift}) — ${wdMsg}`, !wd.healthy);
    }
  }

  function connectResearchStream() {
    if (state.researchEventSource) return;
    if (typeof EventSource === "undefined") return;
    setStreamBadge("stream: connecting…", "warn");
    const es = new EventSource("/api/research/stream", { withCredentials: true });
    state.researchEventSource = es;
    es.onopen = () => setStreamBadge("stream: live", "ok");
    es.onmessage = (e) => {
      try {
        handleResearchStreamEvent(JSON.parse(e.data));
      } catch (_) {}
    };
    es.onerror = () => {
      if (state.researchEventSource !== es) return;
      setStreamBadge("stream: reconnecting…", "warn");
    };
  }

  function setWorkspaceMode(mode) {
    state.workspaceMode = mode === "research" ? "research" : "chat";
    const isRes = state.workspaceMode === "research";
    $("mode-chat-btn").classList.toggle("active", !isRes);
    $("mode-research-btn").classList.toggle("active", isRes);
    $("chat-workspace").classList.toggle("hidden", isRes);
    $("research-workspace").classList.toggle("hidden", !isRes);
    $("chat-title").classList.toggle("hidden", isRes);
    if (isRes) {
      connectResearchStream();
      loadResearchState();
    } else {
      disconnectResearchStream();
    }
  }

  function setResearchSubtab(sub) {
    state.researchSubtab = sub;
    document.querySelectorAll(".res-subtab").forEach((b) => {
      b.classList.toggle("active", b.dataset.subtab === sub);
    });
    ["episodes", "frontier", "findings", "safety"].forEach((k) => {
      $(`res-pane-${k}`)?.classList.toggle("hidden", k !== sub);
    });
  }

  async function loadResearchState() {
    if (state.researchPolling) return;
    state.researchPolling = true;
    try {
      const data = await api("/api/research");
      state.researchState = data;
      renderResearchState(data);
    } catch (_) {
    } finally {
      state.researchPolling = false;
    }
  }

  function syncResearchConfigForm(data) {
    const cfg = data.config || {};
    const packs = data.seed_packs || [];
    const sel = $("res-pack-select");
    if (sel && packs.length > 0) {
      const curOpts = Array.from(sel.options).map((o) => o.value).join(",");
      const nextOpts = packs.map((p) => p.pack_id).join(",");
      if (curOpts !== nextOpts) {
        sel.innerHTML = packs
          .map((p) => `<option value="${escapeHtml(p.pack_id)}">${escapeHtml(p.name)} — ${escapeHtml(p.field)}</option>`)
          .join("");
      }
      sel.value = cfg.active_pack || packs[0].pack_id;
    }
    const enabled = new Set(cfg.enabled_sources || []);
    document.querySelectorAll(".res-src-cb").forEach((cb) => {
      cb.checked = enabled.has(cb.value);
    });
    if ($("res-max-ep")) $("res-max-ep").value = cfg.max_episodes_per_run ?? 0;
    if ($("res-pause-sec")) $("res-pause-sec").value = cfg.pause_between_episodes_sec ?? 2.5;
    if ($("res-max-depth")) $("res-max-depth").value = cfg.max_frontier_depth ?? 3;
    if ($("res-opt3-after")) $("res-opt3-after").value = cfg.option3_graduate_after_verified ?? 5;
    if ($("res-wd-every")) $("res-wd-every").value = cfg.watchdog_every ?? 10;
    if ($("res-wd-drift")) $("res-wd-drift").value = cfg.watchdog_nll_max_drift ?? 0.65;
    if ($("res-auto-opt3")) $("res-auto-opt3").checked = Boolean(cfg.auto_graduate_option3);
    if ($("res-heldout-check")) $("res-heldout-check").checked = Boolean(cfg.held_out_prediction_check);
    if ($("res-think-on")) $("res-think-on").checked = Boolean(cfg.enable_thinking);
  }

  function renderResearchState(data) {
    if (!data) return;
    const isRunning = data.state === "running" || data.state === "stepping";
    $("research-live-dot")?.classList.toggle("hidden", !isRunning);

    const badge = $("res-state-badge");
    badge.textContent = data.state || "idle";
    badge.className = `res-state-badge state-${data.state || "idle"}`;
    $("res-activity").textContent = data.activity || "Idle";

    $("res-start-btn").classList.toggle("hidden", isRunning);
    $("res-pause-btn").classList.toggle("hidden", !isRunning);
    $("res-stop-now-btn").classList.toggle("hidden", !isRunning);
    $("res-step-btn").disabled = isRunning;
    $("res-watchdog-btn").disabled = isRunning;
    $("res-rollback-btn").disabled = isRunning;
    $("res-reset-db-btn").disabled = isRunning;

    if (data.active_pack) {
      $("res-pack-desc").textContent = data.active_pack.description || "";
    }
    if (!state.researchDirty) {
      syncResearchConfigForm(data);
    }

    const st = data.stats || {};
    $("res-stat-episodes").textContent = String(st.episodes_total ?? 0);
    $("res-stat-verified").textContent = `${st.verified_findings ?? 0} / ${st.findings_total ?? 0}`;
    $("res-stat-rext").textContent = Number(st.avg_r_ext ?? 0).toFixed(2);
    $("res-stat-queued").textContent = String(st.frontier_queued ?? 0);
    const wdBase = data.watchdog?.baseline_nll;
    const lastWd = (data.watchdog?.runs || [])[0];
    $("res-stat-watchdog").textContent =
      lastWd != null
        ? `${lastWd.drift >= 0 ? "+" : ""}${lastWd.drift} (${lastWd.healthy ? "ok" : "drift"})`
        : wdBase != null
          ? `base ${wdBase}`
          : "—";

    // Episodes feed (fingerprint-gated + preserves open <details> reasoning traces across polls)
    const eps = data.episodes || [];
    const epSig = JSON.stringify(eps);
    const epList = $("res-episodes-list");
    if (epSig !== state.resRenderSig.episodes) {
      state.resRenderSig.episodes = epSig;
      const openTraceIds = new Set(
        Array.from(epList.querySelectorAll("details.think-box[open][data-ep-id]")).map((el) => el.dataset.epId)
      );
      if (!eps.length) {
        epList.innerHTML = `<p class="muted small" style="padding:12px;">No episodes yet for this specialized pack. Click <strong>Step (1 Episode)</strong> or <strong>Start Autonomous Loop</strong> to begin.</p>`;
      } else {
        epList.innerHTML = eps
          .map((ep) => {
            const s1 = ep.step1 || {};
            const tl = ep.tool || {};
            const s2 = ep.step2 || {};
            const v = ep.verifier || {};
            const ol = ep.online || {};
            const stCls = ep.status === "verified" ? "ok" : ep.status === "tool_error" ? "err" : "warn";
            const urlsHtml = (tl.urls || [])
              .map((u) => {
                if (/^https?:\/\//i.test(u)) {
                  return `<a href="${escapeHtml(u)}" target="_blank" rel="noopener noreferrer">${escapeHtml(u)}</a>`;
                }
                return `<span class="res-pill">${escapeHtml(u)}</span>`;
              })
              .join("");
            const extraBadges = [];
            if (v.nll_gain !== null && v.nll_gain !== undefined) {
              extraBadges.push(`<span class="res-pill ${v.nll_gain > 0 ? "ok" : "warn"}">ΔNLL ${v.nll_gain >= 0 ? "+" : ""}${v.nll_gain}</span>`);
            }
            if (v.python_passed !== null && v.python_passed !== undefined) {
              extraBadges.push(`<span class="res-pill ${v.python_passed ? "ok" : "err"}">Python ${v.python_passed ? "PASS" : "FAIL"}</span>`);
            }
            if (v.graduated_option3) {
              extraBadges.push(`<span class="res-pill ok">Graduated → Option 3</span>`);
            }
            const openAttr = openTraceIds.has(String(ep.id)) ? " open" : "";
            const thinkHtml =
              s1.thinking || s2.thinking
                ? `<details class="think-box" data-ep-id="${escapeHtml(ep.id)}"${openAttr}><summary>Internal Reasoning Trace</summary><div class="think-body">${escapeHtml(
                    [s1.thinking ? `[Step 1]\n${s1.thinking}` : "", s2.thinking ? `[Step 2]\n${s2.thinking}` : ""].filter(Boolean).join("\n\n")
                  )}</div></details>`
                : "";
            return (
              `<div class="res-card">` +
              `<div class="res-card-head">` +
              `<div class="res-card-title">${escapeHtml(ep.question)}</div>` +
              `<div class="res-badges">` +
              `<span class="res-pill ${stCls}">${escapeHtml(ep.status)}</span>` +
              `<span class="res-pill">${escapeHtml((tl.source || "?").toUpperCase())}</span>` +
              `<span class="res-pill">r_ext ${Number(s2.r_ext ?? 0).toFixed(2)}</span>` +
              `<span class="res-pill">DA ${Number(ol.r_da ?? 0).toFixed(2)} · 5-HT ${Number(ol.r_5ht ?? 0).toFixed(2)}</span>` +
              extraBadges.join("") +
              `</div></div>` +
              thinkHtml +
              `<div class="res-section"><strong>Prediction</strong>${escapeHtml(s1.prediction || "—")}</div>` +
              `<div class="res-section"><strong>Tool (${escapeHtml((tl.source || "").toUpperCase())})</strong><code>${escapeHtml(tl.query || "")}</code> — ${escapeHtml(tl.ok ? tl.evidence_preview || "" : tl.error || "failed")}</div>` +
              (urlsHtml ? `<div class="res-links">${urlsHtml}</div>` : "") +
              `<div class="res-section"><strong>Direct Result (${escapeHtml(s2.verdict || "REFINED")})</strong>${escapeHtml(s2.direct_result || "—")}</div>` +
              `<div class="muted small">Step #${ol.online_steps || 0} · t+1 ${ol.t1_eval_ran ? "ran" : "skip"} · open ${ol.open_mean ?? "—"} · ${ep.elapsed_sec}s</div>` +
              `</div>`
            );
          })
          .join("");
      }
    }

    // Frontier list (fingerprint-gated)
    const frontier = data.frontier || [];
    const frSig = JSON.stringify(frontier);
    if (frSig !== state.resRenderSig.frontier) {
      state.resRenderSig.frontier = frSig;
      const fList = $("res-frontier-list");
      if (!frontier.length) {
        fList.innerHTML = `<p class="muted small">Frontier is empty.</p>`;
      } else {
        fList.innerHTML = frontier
          .map((q) => {
            const stCls = q.status === "active" ? "ok" : q.status === "queued" ? "warn" : "";
            return (
              `<div class="res-card">` +
              `<div class="res-card-head">` +
              `<div class="res-card-title">${escapeHtml(q.question)}</div>` +
              `<div class="res-badges">` +
              `<span class="res-pill ${stCls}">${escapeHtml(q.status)}</span>` +
              `<span class="res-pill">prio ${q.priority}</span>` +
              `<span class="res-pill">depth ${q.depth}</span>` +
              (q.surprisal_est != null ? `<span class="res-pill">surp ${q.surprisal_est}</span>` : "") +
              (q.status !== "active"
                ? `<button type="button" class="conv-mini-btn del res-del-frontier" data-fid="${escapeHtml(q.id)}" title="Remove">✕</button>`
                : "") +
              `</div></div></div>`
            );
          })
          .join("");
      }
    }

    // Findings notebook (fingerprint-gated)
    const findings = data.findings || [];
    const fnSig = JSON.stringify(findings);
    if (fnSig !== state.resRenderSig.findings) {
      state.resRenderSig.findings = fnSig;
      const fnList = $("res-findings-list");
      if (!findings.length) {
        fnList.innerHTML = `<p class="muted small">No findings recorded yet for this pack.</p>`;
      } else {
        fnList.innerHTML = findings
          .map((f) => {
            const urlsHtml = (f.evidence_urls || [])
              .map((u) =>
                /^https?:\/\//i.test(u)
                  ? `<a href="${escapeHtml(u)}" target="_blank" rel="noopener noreferrer">${escapeHtml(u)}</a>`
                  : `<span class="res-pill">${escapeHtml(u)}</span>`
              )
              .join("");
            return (
              `<div class="res-card">` +
              `<div class="res-card-head">` +
              `<div class="res-card-title">${escapeHtml(f.question)}</div>` +
              `<div class="res-badges">` +
              `<span class="res-pill ${f.verified ? "ok" : "warn"}">${f.verified ? "VERIFIED" : "UNVERIFIED"}</span>` +
              `<span class="res-pill">${escapeHtml(f.verdict)}</span>` +
              `<span class="res-pill">r_ext ${f.r_ext}</span>` +
              `</div></div>` +
              `<div class="res-section"><strong>Direct Result</strong>${escapeHtml(f.direct_result)}</div>` +
              (urlsHtml ? `<div class="res-links">${urlsHtml}</div>` : "") +
              `</div>`
            );
          })
          .join("");
      }
    }

    // Safety pane: Snapshots, Watchdog, Local Docs (fingerprint-gated)
    const snaps = data.snapshots || [];
    const wds = data.watchdog?.runs || [];
    const ldocs = data.local_docs || [];
    const safeSig = JSON.stringify({ snaps, wds, ldocs, isRunning, dir: data.local_docs_dir || "" });
    if (safeSig !== state.resRenderSig.safety) {
      state.resRenderSig.safety = safeSig;
      $("res-snapshots-list").innerHTML = snaps.length
        ? snaps
            .map(
              (s) =>
                `<div class="res-mini-item">` +
                `<span><code>${escapeHtml(s.snapshot_dir)}</code> · step ${s.online_steps} · ${escapeHtml(s.tag)} ${s.healthy ? "✓" : ""} ${s.active ? "(active)" : ""}</span>` +
                `<button type="button" class="btn btn-ghost btn-sm res-snap-rb" data-snap="${escapeHtml(s.snapshot_dir)}" ${isRunning ? "disabled" : ""}>Restore</button>` +
                `</div>`
            )
            .join("")
        : `<span class="muted small">No saved online snapshots yet.</span>`;

      $("res-watchdog-list").innerHTML = wds.length
        ? wds
            .map(
              (w) =>
                `<div class="res-mini-item">` +
                `<span>Ep #${w.episode_num} · NLL ${w.probe_nll} (drift ${w.drift >= 0 ? "+" : ""}${w.drift})</span>` +
                `<span class="res-pill ${w.healthy ? "ok" : "err"}">${w.rolled_back ? "ROLLED BACK" : w.healthy ? "HEALTHY" : "ALERT"}</span>` +
                `</div>`
            )
            .join("")
        : `<span class="muted small">No watchdog runs yet.</span>`;

      $("res-local-dir").textContent = data.local_docs_dir || "";
      $("res-local-docs-list").innerHTML = ldocs.length
        ? ldocs
            .map(
              (d) =>
                `<div class="res-mini-item"><code>${escapeHtml(d.path)}</code><span class="muted">${d.size_kb} KB</span></div>`
            )
            .join("")
        : `<span class="muted small">Drop .md, .txt, .py, .tex, or .pdf files into this folder to enable local research.</span>`;
    }
  }

  function readResearchConfigForm() {
    const sources = Array.from(document.querySelectorAll(".res-src-cb"))
      .filter((cb) => cb.checked)
      .map((cb) => cb.value);
    return {
      active_pack: $("res-pack-select").value,
      enabled_sources: sources,
      max_episodes_per_run: parseInt($("res-max-ep").value, 10),
      pause_between_episodes_sec: parseFloat($("res-pause-sec").value),
      max_frontier_depth: parseInt($("res-max-depth").value, 10),
      option3_graduate_after_verified: parseInt($("res-opt3-after").value, 10),
      watchdog_every: parseInt($("res-wd-every").value, 10),
      watchdog_nll_max_drift: parseFloat($("res-wd-drift").value),
      auto_graduate_option3: $("res-auto-opt3").checked,
      held_out_prediction_check: $("res-heldout-check").checked,
      enable_thinking: $("res-think-on").checked,
    };
  }

  async function applyResearchConfig() {
    const payload = readResearchConfigForm();
    if (!payload.enabled_sources.length) {
      showToast("Keep at least one research source enabled.", true);
      return;
    }
    const numKeys = [
      "max_episodes_per_run",
      "pause_between_episodes_sec",
      "max_frontier_depth",
      "option3_graduate_after_verified",
      "watchdog_every",
      "watchdog_nll_max_drift",
    ];
    for (const k of numKeys) {
      if (!Number.isFinite(payload[k])) {
        showToast(`Please enter a valid number for ${k}`, true);
        return;
      }
    }
    try {
      const updated = await api("/api/research/config", {
        method: "PATCH",
        body: JSON.stringify(payload),
      });
      state.researchState = updated;
      state.researchDirty = false;
      renderResearchState(updated);
      showToast(`Research config saved (${updated.active_pack?.name || payload.active_pack})`);
    } catch (err) {
      showToast(err.message || "Failed to update research config", true);
    }
  }

  // ---------- Settings Drawer ----------
  function syncSettingsForm(conv) {
    const s = { ...state.defaults, ...(conv?.settings || {}) };
    $("set-system-prompt").value =
      conv && conv.system_prompt !== undefined ? conv.system_prompt : state.defaults.system_prompt;
    $("set-temperature").value = s.temperature;
    $("val-temperature").textContent = String(s.temperature);
    $("set-top-p").value = s.top_p;
    $("val-top-p").textContent = String(s.top_p);
    $("set-top-k").value = s.top_k;
    $("set-max-tokens").value = s.max_tokens;
    $("set-rep-penalty").value = s.repetition_penalty ?? 1.2;
    $("set-state-stream").value = s.state_stream ?? 0;
    $("set-block-size").value = s.block_size ?? 1024;
    $("set-kv-refill").value = s.kv_refill ?? 512;
    $("set-enable-thinking").checked = Boolean(s.enable_thinking);
    $("set-thinking-budget").value = s.thinking_budget ?? 512;
    syncComposerThinkBtn(Boolean(s.enable_thinking));
  }

  function readSettingsForm() {
    return {
      system_prompt: $("set-system-prompt").value,
      temperature: parseFloat($("set-temperature").value),
      top_p: parseFloat($("set-top-p").value),
      top_k: parseInt($("set-top-k").value, 10) || 20,
      max_tokens: parseInt($("set-max-tokens").value, 10) || 512,
      repetition_penalty: parseFloat($("set-rep-penalty").value) || 1.2,
      state_stream: parseInt($("set-state-stream").value, 10) || 0,
      block_size: parseInt($("set-block-size").value, 10) || 1024,
      kv_refill: parseInt($("set-kv-refill").value, 10) || 512,
      enable_thinking: $("set-enable-thinking").checked,
      thinking_budget: parseInt($("set-thinking-budget").value, 10) || 512,
    };
  }

  async function saveCurrentSettings() {
    if (!state.activeConvId) return;
    const vals = readSettingsForm();
    const { system_prompt, ...genSettings } = vals;
    await api(`/api/conversations/${state.activeConvId}`, {
      method: "PATCH",
      body: JSON.stringify({ system_prompt, settings: genSettings }),
    });
    if (state.activeConv) {
      state.activeConv.system_prompt = system_prompt;
      state.activeConv.settings = genSettings;
    }
    showToast("Settings saved to this chat");
  }

  // ---------- Messages & Streaming ----------
  function renderMessages(messages) {
    const container = $("messages");
    if (!messages.length) {
      container.innerHTML =
        `<div id="empty-state" class="empty-state">` +
        `<div class="logo-dot logo-lg"></div>` +
        `<h3>SixEyes 9B5.1 Sparse Distill</h3>` +
        `<p class="muted">Private chat interface running directly on your RunPod GPU pod. Conversations are saved to SQLite on persistent storage.</p>` +
        `</div>`;
      return;
    }
    container.innerHTML = "";
    messages.forEach((m, idx) => {
      const isLastAssistant = m.role === "assistant" && idx === messages.length - 1;
      container.appendChild(createMessageNode(m, { isLastAssistant }));
    });
    scrollToBottom();
  }

  function renderThinkingCard(thinking, thinkingMeta, { isLive = false } = {}) {
    if (!thinking) return "";
    const tm = thinkingMeta || {};
    let label = "Thinking";
    if (isLive) {
      label = "Thinking…";
    } else if (tm.thinking_elapsed_sec || tm.thinking_tokens) {
      const tSec = tm.thinking_elapsed_sec ? `${tm.thinking_elapsed_sec}s` : "";
      const tTok = tm.thinking_tokens ? `${tm.thinking_tokens} tok` : "";
      const bud = tm.budget_hit ? " · budget limit" : "";
      const detail = [tSec, tTok].filter(Boolean).join(", ");
      label = detail ? `Thought (${detail}${bud})` : "Thinking";
    }
    const openAttr = isLive ? " open" : "";
    const liveCls = isLive ? " think-live" : "";
    return (
      `<details class="think-box${liveCls}"${openAttr}>` +
      `<summary>${escapeHtml(label)}</summary>` +
      `<div class="think-body">${escapeHtml(thinking)}</div></details>`
    );
  }

  function renderAssistantHtml(content, thinking, thinkingMeta, { isThinkingLive = false } = {}) {
    const thinkHtml = renderThinkingCard(thinking, thinkingMeta, { isLive: isThinkingLive });
    return thinkHtml + renderMarkdown(content || "");
  }

  function formatStats(meta) {
    const st = meta && meta.stats;
    if (!st || !st.tokens_generated) return "";
    const parts = [];
    if (st.tokens_per_sec) parts.push(`${st.tokens_per_sec} tok/s`);
    parts.push(`${st.tokens_generated} tok`);
    if (st.thinking_tokens) parts.push(`${st.thinking_tokens} think`);
    if (meta.online_telemetry && meta.online_telemetry.online_steps) {
      parts.push(`online #${meta.online_telemetry.online_steps}`);
    }
    if (meta.stopped) parts.push("stopped");
    return parts.join(" · ");
  }

  function createMessageNode(m, { isLastAssistant = false, streaming = false } = {}) {
    const row = document.createElement("div");
    row.className = `msg-row ${m.role}`;
    if (m.id) row.dataset.msgId = String(m.id);

    const bubble = document.createElement("div");
    bubble.className = m.role === "assistant" ? "msg-bubble md" : "msg-bubble";
    if (m.role === "assistant") {
      bubble.innerHTML = renderAssistantHtml(
        m.content || "",
        m.meta?.thinking || "",
        m.meta?.thinking_meta || null
      );
      if (streaming) bubble.classList.add("cursor-blink");
    } else {
      bubble.textContent = m.content || "";
    }
    row.appendChild(bubble);

    const meta = document.createElement("div");
    meta.className = "msg-meta";

    const statsText = formatStats(m.meta);
    if (statsText) {
      const sp = document.createElement("span");
      sp.textContent = statsText;
      meta.appendChild(sp);
    }

    if (!streaming) {
      const copyBtn = document.createElement("button");
      copyBtn.type = "button";
      copyBtn.className = "msg-action-btn";
      copyBtn.textContent = "Copy";
      copyBtn.addEventListener("click", () => {
        navigator.clipboard.writeText(m.content || "");
        copyBtn.textContent = "Copied";
        setTimeout(() => (copyBtn.textContent = "Copy"), 1200);
      });
      meta.appendChild(copyBtn);

      if (m.role === "user" && m.id) {
        const editBtn = document.createElement("button");
        editBtn.type = "button";
        editBtn.className = "msg-action-btn";
        editBtn.textContent = "Edit";
        editBtn.addEventListener("click", () => editAndResend(m));
        meta.appendChild(editBtn);
      }

      if (isLastAssistant) {
        const regenBtn = document.createElement("button");
        regenBtn.type = "button";
        regenBtn.className = "msg-action-btn";
        regenBtn.textContent = "Regenerate";
        regenBtn.addEventListener("click", () => sendMessage({ regenerate: true }));
        meta.appendChild(regenBtn);
      }
    }

    row.appendChild(meta);
    return row;
  }

  function scrollToBottom() {
    const el = $("messages");
    el.scrollTop = el.scrollHeight;
  }

  function setGeneratingUI(active) {
    state.generating = active;
    $("send-btn").classList.toggle("hidden", active);
    $("stop-btn").classList.toggle("hidden", !active);
    $("chat-input").disabled = active;
    $("online-save-btn").disabled = active;
    $("online-reset-btn").disabled = active;
    $("online-apply-btn").disabled = active;
  }

  async function editAndResend(msg) {
    if (state.generating) return;
    const edited = window.prompt("Edit message and regenerate from here:", msg.content);
    if (edited === null || !edited.trim()) return;
    await sendMessage({ text: edited.trim(), editMessageId: msg.id });
  }

  async function sendMessage({ text = null, regenerate = false, editMessageId = null } = {}) {
    if (state.generating) return;
    if (!state.activeConvId) {
      await createNewConversation();
    }

    if (!regenerate) {
      const raw = text !== null ? text : $("chat-input").value;
      text = raw.trim();
      if (!text) return;
      $("chat-input").value = "";
      autoResizeTextarea();
    }

    if (state.modelStatus && state.modelStatus.state !== "ready") {
      showToast(`Model is still ${state.modelStatus.state}: ${state.modelStatus.stage}`, true);
      return;
    }

    const container = $("messages");
    const empty = $("empty-state");
    if (empty) empty.remove();

    if (regenerate && container.lastElementChild?.classList.contains("assistant")) {
      container.lastElementChild.remove();
    }

    if (!regenerate && editMessageId == null) {
      container.appendChild(
        createMessageNode({ role: "user", content: text }, { streaming: true })
      );
    }

    const asstNode = createMessageNode(
      { role: "assistant", content: "" },
      { streaming: true }
    );
    const asstBubble = asstNode.querySelector(".msg-bubble");
    container.appendChild(asstNode);
    scrollToBottom();

    const gen = readSettingsForm();
    const payload = {
      ...gen,
      regenerate,
      ...(regenerate ? {} : { message: text }),
      ...(editMessageId != null ? { edit_message_id: editMessageId } : {}),
    };

    setGeneratingUI(true);
    state.abortController = new AbortController();
    let accText = "";
    let accThink = "";
    let thinkMeta = null;

    // Separate live containers so updating answer deltas never collapses an expanded thinking <details>
    asstBubble.innerHTML = '<div class="stream-think-slot"></div><div class="stream-answer-slot"></div>';
    const thinkSlot = asstBubble.querySelector(".stream-think-slot");
    const answerSlot = asstBubble.querySelector(".stream-answer-slot");

    try {
      const res = await fetch(`/api/conversations/${state.activeConvId}/chat`, {
        method: "POST",
        credentials: "same-origin",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: state.abortController.signal,
      });

      if (res.status === 401) {
        showLogin();
        return;
      }
      if (!res.ok) {
        let msg = `Error (${res.status})`;
        try {
          const err = await res.json();
          msg = err.detail || msg;
        } catch (_) {}
        throw new Error(msg);
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");

        let nlIdx;
        while ((nlIdx = buffer.indexOf("\n\n")) !== -1) {
          const frame = buffer.slice(0, nlIdx).trim();
          buffer = buffer.slice(nlIdx + 2);
          if (!frame || frame.startsWith(":")) continue;

          for (const line of frame.split("\n")) {
            if (!line.startsWith("data:")) continue;
            const jsonStr = line.slice(5).trim();
            if (!jsonStr) continue;
            const evt = JSON.parse(jsonStr);

            if (evt.type === "start") {
              if (evt.title) {
                $("chat-title").textContent = evt.title;
              }
            } else if (evt.type === "think_delta") {
              accThink += evt.text || "";
              thinkSlot.innerHTML = renderThinkingCard(accThink, thinkMeta, { isLive: true });
              scrollToBottom();
            } else if (evt.type === "think_done") {
              thinkMeta = {
                thinking_tokens: evt.thinking_tokens,
                thinking_elapsed_sec: evt.thinking_elapsed_sec,
                budget_hit: evt.budget_hit,
              };
              thinkSlot.innerHTML = renderThinkingCard(accThink, thinkMeta, { isLive: false });
              scrollToBottom();
            } else if (evt.type === "delta") {
              accText += evt.text || "";
              answerSlot.innerHTML = renderMarkdown(accText);
              scrollToBottom();
            } else if (evt.type === "online_update") {
              if (evt.online) {
                state.onlineState = evt.online;
                renderOnlineTelemetry(evt.online);
                if (!state.onlineDirty) syncOnlineConfigForm(evt.online);
              }
            } else if (evt.type === "online_error") {
              showToast(`Online update skipped: ${evt.error}`, true);
            } else if (evt.type === "error") {
              throw new Error(evt.error || "Generation failed");
            }
          }
        }
      }
    } catch (err) {
      if (err.name !== "AbortError") {
        showToast(err.message || "Generation failed", true);
      }
    } finally {
      if (state.stopFallbackTimer) {
        clearTimeout(state.stopFallbackTimer);
        state.stopFallbackTimer = null;
      }
      setGeneratingUI(false);
      state.abortController = null;
      await refreshConversations();
      if (state.activeConvId) {
        await openConversation(state.activeConvId);
      }
      $("chat-input").focus();
    }
  }

  async function stopGeneration() {
    try {
      await api("/api/chat/stop", { method: "POST" });
    } catch (_) {}
    // Allow server to flush & persist partial reply to SQLite before forcing abort if stalled
    if (state.abortController && !state.stopFallbackTimer) {
      state.stopFallbackTimer = setTimeout(() => {
        state.stopFallbackTimer = null;
        if (state.abortController) {
          state.abortController.abort();
        }
      }, 3000);
    }
  }

  // ---------- Export / Import ----------
  function exportChats() {
    window.location.href = "/api/export";
  }

  async function importChatsFromFile(file) {
    try {
      const text = await file.text();
      const parsed = JSON.parse(text);
      const res = await api("/api/import", {
        method: "POST",
        body: JSON.stringify(parsed),
      });
      showToast(`Imported ${res.imported} chat(s) (${res.skipped} skipped)`);
      await refreshConversations();
      if (state.conversations.length > 0 && !state.activeConvId) {
        await openConversation(state.conversations[0].id);
      }
    } catch (err) {
      showToast(`Import failed: ${err.message}`, true);
    }
  }

  // ---------- Mobile Sidebar & Textarea ----------
  function openMobileSidebar() {
    $("sidebar").classList.add("open");
    $("sidebar-backdrop").classList.remove("hidden");
  }

  function closeMobileSidebar() {
    $("sidebar").classList.remove("open");
    $("sidebar-backdrop").classList.add("hidden");
  }

  function autoResizeTextarea() {
    const el = $("chat-input");
    el.style.height = "auto";
    el.style.height = Math.min(el.scrollHeight, 200) + "px";
  }

  // ---------- Event Wiring ----------
  function wireEvents() {
    $("login-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      $("login-error").classList.add("hidden");
      $("login-submit").disabled = true;
      try {
        const res = await api("/api/auth/login", {
          method: "POST",
          body: JSON.stringify({
            username: $("login-username").value,
            password: $("login-password").value,
            remember: $("login-remember").checked,
          }),
        });
        $("login-password").value = "";
        await showApp(res.username);
      } catch (err) {
        $("login-error").textContent = err.message || "Login failed";
        $("login-error").classList.remove("hidden");
      } finally {
        $("login-submit").disabled = false;
      }
    });

    $("logout-btn").addEventListener("click", async () => {
      await api("/api/auth/logout", { method: "POST" }).catch(() => {});
      state.activeConvId = null;
      state.activeConv = null;
      showLogin(true);
    });

    $("new-chat-btn").addEventListener("click", createNewConversation);

    let searchDebounce = null;
    $("search-input").addEventListener("input", (e) => {
      state.searchQuery = e.target.value;
      clearTimeout(searchDebounce);
      searchDebounce = setTimeout(refreshConversations, 180);
    });

    $("conv-list").addEventListener("click", (e) => {
      const item = e.target.closest(".conv-item");
      if (!item) return;
      const cid = item.dataset.id;
      const conv = state.conversations.find((c) => c.id === cid);
      if (e.target.closest(".rename")) {
        e.stopPropagation();
        renameConversation(cid, conv?.title);
      } else if (e.target.closest(".del")) {
        e.stopPropagation();
        deleteConversation(cid);
      } else {
        if (state.generating) {
          showToast("Wait for the current reply to finish or click Stop first.", true);
          return;
        }
        openConversation(cid);
      }
    });

    $("chat-title").addEventListener("click", () => {
      if (state.activeConvId && state.activeConv) {
        renameConversation(state.activeConvId, state.activeConv.title);
      }
    });

    $("chat-form").addEventListener("submit", (e) => {
      e.preventDefault();
      sendMessage();
    });

    $("chat-input").addEventListener("input", autoResizeTextarea);
    $("chat-input").addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        sendMessage();
      }
    });

    $("stop-btn").addEventListener("click", stopGeneration);

    // Delegate code block copy button clicks
    $("messages").addEventListener("click", (e) => {
      const btn = e.target.closest(".copy-code-btn");
      if (!btn) return;
      const code = btn.closest(".code-block")?.querySelector("pre code")?.textContent || "";
      navigator.clipboard.writeText(code);
      btn.textContent = "Copied";
      setTimeout(() => (btn.textContent = "Copy"), 1200);
    });

    $("export-btn").addEventListener("click", exportChats);
    $("import-btn").addEventListener("click", () => $("import-file-input").click());
    $("import-file-input").addEventListener("change", (e) => {
      const f = e.target.files?.[0];
      if (f) importChatsFromFile(f);
      e.target.value = "";
    });

    $("settings-toggle-btn").addEventListener("click", () => {
      $("settings-drawer").classList.toggle("hidden");
    });
    $("settings-close-btn").addEventListener("click", () => {
      $("settings-drawer").classList.add("hidden");
    });

    // Drawer tab switching
    ["tab-hp-btn", "tab-online-btn", "tab-chat-btn"].forEach((btnId) => {
      $(btnId).addEventListener("click", () => {
        const which = $(btnId).dataset.tab;
        $("tab-hp-btn").classList.toggle("active", which === "hp");
        $("tab-online-btn").classList.toggle("active", which === "online");
        $("tab-chat-btn").classList.toggle("active", which === "chat");
        $("tab-hp").classList.toggle("hidden", which !== "hp");
        $("tab-online").classList.toggle("hidden", which !== "online");
        $("tab-chat").classList.toggle("hidden", which !== "chat");
      });
    });

    // Online RL / NTP form wiring
    $("ol-rl-mode").addEventListener("change", (e) => {
      state.onlineDirty = true;
      const mode = e.target.value;
      $("ol-option3-toggle").checked = mode === "option3";
      $("ol-max-prot").disabled = mode !== "option3";
    });
    $("ol-option3-toggle").addEventListener("change", (e) => {
      state.onlineDirty = true;
      if (e.target.checked) {
        $("ol-rl-mode").value = "option3";
      } else if ($("ol-rl-mode").value === "option3") {
        $("ol-rl-mode").value = "option2";
      }
      $("ol-max-prot").disabled = $("ol-rl-mode").value !== "option3";
    });
    $("ol-ntp-weight").addEventListener("input", (e) => {
      state.onlineDirty = true;
      $("ol-ntp-weight-num").value = e.target.value;
    });
    $("ol-ntp-weight-num").addEventListener("input", (e) => {
      state.onlineDirty = true;
      const v = parseFloat(e.target.value);
      if (!Number.isNaN(v)) $("ol-ntp-weight").value = Math.min(2.0, v);
    });
    $("ol-ntp-enabled").addEventListener("change", () => { state.onlineDirty = true; });
    $("ol-ntp-signal-gated").addEventListener("change", () => { state.onlineDirty = true; });
    $("ol-da-manual-on").addEventListener("change", (e) => {
      state.onlineDirty = true;
      const on = e.target.checked;
      $("ol-da-ratio").disabled = !on;
      $("ol-da-ratio-num").disabled = !on;
      updateDaRatioHint(on, $("ol-da-ratio-num").value);
    });
    $("ol-da-ratio").addEventListener("input", (e) => {
      state.onlineDirty = true;
      $("ol-da-ratio-num").value = e.target.value;
      updateDaRatioHint($("ol-da-manual-on").checked, e.target.value);
    });
    $("ol-da-ratio-num").addEventListener("input", (e) => {
      state.onlineDirty = true;
      const v = parseFloat(e.target.value);
      if (!Number.isNaN(v)) {
        $("ol-da-ratio").value = Math.max(0, Math.min(1, v));
        updateDaRatioHint($("ol-da-manual-on").checked, v);
      }
    });
    ["ol-lr", "ol-surprise-target", "ol-intrinsic-cap", "ol-cross-turn-weight", "ol-autosave", "ol-open-target", "ol-open-sigma", "ol-max-prot", "ol-max-tok", "ol-ext-weight", "ol-ext-slot-gate"].forEach((id) => {
      if (!$(id)) return;
      $(id).addEventListener("input", () => { state.onlineDirty = true; });
      $(id).addEventListener("change", () => { state.onlineDirty = true; });
    });
    $("online-apply-btn").addEventListener("click", applyOnlineConfig);
    $("online-save-btn").addEventListener("click", saveOnlineWeights);
    $("online-reset-btn").addEventListener("click", resetOnlineWeights);

    // Workspace mode switch & Autonomous Research Agent controls
    $("mode-chat-btn").addEventListener("click", () => setWorkspaceMode("chat"));
    $("mode-research-btn").addEventListener("click", () => setWorkspaceMode("research"));
    document.querySelectorAll(".res-subtab").forEach((btn) => {
      btn.addEventListener("click", () => setResearchSubtab(btn.dataset.subtab));
    });
    ["res-pack-select", "res-max-ep", "res-pause-sec", "res-max-depth", "res-opt3-after", "res-wd-every", "res-wd-drift", "res-auto-opt3", "res-heldout-check", "res-think-on"].forEach((id) => {
      if (!$(id)) return;
      $(id).addEventListener("input", () => { state.researchDirty = true; });
      $(id).addEventListener("change", () => { state.researchDirty = true; });
    });
    $("res-pack-select").addEventListener("change", (e) => {
      const chosen = (state.researchState?.seed_packs || []).find((p) => p.pack_id === e.target.value);
      if (chosen && $("res-pack-desc")) {
        $("res-pack-desc").textContent = chosen.description || "";
      }
    });
    document.querySelectorAll(".res-src-cb").forEach((cb) => {
      cb.addEventListener("change", () => { state.researchDirty = true; });
    });
    $("res-apply-cfg-btn").addEventListener("click", applyResearchConfig);
    $("res-start-btn").addEventListener("click", async () => {
      try {
        const res = await api("/api/research/start", { method: "POST" });
        state.researchState = res;
        renderResearchState(res);
        showToast("Autonomous research loop started");
      } catch (err) {
        showToast(err.message || "Failed to start research loop", true);
      }
    });
    $("res-pause-btn").addEventListener("click", async () => {
      try {
        const res = await api("/api/research/pause", {
          method: "POST",
          body: JSON.stringify({ immediate: false }),
        });
        state.researchState = res;
        renderResearchState(res);
        showToast("Pausing after current episode");
      } catch (err) {
        showToast(err.message || "Failed to pause", true);
      }
    });
    $("res-stop-now-btn").addEventListener("click", async () => {
      try {
        const res = await api("/api/research/pause", {
          method: "POST",
          body: JSON.stringify({ immediate: true }),
        });
        state.researchState = res;
        renderResearchState(res);
        showToast("Stopping active research step");
      } catch (err) {
        showToast(err.message || "Failed to stop step", true);
      }
    });
    $("res-step-btn").addEventListener("click", async () => {
      try {
        const res = await api("/api/research/step", { method: "POST" });
        state.researchState = res;
        renderResearchState(res);
        showToast("Running 1 autonomous research episode");
      } catch (err) {
        showToast(err.message || "Failed to run step", true);
      }
    });
    $("res-watchdog-btn").addEventListener("click", async () => {
      try {
        const res = await api("/api/research/watchdog", { method: "POST" });
        if (res.research) {
          state.researchState = res.research;
          renderResearchState(res.research);
        }
        const wd = res.watchdog_run || {};
        const wdOutcome = wd.healthy ? "healthy" : wd.rolled_back ? "rolled back" : "drift alert (no rollback snapshot)";
        showToast(`Watchdog: NLL ${wd.probe_nll} (drift ${wd.drift >= 0 ? "+" : ""}${wd.drift}) — ${wdOutcome}`, !wd.healthy);
      } catch (err) {
        showToast(err.message || "Watchdog failed", true);
      }
    });
    $("res-export-btn").addEventListener("click", () => {
      const pack = state.researchState?.config?.active_pack || "";
      window.location.href = `/api/research/export${pack ? `?pack_id=${encodeURIComponent(pack)}` : ""}`;
    });
    $("res-add-seed-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const q = $("res-seed-input").value.trim();
      if (q.length < 12) {
        showToast("Enter a specific research question (at least 12 characters).", true);
        return;
      }
      try {
        const res = await api("/api/research/seeds", {
          method: "POST",
          body: JSON.stringify({ question: q }),
        });
        $("res-seed-input").value = "";
        if (res.research) {
          state.researchState = res.research;
          renderResearchState(res.research);
        }
        showToast("Added specialized seed question to frontier");
      } catch (err) {
        showToast(err.message || "Failed to add seed", true);
      }
    });
    $("res-frontier-list").addEventListener("click", async (e) => {
      const btn = e.target.closest(".res-del-frontier");
      if (!btn) return;
      try {
        await api(`/api/research/frontier/${encodeURIComponent(btn.dataset.fid)}`, { method: "DELETE" });
        await loadResearchState();
        showToast("Removed frontier item");
      } catch (err) {
        showToast(err.message || "Failed to remove item", true);
      }
    });
    $("res-rollback-btn").addEventListener("click", async () => {
      if (!window.confirm("Roll back online weights to the latest healthy snapshot?")) return;
      try {
        const res = await api("/api/research/rollback", { method: "POST", body: JSON.stringify({}) });
        if (res.research) {
          state.researchState = res.research;
          renderResearchState(res.research);
        }
        await loadOnlineState();
        showToast(`Rolled back online weights to ${res.snapshot_dir}`);
      } catch (err) {
        showToast(err.message || "Rollback failed", true);
      }
    });
    $("res-snapshots-list").addEventListener("click", async (e) => {
      const btn = e.target.closest(".res-snap-rb");
      if (!btn) return;
      const snap = btn.dataset.snap;
      if (!window.confirm(`Restore online weights snapshot ${snap}?`)) return;
      try {
        const res = await api("/api/research/rollback", {
          method: "POST",
          body: JSON.stringify({ snapshot_dir: snap }),
        });
        if (res.research) {
          state.researchState = res.research;
          renderResearchState(res.research);
        }
        await loadOnlineState();
        showToast(`Restored snapshot ${res.snapshot_dir}`);
      } catch (err) {
        showToast(err.message || "Restore failed", true);
      }
    });
    $("res-reset-db-btn").addEventListener("click", async () => {
      const pack = $("res-pack-select")?.value || state.researchState?.config?.active_pack || "";
      if (!window.confirm(`Reset frontier, findings, and episodes for pack '${pack}' and re-seed it?`)) return;
      try {
        const res = await api("/api/research/reset", {
          method: "POST",
          body: JSON.stringify({ pack_id: pack || null, reseed: true }),
        });
        state.researchState = res;
        state.researchDirty = false;
        renderResearchState(res);
        showToast("Reset and re-seeded active research pack");
      } catch (err) {
        showToast(err.message || "Reset failed", true);
      }
    });

    // Quick composer thinking toggle synced with chat settings checkbox AND persisted per conversation
    $("composer-think-btn").addEventListener("click", async () => {
      const next = !$("set-enable-thinking").checked;
      $("set-enable-thinking").checked = next;
      syncComposerThinkBtn(next);
      if (state.activeConvId) {
        try {
          const curSettings = { ...(state.activeConv?.settings || {}), ...readSettingsForm(), enable_thinking: next };
          const updated = await api(`/api/conversations/${state.activeConvId}`, {
            method: "PATCH",
            body: JSON.stringify({ settings: curSettings }),
          });
          state.activeConv = updated;
        } catch (_) {}
      }
    });
    $("set-enable-thinking").addEventListener("change", (e) => {
      syncComposerThinkBtn(e.target.checked);
    });

    // Sync slider <-> number inputs for live hyperparams
    function bindSliderPair(rangeId, numId, onChangeExtra) {
      $(rangeId).addEventListener("input", (e) => {
        state.hpDirty = true;
        $(numId).value = e.target.value;
        if (onChangeExtra) onChangeExtra(e.target.value);
      });
      $(numId).addEventListener("input", (e) => {
        state.hpDirty = true;
        const v = parseFloat(e.target.value);
        if (!Number.isNaN(v)) {
          $(rangeId).value = v;
          if (onChangeExtra) onChangeExtra(e.target.value);
        }
      });
    }

    bindSliderPair("hp-gen-temperature", "hp-gen-temperature-num", (val) => {
      $("set-temperature").value = val;
      $("val-temperature").textContent = String(val);
    });
    bindSliderPair("hp-pot-per-step", "hp-pot-per-step-num");
    bindSliderPair("hp-dexat-dev", "hp-dexat-dev-num");
    bindSliderPair("hp-dexat-bias", "hp-dexat-bias-num");
    bindSliderPair("hp-dexat-short-tau", "hp-dexat-short-tau-num");
    bindSliderPair("hp-dep-base", "hp-dep-base-num");

    ["hp-dexat-dev", "hp-dexat-bias", "hp-dexat-short-tau"].forEach((prefix) => {
      $(`${prefix}-on`).addEventListener("change", (e) => {
        state.hpDirty = true;
        setOverrideFieldEnabled(prefix, e.target.checked);
      });
    });

    ["hp-depot-low", "hp-depot-high"].forEach((id) => {
      $(id).addEventListener("input", () => { state.hpDirty = true; });
    });

    $("apply-hp-btn").addEventListener("click", applyHyperparams);
    $("reset-hp-btn").addEventListener("click", resetHyperparams);

    $("set-temperature").addEventListener("input", (e) => {
      $("val-temperature").textContent = e.target.value;
      $("hp-gen-temperature").value = e.target.value;
      $("hp-gen-temperature-num").value = e.target.value;
    });
    $("set-top-p").addEventListener("input", (e) => {
      $("val-top-p").textContent = e.target.value;
    });
    $("save-settings-btn").addEventListener("click", saveCurrentSettings);
    $("reset-settings-btn").addEventListener("click", () => {
      syncSettingsForm({ system_prompt: state.defaults.system_prompt, settings: {} });
    });

    $("open-sidebar-btn").addEventListener("click", openMobileSidebar);
    $("close-sidebar-btn").addEventListener("click", closeMobileSidebar);
    $("sidebar-backdrop").addEventListener("click", closeMobileSidebar);
  }

  async function boot() {
    wireEvents();
    try {
      const me = await api("/api/auth/me");
      if (me.authenticated) {
        await showApp(me.username);
      } else {
        showLogin(me.configured);
      }
    } catch (err) {
      showLogin(true);
    }
  }

  boot();
})();
