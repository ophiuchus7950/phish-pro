"use strict";
// Popup controller: scores the active tab URL, renders verdict/signals,
// owns the flag threshold, and drives the content-script link scan.

(function () {
  const M = globalThis.PhishProMessages;
  const STORAGE_KEY = "phishpro.threshold";
  const DEFAULT_THRESHOLD = 0.5;
  const SIGNAL_PREVIEW = 5;
  const LINK_PREVIEW = 20;
  const LINK_EXPANDED = 50;

  const $ = (id) => document.getElementById(id);
  const els = {
    banner: $("pp-verdict-banner"),
    verdictIcon: $("pp-verdict-icon"),
    verdictLabel: $("pp-verdict-label"),
    verdictDetail: $("pp-verdict-detail"),
    pill: $("pp-header-verdict-pill"),
    retryBtn: $("pp-retry-btn"),
    probPhishing: $("pp-prob-phishing-value"),
    probLegit: $("pp-prob-legit-value"),
    bar: $("pp-prob-bar"),
    barPhishing: $("pp-prob-bar-phishing"),
    marker: $("pp-threshold-marker"),
    currentUrl: $("pp-current-url"),
    signalsSection: $("pp-signals-section"),
    signalsList: $("pp-signals-list"),
    signalsEmpty: $("pp-signals-empty"),
    signalsMoreBtn: $("pp-signals-more-btn"),
    thresholdInput: $("pp-threshold-input"),
    thresholdValue: $("pp-threshold-value"),
    scanBtn: $("pp-scan-btn"),
    scanSummary: $("pp-scan-summary"),
    suspiciousList: $("pp-suspicious-list"),
    scanEmpty: $("pp-scan-empty"),
    scanMoreBtn: $("pp-scan-more-btn"),
  };

  const state = {
    tab: null,
    url: "",
    pPhishing: null,
    signals: [],
    signalsExpanded: false,
    threshold: DEFAULT_THRESHOLD,
    scan: null,
    linksExpanded: false,
    unscannable: false,
    modelError: false,
  };

  function clampThreshold(t) {
    if (!Number.isFinite(t)) return DEFAULT_THRESHOLD;
    const rounded = Math.round(t * 20) / 20; // slider step is 0.05
    return Math.min(0.95, Math.max(0.05, rounded));
  }

  function pct(p) {
    return `${Math.round(p * 100)}%`;
  }

  function stripHash(url) {
    try {
      const u = new URL(url);
      u.hash = "";
      return u.href;
    } catch (err) {
      return url;
    }
  }

  function redactForDisplay(url) {
    try {
      const u = new URL(url);
      if (u.password) u.password = "***";
      return u.href;
    } catch (err) {
      return url;
    }
  }

  function isScannable(url) {
    try {
      const protocol = new URL(url).protocol;
      return protocol === "http:" || protocol === "https:";
    } catch (err) {
      return false;
    }
  }

  function safeTabSend(tabId, message) {
    return new Promise((resolve) => {
      try {
        const p = chrome.tabs.sendMessage(tabId, message);
        if (p && typeof p.then === "function") {
          p.then(resolve).catch(() => resolve(undefined));
        } else {
          resolve(undefined);
        }
      } catch (err) {
        resolve(undefined);
      }
    });
  }

  function setBanner(kind, label, detail, icon) {
    els.banner.className = `pp-banner pp-banner--${kind}`;
    els.verdictLabel.textContent = label;
    els.verdictDetail.textContent = detail;
    els.verdictIcon.textContent = icon;
    const pillKind = kind === "legit" || kind === "phishing" ? kind : "";
    els.pill.className = `pp-header-pill${pillKind ? ` pp-header-pill--${pillKind}` : ""}`;
    els.pill.textContent = label;
  }

  function renderVerdict() {
    const t = state.threshold;
    els.thresholdValue.textContent = pct(t);
    els.thresholdInput.value = String(Math.round(t * 100));
    els.thresholdInput.setAttribute("aria-valuetext", `${Math.round(t * 100)} percent`);
    els.marker.style.left = `${t * 100}%`;

    if (state.modelError) {
      setBanner("error", "MODEL UNAVAILABLE",
        "The bundled model failed to load. Link scanning is disabled.", "!");
      els.retryBtn.hidden = false;
    } else if (state.unscannable) {
      setBanner("unknown", "CAN'T SCAN THIS PAGE",
        "PhishPro only scores http(s) pages.", "i");
      els.retryBtn.hidden = true;
    } else if (state.pPhishing === null) {
      setBanner("loading", "CHECKING THIS PAGE", "Scoring the current URL locally.", "…");
      els.retryBtn.hidden = true;
    } else if (state.pPhishing >= t) {
      setBanner("phishing", "PHISHING",
        `${pct(state.pPhishing)} ≥ your ${pct(t)} threshold. Don't enter credentials here.`, "!");
      els.retryBtn.hidden = true;
    } else {
      setBanner("legit", "LEGITIMATE",
        `Below your ${pct(t)} threshold. Leans legitimate — not a guarantee.`, "✓");
      els.retryBtn.hidden = true;
    }

    const sliderDisabled = state.unscannable || state.modelError;
    els.thresholdInput.disabled = sliderDisabled;

    if (state.pPhishing !== null && !state.unscannable && !state.modelError) {
      const p = state.pPhishing;
      els.probPhishing.textContent = pct(p);
      els.probLegit.textContent = pct(1 - p);
      els.barPhishing.style.width = `${p * 100}%`;
      els.bar.setAttribute("aria-label",
        `Estimated phishing probability ${Math.round(p * 100)} percent`);
    } else {
      els.probPhishing.textContent = "—";
      els.probLegit.textContent = "—";
      els.barPhishing.style.width = "0%";
      els.bar.setAttribute("aria-label", "Estimated phishing probability unavailable");
    }
  }

  function renderSignals() {
    els.signalsList.textContent = "";
    const all = state.signals;
    const shown = state.signalsExpanded ? all : all.slice(0, SIGNAL_PREVIEW);
    for (const signal of shown) {
      const li = document.createElement("li");
      li.className = `pp-chip pp-chip--${signal.severity}`;
      li.textContent = signal.label;
      els.signalsList.appendChild(li);
    }
    els.signalsEmpty.hidden = all.length > 0;
    els.signalsSection.hidden = state.unscannable || state.modelError;
    const canExpand = all.length > SIGNAL_PREVIEW;
    els.signalsMoreBtn.hidden = !canExpand;
    if (canExpand) {
      els.signalsMoreBtn.textContent = state.signalsExpanded
        ? "Show fewer signals" : "Show all signals";
    }
  }

  function renderScan() {
    const scan = state.scan;
    els.suspiciousList.textContent = "";
    if (!scan || !Array.isArray(scan.links)) {
      els.scanSummary.textContent = state.unscannable
        ? "Link scanning is only available on http(s) pages."
        : "Link scan has not run yet.";
      els.scanEmpty.hidden = true;
      els.scanMoreBtn.hidden = true;
      els.scanBtn.disabled = state.unscannable || state.modelError;
      return;
    }
    const suspicious = scan.links
      .filter((link) => link.pPhishing >= state.threshold)
      .sort((a, b) => b.pPhishing - a.pPhishing);
    const truncNote = scan.truncated ? " (first 300 links)" : "";
    els.scanSummary.textContent =
      `${scan.totalLinks} links scanned · ${suspicious.length} suspicious${truncNote}`;
    els.scanEmpty.hidden = suspicious.length > 0;
    els.scanBtn.disabled = false;

    const limit = state.linksExpanded ? LINK_EXPANDED : LINK_PREVIEW;
    for (const link of suspicious.slice(0, limit)) {
      const li = document.createElement("li");
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "pp-link-item";
      const hrefSpan = document.createElement("span");
      hrefSpan.className = "pp-link-href";
      hrefSpan.textContent = redactForDisplay(link.href);
      hrefSpan.title = redactForDisplay(link.href);
      const scoreSpan = document.createElement("span");
      scoreSpan.className = "pp-link-score";
      scoreSpan.textContent = pct(link.pPhishing);
      const sigText = (link.signals || []).map((s) => s.label).join("; ");
      scoreSpan.title = `${pct(link.pPhishing)} phishing probability`
        + (sigText ? ` — ${sigText}` : "");
      btn.appendChild(hrefSpan);
      btn.appendChild(scoreSpan);
      btn.addEventListener("click", () => {
        chrome.tabs.create({ url: link.href }).catch(() => {});
      });
      li.appendChild(btn);
      els.suspiciousList.appendChild(li);
    }
    const remaining = suspicious.length - limit;
    els.scanMoreBtn.hidden = remaining <= 0 && !state.linksExpanded;
    if (state.linksExpanded) {
      els.scanMoreBtn.textContent = "Show fewer";
    } else if (remaining > 0) {
      els.scanMoreBtn.textContent = `+${remaining} more suspicious links`;
    }
  }

  async function runScan(force) {
    if (!state.tab || state.unscannable || state.modelError) return;
    const previousLabel = els.scanBtn.textContent;
    els.scanBtn.disabled = true;
    els.scanBtn.textContent = "Scanning…";
    let result = await safeTabSend(state.tab.id, {
      type: M.SCAN_LINKS, scanId: Date.now(), threshold: state.threshold, force: Boolean(force),
    });
    if (!result || !Array.isArray(result.links)) {
      result = await safeTabSend(state.tab.id, { type: M.GET_SCAN });
    }
    els.scanBtn.disabled = false;
    els.scanBtn.textContent = force ? "Rescan page links" : previousLabel || "Scan page links";
    if (result && Array.isArray(result.links) &&
        result.pageUrl === stripHash(state.tab.url || state.url)) {
      state.scan = result;
      state.linksExpanded = false;
      renderScan();
    }
  }

  async function initScan() {
    if (!state.tab || state.unscannable || state.modelError) {
      renderScan();
      return;
    }
    const cached = await safeTabSend(state.tab.id, { type: M.GET_SCAN });
    if (cached && Array.isArray(cached.links) &&
        cached.pageUrl === stripHash(state.tab.url || state.url)) {
      state.scan = cached;
      renderScan();
      els.scanBtn.textContent = "Rescan page links";
      return;
    }
    await runScan(false);
  }

  let notifyTimer = null;
  function notifyThreshold() {
    if (!state.tab || state.unscannable) return;
    if (notifyTimer) clearTimeout(notifyTimer);
    notifyTimer = setTimeout(() => {
      safeTabSend(state.tab.id, {
        type: M.SET_THRESHOLD, threshold: state.threshold,
      });
    }, 150);
  }

  async function init() {
    // Threshold from storage (falls back to the model default 0.5).
    try {
      const items = await chrome.storage.local.get(STORAGE_KEY);
      state.threshold = clampThreshold(Number(items[STORAGE_KEY]));
    } catch (err) {
      state.threshold = DEFAULT_THRESHOLD;
    }

    let tabs = [];
    try {
      tabs = await chrome.tabs.query({ active: true, currentWindow: true });
    } catch (err) {
      tabs = [];
    }
    state.tab = tabs && tabs[0] ? tabs[0] : null;
    state.url = state.tab && typeof state.tab.url === "string" ? state.tab.url : "";
    state.unscannable = !isScannable(state.url);

    const displayUrl = redactForDisplay(state.url || "(no URL)");
    els.currentUrl.textContent = displayUrl;
    els.currentUrl.title = displayUrl;

    try {
      globalThis.PhishProModel.validateModel(globalThis.PhishProModelData);
    } catch (err) {
      state.modelError = true;
    }

    if (!state.unscannable && !state.modelError && state.url) {
      try {
        const scored = globalThis.PhishProModel.scoreUrl(state.url);
        state.pPhishing = scored.pPhishing;
        state.signals = globalThis.PhishProFeatures.deriveSignals(state.url, scored.features);
      } catch (err) {
        state.modelError = true;
      }
    }

    renderVerdict();
    renderSignals();
    await initScan();
  }

  els.thresholdInput.addEventListener("input", () => {
    state.threshold = clampThreshold(Number(els.thresholdInput.value) / 100);
    state.linksExpanded = false;
    renderVerdict();
    renderScan();
    notifyThreshold();
  });

  els.thresholdInput.addEventListener("change", () => {
    try {
      const p = chrome.storage.local.set({ [STORAGE_KEY]: state.threshold });
      if (p && typeof p.catch === "function") p.catch(() => {});
    } catch (err) {}
  });

  els.signalsMoreBtn.addEventListener("click", () => {
    state.signalsExpanded = !state.signalsExpanded;
    renderSignals();
  });

  els.scanMoreBtn.addEventListener("click", () => {
    state.linksExpanded = !state.linksExpanded;
    renderScan();
  });

  els.scanBtn.addEventListener("click", () => {
    runScan(true);
  });

  els.retryBtn.addEventListener("click", () => {
    globalThis.location.reload();
  });

  init().catch(() => {
    state.modelError = true;
    renderVerdict();
    renderSignals();
    renderScan();
  });
})();
