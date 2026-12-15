"use strict";
// Page link scanner: scores every http(s) anchor, highlights suspicious ones,
// and reports the count to the toolbar badge via the background worker.
// Warn-only: nothing is ever blocked, removed, or rewritten.

(function () {
  if (globalThis.__phishproContentLoaded) return;
  globalThis.__phishproContentLoaded = true;

  const M = globalThis.PhishProMessages;
  const MAX_UNIQUE_LINKS = 300;
  const MAX_HREF_LENGTH = 8192;
  const DEFAULT_HIGHLIGHT_THRESHOLD = 0.8;
  const STORAGE_KEY = "phishpro.threshold";

  let highlightThreshold = DEFAULT_HIGHLIGHT_THRESHOLD;
  let lastScan = null;
  let scanSeq = 0;
  let scoredCache = new Map(); // href -> { pPhishing, features }
  let highlighted = new Map(); // anchor -> { title, hadTitle }
  let applyingHighlights = false;
  let debounceTimer = null;
  let firstPendingAt = 0;

  function stripHash(url) {
    try {
      const u = new URL(url);
      u.hash = "";
      return u.href;
    } catch (err) {
      return url;
    }
  }

  function safeSend(message) {
    try {
      const p = chrome.runtime.sendMessage(message);
      if (p && typeof p.catch === "function") p.catch(() => {});
    } catch (err) {
      // Extension context invalidated (reloaded/updated): stay silent.
    }
  }

  function updateBadge() {
    let count = 0;
    for (const entry of lastScan ? lastScan.links : []) {
      if (entry.pPhishing >= highlightThreshold) count++;
    }
    safeSend({ type: M.UPDATE_BADGE, count });
  }

  function clearHighlights() {
    applyingHighlights = true;
    try {
      for (const [anchor, saved] of highlighted) {
        anchor.classList.remove("pp-suspicious-link");
        if (saved.hadTitle) anchor.title = saved.title;
        else anchor.removeAttribute("title");
        const badge = anchor.querySelector(":scope > .pp-link-badge");
        if (badge) badge.remove();
      }
      highlighted.clear();
    } finally {
      applyingHighlights = false;
    }
  }

  function applyHighlights() {
    clearHighlights();
    if (!lastScan) return;
    const byHref = new Map();
    for (const entry of lastScan.links) {
      if (entry.pPhishing >= highlightThreshold) byHref.set(entry.href, entry);
    }
    if (byHref.size === 0) return;
    applyingHighlights = true;
    try {
      for (const anchor of document.querySelectorAll("a[href]")) {
        const href = anchor.dataset ? anchor.dataset.ppHref : null;
        const entry = href ? byHref.get(href) : null;
        if (!entry) continue;
        anchor.classList.add("pp-suspicious-link");
        const isSvg = anchor.namespaceURI && anchor.namespaceURI.includes("svg");
        let saved = { title: anchor.title || "", hadTitle: anchor.hasAttribute("title") };
        if (!isSvg) {
          const pct = Math.round(entry.pPhishing * 100);
          const sigLabels = (entry.signals || []).slice(0, 2).map((s) => s.label).join("; ");
          const prefix = `PhishPro: ${pct}% phishing probability`
            + (sigLabels ? ` — ${sigLabels}` : "");
          anchor.title = saved.title ? `${prefix} — ${saved.title}` : prefix;
          if (!anchor.querySelector(":scope > .pp-link-badge")) {
            const badge = document.createElement("span");
            badge.className = "pp-link-badge";
            badge.setAttribute("aria-hidden", "true");
            badge.textContent = `${pct}%`;
            anchor.appendChild(badge);
          }
        }
        highlighted.set(anchor, saved);
      }
    } finally {
      applyingHighlights = false;
    }
  }

  function collectLinks() {
    const byHref = new Map(); // href -> anchors[]
    let skippedTooLong = 0;
    let truncated = false;
    const anchors = document.querySelectorAll("a[href]");
    for (const anchor of anchors) {
      const raw = anchor.getAttribute("href");
      if (raw === null || raw === "") continue;
      let parsed;
      try {
        parsed = new URL(raw, document.baseURI);
      } catch (err) {
        continue;
      }
      if (parsed.protocol !== "http:" && parsed.protocol !== "https:") continue;
      parsed.hash = "";
      const href = parsed.href;
      if (href.length > MAX_HREF_LENGTH) {
        skippedTooLong++;
        continue;
      }
      if (href === stripHash(globalThis.location.href)) continue;
      if (!byHref.has(href)) {
        if (byHref.size >= MAX_UNIQUE_LINKS) {
          truncated = true;
          continue;
        }
        byHref.set(href, []);
      }
      byHref.get(href).push(anchor);
      anchor.dataset.ppHref = href;
    }
    return { byHref, skippedTooLong, truncated };
  }

  function runScan(force) {
    const started = Date.now();
    if (force) {
      scoredCache = new Map();
      clearHighlights();
    }
    const { byHref, skippedTooLong, truncated } = collectLinks();
    const links = [];
    let totalLinks = 0;
    for (const href of byHref.keys()) {
      totalLinks++;
      let scored = scoredCache.get(href);
      if (!scored) {
        try {
          scored = globalThis.PhishProModel.scoreUrl(href);
        } catch (err) {
          continue;
        }
        scoredCache.set(href, scored);
      }
      links.push({
        href,
        pPhishing: scored.pPhishing,
        signals: globalThis.PhishProFeatures.deriveSignals(href, scored.features).slice(0, 3),
      });
    }
    links.sort((a, b) => b.pPhishing - a.pPhishing);
    lastScan = {
      type: M.SCAN_RESULT,
      scanId: ++scanSeq,
      status: "complete",
      pageUrl: stripHash(globalThis.location.href),
      urlAtScan: globalThis.location.href,
      totalLinks,
      truncated,
      skippedTooLong,
      durationMs: Date.now() - started,
      links,
    };
    applyHighlights();
    updateBadge();
    return lastScan;
  }

  function scheduleRescan() {
    if (applyingHighlights) return;
    const now = Date.now();
    if (!firstPendingAt) firstPendingAt = now;
    const delay = now - firstPendingAt > 2000 ? 0 : 500;
    if (debounceTimer) clearTimeout(debounceTimer);
    debounceTimer = setTimeout(() => {
      firstPendingAt = 0;
      debounceTimer = null;
      try {
        runScan(false);
      } catch (err) {
        // Context invalidated mid-flight; ignore.
      }
    }, delay);
  }

  function observeDom() {
    if (!document.body) return;
    const observer = new MutationObserver((mutations) => {
      if (applyingHighlights) return;
      for (const m of mutations) {
        if (m.type === "childList") {
          for (const node of m.addedNodes) {
            if (node.nodeType === 1) { scheduleRescan(); return; }
          }
        } else if (m.type === "attributes") {
          scheduleRescan();
          return;
        }
      }
    });
    observer.observe(document.body, {
      childList: true,
      subtree: true,
      attributes: true,
      attributeFilter: ["href"],
    });
  }

  chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
    if (!message || typeof message.type !== "string") return false;
    try {
      if (message.type === M.GET_SCAN) {
        if (lastScan && lastScan.pageUrl === stripHash(globalThis.location.href)) {
          sendResponse(lastScan);
        } else {
          sendResponse(runScan(false));
        }
        return false;
      }
      if (message.type === M.SCAN_LINKS) {
        sendResponse(runScan(Boolean(message.force)));
        return false;
      }
      if (message.type === M.SET_THRESHOLD) {
        const t = Number(message.threshold);
        if (Number.isFinite(t) && t > 0 && t < 1) {
          highlightThreshold = t;
          applyHighlights();
          updateBadge();
        }
        sendResponse({ ok: true });
        return false;
      }
      if (message.type === M.CLEAR_HIGHLIGHTS) {
        clearHighlights();
        safeSend({ type: M.BADGE_CLEAR });
        sendResponse({ ok: true });
        return false;
      }
    } catch (err) {
      try { sendResponse({ status: "error" }); } catch (ignored) {}
    }
    return false;
  });

  function init() {
    const start = () => {
      try {
        runScan(false);
      } catch (err) {
        // Model unavailable etc.: popup surfaces the error state on open.
      }
      observeDom();
    };
    try {
      chrome.storage.local.get(STORAGE_KEY, (items) => {
        const t = items && Number(items[STORAGE_KEY]);
        if (Number.isFinite(t) && t > 0 && t < 1) highlightThreshold = t;
        start();
      });
    } catch (err) {
      start();
    }
  }

  init();
})();
