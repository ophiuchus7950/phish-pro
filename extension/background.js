"use strict";
// Badge relay only. Content scripts cannot call chrome.action, so they send
// PP_UPDATE_BADGE here and this service worker applies it (tab-scoped).

importScripts("messages.js");

const BADGE_COLOR = "#b00020";

function setBadge(tabId, count) {
  const text = count > 0 ? String(Math.min(count, 99)) : "";
  chrome.action.setBadgeText({ tabId, text }).catch(() => {});
  if (count > 0) {
    chrome.action.setBadgeBackgroundColor({ tabId, color: BADGE_COLOR }).catch(() => {});
    chrome.action.setTitle({
      tabId,
      title: `PhishPro: ${count} suspicious link${count === 1 ? "" : "s"} on this page`,
    }).catch(() => {});
  } else {
    chrome.action.setTitle({ tabId, title: "PhishPro URL Scanner" }).catch(() => {});
  }
}

chrome.runtime.onMessage.addListener((message, sender) => {
  const tabId = sender && sender.tab && sender.tab.id;
  if (tabId === undefined || tabId === null) return false;
  if (message && message.type === PhishProMessages.UPDATE_BADGE) {
    const count = Number.isInteger(message.count) && message.count > 0 ? message.count : 0;
    setBadge(tabId, count);
  } else if (message && message.type === PhishProMessages.BADGE_CLEAR) {
    setBadge(tabId, 0);
  }
  return false;
});

// New navigation in a tab invalidates previous highlights.
chrome.tabs.onUpdated.addListener((tabId, changeInfo) => {
  if (changeInfo.url || changeInfo.status === "loading") {
    setBadge(tabId, 0);
  }
});
