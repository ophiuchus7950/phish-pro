"use strict";
// Single source of truth for runtime message types (popup <-> content <-> worker).
globalThis.PhishProMessages = Object.freeze({
  GET_SCAN: "PP_GET_SCAN",
  SCAN_LINKS: "PP_SCAN_LINKS",
  SET_THRESHOLD: "PP_SET_THRESHOLD",
  CLEAR_HIGHLIGHTS: "PP_CLEAR_HIGHLIGHTS",
  UPDATE_BADGE: "PP_UPDATE_BADGE",
  BADGE_CLEAR: "PP_BADGE_CLEAR",
  SCAN_RESULT: "PP_SCAN_RESULT",
});
if (typeof module !== "undefined" && module.exports) {
  module.exports = globalThis.PhishProMessages;
}
