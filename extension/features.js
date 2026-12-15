"use strict";
// JS port of phishpro.FeatureExtractor (34 lexical features) plus deriveSignals.
// Parity target: Python's urlparse semantics. A raw authority parser is used
// (not new URL()) because Python keeps the raw hostname (no punycode encoding,
// no default-port stripping) and the JS port must match it exactly.
// Constants come from generated constants.js (scripts/export_extension_model.py).

(function (global) {
  const C = global.PhishProConstants || {};
  const FEATURE_NAMES = C.FEATURE_NAMES || [];
  const BRAND_LABELS = new Set(C.BRAND_LABELS || []);
  const MULTI_PART_SUFFIXES = new Set(C.MULTI_PART_SUFFIXES || []);
  const SHORTENER_DOMAINS = new Set(C.SHORTENER_DOMAINS || []);
  const SUSPICIOUS_TLDS = new Set(C.SUSPICIOUS_TLDS || []);
  const SUSPICIOUS_KEYWORDS = C.SUSPICIOUS_KEYWORDS || [];

  const IPV4_PATTERN = /^(?:25[0-5]|2[0-4]\d|[01]?\d\d?)(?:\.(?:25[0-5]|2[0-4]\d|[01]?\d\d?)){3}$/;
  const DIGIT_RE = /[\p{Nd}]/u;
  const LETTER_RE = /\p{L}/u;
  const ALNUM_RE = /[\p{L}\p{Nd}]/u;

  function codePoints(s) {
    return [...s];
  }

  function round4(x) {
    // Python round() is banker's rounding; differences only at exact halves.
    return Math.round(x * 10000) / 10000;
  }

  function calculateEntropy(text) {
    const chars = codePoints(text);
    if (chars.length === 0) return 0;
    const counts = new Map();
    for (const ch of chars) counts.set(ch, (counts.get(ch) || 0) + 1);
    let entropy = 0;
    for (const count of counts.values()) {
      const p = count / chars.length;
      entropy -= p * Math.log2(p);
    }
    return round4(entropy);
  }

  // Port of phishpro._levenshtein_capped (cap semantics preserved).
  function levenshteinCapped(a, b, cap) {
    cap = cap === undefined ? 4 : cap;
    const A = codePoints(a);
    const B = codePoints(b);
    if (a === b) return 0;
    if (Math.abs(A.length - B.length) > cap) return cap + 1;
    let x = A;
    let y = B;
    if (x.length < y.length) {
      const t = x; x = y; y = t;
    }
    let prev = [];
    for (let j = 0; j <= y.length; j++) prev.push(j);
    for (let i = 1; i <= x.length; i++) {
      const cur = [i];
      let rowMin = i;
      for (let j = 1; j <= y.length; j++) {
        const cost = x[i - 1] === y[j - 1] ? 0 : 1;
        const v = Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost);
        cur.push(v);
        if (v < rowMin) rowMin = v;
      }
      if (rowMin > cap) return cap + 1;
      prev = cur;
    }
    return prev[y.length];
  }

  function isStrictIpv4(host) {
    const parts = host.split(".");
    if (parts.length !== 4) return false;
    return parts.every((p) => {
      if (!/^\d+$/.test(p)) return false;
      if (p.length > 1 && p.startsWith("0")) return false;
      const n = Number(p);
      return n >= 0 && n <= 255;
    });
  }

  function isIpLiteral(host) {
    if (isStrictIpv4(host)) return true;
    // IPv6-ish (colons + hex): Python ip_address accepts only valid forms;
    // anything with a colon and hex/colons/dots is treated as an IP literal.
    return host.includes(":") && /^[0-9a-fA-F:.]+$/.test(host);
  }

  const EMPTY_SPLIT = {
    labels: [], registrable_label: "", suffix: "", subdomain_labels: [], tld: "",
  };

  function splitHostname(hostname) {
    if (!hostname) return { ...EMPTY_SPLIT };
    if (isIpLiteral(hostname)) return { ...EMPTY_SPLIT };
    const labels = hostname.replace(/\.+$/, "").toLowerCase().split(".").filter(Boolean);
    if (labels.length === 0) return { ...EMPTY_SPLIT };
    const multi = labels.length >= 3 &&
      MULTI_PART_SUFFIXES.has(labels.slice(-2).join("."));
    const keep = multi ? 3 : 2;
    const registrable = labels.length >= keep ? labels.slice(-keep) : labels;
    return {
      labels,
      registrable_label: registrable[0] || "",
      suffix: registrable.slice(1).join("."),
      subdomain_labels: labels.slice(0, labels.length - registrable.length),
      tld: labels[labels.length - 1],
    };
  }

  function registrableDomainStr(hostname, split) {
    const labels = split.labels;
    if (labels.length >= 2) {
      const multi = labels.length >= 3 &&
        MULTI_PART_SUFFIXES.has(labels.slice(-2).join("."));
      return (multi ? labels.slice(-3) : labels.slice(-2)).join(".");
    }
    return hostname;
  }

  function nearestBrand(label) {
    let best = 4;
    let brand = "";
    for (const b of BRAND_LABELS) {
      if (Math.abs(codePoints(b).length - codePoints(label).length) >= best) continue;
      const d = levenshteinCapped(label, b, 4);
      if (d < best) {
        best = d;
        brand = b;
        if (best <= 1) break;
      }
    }
    return { distance: best, brand };
  }

  function brandDomainDistance(hostname) {
    const label = splitHostname(hostname).registrable_label;
    if (!label) return 4;
    if (BRAND_LABELS.has(label)) return 0;
    let best = 4;
    for (const b of BRAND_LABELS) {
      if (Math.abs(codePoints(b).length - codePoints(label).length) >= best) continue;
      const d = levenshteinCapped(label, b, 4);
      if (d < best) {
        best = d;
        if (best <= 1) break;
      }
    }
    return best;
  }

  function lureTokens(hostname, decodedPath) {
    const split = splitHostname(hostname);
    const text = split.subdomain_labels.join(" ") + " " + (decodedPath || "");
    return text.toLowerCase().split(/[^a-z0-9]+/).filter(Boolean);
  }

  function brandInSubdomainOrPath(hostname, decodedPath) {
    const own = splitHostname(hostname).registrable_label;
    const tokens = lureTokens(hostname, decodedPath);
    const longBrands = [...BRAND_LABELS].filter((b) => b !== own && b.length >= 5);
    for (const token of tokens) {
      if (token !== own && BRAND_LABELS.has(token)) return 1;
      if (token.length >= 5 && longBrands.some((b) => token.includes(b))) return 1;
    }
    return 0;
  }

  function findLureBrand(hostname, decodedPath) {
    const own = splitHostname(hostname).registrable_label;
    const tokens = lureTokens(hostname, decodedPath);
    const longBrands = [...BRAND_LABELS].filter((b) => b !== own && b.length >= 5)
      .sort((a, b) => b.length - a.length);
    for (const token of tokens) {
      if (token !== own && BRAND_LABELS.has(token)) return token;
      if (token.length >= 5) {
        const hit = longBrands.find((b) => token.includes(b));
        if (hit) return hit;
      }
    }
    return "";
  }

  function digitLetterTransitions(label) {
    const chars = codePoints(label);
    let n = 0;
    for (let i = 0; i + 1 < chars.length; i++) {
      const a = chars[i];
      const b = chars[i + 1];
      if ((LETTER_RE.test(a) && DIGIT_RE.test(b)) ||
          (DIGIT_RE.test(a) && LETTER_RE.test(b))) n++;
    }
    return n;
  }

  // Python urllib.parse.unquote: %XX -> bytes -> UTF-8 with replacement.
  function pythonUnquote(text) {
    const bytes = [];
    const encoder = new TextEncoder();
    const chars = codePoints(text);
    for (let i = 0; i < chars.length; i++) {
      const ch = chars[i];
      if (ch === "%" && i + 2 < chars.length + 0 &&
          /^[0-9a-fA-F]{2}$/.test(chars[i + 1] + chars[i + 2])) {
        bytes.push(parseInt(chars[i + 1] + chars[i + 2], 16));
        i += 2;
      } else {
        for (const byte of encoder.encode(ch)) bytes.push(byte);
      }
    }
    return new TextDecoder("utf-8", { fatal: false }).decode(new Uint8Array(bytes));
  }

  // Raw authority parser mirroring urlparse(url if "://" in url else "http://"+url).
  // Returns parts or throws (caller applies Python's outer-except defaults).
  function parseUrlParts(input) {
    let target = input.includes("://") ? input : "http://" + input;
    target = target.replace(/[\t\r\n]/g, ""); // urlsplit strips these
    const schemeMatch = /^([A-Za-z][A-Za-z0-9+.\-]*):/.exec(target);
    const scheme = schemeMatch ? schemeMatch[1].toLowerCase() : "";
    let rest = schemeMatch ? target.slice(schemeMatch[0].length) : target;
    let authority = "";
    let path = "";
    if (rest.startsWith("//")) {
      rest = rest.slice(2);
      const end = rest.search(/[/?#]/);
      authority = end === -1 ? rest : rest.slice(0, end);
      path = end === -1 ? "" : rest.slice(end);
    } else {
      path = rest;
    }
    const pathEnd = path.search(/[?#]/);
    if (pathEnd !== -1) path = path.slice(0, pathEnd);

    let userinfo = "";
    let hostport = authority;
    const at = authority.lastIndexOf("@");
    if (at !== -1) {
      userinfo = authority.slice(0, at);
      hostport = authority.slice(at + 1);
    }
    let username = "";
    let password = "";
    if (userinfo) {
      const colon = userinfo.indexOf(":");
      if (colon === -1) {
        username = userinfo;
      } else {
        username = userinfo.slice(0, colon);
        password = userinfo.slice(colon + 1);
      }
    }

    let hostname = "";
    let portStr = null;
    if (hostport.startsWith("[")) {
      const close = hostport.indexOf("]");
      if (close === -1) throw new Error("Invalid IPv6 URL");
      hostname = hostport.slice(1, close).toLowerCase();
      const after = hostport.slice(close + 1);
      if (after.startsWith(":")) portStr = after.slice(1);
    } else {
      const colon = hostport.lastIndexOf(":");
      if (colon === -1) {
        hostname = hostport.toLowerCase();
      } else {
        hostname = hostport.slice(0, colon).toLowerCase();
        portStr = hostport.slice(colon + 1);
      }
    }

    let hasPort = 0;
    if (portStr !== null && portStr !== "") {
      if (/^\d+$/.test(portStr)) {
        const p = Number(portStr);
        if (p <= 65535 && p > 0) hasPort = 1;
      }
      // invalid/out-of-range -> 0 (Python raises ValueError, caught inside)
    }

    return {
      scheme,
      hostname,
      path,
      has_port: hasPort,
      has_https: scheme === "https" ? 1 : 0,
      has_userinfo: username || password ? 1 : 0,
      decoded_path: pythonUnquote(path),
    };
  }

  function countChar(s, ch) {
    let n = 0;
    for (const c of codePoints(s)) if (c === ch) n++;
    return n;
  }

  function extractFeaturesObject(rawUrl) {
    const url = String(rawUrl === null || rawUrl === undefined ? "" : rawUrl).trim();
    let parts;
    try {
      parts = parseUrlParts(url);
    } catch (err) {
      parts = {
        scheme: "", hostname: "", path: "", has_port: 0, has_https: 0,
        has_userinfo: 0, decoded_path: "",
      };
    }
    const hostname = parts.hostname;
    const path = parts.path;

    const chars = codePoints(url);
    const urlLength = chars.length;
    let numDigits = 0;
    let numLetters = 0;
    let numSpecial = 0;
    for (const ch of chars) {
      const isD = DIGIT_RE.test(ch);
      const isL = LETTER_RE.test(ch);
      if (isD) numDigits++;
      if (isL) numLetters++;
      if (!ALNUM_RE.test(ch)) numSpecial++;
    }

    const split = splitHostname(hostname);
    const label = split.registrable_label;
    const urlLower = url.toLowerCase();
    const matchedKeywords = SUSPICIOUS_KEYWORDS.filter((k) => urlLower.includes(k));

    const features = {
      url_length: urlLength,
      num_dots: countChar(url, "."),
      num_slashes: countChar(url, "/"),
      num_hyphens: countChar(url, "-"),
      num_underscores: countChar(url, "_"),
      num_equals: countChar(url, "="),
      num_params: countChar(url, "?"),
      num_ampersands: countChar(url, "&"),
      num_at_signs: countChar(url, "@"),
      num_digits: numDigits,
      num_letters: numLetters,
      num_special_chars: numSpecial,
      digit_ratio: urlLength ? round4(numDigits / urlLength) : 0,
      letter_ratio: urlLength ? round4(numLetters / urlLength) : 0,
      special_char_ratio: urlLength ? round4(numSpecial / urlLength) : 0,
      has_ip_address: IPV4_PATTERN.test(hostname) ? 1 : 0,
      hostname_length: codePoints(hostname).length,
      path_length: codePoints(path).length,
      num_dots_in_path: countChar(path, "."),
      num_subdomains: hostname ? Math.max(0, countChar(hostname, ".") - 1) : 0,
      entropy: calculateEntropy(url),
      num_percent_encodings: countChar(url, "%"),
      suspicious_keywords: matchedKeywords.length,
      // Keys below follow FEATURE_NAMES order via constants.js; the object is
      // keyed by name and extractFeatures() maps it through FEATURE_NAMES.
      has_https: parts.has_https,
      has_port: parts.has_port,
      brand_domain_distance: brandDomainDistance(hostname),
      has_userinfo: parts.has_userinfo,
      has_punycode_host: split.labels.some((l) => l.startsWith("xn--")) ? 1 : 0,
      is_url_shortener: SHORTENER_DOMAINS.has(registrableDomainStr(hostname, split)) ? 1 : 0,
      has_suspicious_tld: SUSPICIOUS_TLDS.has(split.tld) ? 1 : 0,
      brand_in_subdomain_or_path: brandInSubdomainOrPath(hostname, parts.decoded_path),
      domain_label_entropy: calculateEntropy(label),
      domain_digit_letter_transitions: digitLetterTransitions(label),
      has_non_ascii_host: codePoints(hostname).some((c) => c.codePointAt(0) > 127) ? 1 : 0,
      num_hyphens_in_registrable: countChar(label, "-"),
    };
    // has_https/has_port sit in FEATURE_NAMES at their canonical positions;
    // object key order is irrelevant because extractFeatures maps by name.
    return features;
  }

  function extractFeatures(url) {
    const obj = extractFeaturesObject(url);
    return FEATURE_NAMES.map((name) => {
      const v = obj[name];
      return typeof v === "number" && Number.isFinite(v) ? v : 0;
    });
  }

  // Human-readable signals. These name observable URL properties; they are
  // NOT feature-importance explanations for the model score.
  function deriveSignals(url, features) {
    const f = features || {};
    const signals = [];
    const push = (id, label, severity) => signals.push({ id, label, severity });

    let hostname = "";
    let decodedPath = "";
    let registrable = "";
    let tld = "";
    let label = "";
    try {
      const parts = parseUrlParts(String(url).trim());
      hostname = parts.hostname;
      decodedPath = parts.decoded_path;
      const split = splitHostname(hostname);
      registrable = registrableDomainStr(hostname, split);
      tld = split.tld;
      label = split.registrable_label;
    } catch (err) {
      hostname = "";
    }

    const distance = f.brand_domain_distance;
    if (f.brand_in_subdomain_or_path === 1) {
      const brand = findLureBrand(hostname, decodedPath);
      push("brand-in-path",
        brand ? `Brand "${brand}" in subdomain or path` : "Brand name in subdomain or path",
        "high");
    }
    if (distance === 1) {
      const near = label ? nearestBrand(label) : { brand: "" };
      push("brand-distance-1",
        near.brand ? `Domain resembles "${near.brand}" (1 edit away)` : "Domain is 1 edit from a known brand",
        "high");
    }
    if (f.has_userinfo === 1) push("userinfo", "URL contains login credentials (user@host)", "high");
    if (f.has_non_ascii_host === 1) push("non-ascii-host", "Non-ASCII characters in host (look-alike letters)", "high");
    if (f.has_punycode_host === 1) push("punycode-host", "Punycode (xn--) host encoding", "high");
    if (f.has_ip_address === 1) push("ip-host", hostname ? `Raw IP address host (${hostname})` : "Raw IP address host", "high");
    if (f.is_url_shortener === 1) push("shortener", registrable ? `URL shortener host (${registrable})` : "URL shortener host", "medium");
    if (distance === 2) {
      const near = label ? nearestBrand(label) : { brand: "" };
      push("brand-distance-2",
        near.brand ? `Domain resembles "${near.brand}" (2 edits away)` : "Domain is 2 edits from a known brand",
        "medium");
    }
    if (f.domain_digit_letter_transitions >= 2) push("transitions", "Letters and digits mixed in domain name", "medium");
    if (f.has_suspicious_tld === 1) push("suspicious-tld", tld ? `Unusual top-level domain (.${tld})` : "Unusual top-level domain", "medium");
    const matched = SUSPICIOUS_KEYWORDS.filter((k) => String(url).toLowerCase().includes(k));
    if (f.suspicious_keywords >= 2) push("keywords-many", `Suspicious words in URL: ${matched.join(", ")}`, "medium");
    if (f.num_hyphens_in_registrable >= 2) push("hyphens", "Multiple hyphens in domain name", "medium");
    if (f.num_subdomains >= 3) push("subdomains", "Many subdomains", "medium");
    if (f.has_port === 1) push("port", "Explicit non-standard port", "low");
    if (f.has_https === 0) push("no-https", "No HTTPS (plain http)", "low");
    if (f.suspicious_keywords === 1) push("keywords-one", matched[0] ? `Suspicious word in URL: ${matched[0]}` : "Suspicious word in URL", "low");
    if (f.num_percent_encodings >= 3) push("percent", "Heavy percent-encoding", "low");
    if (f.num_at_signs >= 1 && f.has_userinfo !== 1) push("at-sign", "@ in URL outside the host", "low");
    const labelChars = codePoints(label);
    if (labelChars.length >= 8 && f.domain_label_entropy >= 0.9 * Math.log2(labelChars.length)) {
      push("random-label", "Random-looking domain name", "low");
    }
    const complex = [
      f.url_length >= 100,
      f.entropy >= 4.5,
      f.digit_ratio >= 0.25,
      f.special_char_ratio >= 0.15,
      f.hostname_length >= 30,
      f.num_subdomains >= 2,
    ].filter(Boolean).length;
    if (complex >= 2) push("complex-url", "Unusually long or complex URL", "low");

    return signals;
  }

  const api = {
    extractFeatures,
    extractFeaturesObject,
    deriveSignals,
    parseUrlParts,
    splitHostname,
    calculateEntropy,
  };
  global.PhishProFeatures = api;
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
})(typeof window !== "undefined" ? window : globalThis);
