"""PhishPro - phishing URL detection with ML (synthetic-data experiment).

Pipeline: generate a synthetic URL dataset, extract 34 lexical features (plus optional host features, see README),
train/compare six scikit-learn classifiers, then classify URLs.
See README.md for the important limitations of the synthetic benchmark.
"""

import argparse
import csv
import ipaddress
import json
import math
import os
import random
import re
import socket
import ssl
import string
import sys
import tempfile
import urllib.error
import urllib.request
import warnings
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
from typing import ClassVar
from urllib.parse import unquote, urlparse, urlunparse

import numpy as np
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)
from sklearn.model_selection import (
    StratifiedGroupKFold,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Expected convergence noise from MLP/LogisticRegression on some runs;
# everything else (including metric warnings) stays visible.
warnings.filterwarnings("ignore", category=ConvergenceWarning)
# `C` is used in Config.MODELS for compatibility with older scikit-learn;
# newer versions deprecate it in favour of `alpha` (same value when C=1.0).
warnings.filterwarnings("ignore", message=r".*'C' was deprecated.*", category=FutureWarning)

class Config:
    """All configuration settings in one place"""
    RANDOM_SEED = 42
    NUM_LEGITIMATE_URLS = 5000
    NUM_PHISHING_URLS = 5000
    TEST_SIZE = 0.2
    CV_FOLDS = 5
    CALIBRATION_FOLDS = 3
    CLASSIFICATION_THRESHOLD = 0.5
    # Accuracy reported by the paper this experiment compares against.
    PAPER_BASELINE_ACCURACY = 0.762
    # Two-label public suffixes for registrable-domain extraction
    # (stdlib has no PSL; missing entries only over-group, never leak).
    MULTI_PART_SUFFIXES: ClassVar[frozenset] = frozenset({
        "co.uk", "org.uk", "ac.uk", "gov.uk", "com.au", "net.au",
        "org.au", "edu.au", "co.nz", "net.nz", "com.br", "com.cn",
        "com.tw", "co.jp", "co.kr", "com.mx", "co.in", "com.ar",
        "co.za", "com.sg", "com.hk", "co.il", "com.pl", "com.tr",
        "co.id", "com.my",
    })
    # Well-known brand labels for typosquat distance. DatasetGenerator's
    # legitimate domains are unioned in at runtime (see FeatureExtractor).
    BRAND_LABELS: ClassVar[frozenset] = frozenset({
        "google", "youtube", "facebook", "amazon", "apple", "microsoft",
        "twitter", "instagram", "linkedin", "netflix", "ebay", "paypal",
        "wikipedia", "github", "yahoo", "bing", "reddit", "twitch",
        "pinterest", "dropbox", "spotify", "wordpress", "adobe",
        "salesforce", "zoom", "whatsapp", "meta", "visa", "mastercard",
        "tiktok", "samsung", "coinbase", "binance", "steam", "outlook",
        "icloud", "baidu", "duckduckgo", "mozilla",
    })
    SHORTENER_DOMAINS: ClassVar[frozenset] = frozenset({
        "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd",
        "tiny.cc", "rb.gy", "cutt.ly", "shorturl.at",
    })
    SUSPICIOUS_TLDS: ClassVar[frozenset] = frozenset({
        "xyz", "top", "tk", "ml", "ga", "cf", "gq", "buzz", "icu",
        "cyou", "club", "site", "online", "fun", "click", "live",
        "biz", "info",
    })
    FEATURE_NAMES: ClassVar[list[str]] = [
        "url_length",
        "num_dots",
        "num_slashes",
        "num_hyphens",
        "num_underscores",
        "num_equals",
        "num_params",
        "num_ampersands",
        "num_at_signs",
        "num_digits",
        "num_special_chars",
        "has_https",
        "has_ip_address",
        "num_subdomains",
        "hostname_length",
        "path_length",
        "num_dots_in_path",
        "entropy",
        "digit_ratio",
        "letter_ratio",
        "special_char_ratio",
        "has_port",
        "num_percent_encodings",
        "suspicious_keywords",
        "brand_domain_distance",
        "has_userinfo",
        "has_punycode_host",
        "is_url_shortener",
        "has_suspicious_tld",
        "brand_in_subdomain_or_path",
        "domain_label_entropy",
        "domain_digit_letter_transitions",
        "has_non_ascii_host",
        "num_hyphens_in_registrable",
    ]
    # Appended only when --host-features is on (live network probes).
    HOST_FEATURE_NAMES: ClassVar[list[str]] = [
        "dns_resolves",
        "domain_age_days",
        "domain_age_known",
        "has_tls_cert",
        "cert_age_days",
        "cert_self_signed",
        "cert_has_san",
        "http_reachable",
        "redirect_chain_length",
    ]
    SUSPICIOUS_KEYWORDS: ClassVar[list[str]] = [
        "login", "verify", "secure", "account", "update",
        "confirm", "bank", "paypal", "ebay", "signin",
        "password", "free", "winner", "click", "admin",
    ]
    MODELS: ClassVar[dict[str, dict]] = {
        "Random Forest": {
            "n_estimators": 200,
            "max_depth": 20,
            "min_samples_split": 5,
            "min_samples_leaf": 2,
            "random_state": RANDOM_SEED,
        },
        "Extra Trees": {
            "n_estimators": 300,
            "max_depth": 25,
            "min_samples_split": 3,
            "min_samples_leaf": 1,
            "random_state": RANDOM_SEED,
        },
        "Gradient Boosting": {
            "n_estimators": 200,
            "max_depth": 5,
            "learning_rate": 0.1,
            "min_samples_split": 5,
            "random_state": RANDOM_SEED,
        },
        "SVM": {
            "kernel": "rbf",
            "C": 10,
            "gamma": "scale",
        },
        "Logistic Regression": {
            "max_iter": 1000,
            "C": 1.0,
            "random_state": RANDOM_SEED,
        },
        "Neural Network": {
            "hidden_layer_sizes": (128, 64, 32),
            "activation": "relu",
            "solver": "adam",
            "max_iter": 500,
            "random_state": RANDOM_SEED,
            "early_stopping": True,
            "validation_fraction": 0.1,
        },
    }

class DatasetGenerator:
    """Generates realistic phishing and legitimate URLs for training"""
    LEGIT_DOMAINS: ClassVar[list[str]] = [
        "google.com", "facebook.com", "amazon.com", "apple.com",
        "microsoft.com", "twitter.com", "linkedin.com", "github.com",
        "wikipedia.org", "youtube.com", "netflix.com", "ebay.com",
        "paypal.com", "instagram.com", "reddit.com", "stackoverflow.com",
        "dropbox.com", "spotify.com", "airbnb.com", "uber.com",
        "gmail.com", "yahoo.com", "outlook.com", "hotmail.com",
        "chase.com", "wellsfargo.com", "bankofamerica.com",
        "cnn.com", "bbc.com", "reuters.com", "bloomberg.com",
    ]
    LEGIT_PATHS: ClassVar[list[str]] = [
        "/", "/about", "/login", "/signup", "/products",
        "/contact", "/help", "/support", "/account",
        "/profile", "/dashboard", "/search", "/blog",
    ]

    def __init__(self, seed=Config.RANDOM_SEED):
        # Instance RNG: seeding the global `random` module would leak
        # side effects into any caller that imports this module.
        self._random = random.Random(seed)

    def generate_legitimate_url(self):
        """Create a realistic legitimate URL"""
        domain = self._random.choice(self.LEGIT_DOMAINS)
        subdomain = self._random.choice(["", "www.", "mail.", "blog.", "shop."])
        path = self._random.choice(self.LEGIT_PATHS)
        params = ""
        if self._random.random() > 0.7:
            params = f"?id={self._random.randint(1000, 99999)}"
        scheme = "https://" if self._random.random() > 0.1 else "http://"
        return f"{scheme}{subdomain}{domain}{path}{params}"

    def generate_phishing_url(self):
        """Create a realistic phishing URL using common attack tactics"""
        typosquatting_domains = [
            "g00gle.com", "fac3book.com", "amaz0n.com", "appl3.com",
            "micros0ft.com", "tw1tter.com", "linked1n.com",
            "paypa1.com", "netfl1x.com", "instgram.com",
        ]

        def suspicious_domain():
            keyword = self._random.choice(["login-", "verify-", "secure-", "update-", "bank-"])
            random_part = ''.join(self._random.choices(string.ascii_lowercase, k=self._random.randint(5, 10)))
            tld = self._random.choice([".com", ".net", ".info", ".xyz", ".tk"])
            return keyword + random_part + tld

        def ip_address():
            return f"{self._random.randint(1, 255)}.{self._random.randint(0, 255)}.{self._random.randint(0, 255)}.{self._random.randint(1, 255)}"

        tactic_choice = self._random.random()
        if tactic_choice < 0.4:
            domain = self._random.choice(typosquatting_domains)
        elif tactic_choice < 0.7:
            domain = suspicious_domain()
        else:
            domain = ip_address()

        scheme = "https://" if self._random.random() > 0.6 else "http://"
        path = self._random.choice(["/login", "/signin", "/verify", "/confirm", "/update", "/account"])
        user_prefix = ""
        if self._random.random() > 0.85:
            user_prefix = ''.join(self._random.choices(string.ascii_lowercase, k=6)) + "@"
        params = ""
        if self._random.random() > 0.5:
            params = "?token=" + ''.join(self._random.choices(string.ascii_letters + string.digits, k=20))

        return f"{scheme}{user_prefix}{domain}{path}{params}"

    def generate_dataset(self, num_legitimate=None, num_phishing=None):
        """Generate the complete labeled dataset.

        Returns ``(urls, labels)`` with deduplicated URLs shuffled.
        Duplicates are removed because identical strings landing in both
        train and test splits would leak and inflate accuracy (the plain
        generator produced ~2,276 duplicate rows out of 10,000).
        """
        num_legitimate = (
            Config.NUM_LEGITIMATE_URLS if num_legitimate is None else num_legitimate
        )
        num_phishing = (
            Config.NUM_PHISHING_URLS if num_phishing is None else num_phishing
        )

        print(f"  \u2192 Generating {num_legitimate} legitimate URLs...")
        pairs = [(self.generate_legitimate_url(), 0) for _ in range(num_legitimate)]
        print(f"  \u2192 Generating {num_phishing} phishing URLs...")
        pairs += [(self.generate_phishing_url(), 1) for _ in range(num_phishing)]

        unique = {}
        for url, label in pairs:
            unique.setdefault(url, label)
        items = list(unique.items())
        self._random.shuffle(items)

        urls = [url for url, _ in items]
        labels = [label for _, label in items]

        print(
            f"  \u2713 Dataset created: {len(items)} unique URLs "
            f"({len(pairs) - len(items)} duplicates removed)"
        )
        print(f"    \u2022 Legitimate: {labels.count(0)}")
        print(f"    \u2022 Phishing:   {labels.count(1)}\n")

        return urls, labels

def load_csv_dataset(path, max_per_class=None, seed=Config.RANDOM_SEED):
    """Load a labeled URL dataset from a CSV with ``url`` and ``label`` columns.

    Labels are 0 (legitimate) / 1 (phishing); extra columns are ignored.
    Duplicate URLs are removed; a URL appearing with both labels is dropped
    as label noise. Returns shuffled ``(urls, labels)`` like
    ``DatasetGenerator.generate_dataset``. ``max_per_class`` subsamples each
    class (used with --quick).
    """
    pairs = {}
    conflicts = set()
    with open(path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields = {
            name.lower().strip(): name
            for name in (reader.fieldnames or [])
            if name
        }
        if "url" not in fields or "label" not in fields:
            raise ValueError(
                f"{path}: expected 'url' and 'label' columns, "
                f"got {reader.fieldnames}"
            )
        for row in reader:
            url = (row[fields["url"]] or "").strip()
            try:
                label = int(row[fields["label"]])
            except (TypeError, ValueError):
                continue
            if not url or label not in (0, 1) or url in conflicts:
                continue
            if url in pairs and pairs[url] != label:
                del pairs[url]
                conflicts.add(url)
                continue
            pairs[url] = label

    by_class = {0: [], 1: []}
    for url, label in pairs.items():
        by_class[label].append(url)
    if not by_class[0] or not by_class[1]:
        raise ValueError(
            f"{path}: need at least one legitimate (0) and one phishing (1) URL"
        )

    rng = random.Random(seed)
    items = []
    for label in (0, 1):
        class_urls = by_class[label]
        rng.shuffle(class_urls)
        if max_per_class:
            class_urls = class_urls[:max_per_class]
        items.extend((url, label) for url in class_urls)
    rng.shuffle(items)

    urls = [url for url, _ in items]
    labels = [label for _, label in items]
    print(f"  \u2713 Loaded dataset from {path}: {len(items)} unique URLs")
    print(f"    \u2022 Legitimate: {labels.count(0)}")
    print(f"    \u2022 Phishing:   {labels.count(1)}\n")
    return urls, labels


@lru_cache(maxsize=8192)
def _levenshtein_capped(a, b, cap=4):
    """Levenshtein distance, early-exiting once a row exceeds ``cap``."""
    if a == b:
        return 0
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        row_min = i
        for j, cb in enumerate(b, start=1):
            current.append(min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (ca != cb),
            ))
            row_min = min(row_min, current[j])
        if row_min > cap:
            return cap + 1
        previous = current
    return previous[-1]


class HostFeatureExtractor:
    """OPTIONAL live-network host features (off by default).

    Probes DNS, RDAP domain age, the TLS certificate and the redirect
    chain. Every probe is time-bounded, cached (negatives included) and
    fails to documented defaults. Private/loopback/link-local targets are
    refused unless ``allow_private_hosts=True`` (constructor only, never a
    CLI flag), so classifying a URL cannot probe an internal network.
    Response bodies are never read.
    """

    _UA = "PhishPro/0.1 (educational research)"
    _MAX_AGE_DAYS = 3650

    def __init__(self, timeout=3.0, allow_private_hosts=False, now_fn=None):
        self.timeout = timeout
        self.allow_private_hosts = allow_private_hosts
        self._now_fn = now_fn or (lambda: datetime.now(timezone.utc))
        self._dns_cache = {}
        self._age_cache = {}
        self._tls_cache = {}
        self._redirect_cache = {}
        self._rdap_rate_limited = False

    # -- parsing / safety helpers ------------------------------------------
    @staticmethod
    def _parse_url(url):
        try:
            parsed = urlparse(url if "://" in str(url) else "http://" + str(url))
            host = parsed.hostname or ""
            try:
                port = parsed.port
            except ValueError:  # invalid / out-of-range port
                port = None
            return parsed, host, port
        except (TypeError, ValueError):
            return None, "", None

    @staticmethod
    def _sanitize(parsed, host, port):
        """Rebuild the URL without userinfo/fragment (safe to request)."""
        if parsed.scheme not in ("http", "https") or not host:
            return None
        netloc = f"[{host}]" if ":" in host and not host.startswith("[") else host
        if port:
            netloc += f":{port}"
        return urlunparse(
            (parsed.scheme, netloc, parsed.path or "/", parsed.params,
             parsed.query, "")
        )

    def _resolve(self, host):
        if host not in self._dns_cache:
            try:
                infos = socket.getaddrinfo(host, None)
                self._dns_cache[host] = {info[4][0] for info in infos}
            except (OSError, UnicodeError):
                self._dns_cache[host] = set()
        return self._dns_cache[host]

    def _is_blocked(self, host, ips):
        """Refuse probes to non-global addresses unless explicitly allowed."""
        if self.allow_private_hosts:
            return False
        if not ips:
            return True
        for ip in ips:
            try:
                if ipaddress.ip_address(ip).is_global:
                    return False
            except ValueError:
                continue
        return True

    # -- RDAP domain age -----------------------------------------------------
    def _domain_age(self, registrable):
        if registrable in self._age_cache:
            return self._age_cache[registrable]
        age = -1
        if not self._rdap_rate_limited:
            try:
                request = urllib.request.Request(
                    f"https://rdap.org/domain/{registrable}",
                    headers={"User-Agent": self._UA},
                )
                with urllib.request.urlopen(
                    request, timeout=self.timeout
                ) as response:
                    payload = json.loads(
                        response.read().decode("utf-8", "replace")
                    )
                for event in payload.get("events", []):
                    if event.get("eventAction") == "registration":
                        when = datetime.fromisoformat(
                            str(event.get("eventDate", "")).replace("Z", "+00:00")
                        )
                        if when.tzinfo is None:
                            when = when.replace(tzinfo=timezone.utc)
                        age = max(
                            0,
                            min(
                                self._MAX_AGE_DAYS,
                                (self._now_fn() - when).days,
                            ),
                        )
                        break
            except urllib.error.HTTPError as exc:
                if exc.code == 429:  # circuit breaker: stop asking RDAP
                    self._rdap_rate_limited = True
            except Exception:  # any other failure -> unknown (-1)
                pass
        self._age_cache[registrable] = age
        return age

    # -- TLS certificate ------------------------------------------------------
    @staticmethod
    def _decode_cert(der):
        path = None
        try:
            with tempfile.NamedTemporaryFile(
                "w", suffix=".pem", delete=False
            ) as handle:
                handle.write(ssl.DER_cert_to_PEM_cert(der))
                path = handle.name
            return ssl._ssl._test_decode_cert(path)
        except Exception:
            return None
        finally:
            if path:
                try:
                    os.unlink(path)
                except OSError:
                    pass

    def _tls_info(self, host, port, probe_tls):
        key = (host, port)
        if key not in self._tls_cache:
            info = {
                "has_tls_cert": 0,
                "cert_age_days": -1,
                "cert_self_signed": 0,
                "cert_has_san": 0,
            }
            if probe_tls:
                try:
                    try:
                        ipaddress.ip_address(host)
                        is_ip = True
                    except ValueError:
                        is_ip = False
                    sni = None if is_ip else host.encode("idna").decode("ascii")
                    context = ssl._create_unverified_context()
                    raw = socket.create_connection(
                        (host, port), timeout=self.timeout
                    )
                    with context.wrap_socket(raw, server_hostname=sni) as conn:
                        der = conn.getpeercert(binary_form=True)
                    if der:
                        info["has_tls_cert"] = 1
                        cert = self._decode_cert(der)
                        if cert:
                            info["cert_has_san"] = (
                                1 if "subjectAltName" in cert else 0
                            )
                            info["cert_self_signed"] = (
                                1
                                if cert.get("issuer")
                                and cert.get("issuer") == cert.get("subject")
                                else 0
                            )
                            not_before = cert.get("notBefore")
                            if not_before:
                                when = datetime.strptime(
                                    not_before, "%b %d %H:%M:%S %Y %Z"
                                ).replace(tzinfo=timezone.utc)
                                info["cert_age_days"] = max(
                                    0,
                                    min(
                                        self._MAX_AGE_DAYS,
                                        (self._now_fn() - when).days,
                                    ),
                                )
                except Exception:  # unreachable / handshake failure -> defaults
                    pass
            self._tls_cache[key] = info
        return self._tls_cache[key]

    # -- redirect chain --------------------------------------------------------
    def _redirect_info(self, sanitised_url):
        if sanitised_url not in self._redirect_cache:
            counter = {"n": 0}
            extractor = self

            class _CountingHandler(urllib.request.HTTPRedirectHandler):
                def redirect_request(
                    self, req, fp, code, msg, headers, newurl
                ):
                    target = urlparse(newurl)
                    if target.scheme not in ("http", "https"):
                        return None
                    try:
                        ip = ipaddress.ip_address(target.hostname or "")
                    except ValueError:
                        pass  # domain hop: initial resolve already vetted
                    else:
                        if not extractor.allow_private_hosts and not ip.is_global:
                            return None
                    counter["n"] += 1
                    if counter["n"] > 5:
                        return None
                    return super().redirect_request(
                        req, fp, code, msg, headers, newurl
                    )

            result = (0, -1)
            try:
                opener = urllib.request.build_opener(
                    urllib.request.ProxyHandler({}),
                    urllib.request.HTTPSHandler(
                        context=ssl._create_unverified_context()
                    ),
                    _CountingHandler(),
                )
                request = urllib.request.Request(
                    sanitised_url, method="GET", headers={"User-Agent": self._UA}
                )
                with opener.open(request, timeout=self.timeout) as response:
                    response.close()  # headers only; body is never read
                result = (1, counter["n"])
            except urllib.error.HTTPError:
                result = (1, counter["n"])  # an HTTP error still means reachable
            except Exception:
                result = (0, -1)
            self._redirect_cache[sanitised_url] = result
        return self._redirect_cache[sanitised_url]

    # -- public API --------------------------------------------------------------
    def extract(self, url):
        out = {
            "dns_resolves": 0,
            "domain_age_days": -1,
            "domain_age_known": 0,
            "has_tls_cert": 0,
            "cert_age_days": -1,
            "cert_self_signed": 0,
            "cert_has_san": 0,
            "http_reachable": 0,
            "redirect_chain_length": -1,
        }
        parsed, host, port = self._parse_url(url)
        if parsed is None or not host:
            return out
        ips = self._resolve(host)
        out["dns_resolves"] = 1 if ips else 0
        if self._is_blocked(host, ips):
            return out
        registrable = registrable_domain(url)
        try:
            ipaddress.ip_address(registrable)
        except ValueError:
            if registrable:
                age = self._domain_age(registrable)
                out["domain_age_days"] = age
                out["domain_age_known"] = 1 if age >= 0 else 0
        probe_tls = parsed.scheme == "https" or port is not None
        out.update(self._tls_info(host, port or 443, probe_tls))
        sanitised = self._sanitize(parsed, host, port)
        if sanitised:
            reachable, chain = self._redirect_info(sanitised)
            out["http_reachable"] = reachable
            out["redirect_chain_length"] = chain
        return out


class FeatureExtractor:
    """
    Extracts 34 numerical features from URLs.

    CRITICAL IMPROVEMENT OVER PAPER:
    The original paper converted all features to binary (0 or 1) which
    threw away most of the information. We keep raw numerical values so
    the models can learn the actual patterns.
    """

    def __init__(self, use_host_features=False):
        self.use_host_features = use_host_features
        self.host_extractor = (
            HostFeatureExtractor() if use_host_features else None
        )
        self.feature_names = list(Config.FEATURE_NAMES)
        if use_host_features:
            self.feature_names += list(Config.HOST_FEATURE_NAMES)

    @staticmethod
    def calculate_entropy(text):
        """Calculate Shannon entropy - measures randomness/complexity"""
        if not text:
            return 0.0

        counter = Counter(text)
        length = len(text)
        entropy = -sum(
            (count / length) * math.log2(count / length)
            for count in counter.values()
        )
        return round(entropy, 4)

    _IPV4_PATTERN = re.compile(
        r"^(?:25[0-5]|2[0-4]\d|[01]?\d\d?)(?:\.(?:25[0-5]|2[0-4]\d|[01]?\d\d?)){3}$"
    )

    @staticmethod
    def has_ip_address(hostname):
        """Check if the hostname itself is an IPv4 address (path/query ignored)."""
        return 1 if FeatureExtractor._IPV4_PATTERN.match(hostname or "") else 0

    @staticmethod
    def count_subdomains(hostname):
        """Count subdomains: labels before the registrable domain.

        ``example.com`` -> 0, ``www.example.com`` -> 1, ``a.b.example.com`` -> 2.
        (Public-suffix rules such as ``example.co.uk`` are not handled.)
        """
        if not hostname:
            return 0
        return max(0, hostname.count(".") - 1)

    @staticmethod
    def split_hostname(hostname):
        """Split a hostname into labels / registrable label / suffix / TLD.

        Returns ``{"labels": [...], "registrable_label": str, "suffix": str,
        "subdomain_labels": [...], "tld": str}``. IP hosts and unparseable
        hosts get an empty registrable label (no brand semantics apply).
        """
        empty = {"labels": [], "registrable_label": "", "suffix": "",
                 "subdomain_labels": [], "tld": ""}
        if not hostname:
            return empty
        try:
            ipaddress.ip_address(hostname)
            return empty
        except ValueError:
            pass
        labels = [lb for lb in str(hostname).rstrip(".").lower().split(".") if lb]
        if not labels:
            return empty
        multi = len(labels) >= 3 and ".".join(labels[-2:]) in Config.MULTI_PART_SUFFIXES
        keep = 3 if multi else 2
        registrable = labels[-keep:] if len(labels) >= keep else labels
        return {
            "labels": labels,
            "registrable_label": registrable[0] if registrable else "",
            "suffix": ".".join(registrable[1:]) if len(registrable) > 1 else "",
            "subdomain_labels": labels[: len(labels) - len(registrable)],
            "tld": labels[-1],
        }

    _brand_labels_cache = None

    @classmethod
    def _brand_labels(cls):
        """BRAND_LABELS unioned with every legitimate-domain label."""
        if cls._brand_labels_cache is None:
            brands = set(Config.BRAND_LABELS)
            for domain in DatasetGenerator.LEGIT_DOMAINS:
                parts = [p for p in domain.lower().split(".") if p]
                if len(parts) >= 2:
                    brands.add(parts[-2])
                elif parts:
                    brands.add(parts[0])
            cls._brand_labels_cache = frozenset(brands)
        return cls._brand_labels_cache

    @classmethod
    def brand_domain_distance(cls, hostname):
        """Min Levenshtein distance from the registrable label to any brand.

        0 = the domain IS a known brand, 1 = one edit away (fac3book-style
        typosquat), capped at 4 (= "not close to any brand" / no label).
        """
        label = cls.split_hostname(hostname)["registrable_label"]
        if not label:
            return 4
        brands = cls._brand_labels()
        if label in brands:
            return 0
        best = 4
        for brand in brands:
            if abs(len(brand) - len(label)) >= best:
                continue
            dist = _levenshtein_capped(label, brand, cap=4)
            if dist < best:
                best = dist
                if best <= 1:
                    break
        return best

    @classmethod
    def brand_in_subdomain_or_path(cls, hostname, decoded_path):
        """1 if a known brand appears as a subdomain label or path segment.

        Catches lures like ``paypal.com.evil.com`` and ``evil.com/paypal``.
        The URL's own registrable brand is suppressed (paypal.com/paypal
        is not flagged). Exact token match always counts; substring match
        requires a brand of length >= 5 to avoid noise from short brands.
        Query/fragment are never inspected (they legitimately carry tokens).
        """
        parts = cls.split_hostname(hostname)
        own = parts["registrable_label"]
        brands = cls._brand_labels() - {own}
        text = " ".join(parts["subdomain_labels"]) + " " + (decoded_path or "")
        tokens = [t for t in re.split(r"[^a-z0-9]+", text.lower()) if t]
        long_brands = [b for b in brands if len(b) >= 5]
        for token in tokens:
            if token in brands:
                return 1
            if len(token) >= 5 and any(b in token for b in long_brands):
                return 1
        return 0

    @staticmethod
    def digit_letter_transitions(label):
        """Adjacent letter<->digit switches inside a domain label.

        ``fac3book`` -> 2, ``g00gle`` -> 2, ``facebook`` -> 0.
        """
        return sum(
            1 for a, b in zip(label, label[1:])
            if (a.isalpha() and b.isdigit()) or (a.isdigit() and b.isalpha())
        )

    def extract_features(self, url):
        """
        Extract all features from a single URL.
        Returns a dictionary of feature_name -> numeric_value
        """
        url = str(url).strip()
        try:
            parsed = urlparse(url if "://" in url else "http://" + url)
            hostname = parsed.hostname or ""
            path = parsed.path or ""
            try:
                has_port = 1 if parsed.port else 0
            except ValueError:  # invalid / out-of-range port in netloc
                has_port = 0
            has_https = 1 if parsed.scheme == "https" else 0
            has_userinfo = 1 if (parsed.username or parsed.password) else 0
            decoded_path = unquote(path)
        except (TypeError, ValueError):
            hostname = ""
            path = ""
            has_port = 0
            has_https = 0
            has_userinfo = 0
            decoded_path = ""

        num_dots = url.count(".")
        num_slashes = url.count("/")
        num_hyphens = url.count("-")
        num_underscores = url.count("_")
        num_equals = url.count("=")
        num_params = url.count("?")
        num_ampersands = url.count("&")
        num_at_signs = url.count("@")
        num_digits = sum(c.isdigit() for c in url)
        num_letters = sum(c.isalpha() for c in url)
        num_special = sum(not c.isalnum() for c in url)

        url_length = len(url)
        digit_ratio = round(num_digits / url_length, 4) if url_length else 0
        letter_ratio = round(num_letters / url_length, 4) if url_length else 0
        special_ratio = round(num_special / url_length, 4) if url_length else 0
        has_ip = self.has_ip_address(hostname)
        hostname_len = len(hostname)
        path_len = len(path)
        num_dots_path = path.count(".")
        num_subdoms = self.count_subdomains(hostname)
        entropy = self.calculate_entropy(url)
        num_percent_encodings = url.count("%")
        url_lower = url.lower()
        keyword_count = sum(
            1 for keyword in Config.SUSPICIOUS_KEYWORDS
            if keyword in url_lower
        )

        host_parts = self.split_hostname(hostname)
        registrable_label = host_parts["registrable_label"]
        host_labels = host_parts["labels"]
        registrable_domain_str = ".".join(
            host_labels[-3:] if len(host_labels) >= 3
            and ".".join(host_labels[-2:]) in Config.MULTI_PART_SUFFIXES
            else host_labels[-2:]
        ) if len(host_labels) >= 2 else hostname
        brand_distance = self.brand_domain_distance(hostname)
        brand_in_lure = self.brand_in_subdomain_or_path(hostname, decoded_path)
        label_entropy = self.calculate_entropy(registrable_label)
        transitions = self.digit_letter_transitions(registrable_label)
        has_punycode = 1 if any(lb.startswith("xn--") for lb in host_labels) else 0
        is_shortener = 1 if registrable_domain_str in Config.SHORTENER_DOMAINS else 0
        has_suspicious_tld = 1 if host_parts["tld"] in Config.SUSPICIOUS_TLDS else 0
        has_non_ascii = 1 if any(ord(c) > 127 for c in hostname) else 0
        hyphens_in_registrable = registrable_label.count("-")

        features = {
            "url_length": url_length,
            "num_dots": num_dots,
            "num_slashes": num_slashes,
            "num_hyphens": num_hyphens,
            "num_underscores": num_underscores,
            "num_equals": num_equals,
            "num_params": num_params,
            "num_ampersands": num_ampersands,
            "num_at_signs": num_at_signs,
            "num_digits": num_digits,
            "num_special_chars": num_special,
            "has_https": has_https,
            "has_ip_address": has_ip,
            "num_subdomains": num_subdoms,
            "hostname_length": hostname_len,
            "path_length": path_len,
            "num_dots_in_path": num_dots_path,
            "entropy": entropy,
            "digit_ratio": digit_ratio,
            "letter_ratio": letter_ratio,
            "special_char_ratio": special_ratio,
            "has_port": has_port,
            "num_percent_encodings": num_percent_encodings,
            "suspicious_keywords": keyword_count,
            "brand_domain_distance": brand_distance,
            "has_userinfo": has_userinfo,
            "has_punycode_host": has_punycode,
            "is_url_shortener": is_shortener,
            "has_suspicious_tld": has_suspicious_tld,
            "brand_in_subdomain_or_path": brand_in_lure,
            "domain_label_entropy": label_entropy,
            "domain_digit_letter_transitions": transitions,
            "has_non_ascii_host": has_non_ascii,
            "num_hyphens_in_registrable": hyphens_in_registrable,
        }

        if self.use_host_features:
            features.update(self.host_extractor.extract(url))

        return features

    def extract_features_for_urls(self, urls):
        """Extract features for an iterable of URLs -> (n, n_features) float array."""
        features_list = [self.extract_features(url) for url in urls]
        if features_list:
            features_array = np.array(
                [[f[name] for name in self.feature_names] for f in features_list],
                dtype=float,
            )
        else:
            features_array = np.empty((0, len(self.feature_names)))

        print("  \u2713 Features extracted successfully")
        print(f"    \u2022 Total features per URL: {len(self.feature_names)}")
        print(f"    \u2022 Feature matrix shape: {features_array.shape}\n")

        return features_array

def _phishing_proba(model, X):
    """P(phishing) for each row, resolving the column via ``classes_``.

    Shared by ModelTrainer and URLClassifier. Falls back to the last
    pipeline step's classes_ (pipelines expose classes_ in recent sklearn,
    older ones may not). Returns zeros if the model has no class 1.
    """
    probabilities = np.asarray(model.predict_proba(X), dtype=float)
    raw_classes = getattr(model, "classes_", None)
    classes = list(raw_classes) if raw_classes is not None else []
    if not classes:
        steps = getattr(model, "steps", None)
        if steps:
            classes = list(steps[-1][1].classes_)
    if 1 not in classes:
        return np.zeros(len(probabilities))
    return probabilities[:, classes.index(1)]


def _test_pr_metrics(y_test, prob_phishing):
    """(PR-AUC, recall@FPR<=1%, recall@FPR<=5%) from test probabilities.

    PR-AUC here is average precision (sklearn's formulation). The recall
    values pick their threshold on the test set itself, so they describe
    the ranking quality rather than a deployable operating point.
    """
    y_test = np.asarray(y_test)
    prob_phishing = np.asarray(prob_phishing, dtype=float)
    if len(np.unique(y_test)) < 2:
        return 0.0, 0.0, 0.0
    pr_auc = float(average_precision_score(y_test, prob_phishing))
    fpr, tpr, _ = roc_curve(y_test, prob_phishing)

    def recall_at(cap):
        return float(tpr[fpr <= cap + 1e-12].max())

    return pr_auc, recall_at(0.01), recall_at(0.05)


def registrable_domain(url):
    """Group key for domain-grouped splits: the registrable domain.

    ``www.mail.example.com`` -> ``example.com``; multi-part suffixes such
    as ``co.uk`` keep three labels. IP hosts group by the IP itself,
    localhost-ish hosts by ``localhost``, unparseable URLs by ``""``.
    """
    text = str(url)
    try:
        host = urlparse(text if "://" in text else "http://" + text).hostname or ""
    except (TypeError, ValueError):
        return ""
    if not host:
        return ""
    if host == "localhost" or host.endswith(".localhost"):
        return "localhost"
    try:
        ipaddress.ip_address(host)
        return host
    except ValueError:
        pass
    labels = [label for label in host.rstrip(".").split(".") if label]
    if len(labels) <= 2:
        return ".".join(labels)
    if ".".join(labels[-2:]) in Config.MULTI_PART_SUFFIXES:
        return ".".join(labels[-3:])
    return ".".join(labels[-2:])


class ModelTrainer:
    """Trains multiple ML models and picks the best one"""

    def __init__(self, model_names=None):
        self.models = self._initialize_models(model_names)
        self.best_model = None
        self.calibrated_model = None
        self.results = []

    def _initialize_models(self, model_names=None):
        """Create instances of all models we want to test (or a named subset)."""
        models = {
            "Random Forest": RandomForestClassifier(**Config.MODELS["Random Forest"]),

            "Extra Trees": ExtraTreesClassifier(**Config.MODELS["Extra Trees"]),

            "Gradient Boosting": GradientBoostingClassifier(**Config.MODELS["Gradient Boosting"]),

            "SVM": Pipeline([
                ("scaler", StandardScaler()),
                ("svm", SVC(**Config.MODELS["SVM"], probability=True, random_state=Config.RANDOM_SEED))
            ]),

            "Logistic Regression": Pipeline([
                ("scaler", StandardScaler()),
                ("lr", LogisticRegression(**Config.MODELS["Logistic Regression"]))
            ]),

            "Neural Network": Pipeline([
                ("scaler", StandardScaler()),
                ("nn", MLPClassifier(**Config.MODELS["Neural Network"]))
            ]),
        }
        if model_names is None:
            return models
        unknown = [name for name in model_names if name not in models]
        if unknown:
            raise ValueError(
                f"Unknown model(s): {unknown}. Choose from {list(models)}"
            )
        return {name: models[name] for name in model_names}

    def train_and_evaluate(self, X, y, groups=None):
        """
        Train all models and evaluate them using:
        1. Group-aware cross-validation on the training set
           (best model selected by CV PR-AUC)
        2. Final evaluation on a held-out test set

        With ``groups`` (one registrable domain per sample), both the
        holdout and the CV folds are domain-grouped: no domain appears
        in more than one partition, so scores cannot be inflated by
        near-identical URLs from a seen domain. Without groups, the
        legacy stratified split is used.
        """
        X = np.asarray(X)
        y = np.asarray(y)
        if groups is not None:
            groups = np.asarray(groups)
            if len(groups) != len(y):
                raise ValueError("groups must have one entry per sample")
            n_groups = len(set(groups.tolist()))
            if n_groups < Config.CV_FOLDS:
                raise ValueError(
                    f"grouped split needs at least {Config.CV_FOLDS} "
                    f"distinct groups, got {n_groups}"
                )
            splitter = StratifiedGroupKFold(
                n_splits=Config.CV_FOLDS,
                shuffle=True,
                random_state=Config.RANDOM_SEED,
            )
            train_idx, test_idx = next(splitter.split(X, y, groups))
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            groups_train = groups[train_idx]
            if set(groups_train.tolist()) & set(groups[test_idx].tolist()):
                raise RuntimeError("grouped split leaked a domain across train/test")
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y,
                test_size=Config.TEST_SIZE,
                random_state=Config.RANDOM_SEED,
                stratify=y,
            )
            groups_train = None
        self._X_train, self._y_train, self._groups_train = (
            X_train,
            y_train,
            groups_train,
        )

        print(f"  → Training set: {len(X_train)} samples")
        print(f"  → Test set:     {len(X_test)} samples\n")

        for model_name, model in self.models.items():
            print(f"  ▶ Training {model_name}...")
            if groups_train is not None:
                cv = StratifiedGroupKFold(
                    n_splits=Config.CV_FOLDS,
                    shuffle=True,
                    random_state=Config.RANDOM_SEED
                )
            else:
                cv = StratifiedKFold(
                    n_splits=Config.CV_FOLDS,
                    shuffle=True,
                    random_state=Config.RANDOM_SEED
                )
            cv_scores = cross_val_score(
                model, X_train, y_train,
                cv=cv, scoring="average_precision", groups=groups_train
            )
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, zero_division=0)
            recall = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)
            pr_auc, recall_fpr_001, recall_fpr_005 = _test_pr_metrics(
                y_test, _phishing_proba(model, X_test)
            )

            print(f"    ✓ CV PR-AUC:     {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
            print(f"      Test Accuracy: {accuracy:.4f}")
            print(f"      Precision:     {precision:.4f}")
            print(f"      Recall:        {recall:.4f}")
            print(f"      F1-Score:      {f1:.4f}")
            print(f"      PR-AUC:        {pr_auc:.4f}")
            print(f"      Recall@1%FPR:  {recall_fpr_001:.4f}")
            print(f"      Recall@5%FPR:  {recall_fpr_005:.4f}\n")

            self.results.append({
                "model_name": model_name,
                "cv_pr_auc": cv_scores.mean(),
                "cv_pr_auc_std": cv_scores.std(),
                "pr_auc": pr_auc,
                "recall_at_fpr_001": recall_fpr_001,
                "recall_at_fpr_005": recall_fpr_005,
                "test_accuracy": accuracy,
                "precision": precision,
                "recall": recall,
                "f1_score": f1,
                "model_instance": model
            })

        if not self.results:
            raise ValueError("No models were trained (check model_names)")
        # Select on cross-validation PR-AUC: using the test set to pick
        # the winner would leak it and inflate the reported score.
        self.results.sort(key=lambda x: x["cv_pr_auc"], reverse=True)
        self.best_model = self.results[0]["model_instance"]
        self._calibrate_best()

        return self.results

    def _calibrate_best(self):
        """Fit sigmoid calibration for the CV winner on TRAINING data only.

        The held-out test set is never touched, so the calibrated
        probabilities stay honest. ``best_model`` remains the raw CV winner
        (``results`` keep pointing at it); ``calibrated_model`` is what
        classification uses. Falls back 3 folds -> 2 folds -> none.
        """
        self.calibrated_model = None
        X_train, y_train, groups_train = (
            self._X_train,
            self._y_train,
            self._groups_train,
        )
        for folds in (Config.CALIBRATION_FOLDS, 2):
            if groups_train is not None:
                if len(set(groups_train.tolist())) < folds:
                    continue
                splitter = StratifiedGroupKFold(
                    n_splits=folds,
                    shuffle=True,
                    random_state=Config.RANDOM_SEED,
                )
                splits = list(splitter.split(X_train, y_train, groups_train))
            else:
                splitter = StratifiedKFold(
                    n_splits=folds,
                    shuffle=True,
                    random_state=Config.RANDOM_SEED,
                )
                splits = list(splitter.split(X_train, y_train))
            try:
                calibrated = CalibratedClassifierCV(
                    clone(self.best_model),
                    method="sigmoid",
                    cv=splits,
                    ensemble=False,
                )
                calibrated.fit(X_train, y_train)
            except Exception as exc:  # tiny/one-class fold etc: try fewer folds
                print(
                    f"  \u26a0 Calibration with {folds} folds failed "
                    f"({exc}); retrying with fewer folds."
                )
                continue
            self.calibrated_model = calibrated
            print(
                f"  \u2713 Calibrated best model (sigmoid, {folds}-fold, "
                "training data only)"
            )
            return
        print("  \u26a0 Calibration skipped; using raw best-model probabilities.")

    def print_comparison(self):
        """Print a nice comparison table"""
        if not self.results:
            print("  No models trained yet.")
            return
        print()
        print(f"  {'Model':<25} {'Test Accuracy':>15} {'vs Paper':>12}")
        print("  " + "─" * 60)
        print(f"  {'Paper (ANN/BPN)':<25} {Config.PAPER_BASELINE_ACCURACY * 100:>14.2f}% {'baseline':>12}")
        print()

        for result in self.results:
            accuracy_pct = result["test_accuracy"] * 100
            improvement = (result["test_accuracy"] - Config.PAPER_BASELINE_ACCURACY) * 100
            print(f"  {result['model_name']:<25} {accuracy_pct:>14.2f}% {improvement:>11.2f}%")

        print()
        print("  " + "═" * 60)
        best = self.results[0]
        improvement = (best["test_accuracy"] - Config.PAPER_BASELINE_ACCURACY) * 100
        print(f"  🏆 Best Model: {best['model_name']}")
        print(f"     Test Accuracy: {best['test_accuracy'] * 100:.2f}%")
        print(f"     PR-AUC (test): {best['pr_auc']:.4f}")
        print(f"     Recall@5%FPR:  {best['recall_at_fpr_005']:.4f}")
        print(f"     Improvement over paper: +{improvement:.2f}%")
        print("  " + "═" * 60)
        print()

class URLClassifier:
    """Uses the trained model to classify new URLs"""

    def __init__(
        self, model, feature_extractor,
        threshold=Config.CLASSIFICATION_THRESHOLD,
    ):
        if not 0 < threshold < 1:
            raise ValueError(f"threshold must be in (0, 1), got {threshold}")
        self.model = model
        self.feature_extractor = feature_extractor
        self.threshold = threshold

    def classify_url(self, url):
        """
        Classify a single URL as phishing or legitimate.

        Returns a dict with ``label``, ``confidence`` (probability assigned
        to the predicted label) and per-class probabilities as formatted
        strings, plus ``probability_phishing`` as a float in [0, 1].
        Classes are read from the model (``classes_``) instead of assuming
        column order, so pipelines / reversed class order stay correct.
        """
        features = self.feature_extractor.extract_features(url)
        names = getattr(
            self.feature_extractor, "feature_names", Config.FEATURE_NAMES
        )
        X = np.array([[features[name] for name in names]], dtype=float)
        expected = getattr(self.model, "n_features_in_", None)
        if expected is None and hasattr(self.model, "steps"):
            expected = getattr(self.model.steps[-1][1], "n_features_in_", None)
        if expected is not None and expected != X.shape[1]:
            raise ValueError(
                f"feature mismatch: extractor produced {X.shape[1]} features "
                f"but model expects {expected} (host-features flag mismatch?)"
            )

        prob_phishing = float(_phishing_proba(self.model, X)[0])
        prob_legitimate = 1.0 - prob_phishing
        # The label comes from the (calibrated) probability compared
        # with the deployment threshold -- never from model.predict,
        # which would ignore both calibration and the threshold.
        prediction = 1 if prob_phishing >= self.threshold else 0
        confidence = prob_phishing if prediction == 1 else prob_legitimate

        return {
            "url": url,
            "label": "\U0001f6a8 PHISHING" if prediction == 1 else "\u2705 LEGITIMATE",
            "confidence": f"{confidence * 100:.2f}%",
            "prob_legitimate": f"{prob_legitimate * 100:.2f}%",
            "prob_phishing": f"{prob_phishing * 100:.2f}%",
            "probability_phishing": prob_phishing,
            "threshold": self.threshold,
        }

    def demo_predictions(self):
        """Run predictions on a set of example URLs"""
        print()

        test_urls = [
            "https://www.google.com/search?q=machine+learning",
            "https://github.com/tensorflow/tensorflow",
            "https://www.amazon.com/dp/B08XYZ123",
            "https://mail.google.com/mail/u/0/",
            "https://www.wikipedia.org/wiki/Phishing",
            "http://g00gle-login.com/signin?verify=true",
            "http://192.168.1.100/admin/login.php",
            "http://secure-paypal-verify.xyz/account",
            "http://micros0ft-update.tk/download",
            "http://user@fac3book.net/signin.asp?token=abc123",
        ]

        print("  Sample URL Classifications:\n")
        for url in test_urls:
            result = self.classify_url(url)
            display_url = url if len(url) <= 45 else url[:42] + "..."
            print(f"  {result['label']:<15} {result['confidence']:>7}   {display_url}")

        print()

MODEL_KEYS = {
    "random-forest": "Random Forest",
    "extra-trees": "Extra Trees",
    "gradient-boosting": "Gradient Boosting",
    "svm": "SVM",
    "logistic-regression": "Logistic Regression",
    "neural-network": "Neural Network",
}


def _ensure_utf8_stdout():
    """Avoid UnicodeEncodeError on Windows consoles (cp1252) when printing."""
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is None:
        return
    try:
        reconfigure(encoding="utf-8", errors="replace")
    except (OSError, ValueError):
        pass


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "PhishPro: train URL-phishing classifiers on a synthetic "
            "dataset and classify URLs. See README.md for limitations."
        )
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help=(
            "Small dataset (500 URLs/class) and only Random Forest + "
            "Logistic Regression; useful for smoke tests."
        ),
    )
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        metavar="CSV",
        help=(
            "Train on a real labeled CSV (columns: url,label with label "
            "0=legitimate, 1=phishing) instead of the synthetic generator. "
            "With --quick, at most 500 URLs/class are used."
        ),
    )
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=None,
        help="URLs per class to generate (default: 5000, or 500 with --quick)",
    )
    parser.add_argument(
        "--models",
        type=str,
        default=None,
        help=(
            "Comma-separated subset: random-forest,extra-trees,"
            "gradient-boosting,svm,logistic-regression,neural-network"
        ),
    )
    parser.add_argument(
        "--url",
        action="append",
        default=[],
        metavar="URL",
        help="Classify this URL after training (repeatable)",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help=(
            "Prompt for URLs on stdin after training "
            "(off by default so runs never block)"
        ),
    )
    parser.add_argument(
        "--host-features",
        action="store_true",
        help=(
            "Also extract 9 live-network host features (DNS, RDAP domain "
            "age, TLS certificate, redirect chain). Off by default: slow, "
            "needs internet, and sends each hostname to third parties."
        ),
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        metavar="P",
        help=(
            "Decision threshold on P(phishing) for the final label "
            "(default 0.5). Lower it to catch more phishing at the "
            "cost of more false alarms; raise it for fewer false alarms."
        ),
    )
    args = parser.parse_args(argv)
    if args.samples_per_class is not None and args.samples_per_class <= 0:
        parser.error("--samples-per-class must be positive")
    if args.threshold is not None and not 0 < args.threshold < 1:
        parser.error("--threshold must be between 0 and 1 (exclusive)")
    return args


def _print_classification_result(result):
    print()
    print(f"  {result['label']}  {result['url']}")
    print(f"    Confidence:  {result['confidence']}")
    print(f"    P(Legit):    {result['prob_legitimate']}")
    print(f"    P(Phishing): {result['prob_phishing']}")
    print(f"    Threshold:   {result.get('threshold', Config.CLASSIFICATION_THRESHOLD)}\n")


def main(argv=None):
    """
    Main entry point - runs the complete pipeline:
    1. Generate dataset
    2. Extract features
    3. Train models
    4. Show results
    5. Demo predictions
    6. Optionally classify --url values / interactive URLs
    """
    _ensure_utf8_stdout()
    args = parse_args(argv)

    if args.quick:
        samples_per_class = 500
        model_names = ["Random Forest", "Logistic Regression"]
    else:
        samples_per_class = args.samples_per_class or Config.NUM_LEGITIMATE_URLS
        model_names = None
    if args.models:
        model_names = [
            MODEL_KEYS[key.strip()]
            for key in args.models.split(",")
            if key.strip()
        ]

    print("\n")
    print("    PHISHING URL DETECTION - IMPROVED ML IMPLEMENTATION".center(70))
    print("    Goal: compare 6 classifiers against the paper's 76.2% baseline".center(70))
    _origin = (
        f"training data: {args.data}"
        if args.data
        else "synthetic-data benchmark - see README limitations"
    )
    print(f"    ({_origin})".center(70))
    if args.host_features:
        print("    (--host-features: live DNS/RDAP/TLS/HTTP probes per URL;")
        print("     slow, needs internet, reveals hostnames to third parties)")
    print()

    if args.data:
        if args.samples_per_class:
            print("  (--samples-per-class is ignored with --data)")
        urls, labels = load_csv_dataset(
            args.data,
            max_per_class=samples_per_class if args.quick else None,
        )
    else:
        generator = DatasetGenerator()
        urls, labels = generator.generate_dataset(
            num_legitimate=samples_per_class, num_phishing=samples_per_class
        )

    extractor = FeatureExtractor(use_host_features=args.host_features)
    X = extractor.extract_features_for_urls(urls)
    y = np.array(labels)

    trainer = ModelTrainer(model_names=model_names)
    groups = [registrable_domain(url) for url in urls]
    results = trainer.train_and_evaluate(X, y, groups=groups)
    trainer.print_comparison()

    classifier = URLClassifier(
        trainer.calibrated_model or trainer.best_model,
        extractor,
        threshold=(
            Config.CLASSIFICATION_THRESHOLD
            if args.threshold is None
            else args.threshold
        ),
    )
    classifier.demo_predictions()

    print("    \u2713 SUCCESS! System Ready".center(70))
    print(f"    Best Model: {results[0]['model_name']}".center(70))
    print(f"    Accuracy: {results[0]['test_accuracy'] * 100:.2f}%".center(70))
    print()

    for url in args.url:
        _print_classification_result(classifier.classify_url(url))

    if args.interactive:
        print("\u2500" * 72)
        print("  Enter URLs to classify (type 'quit' to exit):\n")
        while True:
            try:
                url = input("  URL: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n  Thanks for using the phishing detector!")
                break

            if url.lower() in ("quit", "exit", "q"):
                print("\n  Thanks for using the phishing detector!")
                break

            if not url:
                continue

            _print_classification_result(classifier.classify_url(url))


if __name__ == "__main__":
    main()