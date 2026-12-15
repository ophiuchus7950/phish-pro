# PhishPro — Phishing URL Detection with ML

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

PhishPro is an educational machine-learning experiment that classifies URLs as
**phishing** or **legitimate** from 34 lexical (URL-string) features, with 9
optional live host features (DNS/TLS/domain-age) behind a single flag. It can
train on a built-in synthetic dataset or on a real-world CSV built from
PhishTank + Tranco, compares six scikit-learn classifiers with
leakage-resistant evaluation, calibrates the winner, and reports each model
against a 76.2% accuracy baseline from an earlier paper — a baseline this
project does **not** reproduce (its ANN/back-propagation network was not
reimplemented here).

> ## ⚠️ Read first: two data modes, two very different accuracies
>
> **Default (synthetic) mode** generates its training data in code: legitimate
> URLs from a fixed list of well-known domains, phishing URLs from
> typosquatting, keyword+random domains, and raw IPs. The classes are
> separable **by construction**, so synthetic scores near 100% only measure
> fit to *this generator* — with the current brand features the synthetic
> quick run is literally perfect (see Results), which is a generator artifact,
> not detection skill.
>
> **`--data` (real-world) mode** trains on PhishTank phishing URLs and Tranco
> legitimate domains. Scores there are lower and far more meaningful — but the
> legitimate side is bare domain roots (`https://example.com/`), which still
> leaks some shortcuts (see [Limitations](#limitations--responsible-use)).
> Judging this project by the synthetic numbers alone would be misleading.

## Features

- **Two data modes** — a seeded synthetic generator (5,000 legitimate + 5,000
  phishing URLs by default, deduplicated) *or* a real-world CSV via
  `--data urls.csv` (`url,label` columns; build one with
  `scripts/fetch_real_data.py` from PhishTank + Tranco).
- **34-feature extractor** — raw numeric lexical features (lengths, ratios,
  entropy, …) plus brand-aware signals: Levenshtein distance from the domain
  label to known brands (`fac3book` → 1), userinfo present, punycode,
  shorteners, suspicious TLDs, brand names hiding in subdomains/paths,
  digit-letter transitions in the domain label, and more.
- **Leakage-resistant evaluation** — train/test splits and cross-validation
  group URLs by registrable domain (a domain never appears on both sides),
  and models are ranked by CV **PR-AUC**, with recall at 1%/5% false-positive
  rates reported on the test set.
- **Calibrated probabilities + tunable threshold** — the winning model is
  sigmoid-calibrated on training data only (5-fold grouped holdout intact),
  and the label is decided by P(phishing) ≥ `--threshold`.
- **Optional host features** (`--host-features`) — 9 live signals (DNS
  resolves, RDAP domain age, TLS certificate presence/age/self-signed/SAN,
  reachability, redirect chain length). Off by default: they need network
  access, are slower, and probe third-party hosts; private/loopback targets
  are refused.
- **URL classifier CLI** — prints the predicted label plus
  P(legitimate) / P(phishing) for any URL.

## Results

### Real data (`--data data/phishpro_urls.csv`) — verified

8,000 URLs (4,000 phishing + 4,000 legitimate), grouped-by-domain split
(6,400 train / 1,600 test), best model selected by CV PR-AUC and sigmoid-
calibrated on the training split only. Note the honest drop from the
synthetic benchmark's perfect scores:

| Model | CV PR-AUC | Test accuracy | Test PR-AUC | Recall@1% FPR | Recall@5% FPR |
|---|---|---|---|---|---|
| Random Forest | 0.9954 ± 0.0015 | 98.75% | 0.9979 | 0.9875 | 0.9962 |
| Gradient Boosting | 0.9949 ± 0.0034 | 98.88% | 0.9982 | 0.9900 | 0.9950 |
| Neural Network | 0.9941 ± 0.0024 | 98.88% | 0.9984 | 0.9862 | 0.9962 |
| Logistic Regression | 0.9938 ± 0.0018 | 98.06% | 0.9974 | 0.9675 | 0.9950 |
| Extra Trees | 0.9933 ± 0.0010 | 98.94% | 0.9977 | 0.9875 | 0.9962 |
| SVM | 0.9932 ± 0.0018 | 98.81% | 0.9949 | 0.9862 | 0.9950 |

Dataset provenance: built by `scripts/fetch_real_data.py` from the
**PhishTank (Cisco Talos)** verified-phishing feed and the **Tranco** top-1M
list (list ID `Q2ZV4`, accessed 2026-12-15; legitimate entries are that
domain's root URL `https://<domain>/`, seeded sample), with hostnames
appearing in both classes removed. It is tracked in git as
`data/phishpro_urls.csv` (source label `phishpro-urls`) — re-run the script
to refresh it.

> **Known distribution-shift caveat:** because the legitimate URLs are bare
> domain roots (no path), the real-data model learns "has a path/query →
> phishing" and currently flags path-bearing legitimate URLs — e.g.
> `https://www.google.com` scored **PHISHING at 91.01%** in the verified run,
> and all five built-in legitimate demo URLs (which contain paths) flipped
> to phishing at 99.84%–99.98%. The synthetic-mode model classifies those
> same demo URLs correctly. Fixing this needs legitimate URLs *with* real
> paths (see Roadmap) — the grouped metrics above are still valid for
> root-vs-phishing discrimination, but do not read them as general
> URL-classifier accuracy.

### Synthetic data (default) — perfect scores are an artifact

Verified quick-mode run (`python phishpro.py --quick`, 500 URLs/class →
942 unique after deduplication): Random Forest and Logistic Regression both
reach CV PR-AUC 1.0000 ± 0.0000 with every test metric (accuracy, precision,
recall, F1, PR-AUC, recall@1%/5% FPR) at 1.0000. The classes are separable by
construction — the generator's templates (typosquatting, keyword domains,
raw IPs) are exactly what the feature set detects, brand features included —
so treat this as a pipeline smoke test, not a detection result.

Historical note: the original Colab run (pre-refactor code, no
deduplication — 2,276 duplicate rows in 10,000) reported 99.45%–100.00% vs.
the paper's 76.20%. Quoted for provenance only; duplicates leaked across
train/test splits, and the paper was not reproduced.

## Tech stack

- **Python 3.10+**
- **NumPy** and **scikit-learn** (see `requirements.txt`) — everything else is
  the Python standard library. (An earlier version used pandas; the pipeline
  now works directly with lists/NumPy arrays.)

## Project structure

```
phishpro/
├── phishpro.py                        # CLI + full pipeline (single file)
├── notebooks/
│   └── phishing_url_detection.ipynb   # Interactive walkthrough (no outputs)
├── tests/
│   └── test_phishpro.py               # pytest suite
├── scripts/
│   └── fetch_real_data.py             # Build data/phishpro_urls.csv (PhishTank + Tranco)
├── data/
│   └── phishpro_urls.csv              # Tracked dataset (4,000 phishing + 4,000 legitimate)
├── requirements.txt
├── pyproject.toml                     # Ruff + pytest configuration
├── .github/workflows/ci.yml           # Lint + tests + quick smoke run
├── extension/                       # Chromium MV3 browser extension (see below)
└── LICENSE
```

## Getting started

### Prerequisites

- Python 3.10 or newer
- `pip`

### Install

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### Run

```bash
# Full run: 5,000 URLs/class, all six models with 5-fold CV (takes minutes)
python phishpro.py

# Quick run: 500 URLs/class, Random Forest + Logistic Regression (~15s)
python phishpro.py --quick

# Quick run + classify your own URLs
python phishpro.py --quick --url https://www.google.com --url http://192.168.1.100/admin/login.php

# Train a subset of models
python phishpro.py --quick --models random-forest,svm

# Real-world data (build data/phishpro_urls.csv first — see scripts/fetch_real_data.py)
python scripts/fetch_real_data.py
python phishpro.py --data data/phishpro_urls.csv

# Stricter operating point: only flag phishing at >= 90% confidence
python phishpro.py --quick --threshold 0.9

# Add 9 live host features (DNS / TLS / domain age — needs network, slower)
python phishpro.py --data data/phishpro_urls.csv --host-features --url https://www.google.com

# Interactive prompt for URLs (only with this flag; runs never block otherwise)
python phishpro.py --quick --interactive

# Unit tests + lint
pytest -q
ruff check phishpro.py tests
```

All flags are documented in `python phishpro.py --help`. Models are retrained
from scratch on every run — there is no saved model file.

### Sample output (`--quick`, abridged)

```
  ✓ Dataset created: 942 unique URLs (58 duplicates removed)
  ▶ Training Random Forest...
    ✓ CV PR-AUC: 1.0000 ± 0.0000
      Test Accuracy: 1.0000
      PR-AUC (test): 1.0000
      Recall@5%FPR:  1.0000

  ✓ Calibrated best model (sigmoid, 3-fold, training data only)

  Sample URL Classifications:

  🚨 PHISHING       99.93%   http://user@fac3book.net/signin.asp?token=...

  ✅ LEGITIMATE  https://www.google.com
    Confidence:  99.76%
    P(Legit):    99.76%
    P(Phishing): 0.24%
    Threshold:   0.50
```

## How it works

1. **Load data** — either generate a balanced synthetic dataset
   (`DatasetGenerator`: legitimate URLs from well-known domains; phishing via
   typosquatting, keyword-based domains, or IP hosts; deduplicated, shuffled
   with a seeded `random.Random(42)`) or load a real CSV with `--data`
   (`load_csv_dataset`: `url,label` columns, deduplicated, conflicting labels
   dropped).
2. **Extract features** (`FeatureExtractor`): 34 numeric lexical features per
   URL (table below), plus 9 live host features with `--host-features`.
   Returned as a NumPy array in a fixed column order.
3. **Train & evaluate** (`ModelTrainer`): URLs are grouped by registrable
   domain; the test set is the first fold of a stratified group 5-fold split,
   so no domain appears on both sides. Models are ranked by cross-validated
   **PR-AUC**; accuracy/precision/recall/F1 and recall at 1%/5% FPR are
   reported on the held-out test part. The winner is then sigmoid-calibrated
   using grouped folds of the *training* data only.
4. **Classify** (`URLClassifier`): calibrated `P(phishing)` (read via the
   model's `classes_` so pipelines and class ordering are safe); the label is
   phishing iff that probability meets `--threshold` (default 0.5).

### The 34 lexical features

| Feature | Meaning |
|---|---|
| `url_length` | Length of the full URL |
| `num_dots`, `num_slashes`, `num_hyphens`, `num_underscores`, `num_equals`, `num_params`, `num_ampersands`, `num_at_signs` | Character counts in the URL |
| `num_digits`, `num_special_chars` | Digit / non-alphanumeric character counts |
| `has_https` | 1 if the URL scheme is `https` |
| `has_ip_address` | 1 if the **hostname** is an IPv4 address |
| `num_subdomains` | Labels before the registrable domain (`www.example.com` → 1) |
| `hostname_length`, `path_length`, `num_dots_in_path` | Parsed component sizes |
| `entropy` | Shannon entropy of the URL string |
| `digit_ratio`, `letter_ratio`, `special_char_ratio` | Character-class proportions |
| `has_port` | 1 if an explicit port is present in the netloc |
| `num_percent_encodings` | Count of `%` (percent-encoding) |
| `suspicious_keywords` | How many of 16 keywords (login, verify, secure, …) appear |
| `brand_domain_distance` | Edit distance from the domain label to the nearest known brand (0 = exact brand, 1 = typosquat like `fac3book`, capped at 4) |
| `has_userinfo` | 1 if the URL carries `user:pass@` userinfo |
| `has_punycode_host` | 1 if any hostname label starts with `xn--` |
| `is_url_shortener` | 1 if the registrable domain is a known shortener (`bit.ly`, `t.co`, …) |
| `has_suspicious_tld` | 1 for commonly abused TLDs (`.xyz`, `.top`, `.tk`, …) |
| `brand_in_subdomain_or_path` | 1 if a brand name appears in a subdomain label or path segment (e.g. `paypal.com.evil.com`) |
| `domain_label_entropy` | Shannon entropy of the registrable domain label |
| `domain_digit_letter_transitions` | Letter↔digit switches in the domain label (`fac3book` → 2) |
| `has_non_ascii_host` | 1 if the hostname contains non-ASCII (homograph) characters |
| `num_hyphens_in_registrable` | Hyphens inside the registrable domain label |

**Optional host features** (`--host-features`, 9 more, fetched live): DNS
resolution, RDAP domain age (days, −1 = unknown), TLS certificate present /
age / self-signed / has SAN, HTTP reachability, and redirect chain length.
Private/loopback targets are refused by default.

### Models compared

| Model | Key hyperparameters |
|---|---|
| Random Forest | 200 trees, max depth 20 |
| Extra Trees | 300 trees, max depth 25 |
| Gradient Boosting | 200 trees, learning rate 0.1, max depth 5 |
| SVM | RBF kernel, C=10 (scaled pipeline, seeded probabilities) |
| Logistic Regression | C=1.0, max_iter 1000 (scaled pipeline) |
| Neural Network | MLP (128, 64, 32), Adam, max_iter 500 (scaled pipeline) |

## Browser extension

An unpacked Chromium (Chrome/Edge/Brave) MV3 extension lives in
[`extension/`](extension/README.md): popup verdict for the current tab plus a
page-link scan that outlines and badges suspicious links. It runs the same
34-feature logistic-regression model locally in the browser (weights exported
by `scripts/export_extension_model.py`; JS/Python feature parity verified
bit-for-bit) and makes no network requests. Load it via
`chrome://extensions` → Developer mode → **Load unpacked** → this repo's
`extension/` folder. Details, privacy notes, and limitations:
[`extension/README.md`](extension/README.md).

## Limitations & responsible use

- **Synthetic mode is circular.** In the default mode the generator and the
  features encode the same assumptions (typosquats, IPs, "login"-style
  keywords), so synthetic scores — currently a perfect 1.0000 on the quick
  run — say nothing about real phishing. Use their *ranking* behaviour only
  as a smoke test; `--data` mode is the honest benchmark.
- **Real data still leaks a little.** Tranco legitimate URLs are bare domain
  roots (`https://example.com/`), which inflates features like `path_length`
  and `has_https` as class signals. Grouped-by-domain splits stop the worst
  memorisation, but expect real-world numbers below the CSV benchmark.
- **Lexical features by default.** The 34 default features read only the URL
  string. `--host-features` adds live DNS/TLS/RDAP signals, but those probe
  third-party hosts (network access, latency, privacy), fail soft to
  "unknown", and there is still no page-content or reputation signal.
- **The old demo miss is fixed.** `http://user@fac3book.net/signin.asp?token=abc123`
  is now flagged phishing (brand distance 1 + userinfo) — a reminder that
  targeted features beat raw character counts.
- **No model persistence.** Every run retrains from scratch.
- **Educational/defensive use only.** The phishing-URL generator synthesises
  look-alike URLs for training data; use this project for detection research
  and teaching, not for creating deceptive links.

## Roadmap

- [x] Train/evaluate on real data (PhishTank phishing + Tranco legitimate
      via `scripts/fetch_real_data.py`, `--data data/phishpro_urls.csv`).
- [x] Add optional host-based features (domain age, DNS, certificate,
      redirects) behind `--host-features`.
- [x] Leakage-resistant grouped evaluation (by registrable domain),
      PR-AUC model selection, calibrated probabilities, tunable threshold.
- [ ] Legitimate URLs with real paths (not just Tranco roots) to remove the
      remaining shortcut features in real-data mode.
- [ ] Save/load trained models (e.g. joblib) so classification doesn't
      retrain.
- [ ] Add the full citation for the 76.2% paper baseline (not recorded in the
      original notebook).

## License

MIT — see [LICENSE](LICENSE).
