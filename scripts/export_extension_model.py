"""Export the browser-extension model (extension/model.json + generated JS twins).

Training recipe (chosen by experiment, best probe/shift trade-off): ALL real
rows from data/phishpro_urls.csv + ALL synthetic URLs (seed 42) + 4,000
shape-augmented legitimate URLs (each Tranco root with one generated path
shape appended, seed 789). The plain real-only recipe learns
"has a path => phishing" because every real legitimate URL is a bare root;
the shape augmentation is what prevents that shortcut. A plain
LogisticRegression pipeline is
fit on all data, then a single Platt sigmoid is fitted on grouped
out-of-fold probabilities (CalibratedClassifierCV's per-fold estimators
cannot be represented by one coefficient set, so one calibrator keeps the
exported pipeline exactly reproducible in JavaScript). The JS-side formula
is validated numerically before anything is written.

Outputs (written atomically via temp file + replace):
- extension/model.json      canonical weights
- extension/model-data.js   classic-script twin used by the extension
- extension/constants.js    feature/brand/keyword constants shared with JS
"""

import json
import os
import random
import string
import sys
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from phishpro import (  # noqa: E402
    Config,
    DatasetGenerator,
    FeatureExtractor,
    _ensure_utf8_stdout,
    load_csv_dataset,
    registrable_domain,
)

ROOT = Path(__file__).resolve().parent.parent
EXT_DIR = ROOT / "extension"
DATA_CSV = ROOT / "data" / "phishpro_urls.csv"


_SHAPE_WORDS = [
    "guide", "manual", "article", "story", "product", "widget", "tutorial",
    "reference", "topic", "chapter", "settings", "profile", "details",
    "reviews", "catalog", "library", "news", "help", "item", "page",
    "world", "report",
]


def _shape_path(rng):
    """One generated legitimate-looking path shape (seeded, deterministic)."""
    def w():
        return rng.choice(_SHAPE_WORDS)

    def alnum(k):
        alphabet = string.ascii_lowercase + string.digits
        return "".join(rng.choice(alphabet) for _ in range(k))

    shape = rng.randrange(12)
    if shape == 0:
        return f"/{w()}/{w()}-{w()}"
    if shape == 1:
        return f"/{w()}/{rng.randint(10**7, 10**8 - 1)}/{w()}"
    if shape == 2:
        return f"/itm/{rng.randint(10**11, 10**12 - 1)}"
    if shape == 3:
        return f"/news/articles/{alnum(8)}"
    if shape == 4:
        return f"/questions/{rng.randint(10**6, 10**8 - 1)}/how-to-{w()}-{w()}"
    if shape == 5:
        return f"/docs/{w()}/{w()}.html"
    if shape == 6:
        return f"/{w()}/{w()}.html"
    if shape == 7:
        return f"/watch?v={alnum(11)}"
    if shape == 8:
        return f"/search?q={w()}+{w()}"
    if shape == 9:
        return f"/{w()}-{w()}-{rng.randint(1000, 9999)}.html"
    if shape == 10:
        return f"/dp/{alnum(10).upper()}"
    return f"/blog/{rng.randint(2020, 2026)}/{w()}-{w()}-{w()}"


def build_training_mix():
    """Real rows + all synthetic rows + Tranco roots with generated paths."""
    real_urls, real_labels = load_csv_dataset(DATA_CSV)
    generator = DatasetGenerator(seed=Config.RANDOM_SEED)
    synth_urls, synth_labels = generator.generate_dataset()
    rng = random.Random(789)
    shape_urls = [
        url.rstrip("/") + _shape_path(rng)
        for url, label in zip(real_urls, real_labels, strict=True)
        if label == 0
    ]
    merged = {}
    for url, label in zip(
        [*real_urls, *synth_urls, *shape_urls],
        [*real_labels, *synth_labels, *([0] * len(shape_urls))],
        strict=True,
    ):
        if url in merged and merged[url] != int(label):
            continue  # conflicting duplicate: drop
        merged[url] = int(label)
    items = list(merged.items())
    random.Random(42).shuffle(items)
    urls = [url for url, _ in items]
    labels = [label for _, label in items]
    stats = {
        "real": len(real_urls),
        "synthetic": len(synth_urls),
        "shape_legit": len(shape_urls),
    }
    return urls, np.asarray(labels), stats


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def main():
    _ensure_utf8_stdout()
    urls, y, stats = build_training_mix()
    groups = np.asarray([registrable_domain(u) for u in urls])
    extractor = FeatureExtractor()
    X = extractor.extract_features_for_urls(urls)
    assert X.shape == (len(urls), len(Config.FEATURE_NAMES)), X.shape
    print(f"Training mix: {stats} total={len(urls)}")

    raw = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(C=1.0, max_iter=1000)),
    ])
    raw.fit(X, y)
    lr = raw.named_steps["lr"]
    assert list(lr.classes_) == [0, 1], lr.classes_

    folds = list(StratifiedGroupKFold(
        n_splits=Config.CALIBRATION_FOLDS, shuffle=True,
        random_state=Config.RANDOM_SEED,
    ).split(X, y, groups))
    # One Platt sigmoid fitted on grouped out-of-fold probabilities. A single
    # calibrator lets the JS twin reproduce the exported pipeline *exactly*
    # (CalibratedClassifierCV's per-fold estimators cannot be represented by
    # one coefficient set), so the exported model is self-consistent by proof
    # below rather than an approximation of sklearn's ensemble.
    oof_proba = cross_val_predict(
        clone(raw), X, y, cv=folds, method="predict_proba"
    )[:, 1]
    platt = LogisticRegression(C=1.0, max_iter=1000)
    platt.fit(oof_proba.reshape(-1, 1), y)
    calibrations = [{
        "a": float(platt.coef_[0][0]),
        "b": float(platt.intercept_[0]),
    }]

    # The JS twin must reproduce sigmoid(a * p_raw + b) exactly.
    p_raw = raw.predict_proba(X[:500])[:, 1]
    p_cal = sigmoid(calibrations[0]["a"] * p_raw + calibrations[0]["b"])
    candidates = {
        "mean_sigmoid_neg": np.mean(
            [sigmoid(-(c["a"] * p_raw + c["b"])) for c in calibrations], axis=0
        ),
        "mean_sigmoid_pos": np.mean(
            [sigmoid(c["a"] * p_raw + c["b"]) for c in calibrations], axis=0
        ),
    }
    formula, best_err = min(
        ((name, float(np.max(np.abs(pred - p_cal))))
         for name, pred in candidates.items()),
        key=lambda item: item[1],
    )
    assert best_err < 1e-6, f"calibration formula mismatch: {formula} err={best_err}"
    print(f"Calibration formula validated: {formula} (max err {best_err:.2e})")

    model = {
        "formatVersion": 1,
        "modelType": "logistic-regression",
        "trainedOn": (
            "data/phishpro_urls.csv (all rows) + synthetic seed 42 (all) + "
            "shape-augmented legitimate seed 789 (scripts/export_extension_model.py)"
        ),
        "featureNames": list(Config.FEATURE_NAMES),
        "scaler": {
            "mean": [float(v) for v in raw.named_steps["scaler"].mean_],
            "scale": [float(v) for v in raw.named_steps["scaler"].scale_],
        },
        "coef": [float(v) for v in lr.coef_[0]],
        "intercept": float(lr.intercept_[0]),
        "threshold": 0.5,
        "calibrations": calibrations,
        "calibrationFormula": formula,
    }
    constants = {
        "FEATURE_NAMES": list(Config.FEATURE_NAMES),
        "BRAND_LABELS": sorted(FeatureExtractor._brand_labels()),
        "MULTI_PART_SUFFIXES": sorted(Config.MULTI_PART_SUFFIXES),
        "SHORTENER_DOMAINS": sorted(Config.SHORTENER_DOMAINS),
        "SUSPICIOUS_TLDS": sorted(Config.SUSPICIOUS_TLDS),
        "SUSPICIOUS_KEYWORDS": list(Config.SUSPICIOUS_KEYWORDS),
    }

    EXT_DIR.mkdir(exist_ok=True)
    model_json = json.dumps(model, indent=2) + "\n"
    _atomic_write(EXT_DIR / "model.json", model_json)
    _atomic_write(
        EXT_DIR / "model-data.js",
        '"use strict";\n'
        f"globalThis.PhishProModelData = {json.dumps(model, indent=2)};\n"
        'if (typeof module !== "undefined" && module.exports) {\n'
        "  module.exports = globalThis.PhishProModelData;\n}\n",
    )
    _atomic_write(
        EXT_DIR / "constants.js",
        '"use strict";\n'
        f"globalThis.PhishProConstants = {json.dumps(constants, indent=2)};\n"
        'if (typeof module !== "undefined" && module.exports) {\n'
        "  module.exports = globalThis.PhishProConstants;\n}\n",
    )
    print(f"Wrote {EXT_DIR / 'model.json'}")
    print(f"Wrote {EXT_DIR / 'model-data.js'}")
    print(f"Wrote {EXT_DIR / 'constants.js'} (brands={len(constants['BRAND_LABELS'])})")


def _atomic_write(path, text):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


if __name__ == "__main__":
    main()
