"""PhishPro - phishing URL detection with ML (synthetic-data experiment).

Pipeline: generate a synthetic URL dataset, extract 24 lexical features,
train/compare six scikit-learn classifiers, then classify URLs.
See README.md for the important limitations of the synthetic benchmark.
"""

import argparse
import math
import random
import re
import string
import sys
import warnings
from collections import Counter
from typing import ClassVar
from urllib.parse import urlparse

import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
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
    # Accuracy reported by the paper this experiment compares against.
    PAPER_BASELINE_ACCURACY = 0.762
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

class FeatureExtractor:
    """
    Extracts 24 numerical features from URLs.

    CRITICAL IMPROVEMENT OVER PAPER:
    The original paper converted all features to binary (0 or 1) which
    threw away most of the information. We keep raw numerical values so
    the models can learn the actual patterns.
    """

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

    def extract_features(self, url):
        """
        Extract all 24 features from a single URL.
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
        except (TypeError, ValueError):
            hostname = ""
            path = ""
            has_port = 0
            has_https = 0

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
        }

        return features

    def extract_features_for_urls(self, urls):
        """Extract features for an iterable of URLs -> (n, 24) float array."""
        features_list = [self.extract_features(url) for url in urls]
        if features_list:
            features_array = np.array(
                [[f[name] for name in Config.FEATURE_NAMES] for f in features_list],
                dtype=float,
            )
        else:
            features_array = np.empty((0, len(Config.FEATURE_NAMES)))

        print("  \u2713 Features extracted successfully")
        print(f"    \u2022 Total features per URL: {len(Config.FEATURE_NAMES)}")
        print(f"    \u2022 Feature matrix shape: {features_array.shape}\n")

        return features_array

class ModelTrainer:
    """Trains multiple ML models and picks the best one"""

    def __init__(self, model_names=None):
        self.models = self._initialize_models(model_names)
        self.best_model = None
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

    def train_and_evaluate(self, X, y):
        """
        Train all models and evaluate them using:
        1. Cross-validation on training set (to check consistency)
        2. Final evaluation on held-out test set
        """
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=Config.TEST_SIZE,
            random_state=Config.RANDOM_SEED,
            stratify=y
        )

        print(f"  → Training set: {len(X_train)} samples")
        print(f"  → Test set:     {len(X_test)} samples\n")

        for model_name, model in self.models.items():
            print(f"  ▶ Training {model_name}...")
            cv = StratifiedKFold(
                n_splits=Config.CV_FOLDS,
                shuffle=True,
                random_state=Config.RANDOM_SEED
            )
            cv_scores = cross_val_score(
                model, X_train, y_train,
                cv=cv, scoring="accuracy"
            )
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, zero_division=0)
            recall = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)

            print(f"    ✓ CV Accuracy:   {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
            print(f"      Test Accuracy: {accuracy:.4f}")
            print(f"      Precision:     {precision:.4f}")
            print(f"      Recall:        {recall:.4f}")
            print(f"      F1-Score:      {f1:.4f}\n")

            self.results.append({
                "model_name": model_name,
                "cv_accuracy": cv_scores.mean(),
                "test_accuracy": accuracy,
                "precision": precision,
                "recall": recall,
                "f1_score": f1,
                "model_instance": model
            })

        if not self.results:
            raise ValueError("No models were trained (check model_names)")
        # Select on cross-validation accuracy: using the test set to pick
        # the winner would leak it and inflate the reported score.
        self.results.sort(key=lambda x: x["cv_accuracy"], reverse=True)
        self.best_model = self.results[0]["model_instance"]

        return self.results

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
        print(f"     Improvement over paper: +{improvement:.2f}%")
        print("  " + "═" * 60)
        print()

class URLClassifier:
    """Uses the trained model to classify new URLs"""

    def __init__(self, model, feature_extractor):
        self.model = model
        self.feature_extractor = feature_extractor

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
        X = np.array(
            [[features[name] for name in Config.FEATURE_NAMES]], dtype=float
        )

        prediction = int(self.model.predict(X)[0])
        probabilities = self.model.predict_proba(X)[0]

        classes = list(getattr(self.model, "classes_", []))
        if not classes:
            steps = getattr(self.model, "steps", None)
            if steps:
                classes = list(steps[-1][1].classes_)
        if not classes:
            classes = [0, 1]

        prob_phishing = (
            float(probabilities[classes.index(1)]) if 1 in classes else 0.0
        )
        prob_legitimate = (
            float(probabilities[classes.index(0)])
            if 0 in classes
            else 1.0 - prob_phishing
        )
        confidence = prob_phishing if prediction == 1 else prob_legitimate

        return {
            "url": url,
            "label": "\U0001f6a8 PHISHING" if prediction == 1 else "\u2705 LEGITIMATE",
            "confidence": f"{confidence * 100:.2f}%",
            "prob_legitimate": f"{prob_legitimate * 100:.2f}%",
            "prob_phishing": f"{prob_phishing * 100:.2f}%",
            "probability_phishing": prob_phishing,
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
    args = parser.parse_args(argv)
    if args.samples_per_class is not None and args.samples_per_class <= 0:
        parser.error("--samples-per-class must be positive")
    return args


def _print_classification_result(result):
    print()
    print(f"  {result['label']}  {result['url']}")
    print(f"    Confidence:  {result['confidence']}")
    print(f"    P(Legit):    {result['prob_legitimate']}")
    print(f"    P(Phishing): {result['prob_phishing']}\n")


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
    print("    (synthetic-data benchmark - see README limitations)".center(70))
    print()

    generator = DatasetGenerator()
    urls, labels = generator.generate_dataset(
        num_legitimate=samples_per_class, num_phishing=samples_per_class
    )

    extractor = FeatureExtractor()
    X = extractor.extract_features_for_urls(urls)
    y = np.array(labels)

    trainer = ModelTrainer(model_names=model_names)
    results = trainer.train_and_evaluate(X, y)
    trainer.print_comparison()

    classifier = URLClassifier(trainer.best_model, extractor)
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