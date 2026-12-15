"""Tests for PhishPro feature extraction, dataset generation, and classification."""

import numpy as np
import pytest
from sklearn.calibration import CalibratedClassifierCV

import phishpro
from phishpro import (
    Config,
    DatasetGenerator,
    FeatureExtractor,
    HostFeatureExtractor,
    ModelTrainer,
    URLClassifier,
    _test_pr_metrics,
    load_csv_dataset,
    parse_args,
    registrable_domain,
)

extractor = FeatureExtractor()


# --- FeatureExtractor basics -------------------------------------------------

def test_entropy_edge_cases():
    assert FeatureExtractor.calculate_entropy("") == 0.0
    assert FeatureExtractor.calculate_entropy("aaaa") == 0.0
    assert FeatureExtractor.calculate_entropy("ab") == pytest.approx(1.0)
    assert FeatureExtractor.calculate_entropy("aB3$xY9!") > 0


def test_extract_features_returns_all_in_order():
    features = extractor.extract_features("https://www.example.com/path?id=42")
    assert list(features) == Config.FEATURE_NAMES
    assert len(features) == len(Config.FEATURE_NAMES) == 34
    assert all(isinstance(v, (int, float)) for v in features.values())


def test_https_feature_uses_scheme_not_prefix():
    assert extractor.extract_features("https://example.com")["has_https"] == 1
    assert extractor.extract_features("http://example.com")["has_https"] == 0
    assert extractor.extract_features("httpsx://example.com/login")["has_https"] == 0


def test_ip_feature_checks_hostname_only():
    assert extractor.extract_features("http://192.168.1.1/login")["has_ip_address"] == 1
    # An IP-looking string in the path must not trigger the feature.
    assert extractor.extract_features("https://example.com/page1.2.3.4")["has_ip_address"] == 0


def test_port_feature_uses_parsed_port():
    assert extractor.extract_features("http://example.com:8080/path")["has_port"] == 1
    assert extractor.extract_features("http://example.com:8/path")["has_port"] == 1
    # Colons in the query string are not a port.
    assert extractor.extract_features("https://example.com/?t=12:30")["has_port"] == 0
    # Out-of-range port: no crash, reported as no usable port.
    assert extractor.extract_features("http://example.com:99999/path")["has_port"] == 0


def test_subdomain_count():
    assert extractor.extract_features("https://example.com")["num_subdomains"] == 0
    assert extractor.extract_features("https://www.example.com")["num_subdomains"] == 1
    assert extractor.extract_features("https://a.b.example.com")["num_subdomains"] == 2


def test_percent_encoding_feature():
    features = extractor.extract_features("https://example.com/a%20b%2Fc")
    assert "num_percent_encodings" in Config.FEATURE_NAMES
    assert features["num_percent_encodings"] == 2


def test_malformed_and_empty_urls_do_not_crash():
    for url in ("", "http://[::1/bad", "not a url at all"):
        features = extractor.extract_features(url)
        assert len(features) == len(Config.FEATURE_NAMES)
        assert features["has_ip_address"] == 0


def test_extract_for_urls_shape_and_empty():
    X = extractor.extract_features_for_urls(
        ["https://example.com", "http://192.168.0.1/login"]
    )
    assert X.shape == (2, len(Config.FEATURE_NAMES))
    assert extractor.extract_features_for_urls([]).shape == (0, len(Config.FEATURE_NAMES))


# --- DatasetGenerator --------------------------------------------------------

def test_generator_is_deterministic_and_deduplicated():
    urls_a, labels_a = DatasetGenerator(seed=7).generate_dataset(30, 30)
    urls_b, labels_b = DatasetGenerator(seed=7).generate_dataset(30, 30)
    assert urls_a == urls_b
    assert labels_a == labels_b
    assert len(urls_a) == len(set(urls_a))  # no duplicate strings
    assert set(labels_a) <= {0, 1}


# --- URLClassifier with a stub model -----------------------------------------

class StubModel:
    """Mimics sklearn's predict/predict_proba/classes_ surface."""

    def __init__(self, classes, prediction, proba_row):
        self.classes_ = classes
        self._prediction = prediction
        self._proba_row = proba_row

    def predict(self, X):
        assert X.shape == (1, len(Config.FEATURE_NAMES))
        return [self._prediction]

    def predict_proba(self, X):
        assert X.shape == (1, len(Config.FEATURE_NAMES))
        return [self._proba_row]


def test_classifier_respects_reversed_class_order():
    # classes_=[1, 0] means proba column 0 is P(phishing).
    model = StubModel(classes=[1, 0], prediction=1, proba_row=[0.8, 0.2])
    result = URLClassifier(model, extractor).classify_url("http://example.com/login")
    assert result["probability_phishing"] == pytest.approx(0.8)
    assert result["prob_phishing"] == "80.00%"
    assert "PHISHING" in result["label"]
    assert result["confidence"] == "80.00%"


def test_classifier_legitimate_probabilities():
    model = StubModel(classes=[0, 1], prediction=0, proba_row=[0.7, 0.3])
    result = URLClassifier(model, extractor).classify_url("https://example.com")
    assert result["probability_phishing"] == pytest.approx(0.3)
    assert result["prob_legitimate"] == "70.00%"
    assert "LEGITIMATE" in result["label"]


# --- ModelTrainer smoke test (tiny, fast) ------------------------------------

def test_trainer_smoke_logistic_regression():
    urls, labels = DatasetGenerator(seed=42).generate_dataset(120, 120)
    X = extractor.extract_features_for_urls(urls)
    y = np.array(labels)

    trainer = ModelTrainer(model_names=["Logistic Regression"])
    results = trainer.train_and_evaluate(X, y)

    assert len(results) == 1
    assert trainer.best_model is not None
    assert 0.0 <= results[0]["test_accuracy"] <= 1.0
    # Best model must be selected by CV PR-AUC (results sorted by it), and
    # best_model stays the RAW model even though calibration also ran.
    assert results[0]["model_instance"] is trainer.best_model
    assert "cv_pr_auc" in results[0] and "pr_auc" in results[0]


def test_trainer_unknown_model_raises():
    with pytest.raises(ValueError, match="Unknown model"):
        ModelTrainer(model_names=["Not A Model"])


# --- CLI parsing --------------------------------------------------------------

def test_parse_args_quick_and_urls():
    args = parse_args(["--quick", "--url", "https://example.com"])
    assert args.quick is True
    assert args.url == ["https://example.com"]
    assert args.interactive is False


def test_parse_args_rejects_nonpositive_samples():
    with pytest.raises(SystemExit):
        parse_args(["--samples-per-class", "0"])


# --- Stage 3 lexical features --------------------------------------------------

def test_split_hostname_multi_part_suffix():
    parts = FeatureExtractor.split_hostname("www.example.co.uk")
    assert parts["registrable_label"] == "example"
    assert parts["suffix"] == "co.uk"
    assert parts["subdomain_labels"] == ["www"]
    assert FeatureExtractor.split_hostname("192.168.1.1")["registrable_label"] == ""


def test_brand_and_userinfo_features():
    demo = extractor.extract_features(
        "http://user@fac3book.net/signin.asp?token=abc123"
    )
    assert demo["brand_domain_distance"] == 1
    assert demo["has_userinfo"] == 1
    assert demo["domain_digit_letter_transitions"] == 2
    google = extractor.extract_features("https://www.google.com/search")
    assert google["brand_domain_distance"] == 0
    assert google["has_userinfo"] == 0
    # An @ in the query string is NOT userinfo.
    assert extractor.extract_features(
        "https://example.com/?next=user@evil.com"
    )["has_userinfo"] == 0
    # IP hosts have no brand label -> capped distance.
    assert extractor.extract_features(
        "http://192.168.1.1/login"
    )["brand_domain_distance"] == 4


def test_punycode_shortener_and_tld_features():
    assert extractor.extract_features(
        "https://xn--exmple-cua.com/"
    )["has_punycode_host"] == 1
    assert extractor.extract_features(
        "https://bit.ly/3abc"
    )["is_url_shortener"] == 1
    assert extractor.extract_features(
        "http://login-secure.xyz/verify"
    )["has_suspicious_tld"] == 1
    assert extractor.extract_features(
        "https://www.example.com/"
    )["has_suspicious_tld"] == 0


def test_brand_in_subdomain_or_path():
    # Brand parked in a subdomain of an attacker domain.
    assert extractor.extract_features(
        "http://paypal.com.evil.com/login"
    )["brand_in_subdomain_or_path"] == 1
    # Brand in the path of an attacker domain.
    assert extractor.extract_features(
        "http://evil-example.com/paypal-login"
    )["brand_in_subdomain_or_path"] == 1
    # The brand's OWN site is not flagged.
    assert extractor.extract_features(
        "https://www.paypal.com/paypal"
    )["brand_in_subdomain_or_path"] == 0


def test_non_ascii_and_hyphen_features():
    # \u0430 is a Cyrillic lookalike of 'a'.
    assert extractor.extract_features(
        "https://ex\u0430mple.com/"
    )["has_non_ascii_host"] == 1
    assert extractor.extract_features(
        "https://www.example.com/"
    )["has_non_ascii_host"] == 0
    assert extractor.extract_features(
        "http://my-bank-login.com/"
    )["num_hyphens_in_registrable"] == 2
    assert extractor.extract_features(
        "https://www.google.com/"
    )["num_hyphens_in_registrable"] == 0


# --- Stage 1 CSV loader --------------------------------------------------------

def _write_csv(tmp_path, text):
    path = tmp_path / "data.csv"
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_load_csv_dataset_dedupes_and_drops_conflicts(tmp_path):
    path = _write_csv(
        tmp_path,
        "URL,Label\n"
        "https://a.example.com,0\n"
        "https://a.example.com,0\n"          # duplicate -> dropped
        "https://b.example.com,0\n"
        "http://evil.example.com,1\n"
        "http://conflict.example.com,0\n"
        "http://conflict.example.com,1\n",   # conflicting label -> dropped
    )
    urls, labels = load_csv_dataset(path)
    assert sorted(urls) == [
        "http://evil.example.com",
        "https://a.example.com",
        "https://b.example.com",
    ]
    assert set(zip(urls, labels)) == {
        ("https://a.example.com", 0),
        ("https://b.example.com", 0),
        ("http://evil.example.com", 1),
    }


def test_load_csv_dataset_caps_per_class(tmp_path):
    rows = "\n".join(
        [f"https://good{i}.example.com,0" for i in range(5)]
        + [f"http://bad{i}.example.com,1" for i in range(5)]
    )
    path = _write_csv(tmp_path, f"url,label\n{rows}\n")
    urls, labels = load_csv_dataset(path, max_per_class=2, seed=1)
    assert len(urls) == 4
    assert list(labels).count(0) == 2
    assert list(labels).count(1) == 2


def test_load_csv_dataset_missing_columns_raises(tmp_path):
    path = _write_csv(tmp_path, "url,score\nhttps://a.example.com,9\n")
    with pytest.raises(ValueError, match="label"):
        load_csv_dataset(path)


# --- Stage 2 grouped evaluation / PR metrics -----------------------------------

def test_registrable_domain():
    assert registrable_domain("https://www.mail.example.co.uk/x") == "example.co.uk"
    assert registrable_domain("https://www.google.com/search") == "google.com"
    assert registrable_domain("http://192.168.1.1/admin") == "192.168.1.1"
    assert registrable_domain("http://[::1]/") == "::1"
    assert registrable_domain("http://localhost:8000/x") == "localhost"
    assert registrable_domain("https://example.com") == "example.com"
    assert registrable_domain("") == ""


def test_pr_metrics_known_values():
    perfect = _test_pr_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert perfect == pytest.approx((1.0, 1.0, 1.0))
    reversed_ = _test_pr_metrics([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1])
    assert reversed_[0] == pytest.approx(0.4167, abs=1e-3)
    assert reversed_[1] == 0.0 and reversed_[2] == 0.0
    # Single class present -> defined zeros, no crash.
    assert _test_pr_metrics([1, 1, 1], [0.5, 0.5, 0.5]) == (0.0, 0.0, 0.0)


def test_trainer_grouped_split_and_calibration():
    urls, labels = DatasetGenerator(seed=42).generate_dataset(120, 120)
    X = extractor.extract_features_for_urls(urls)
    y = np.array(labels)
    groups = np.array([registrable_domain(u) for u in urls])

    trainer = ModelTrainer(model_names=["Logistic Regression"])
    results = trainer.train_and_evaluate(X, y, groups=groups)

    assert results[0]["model_instance"] is trainer.best_model
    assert isinstance(trainer.calibrated_model, CalibratedClassifierCV)
    # Calibration saw only training rows -> strictly fewer than the full set.
    assert len(trainer._y_train) < len(y)
    # No registrable domain appears on both sides of the holdout.
    train_groups = set(trainer._groups_train.tolist())
    assert train_groups <= set(groups.tolist())
    assert len(train_groups) > 5
    # Calibrated probabilities are usable and sum to 1.
    proba = trainer.calibrated_model.predict_proba(X[:4])
    assert proba.shape == (4, 2)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_trainer_grouped_rejects_bad_groups():
    urls, labels = DatasetGenerator(seed=42).generate_dataset(40, 40)
    X = extractor.extract_features_for_urls(urls)
    y = np.array(labels)
    trainer = ModelTrainer(model_names=["Logistic Regression"])
    with pytest.raises(ValueError):
        trainer.train_and_evaluate(X, y, groups=["only-one.com"] * len(y))
    with pytest.raises(ValueError):
        trainer.train_and_evaluate(X, y[:10])


# --- Stage 5 threshold -----------------------------------------------------------

class ProbaOnlyModel:
    """No predict() at all: classifier must work from probabilities alone."""

    def __init__(self, classes, proba_row):
        self.classes_ = classes
        self._proba_row = proba_row

    def predict_proba(self, X):
        assert X.shape == (1, len(Config.FEATURE_NAMES))
        return [self._proba_row]


def test_classifier_threshold_overrides_probability():
    model = ProbaOnlyModel(classes=[0, 1], proba_row=[0.4, 0.6])  # P(phish)=0.6
    url = "http://example.com/login"
    # Default 0.5 threshold -> PHISHING ...
    assert "PHISHING" in URLClassifier(model, extractor).classify_url(url)["label"]
    # ... but a stricter threshold flips the label without touching the model.
    strict = URLClassifier(model, extractor, threshold=0.7)
    result = strict.classify_url(url)
    assert "LEGITIMATE" in result["label"]
    assert result["probability_phishing"] == pytest.approx(0.6)
    assert result["threshold"] == pytest.approx(0.7)
    # Boundary: probability exactly at the threshold counts as phishing.
    edge = ProbaOnlyModel(classes=[0, 1], proba_row=[0.5, 0.5])
    at = URLClassifier(edge, extractor, threshold=0.5).classify_url(url)
    assert "PHISHING" in at["label"]


def test_classifier_rejects_invalid_thresholds():
    model = ProbaOnlyModel(classes=[0, 1], proba_row=[0.5, 0.5])
    for bad in (0.0, 1.0, 1.5, -0.1):
        with pytest.raises(ValueError, match="threshold"):
            URLClassifier(model, extractor, threshold=bad)


def test_parse_args_threshold_and_data_and_host_flags():
    args = parse_args(["--data", "data/phishpro_urls.csv", "--host-features",
                       "--threshold", "0.7"])
    assert args.data == "data/phishpro_urls.csv"
    assert args.host_features is True
    assert args.threshold == pytest.approx(0.7)
    assert parse_args([]).threshold is None
    assert parse_args([]).host_features is False
    with pytest.raises(SystemExit):
        parse_args(["--threshold", "1.5"])
    with pytest.raises(SystemExit):
        parse_args(["--threshold", "0"])


# --- Stage 4 host features (all network access mocked) ---------------------------

def test_host_features_off_by_default():
    assert extractor.feature_names == Config.FEATURE_NAMES
    assert len(extractor.feature_names) == 34


def test_host_extractor_dns_failure_defaults(monkeypatch):
    def boom(*args, **kwargs):
        raise OSError("no DNS")

    monkeypatch.setattr(phishpro.socket, "getaddrinfo", boom)
    feats = HostFeatureExtractor().extract("https://example.com/")
    assert feats == {
        "dns_resolves": 0, "domain_age_days": -1, "domain_age_known": 0,
        "has_tls_cert": 0, "cert_age_days": -1, "cert_self_signed": 0,
        "cert_has_san": 0, "http_reachable": 0, "redirect_chain_length": -1,
    }


def test_host_extractor_blocks_private_literal_ip(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("network probe attempted for a private host")

    monkeypatch.setattr(phishpro.socket, "create_connection", forbidden)
    monkeypatch.setattr(phishpro.urllib.request, "urlopen", forbidden)
    monkeypatch.setattr(phishpro.urllib.request, "build_opener", forbidden)
    feats = HostFeatureExtractor().extract("http://192.168.1.100/admin/login.php")
    assert feats["http_reachable"] == 0
    assert feats["has_tls_cert"] == 0
    assert feats["redirect_chain_length"] == -1


def test_host_extractor_caches(monkeypatch):
    calls = {"dns": 0, "tls": 0, "open": 0}

    def fake_getaddrinfo(host, port=None, *args, **kwargs):
        calls["dns"] += 1
        return [(phishpro.socket.AF_INET, phishpro.socket.SOCK_STREAM, 6, "",
                 ("93.184.216.34", port or 443))]

    def fake_create_connection(*args, **kwargs):
        calls["tls"] += 1
        raise OSError("offline")

    def fake_build_opener(*args, **kwargs):
        calls["open"] += 1
        raise OSError("offline")

    def fake_urlopen(*args, **kwargs):
        raise OSError("offline")

    monkeypatch.setattr(phishpro.socket, "getaddrinfo", fake_getaddrinfo)
    monkeypatch.setattr(phishpro.socket, "create_connection", fake_create_connection)
    monkeypatch.setattr(phishpro.urllib.request, "build_opener", fake_build_opener)
    monkeypatch.setattr(phishpro.urllib.request, "urlopen", fake_urlopen)

    host = HostFeatureExtractor()
    first = host.extract("https://example.com/page")
    second = host.extract("https://example.com/page")
    assert first == second
    assert first["dns_resolves"] == 1
    assert calls == {"dns": 1, "tls": 1, "open": 1}  # second call fully cached
