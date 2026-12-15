"""Tests for PhishPro feature extraction, dataset generation, and classification."""

import numpy as np
import pytest

from phishpro import (
    Config,
    DatasetGenerator,
    FeatureExtractor,
    ModelTrainer,
    URLClassifier,
    parse_args,
)

extractor = FeatureExtractor()


# --- FeatureExtractor basics -------------------------------------------------

def test_entropy_edge_cases():
    assert FeatureExtractor.calculate_entropy("") == 0.0
    assert FeatureExtractor.calculate_entropy("aaaa") == 0.0
    assert FeatureExtractor.calculate_entropy("ab") == pytest.approx(1.0)
    assert FeatureExtractor.calculate_entropy("aB3$xY9!") > 0


def test_extract_features_returns_all_24_in_order():
    features = extractor.extract_features("https://www.example.com/path?id=42")
    assert list(features) == Config.FEATURE_NAMES
    assert len(features) == 24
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
        assert len(features) == 24
        assert features["has_ip_address"] == 0


def test_extract_for_urls_shape_and_empty():
    X = extractor.extract_features_for_urls(
        ["https://example.com", "http://192.168.0.1/login"]
    )
    assert X.shape == (2, 24)
    assert extractor.extract_features_for_urls([]).shape == (0, 24)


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
        assert X.shape == (1, 24)
        return [self._prediction]

    def predict_proba(self, X):
        assert X.shape == (1, 24)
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
    # Best model must be selected by CV accuracy (results sorted by it).
    assert results[0]["model_instance"] is trainer.best_model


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
