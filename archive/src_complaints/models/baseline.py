"""Classical NLP classifiers and CPU-friendly sentence-embedding baseline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC


def build_majority_baseline() -> DummyClassifier:
    """Create a majority-class dummy baseline."""
    return DummyClassifier(strategy="most_frequent")


def build_tfidf_vectorizer(cfg: dict[str, Any]) -> TfidfVectorizer | FeatureUnion:
    """Build word TF-IDF vectorizer, optionally combined with character n-grams."""
    b_cfg = cfg["baseline"]
    ngram_range = tuple(b_cfg.get("tfidf_ngram_range", [1, 2]))
    word_vec = TfidfVectorizer(
        ngram_range=ngram_range,
        max_features=int(b_cfg.get("tfidf_max_features", 100000)),
        min_df=int(b_cfg.get("tfidf_min_df", 3)),
        sublinear_tf=bool(b_cfg.get("tfidf_sublinear_tf", True)),
        strip_accents="unicode",
    )
    if not bool(b_cfg.get("use_char_ngrams", False)):
        return word_vec

    char_range = tuple(b_cfg.get("char_ngram_range", [3, 5]))
    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=char_range,
        max_features=int(b_cfg.get("char_max_features", 60000)),
        min_df=int(b_cfg.get("char_min_df", 5)),
        sublinear_tf=True,
    )
    return FeatureUnion([("word", word_vec), ("char", char_vec)])


def build_tfidf_logreg_pipeline(cfg: dict[str, Any]) -> Pipeline:
    """Build TF-IDF + Logistic Regression pipeline."""
    b_cfg = cfg["baseline"]
    seed = int(cfg["project"].get("random_seed", 42))
    vectorizer = build_tfidf_vectorizer(cfg)
    clf = LogisticRegression(
        C=float(b_cfg.get("logreg_c", 2.0)),
        max_iter=int(b_cfg.get("logreg_max_iter", 1000)),
        class_weight=b_cfg.get("class_weight", "balanced"),
        random_state=seed,
    )
    return Pipeline([("tfidf", vectorizer), ("clf", clf)])


def build_tfidf_linearsvc_calibrated_pipeline(cfg: dict[str, Any]) -> Pipeline:
    """Build TF-IDF + Calibrated LinearSVC pipeline for probability outputs."""
    b_cfg = cfg["baseline"]
    seed = int(cfg["project"].get("random_seed", 42))
    vectorizer = build_tfidf_vectorizer(cfg)
    base_svc = LinearSVC(
        C=float(b_cfg.get("svc_c", 1.0)),
        class_weight=b_cfg.get("class_weight", "balanced"),
        random_state=seed,
    )
    clf = CalibratedClassifierCV(
        estimator=base_svc,
        method=str(b_cfg.get("svc_cal_method", "sigmoid")),
        cv=int(b_cfg.get("svc_cal_cv", 3)),
    )
    return Pipeline([("tfidf", vectorizer), ("clf", clf)])


def build_tfidf_complement_nb_pipeline(cfg: dict[str, Any]) -> Pipeline:
    """Build TF-IDF + Complement Naive Bayes pipeline (fast imbalanced-text baseline)."""
    b_cfg = cfg["baseline"]
    vectorizer = build_tfidf_vectorizer(cfg)
    clf = ComplementNB(
        alpha=float(b_cfg.get("cnb_alpha", 0.5)),
        norm=bool(b_cfg.get("cnb_norm", False)),
    )
    return Pipeline([("tfidf", vectorizer), ("clf", clf)])


def encode_sentence_embeddings(
    texts: list[str],
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    max_length: int = 128,
    batch_size: int = 64,
    num_threads: int = 8,
) -> np.ndarray:
    """Compute L2-normalized mean-pooled HuggingFace embeddings on CPU or GPU."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    if not texts:
        return np.zeros((0, 0), dtype=np.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu" and num_threads > 0:
        torch.set_num_threads(num_threads)

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        model = AutoModel.from_pretrained(model_name, local_files_only=True).to(device)
    except OSError:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()

    # Sort by length so each batch pads only to its longest sample, then restore original order
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    sorted_texts = [texts[i] for i in order]
    chunks: list[np.ndarray] = []

    with torch.no_grad():
        for start in range(0, len(sorted_texts), batch_size):
            batch_texts = sorted_texts[start : start + batch_size]
            enc = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)
            out = model(input_ids=input_ids, attention_mask=attention_mask)
            token_embs = out.last_hidden_state
            mask_exp = attention_mask.unsqueeze(-1).expand(token_embs.size()).float()
            summed = (token_embs * mask_exp).sum(dim=1)
            counts = mask_exp.sum(dim=1).clamp(min=1e-9)
            pooled = summed / counts
            normed = torch.nn.functional.normalize(pooled, p=2, dim=1)
            chunks.append(normed.cpu().numpy())

    sorted_embs = np.vstack(chunks).astype(np.float32)
    restored = np.empty_like(sorted_embs)
    for sorted_idx, orig_idx in enumerate(order):
        restored[orig_idx] = sorted_embs[sorted_idx]
    return restored


def save_sklearn_model(model: Any, output_path: Path) -> Path:
    """Persist trained scikit-learn estimator/pipeline with joblib."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_path)
    return output_path


def load_sklearn_model(model_path: Path) -> Any:
    """Load a persisted scikit-learn estimator/pipeline."""
    return joblib.load(model_path)
