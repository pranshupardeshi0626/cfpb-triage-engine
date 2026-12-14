"""Phase 2 tests: classical model variants, sentence embeddings, and GPU-ready transformer options."""

from __future__ import annotations

from pathlib import Path

# isort: off
import torch  # noqa: I001

# isort: on
import pandas as pd

from complaints.models.baseline import (
    build_tfidf_complement_nb_pipeline,
    build_tfidf_linearsvc_calibrated_pipeline,
    build_tfidf_logreg_pipeline,
    encode_sentence_embeddings,
)
from complaints.models.transformer import compute_class_weight_tensor, train_transformer_classifier


def _sample_cfg(use_char: bool = False) -> dict:
    return {
        "project": {"random_seed": 42},
        "baseline": {
            "tfidf_ngram_range": [1, 2],
            "tfidf_max_features": 200,
            "tfidf_min_df": 1,
            "tfidf_sublinear_tf": True,
            "use_char_ngrams": use_char,
            "char_ngram_range": [3, 4],
            "char_max_features": 200,
            "char_min_df": 1,
            "logreg_c": 2.0,
            "logreg_max_iter": 200,
            "class_weight": "balanced",
            "svc_c": 1.0,
            "svc_cal_cv": 2,
            "cnb_alpha": 0.5,
        },
        "transformer": {
            "model_name": "huawei-noah/TinyBERT_General_4L_312D",
            "max_length": 32,
            "batch_size": 4,
            "epochs": 1,
            "learning_rate": 1.0e-4,
            "class_weight_mode": "sqrt_balanced",
            "early_stopping_patience": 1,
            "use_amp": False,
            "cpu_max_train_rows": 12,
            "cpu_max_val_rows": 6,
            "cpu_freeze_bottom_layers": 2,
            "cpu_num_threads": 2,
        },
    }


def _toy_data() -> tuple[list[str], list[str]]:
    texts = [
        "credit card annual fee dispute statement billing",
        "credit card rewards balance unauthorized charge",
        "credit card statement fee billing dispute",
        "debt collector calling medical bill owed",
        "collection agency medical debt validation notice",
        "debt collector harassing phone calls bill",
        "mortgage escrow payment home loan modification",
        "mortgage servicer escrow house payment error",
        "home loan mortgage escrow statement dispute",
    ]
    labels = [
        "Credit card",
        "Credit card",
        "Credit card",
        "Debt collection",
        "Debt collection",
        "Debt collection",
        "Mortgage",
        "Mortgage",
        "Mortgage",
    ]
    return texts, labels


def test_classical_alternatives_fit_and_predict_proba() -> None:
    texts, labels = _toy_data()
    for pipe in (
        build_tfidf_logreg_pipeline(_sample_cfg(use_char=True)),
        build_tfidf_linearsvc_calibrated_pipeline(_sample_cfg()),
        build_tfidf_complement_nb_pipeline(_sample_cfg()),
    ):
        pipe.fit(texts, labels)
        probs = pipe.predict_proba(texts)
        assert probs.shape == (len(texts), 3)
        assert abs(float(probs[0].sum()) - 1.0) < 1e-5


def test_compute_class_weight_tensor_modes() -> None:
    cpu = torch.device("cpu")
    assert compute_class_weight_tensor([0, 0, 1], 2, "none", cpu) is None
    w_bal = compute_class_weight_tensor([0, 0, 1], 2, "balanced", cpu)
    w_sqrt = compute_class_weight_tensor([0, 0, 1], 2, "sqrt_balanced", cpu)
    assert w_bal is not None and w_sqrt is not None
    assert float(w_bal[1]) > float(w_bal[0])
    assert float(w_sqrt[1]) < float(w_bal[1])


def test_encode_sentence_embeddings_empty_and_smoke() -> None:
    empty = encode_sentence_embeddings([], model_name="huawei-noah/TinyBERT_General_4L_312D")
    assert empty.shape[0] == 0

    embs = encode_sentence_embeddings(
        ["credit card dispute", "mortgage escrow payment"],
        model_name="huawei-noah/TinyBERT_General_4L_312D",
        max_length=16,
        batch_size=2,
        num_threads=2,
    )
    assert embs.shape[0] == 2
    assert abs(float((embs[0] ** 2).sum()) - 1.0) < 1e-4


def test_transformer_smoke_with_early_stopping(tmp_path: Path) -> None:
    texts, labels = _toy_data()
    df = pd.DataFrame({"text": texts, "product": labels})
    res = train_transformer_classifier(df, df.iloc[:6].copy(), _sample_cfg(), output_dir=tmp_path)
    assert (tmp_path / "meta.json").exists()
    assert res.epochs_run == 1
    assert res.max_length == 32
