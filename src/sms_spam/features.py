"""Preprocessing transformers and scikit-learn pipeline builders."""

from __future__ import annotations

import re
from typing import Iterable

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline

from sms_spam.config import EMAIL_PATTERN, PHONE_PATTERN, URL_PATTERN


class PatternTokenTransformer(BaseEstimator, TransformerMixin):
    """Optionally normalize URLs, emails, phone numbers, and digits into explicit tokens."""

    def __init__(self, mode: str = "raw") -> None:
        self.mode = mode

    def fit(self, X: Iterable[str], y=None):  # noqa: N803
        return self

    def transform(self, X: Iterable[str]) -> list[str]:  # noqa: N803
        if self.mode == "raw":
            return [" ".join(str(text).split()) for text in X]
        if self.mode == "tokenized":
            out: list[str] = []
            for text in X:
                cleaned = " ".join(str(text).split())
                cleaned = URL_PATTERN.sub(" __URL__ ", cleaned)
                cleaned = EMAIL_PATTERN.sub(" __EMAIL__ ", cleaned)
                cleaned = PHONE_PATTERN.sub(" __PHONE__ ", cleaned)
                cleaned = re.sub(r"\d+", " __NUM__ ", cleaned)
                out.append(" ".join(cleaned.split()))
            return out
        raise ValueError(f"Unsupported PatternTokenTransformer mode: {self.mode!r}")


WORD_TOKEN_PATTERN = r"(?u)\b\w+\b|[!?£$€%]+"


def build_feature_extractor(
    feature_mode: str = "word",
    preprocess_mode: str = "raw",
    word_ngram_range: tuple[int, int] = (1, 2),
    char_ngram_range: tuple[int, int] = (3, 5),
    min_df: int = 1,
    sublinear_tf: bool = True,
) -> Pipeline:
    """Build text preprocessing + TF-IDF vectorizer pipeline."""
    word_vec = TfidfVectorizer(
        analyzer="word",
        ngram_range=word_ngram_range,
        lowercase=True,
        token_pattern=WORD_TOKEN_PATTERN,
        min_df=min_df,
        sublinear_tf=sublinear_tf,
    )

    if feature_mode == "word":
        vectorizer = word_vec
    elif feature_mode == "word_char":
        char_vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=char_ngram_range,
            lowercase=True,
            min_df=max(min_df, 2),
            sublinear_tf=sublinear_tf,
        )
        vectorizer = FeatureUnion(
            transformer_list=[
                ("word_tfidf", word_vec),
                ("char_tfidf", char_vec),
            ]
        )
    else:
        raise ValueError(f"Unsupported feature_mode: {feature_mode!r}")

    return Pipeline(
        steps=[
            ("text_prep", PatternTokenTransformer(mode=preprocess_mode)),
            ("vectorizer", vectorizer),
        ]
    )


def build_candidate_pipeline(spec: dict, seed: int) -> Pipeline:
    """Build a full sklearn classification pipeline from a candidate specification dict."""
    prep_and_vec = build_feature_extractor(
        feature_mode=spec["feature_mode"],
        preprocess_mode=spec["preprocess_mode"],
        word_ngram_range=tuple(spec.get("word_ngram_range", (1, 2))),
        char_ngram_range=tuple(spec.get("char_ngram_range", (3, 5))),
        min_df=int(spec.get("min_df", 1)),
        sublinear_tf=bool(spec.get("sublinear_tf", True)),
    )

    model_type = spec["model_type"]
    if model_type == "multinomial_nb":
        clf = MultinomialNB(alpha=float(spec.get("alpha", 1.0)))
    elif model_type == "logistic_regression":
        clf = LogisticRegression(
            C=float(spec.get("C", 1.0)),
            class_weight=spec.get("class_weight"),
            max_iter=int(spec.get("max_iter", 1000)),
            solver="lbfgs",
            random_state=seed,
        )
    else:
        raise ValueError(f"Unsupported model_type: {model_type!r}")

    return Pipeline(
        steps=[
            *prep_and_vec.steps,
            ("classifier", clf),
        ]
    )
