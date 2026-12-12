"""Shared preprocessing for YouTube engagement-tier classification.

All profiles are defined in this one file. The default profile is the complete
Feature Engineering V2 pipeline. The optional profiles are only for controlled
feature-ablation experiments; they do not create separate preprocessing files.

Target leakage policy: views, likes, comments and engagement_rate are excluded
from model input features.
"""

from __future__ import annotations

import re
import unicodedata

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
CLASS_NAMES = ["Low", "Medium", "High"]

# V2 numeric features. Time-of-day, weekday and month are encoded cyclically.
NUMERIC_FEATURES = [
    "published_year",
    "published_hour_sin",
    "published_hour_cos",
    "published_dayofweek_sin",
    "published_dayofweek_cos",
    "published_month_sin",
    "published_month_cos",
    "title_char_count",
    "title_word_count",
    "channel_title_char_count",
    "title_unique_word_ratio",
    "title_avg_word_length",
    "title_uppercase_ratio",
    "title_digit_ratio",
    "title_exclamation_count",
    "title_question_count",
    "title_hashtag_count",
    "title_punctuation_count",
    "title_symbol_count",
]

RAW_FEATURES = [
    "title",
    "channel_title",
    "category_name",
    *NUMERIC_FEATURES,
]

FEATURE_PROFILES = {
    "full_v2": "All V2 features (reference profile)",
    "without_channel": "Remove channel title TF-IDF and channel title length",
    "without_title_char_tfidf": "Remove character-level title TF-IDF only",
}


def _extract_title_features(value: str) -> dict:
    """Extract language-tolerant title statistics."""
    text = str(value)
    words = re.findall(r"\w+", text.lower(), flags=re.UNICODE)
    letters = [char for char in text if char.isalpha()]
    punctuation_count = sum(
        unicodedata.category(char).startswith("P") for char in text
    )
    symbol_count = sum(
        unicodedata.category(char).startswith("S") for char in text
    )
    char_count = max(len(text), 1)

    return {
        "title_unique_word_ratio": (
            len(set(words)) / len(words) if words else 0.0
        ),
        "title_avg_word_length": (
            sum(map(len, words)) / len(words) if words else 0.0
        ),
        "title_uppercase_ratio": (
            sum(char.isupper() for char in letters) / len(letters)
            if letters else 0.0
        ),
        "title_digit_ratio": (
            sum(char.isdigit() for char in text) / char_count
        ),
        "title_exclamation_count": text.count("!"),
        "title_question_count": text.count("?"),
        "title_hashtag_count": text.count("#"),
        "title_punctuation_count": punctuation_count,
        # Unicode symbols are a proxy for emoji/symbol usage, not an exact
        # emoji parser. Currency and mathematical symbols may also be counted.
        "title_symbol_count": symbol_count,
    }


def _add_v2_metadata_features(data: pd.DataFrame) -> pd.DataFrame:
    """Apply the single V2 feature-engineering definition to raw video rows."""
    data = data.copy()

    for column in ["title", "channel_title", "category_name"]:
        data[column] = data[column].fillna("Unknown").astype(str)

    published = pd.to_datetime(
        data["published_at"], errors="coerce", utc=True
    )
    if published.isna().any():
        raise ValueError("One or more rows have invalid published_at values.")
    data["published_at"] = published

    data["published_year"] = published.dt.year.astype("int16")

    month = published.dt.month.astype(float)
    weekday = published.dt.dayofweek.astype(float)
    hour = published.dt.hour.astype(float)

    data["published_hour_sin"] = np.sin(2 * np.pi * hour / 24)
    data["published_hour_cos"] = np.cos(2 * np.pi * hour / 24)
    data["published_dayofweek_sin"] = np.sin(2 * np.pi * weekday / 7)
    data["published_dayofweek_cos"] = np.cos(2 * np.pi * weekday / 7)
    data["published_month_sin"] = np.sin(2 * np.pi * (month - 1) / 12)
    data["published_month_cos"] = np.cos(2 * np.pi * (month - 1) / 12)

    data["title_char_count"] = data["title"].str.len().astype("int32")
    data["title_word_count"] = (
        data["title"].str.split().str.len().fillna(0).astype("int32")
    )
    data["channel_title_char_count"] = (
        data["channel_title"].str.len().astype("int32")
    )

    title_stats = pd.DataFrame(
        data["title"].map(_extract_title_features).tolist(),
        index=data.index,
    )
    data = pd.concat([data, title_stats], axis=1)
    data = data.replace([np.inf, -np.inf], np.nan)
    data[NUMERIC_FEATURES] = data[NUMERIC_FEATURES].fillna(0.0)
    return data


def prepare_inference_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Build the same V2 raw feature columns for API inference, without a target."""
    required = {"title", "channel_title", "category_name", "published_at"}
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f"Missing inference columns: {sorted(missing)}")
    if raw.empty:
        raise ValueError("No inference rows were provided.")

    data = _add_v2_metadata_features(raw)
    return data.loc[:, RAW_FEATURES].reset_index(drop=True)


def prepare_data(raw: pd.DataFrame) -> pd.DataFrame:
    """Clean training data and create V2 metadata features."""
    required = {
        "title",
        "channel_title",
        "category_name",
        "published_at",
        "engagement_rate",
    }
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    data = raw.copy()
    data["engagement_rate"] = pd.to_numeric(
        data["engagement_rate"], errors="coerce"
    )
    data["published_at"] = pd.to_datetime(
        data["published_at"], errors="coerce", utc=True
    )
    data = data.replace([np.inf, -np.inf], np.nan)
    data = data.dropna(subset=["engagement_rate", "published_at"])
    if data.empty:
        raise ValueError("No usable training data.")

    data = _add_v2_metadata_features(data)
    data = data.reset_index(drop=True)
    print(f"Usable rows: {len(data):,}", flush=True)
    return data


def get_tier_thresholds(train_rates: pd.Series):
    """Calculate class thresholds from training data only."""
    low = float(train_rates.quantile(1 / 3))
    high = float(train_rates.quantile(2 / 3))
    if not low < high:
        raise ValueError("Cannot create three distinct engagement tiers.")
    return low, high


def make_tiers(values, low_threshold, high_threshold):
    """Convert engagement rate into Low, Medium and High."""
    tiers = pd.cut(
        values.astype(float),
        bins=[-np.inf, low_threshold, high_threshold, np.inf],
        labels=CLASS_NAMES,
        include_lowest=True,
        right=True,
    )
    if tiers.isna().any():
        raise ValueError("Some rows could not be assigned a tier.")
    return tiers.astype(str)


def build_preprocessor(
    scale_numeric: bool = False,
    feature_profile: str = "full_v2",
):
    """Build fold-local preprocessing for the selected feature profile.

    Profiles:
      full_v2: complete V2 reference feature set.
      without_channel: removes channel-title TF-IDF and its length feature.
      without_title_char_tfidf: removes only character-level title TF-IDF.

    The default remains full_v2 so existing model builders continue to work.
    """
    if feature_profile not in FEATURE_PROFILES:
        choices = ", ".join(FEATURE_PROFILES)
        raise ValueError(
            f"Unknown feature_profile={feature_profile!r}. Choose: {choices}"
        )

    numeric_features = list(NUMERIC_FEATURES)
    if feature_profile == "without_channel":
        numeric_features.remove("channel_title_char_count")

    numeric_transformer = (
        StandardScaler(with_mean=False) if scale_numeric else "passthrough"
    )

    transformers = [
        (
            "title_word_tfidf",
            TfidfVectorizer(
                lowercase=True,
                strip_accents="unicode",
                ngram_range=(1, 2),
                min_df=3,
                max_features=2500,
                sublinear_tf=True,
            ),
            "title",
        ),
        (
            "category_onehot",
            OneHotEncoder(handle_unknown="ignore"),
            ["category_name"],
        ),
        ("metadata_numeric", numeric_transformer, numeric_features),
    ]

    if feature_profile != "without_title_char_tfidf":
        transformers.insert(
            1,
            (
                "title_char_tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    lowercase=True,
                    strip_accents="unicode",
                    ngram_range=(3, 5),
                    min_df=3,
                    max_features=3000,
                    sublinear_tf=True,
                ),
                "title",
            ),
        )

    if feature_profile != "without_channel":
        transformers.insert(
            2,
            (
                "channel_tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    strip_accents="unicode",
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=1000,
                    sublinear_tf=True,
                ),
                "channel_title",
            ),
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=0.3,
    )
