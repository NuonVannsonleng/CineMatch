"""Central configuration for the CineMatch ML pipeline.

Every path and hyperparameter used by the pipeline lives here so that the
training run is reproducible: same config + same seed => same model.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
CACHE_DIR = DATA_DIR / "cache"
ARTIFACTS_DIR = ROOT / "artifacts"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_DIR = REPORTS_DIR / "metrics"

DATASET_NAME = "ml-latest-small"
DATASET_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
DATASET_DIR = RAW_DIR / DATASET_NAME

SEED = 42
MODEL_VERSION = "1.2.0"

# Ratings in MovieLens are half stars between 0.5 and 5.0.
RATING_MIN = 0.5
RATING_MAX = 5.0
RELEVANT_THRESHOLD = 4.0  # a held-out rating >= 4 counts as "relevant"


@dataclass
class SplitConfig:
    train_frac: float = 0.80
    val_frac: float = 0.10  # test gets the remaining 10 %


@dataclass
class PopularityConfig:
    # Bayesian weighted rating: WR = v/(v+m) * R + m/(v+m) * C
    # m = the number of ratings a movie needs before its own mean is trusted
    # as much as the global mean. Chosen as a quantile of training counts.
    min_votes_quantile: float = 0.80
    quantile_grid: tuple[float, ...] = (0.5, 0.8, 0.9, 0.95, 0.99, 0.995, 0.999)
    # Time decay: a rating's weight halves every `half_life_days` before the end of the
    # training window (None = no decay, every rating counts equally). Tuned on validation.
    half_life_grid_days: tuple[float | None, ...] = (None, 90.0, 180.0, 365.0, 730.0, 1460.0)


@dataclass
class ContentConfig:
    genre_weight: float = 1.0
    tag_weight: float = 0.6
    year_weight: float = 0.25
    min_tag_df: int = 2  # a tag must appear on >= 2 movies to enter the vocabulary
    like_threshold: float = 4.0  # ratings >= 4 build the "liked" profile
    # cast & crew blocks (ml/credits.py): overall weight tuned on validation; 0 = v1.1 features
    credit_weight_grid: tuple[float, ...] = (0.0, 0.05, 0.1, 0.25, 0.5, 1.0)
    min_person_df: int = 2  # a person must appear on >= 2 training movies to become a feature
    # people-aware space for person-driven features ("If you like <person>"); fixed, not tuned on ratings
    people_space_weight: float = 1.0


@dataclass
class MFConfig:
    factors_grid: tuple[int, ...] = (16, 32, 64)
    lr_grid: tuple[float, ...] = (0.005, 0.01, 0.02)
    reg_grid: tuple[float, ...] = (0.02, 0.05, 0.1)
    max_epochs: int = 60
    patience: int = 5  # early stopping: epochs without validation improvement
    init_std: float = 0.1
    foldin_lambda_grid: tuple[float, ...] = (0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0)


@dataclass
class HybridConfig:
    alpha_grid: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
    # Hard filter for personalised rankers: only recommend movies with at least this many
    # training ratings (their scores are unreliable below it). Tuned on validation.
    min_support_grid: tuple[int, ...] = (1, 5, 10, 20, 50)
    # Share of the (time-decayed) popularity score blended into the hybrid score.
    pop_weight_grid: tuple[float, ...] = (0.0, 0.25, 0.5)


@dataclass
class RefitConfig:
    # After every setting is chosen on validation, refit the served model on
    # train + validation (the test window is still never used).
    enabled: bool = True


@dataclass
class EvalConfig:
    ks: tuple[int, ...] = (1, 3, 5, 10, 20)
    primary_k: int = 10
    min_history_for_warm: int = 1


@dataclass
class PipelineConfig:
    seed: int = SEED
    split: SplitConfig = field(default_factory=SplitConfig)
    popularity: PopularityConfig = field(default_factory=PopularityConfig)
    content: ContentConfig = field(default_factory=ContentConfig)
    mf: MFConfig = field(default_factory=MFConfig)
    hybrid: HybridConfig = field(default_factory=HybridConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    refit: RefitConfig = field(default_factory=RefitConfig)

    def to_dict(self) -> dict:
        return asdict(self)


def ensure_dirs() -> None:
    for d in (RAW_DIR, PROCESSED_DIR, CACHE_DIR, ARTIFACTS_DIR, FIGURES_DIR, METRICS_DIR):
        d.mkdir(parents=True, exist_ok=True)
