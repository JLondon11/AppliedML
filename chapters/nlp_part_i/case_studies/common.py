"""Shared utilities for NLP Part I (Chapter 8) real-data case studies.

Provides dataset paths, deterministic seeding, bootstrap confidence intervals,
retrieval metrics, and the frozen Master QA v8.5 figure style (SFAS-5 semantic
palette, Computer Modern typography, white background, no embedded titles).
"""
from __future__ import annotations

import json
import os
import platform
import random
import subprocess
from pathlib import Path

import numpy as np

DATA = Path(os.environ.get("NLP1_DATA", str(Path.home() / "nlp1_data"))).expanduser()
SEED = 1729

# SFAS-5 frozen semantic mapping
NAVY = "#1B2A44"     # representations, embeddings, model outputs
GREEN = "#2E6B4F"    # actions/decisions, optimization updates, proposed method
ORANGE = "#B8652B"   # losses, objectives, targets
SLATE = "#6B7280"    # neutral computation, baselines, context
VIOLET = "#6D5A8C"   # uncertainty, probability, confidence intervals
CRIMSON = "#9B2335"  # errors and failures only
LIGHT = "#D9DEE5"


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.set_num_threads(2)
    except ImportError:
        pass


def figure_style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["cmr10", "Computer Modern Roman", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": False,
        "font.size": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "svg.fonttype": "path",
        "pdf.fonttype": 42,
    })
    return plt


def panel(ax, letter: str) -> None:
    """Panel marker placed outside the plotting area to avoid collisions (NOMCS)."""
    ax.text(-0.14, 1.04, f"({letter})", transform=ax.transAxes, fontsize=9,
            fontweight="bold", va="bottom", ha="left")


def save_figure(fig, outdir: Path, stem: str) -> dict:
    outdir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for ext in ("pdf", "svg", "png"):
        p = outdir / f"{stem}.{ext}"
        fig.savefig(p, dpi=300 if ext == "png" else None, bbox_inches="tight", pad_inches=0.04)
        paths[ext] = str(p.name)
    return paths


def bootstrap_ci(values_or_fn, n: int | None = None, reps: int = 2000, seed: int = SEED, alpha: float = 0.05):
    """Percentile bootstrap. Either pass a 1-D array (mean is bootstrapped) or a
    function f(idx)->float together with n (resampled index statistic)."""
    rng = np.random.default_rng(seed)
    if callable(values_or_fn):
        f = values_or_fn
        stats = [f(rng.integers(0, n, n)) for _ in range(reps)]
    else:
        v = np.asarray(values_or_fn, dtype=float)
        stats = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(reps)]
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def paired_bootstrap_p(a, b, reps: int = 5000, seed: int = SEED) -> float:
    """Two-sided paired bootstrap p-value for mean(a) - mean(b) == 0."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    rng = np.random.default_rng(seed)
    obs = d.mean()
    centered = d - obs
    boots = np.array([centered[rng.integers(0, len(d), len(d))].mean() for _ in range(reps)])
    return float((np.abs(boots) >= abs(obs)).mean())


# ---------------- retrieval metrics ----------------
def ndcg_at_k(ranked, rel: dict, k: int = 10) -> float:
    gains = [rel.get(d, 0) for d in ranked[:k]]
    dcg = sum((2 ** g - 1) / np.log2(i + 2) for i, g in enumerate(gains))
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = sum((2 ** g - 1) / np.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def average_precision(ranked, relevant: set, k: int | None = None) -> float:
    hits, s = 0, 0.0
    for i, d in enumerate(ranked[:k] if k else ranked):
        if d in relevant:
            hits += 1
            s += hits / (i + 1)
    return s / len(relevant) if relevant else 0.0


def recall_at_k(ranked, relevant: set, k: int) -> float:
    return len(set(ranked[:k]) & relevant) / len(relevant) if relevant else 0.0


def environment() -> dict:
    env = {"python": platform.python_version(), "platform": platform.platform(), "seed": SEED}
    for mod in ("numpy", "scipy", "sklearn", "torch", "gensim", "sklearn_crfsuite", "rank_bm25", "sacrebleu", "matplotlib", "pandas"):
        try:
            env[mod] = __import__(mod).__version__
        except Exception:
            pass
    try:
        env["repo_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                            cwd=Path(__file__).parent).stdout.strip()
    except Exception:
        pass
    return env


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float))
