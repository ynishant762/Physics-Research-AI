"""Shared plotting utilities for the Physics Engine."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")  # non-interactive, file-output only
import matplotlib.pyplot as plt
import numpy as np

_OUTPUT_DIR = Path(__file__).parent / "outputs"


def get_output_dir(subdir: str = "") -> Path:
    d = _OUTPUT_DIR / subdir if subdir else _OUTPUT_DIR
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_figure(fig: plt.Figure, filename: str, subdir: str = "") -> str:
    """Save *fig* to disk and return its absolute path string."""
    path = get_output_dir(subdir) / filename
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def save_csv(data: dict[str, Any], filename: str, subdir: str = "") -> str:
    """
    Save a dict of equal-length sequences to CSV.
    Returns the absolute path string.
    """
    path = get_output_dir(subdir) / filename
    keys = list(data.keys())
    arrays = [np.asarray(v).ravel() for v in data.values()]
    max_len = max(len(a) for a in arrays)

    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(keys)
        for i in range(max_len):
            w.writerow([
                float(a[i]) if i < len(a) else "" for a in arrays
            ])
    return str(path)


def styled_figure(title: str = "", figsize: tuple = (9, 5)) -> tuple[plt.Figure, Any]:
    """Return a (fig, ax) pair with consistent house style."""
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_title(title)
    ax.grid(True, alpha=0.35)
    return fig, ax
