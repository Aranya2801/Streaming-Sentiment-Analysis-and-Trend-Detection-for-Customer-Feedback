import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FIG = ROOT / "results" / "figures"
TAB = ROOT / "results" / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 150,
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "legend.frameon": False,
})

# fixed colours per detector / model so figures stay comparable
COLORS = {
    "cusum": "#1f77b4", "ewma": "#ff7f0e", "page-hinkley": "#2ca02c",
    "rolling-z": "#d62728", "window-scan": "#9467bd", "bocpd": "#8c564b",
    "online-sgd": "#1f77b4", "online-pa": "#2ca02c", "online-nb": "#9467bd",
    "batch-retrain": "#ff7f0e", "vader": "#7f7f7f", "frozen": "#d62728",
    "gold": "#000000", "online-sgd-J": "#17becf",
}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def dump(obj, name):
    with open(ROOT / "results" / f"{name}.json", "w") as f:
        json.dump(obj, f, indent=2, default=float)
