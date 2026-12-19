"""Draw the plain-English workflow diagram used in the README.

Saves figures/workflow.png and figures/workflow.svg.

Usage:
    python src/make_workflow_diagram.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

REPO_ROOT = Path(__file__).resolve().parents[1]
FIGURES_DIR = REPO_ROOT / "figures"

STEPS = [
    ("1. Collect\nreviews", "20,000 labelled\nIMDb reviews"),
    ("2. Clean &\nsplit", "16,000 to learn from\n4,000 held back to test"),
    ("3. Turn words\ninto numbers", "Count distinctive\nwords & phrases"),
    ("4. Train two\nmodels", "Simple baseline vs\ntuned stronger model"),
    ("5. Test &\ninspect errors", "Score on unseen reviews;\nread the mistakes"),
    ("6. Decide", "Good enough to triage?\nWhere is human review\nstill needed?"),
]


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 2.6))
    ax.set_xlim(-0.18, 12.18)
    ax.set_ylim(0, 2.6)
    ax.axis("off")

    box_w, box_h, y = 1.72, 1.7, 0.45
    gap = (12 - len(STEPS) * box_w) / (len(STEPS) - 1)
    colours = ["#d6eaf8", "#d6eaf8", "#fdebd0", "#fdebd0", "#d5f5e3", "#f9e79f"]
    for i, ((title, body), colour) in enumerate(zip(STEPS, colours)):
        x = i * (box_w + gap)
        ax.add_patch(
            FancyBboxPatch(
                (x, y), box_w, box_h,
                boxstyle="round,pad=0.04,rounding_size=0.12",
                facecolor=colour, edgecolor="#2e4053", linewidth=1.1,
            )
        )
        ax.text(x + box_w / 2, y + box_h - 0.42, title, ha="center",
                va="center", fontsize=10, fontweight="bold", color="#1b2631")
        ax.text(x + box_w / 2, y + 0.48, body, ha="center", va="center",
                fontsize=7.8, color="#2e4053")
        if i < len(STEPS) - 1:
            ax.add_patch(
                FancyArrowPatch(
                    (x + box_w + 0.02, y + box_h / 2),
                    (x + box_w + gap - 0.02, y + box_h / 2),
                    arrowstyle="-|>", mutation_scale=13, color="#2e4053",
                )
            )
    ax.set_title("How this project works, step by step", fontsize=13,
                 fontweight="bold", color="#1b2631", pad=10)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "workflow.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIGURES_DIR / "workflow.svg", bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {FIGURES_DIR / 'workflow.png'} and {FIGURES_DIR / 'workflow.svg'}")


if __name__ == "__main__":
    main()
