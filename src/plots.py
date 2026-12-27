"""Draw the README charts from the saved results.

    python -m src.plots
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.evaluate import RESULTS_DIR

FIGURES = RESULTS_DIR / "figures"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9c9c9c"
INK, SECONDARY, GRID = "#191919", "#666666", "#e4e4e4"
NAMES = {"random_forest": "Random Forest", "xgboost": "XGBoost", "catboost": "CatBoost",
         "logistic_regression": "Logistic regression", "ordered_logit": "Ordered logit",
         "average of all models": "Average of all five", "dixon_coles": "Dixon-Coles alone",
         "elo_only": "Elo only", "always_home": "Always home"}
LEAGUES = {"EPL": "Premier League", "La_liga": "La Liga", "Serie_A": "Serie A",
           "Bundesliga": "Bundesliga", "Ligue_1": "Ligue 1"}

plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "text.color": INK,
                     "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
                     "axes.edgecolor": GRID, "xtick.color": SECONDARY, "ytick.color": INK,
                     "axes.labelcolor": SECONDARY})

SEASONS = [("validation", "2024/25 (validation)", BLUE, -0.15), ("test", "2025/26 (final test)", ORANGE, 0.15)]


def start(title, subtitle, height):
    fig, ax = plt.subplots(figsize=(8, height))
    fig.subplots_adjust(left=0.21, right=0.96, top=1 - 0.95 / height, bottom=0.65 / height)
    fig.text(0.02, 1 - 0.32 / height, title, fontsize=14, fontweight="bold")
    fig.text(0.02, 1 - 0.60 / height, subtitle, fontsize=10.5, color=SECONDARY)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    return fig, ax


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / name, dpi=200, facecolor="white")
    plt.close(fig)


def effect_axes(title, subtitle, height, limit):
    fig, ax = start(title, subtitle, height)
    ax.axvline(0, color=SECONDARY, linewidth=1.5, linestyle=(0, (6, 4)), zorder=1)
    ax.set_xlim(-limit, limit)
    ax.set_xticks([-limit, -limit / 2, 0, limit / 2, limit],
                  [f"−{limit}", f"−{limit / 2}", "0", f"+{limit / 2}", f"+{limit}"])
    ax.text(-0.03 * limit, -0.6, "better with xG", ha="right", color=SECONDARY, fontsize=10)
    ax.text(0.03 * limit, -0.6, "worse with xG", ha="left", color=SECONDARY, fontsize=10)
    return fig, ax


def season_legend(fig, ax):
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.585, 0.0), ncol=2,
               frameon=False, handletextpad=0.3)


def xg_effect():
    fig, ax = effect_axes("Adding xG made no clear difference",
                          "Change in log loss when the xG features are added, with 95% intervals", 4.7, 0.004)
    for prefix, label, color, offset in SEASONS:
        effects = pd.read_csv(RESULTS_DIR / f"{prefix}_xg_effect.csv")
        rows = [i + offset + (0.35 if m.startswith("average") else 0) for i, m in enumerate(effects["model"])]
        ax.hlines(rows, effects["low_95"], effects["high_95"], color=color, linewidth=2)
        ax.scatter(effects["log_loss_change_with_xg"], rows, s=64, color=color, edgecolor="white",
                   linewidth=1.5, zorder=3, label=label)
    ticks = [i + (0.35 if m.startswith("average") else 0) for i, m in enumerate(effects["model"])]
    ax.set_yticks(ticks, [NAMES[m] for m in effects["model"]])
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.set_ylim(ticks[-1] + 0.5, -0.95)
    season_legend(fig, ax)
    save(fig, "xg_effect.png")


def xg_effect_per_league():
    fig, ax = effect_axes("No league had a clear xG gain in both seasons",
                          "Change in log loss with xG, averaged over the five models, with 95% intervals", 4.4, 0.008)
    for prefix, label, color, offset in SEASONS:
        leagues = pd.read_csv(RESULTS_DIR / f"{prefix}_per_league.csv").set_index("league").loc[list(LEAGUES)]
        rows = [i + offset for i in range(len(leagues))]
        ax.hlines(rows, leagues["low_95"], leagues["high_95"], color=color, linewidth=2)
        ax.scatter(leagues["log_loss_change_with_xg"], rows, s=64, color=color, edgecolor="white",
                   linewidth=1.5, zorder=3, label=label)
    ax.set_yticks(range(len(LEAGUES)), LEAGUES.values())
    ax.set_ylim(len(LEAGUES) - 0.5, -0.95)
    season_legend(fig, ax)
    save(fig, "xg_effect_per_league.png")


def models_against_baselines():
    metrics = pd.read_csv(RESULTS_DIR / "test_metrics.csv")
    metrics = metrics[metrics["features"] != "without_xg"].sort_values("log_loss").reset_index(drop=True)
    is_model = metrics["features"] == "with_xg"
    fig, ax = start("Every model had a better log loss than the baselines",
                    "Final test on 2025/26, 1,752 matches. Lower is better. Models shown with xG.", 4.4)
    for mask, color, label in ((is_model, BLUE, "Trained models"), (~is_model, GRAY, "Baselines")):
        ax.scatter(metrics.loc[mask, "log_loss"], metrics.index[mask], s=80, color=color, edgecolor="white",
                   linewidth=1.5, zorder=3, label=label)
    for i, row in metrics.iterrows():
        if i == 0 or not is_model[i]:  # label the best model and the baselines; the table has the rest
            ax.annotate(f"{row['log_loss']:.3f}", (row["log_loss"], i), xytext=(9, 0),
                        textcoords="offset points", va="center", fontsize=10,
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
    ax.set_yticks(range(len(metrics)), [NAMES[m] for m in metrics["model"]])
    ax.set_ylim(len(metrics) - 0.5, -0.5)
    ax.set_xlim(0.98, 1.085)
    ax.set_xticks([0.98, 1.0, 1.02, 1.04, 1.06, 1.08])
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.585, 0.0), ncol=2,
               frameon=False, handletextpad=0.3)
    save(fig, "models_vs_baselines.png")


if __name__ == "__main__":
    xg_effect()
    xg_effect_per_league()
    models_against_baselines()
    print(f"Charts saved to {FIGURES}")
