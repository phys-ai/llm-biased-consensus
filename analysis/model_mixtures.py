import glob
import os

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from biased_consensus.smoothing import smooth_band


plt.rcParams.update({"font.size": 13})
mpl.rcParams["axes.spines.top"] = False
mpl.rcParams["axes.spines.right"] = False
mpl.rcParams["axes.spines.left"] = True
mpl.rcParams["axes.spines.bottom"] = True
mpl.rcParams["axes.linewidth"] = 2
mpl.rcParams["xtick.direction"] = "out"
mpl.rcParams["ytick.direction"] = "out"
mpl.rcParams["xtick.major.width"] = 1.0
mpl.rcParams["ytick.major.width"] = 1.0
mpl.rcParams["xtick.major.size"] = 5

OUTDIR = os.environ.get("BC_OUTPUT_DIR", "outputs")
ROUNDS = 4
AGENTS = 3
TARGET_T_TAG = 12.0

COLORS = ["#C42B1D", "#FFDC04", "#303684"]

HOMOGENEOUS_SETS = [
    ["gpt-4.1-nano-2025-04-14"] * AGENTS,
    ["Meta-Llama-3.1-405B-Instruct-Turbo"] * AGENTS,
    ["deepseek-v3-0324"] * AGENTS,
]

HETEROGENEOUS_SETS = [
    [
        "gpt-4.1-nano-2025-04-14",
        "gpt-4.1-nano-2025-04-14",
        "Meta-Llama-3.1-405B-Instruct-Turbo",
    ],
    [
        "Meta-Llama-3.1-405B-Instruct-Turbo",
        "Meta-Llama-3.1-405B-Instruct-Turbo",
        "gpt-4.1-nano-2025-04-14",
    ],
    ["deepseek-v3-0324", "deepseek-v3-0324", "gpt-4.1-nano-2025-04-14"],
]


def lighten(hexcolor, amount):
    color = np.array(mcolors.to_rgb(hexcolor))
    return mcolors.to_hex((1 - amount) * color + amount * np.ones(3))


def safe_slug(value):
    return "".join(
        char if char.isalnum() or char in "-._" else "_" for char in value
    )[:120]


def preprocess_choice(df, option):
    df = df.copy()
    df["choice"] = df["choice"].astype(str).str.replace(".", "", regex=False)
    df["choice"] = np.where(df["choice"] == option, 1, -1)
    return df


def load_runs(model_codes, option="O"):
    model_tag = safe_slug("models_" + ",".join(model_codes))
    pattern = (
        f"{OUTDIR}/synthetic_naming_{model_tag}_{option}_r{ROUNDS}_N{AGENTS}"
        f"_T{TARGET_T_TAG}_h*_cot0_syc0_sparse100_conf0_reason0_q10.0_memory1_*.csv"
    )
    frames = []
    for filename in glob.glob(pattern):
        df = preprocess_choice(pd.read_csv(filename), option)
        df["T"] = round(float(filename.split("_T", 1)[1].split("_", 1)[0]) * 0.1, 1)
        df["b"] = round(float(filename.split("_h", 1)[1].split("_", 1)[0]) * 0.1, 1)
        frames.append(df)

    if not frames:
        raise FileNotFoundError(f"No model-mixture runs matched {pattern}")
    return pd.concat(frames, ignore_index=True)


def final_round_curve(df_all, group_col="model"):
    df_final = df_all[df_all["round"] == ROUNDS - 1].copy()
    grouped = (
        df_final.groupby(["iteration", "b", "T", group_col], as_index=False)
        .agg(mean=("choice", "mean"))
        .groupby("b")["mean"]
        .agg(["mean", "std", "count"])
        .rename(columns={"std": "sd", "count": "n"})
        .sort_index()
    )
    grouped["sem"] = grouped["sd"] / np.sqrt(grouped["n"].clip(lower=1))
    return grouped


def plot_sets(model_sets, output_name, lighten_amount, ylim=None):
    fig, ax = plt.subplots(figsize=(4, 3))
    for index, model_codes in enumerate(model_sets):
        color = lighten(COLORS[index], lighten_amount)
        curve = final_round_curve(load_runs(model_codes))
        mean, lower, upper = smooth_band(curve["mean"], curve["sem"].fillna(0.0))
        ax.plot(curve.index, mean, color=color, alpha=0.7, lw=2)
        ax.fill_between(
            curve.index,
            lower,
            upper,
            color=color,
            alpha=0.1,
            linewidth=0,
        )

    ax.set_xlabel(r"Local Bias $b$")
    ax.set_ylabel(r"Consensus $m(R)$")
    ax.set_xlim(0.2, 3.9)
    if ylim is not None:
        ax.set_ylim(ylim)
    plot_ylim = ax.get_ylim()
    fig.tight_layout()
    output_path = f"{OUTDIR}/{output_name}_T{TARGET_T_TAG}.png"
    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.05,
        transparent=True,
    )
    plt.close(fig)
    return plot_ylim


def main():
    homogeneous_ylim = plot_sets(
        HOMOGENEOUS_SETS,
        "homogeneous_models_h",
        lighten_amount=0.0,
    )
    plot_sets(
        HETEROGENEOUS_SETS,
        "heterogeneous_models_h",
        lighten_amount=0.4,
        ylim=homogeneous_ylim,
    )


if __name__ == "__main__":
    main()
