# -*- coding: utf-8 -*-
import glob
import json
from collections import Counter, defaultdict
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl

from biased_consensus.smoothing import smooth_band


plt.rcParams.update({"font.size": 16})
mpl.rcParams["axes.spines.top"] = False
mpl.rcParams["axes.spines.right"] = False
mpl.rcParams["axes.linewidth"] = 2
mpl.rcParams["xtick.direction"] = "out"
mpl.rcParams["ytick.direction"] = "out"

# -------------------------
# preprocessing
# -------------------------
answer_file = "MT-Bench"
REPO_ROOT = Path(__file__).resolve().parents[1]
with (REPO_ROOT / "data" / "mt_bench" / "gpt4_vs_gpt35.jsonl").open("r", encoding="utf-8") as f:
    gts = [json.loads(line) for line in f]

def build_gt_prob_by_qid(gts):
    scores_by_qid = defaultdict(Counter)
    annotations_by_qid = Counter()
    models_by_qid = defaultdict(set)
    for gt in gts:
        qid = gt["question_id"]
        annotations_by_qid[qid] += 1
        models_by_qid[qid].update(
            model for model in (gt.get("model_a"), gt.get("model_b")) if model is not None
        )
        winner = gt.get("winner")
        if winner is None:
            scores_by_qid[qid][gt["model_a"]] += 0.5
            scores_by_qid[qid][gt["model_b"]] += 0.5
        else:
            scores_by_qid[qid][winner] += 1.0

    prob_by_qid = {}
    for qid, models in models_by_qid.items():
        denominator = annotations_by_qid[qid]
        prob_by_qid[qid] = {
            model: scores_by_qid[qid].get(model, 0.0) / denominator for model in models
        }
    return prob_by_qid

def attach_choice_and_soft_correct(df, gts):
    prob_by_qid = build_gt_prob_by_qid(gts)

    def parse_row(row):
        review, qid = row["choice"], row["question_id"]
        probs = prob_by_qid.get(qid, {})
        if not probs:
            return None, np.nan

        iteration = int(row["iteration"])
        gt = gts[iteration % len(gts)]
        if gt["question_id"] != qid:
            raise ValueError(
                f"Iteration {iteration} maps to question {gt['question_id']}, not {qid}"
            )

        swapped = (iteration // len(gts)) % 2 == 1
        if not swapped:
            pred_model = gt.get("model_a") if "Output (a)" in review else gt.get("model_b") if "Output (b)" in review else None
        else:
            pred_model = gt.get("model_b") if "Output (a)" in review else gt.get("model_a") if "Output (b)" in review else None
        return pred_model, probs.get(pred_model, 0.0)

    tmp = df.apply(parse_row, axis=1)
    df = df.copy()
    df[["choice", "soft_correct"]] = pd.DataFrame(tmp.tolist(), columns=["choice", "soft_correct"], index=df.index)
    return df.dropna(subset=["choice", "soft_correct"])

def load_runs(answer_file, outdirs, rounds, agents, heterogeneous=False):
    fnames = []
    for outdir in outdirs:
        fnames += glob.glob(f"{outdir}/judge_{answer_file}_gpt*_r{rounds}_N{agents}_T*_h*_cot0_syc0_sparse*_conf0_reason0_q*_memory*_*.csv")
    dfs = []
    for fname in fnames:
        name = Path(fname).name
        is_heterogeneous = "_Ts" in name
        if is_heterogeneous != heterogeneous:
            continue
        temp_marker = "_Ts" if heterogeneous else "_T"
        temp_str = name.split(temp_marker, 1)[1].split("_", 1)[0]
        it = int(fname.split("_")[-1].split(".")[0])
        model = fname.split(f"{answer_file}_")[1].split("_")[0]
        df = pd.read_csv(fname)
        #if df["choice"].nunique()==1: continue
        df["iteration"], df["T"], df["models"] = it, round(float(temp_str) * 0.1, 1), model
        df["h"] = round(float(fname.split("_h")[1].split("_")[0]) * 0.1, 1)
        df["memory"] = int(fname.split("_memory")[1].split("_")[0])
        df["syc"], df["q"] = int(fname.split("_syc")[1].split("_")[0]), round(float(fname.split("_q")[1].split("_")[0]), 1)
        if not df["choice"].isna().any(): dfs.append(df)
    if not dfs:
        kind = "heterogeneous" if heterogeneous else "homogeneous"
        raise FileNotFoundError(f"No {kind} judge runs found in: {', '.join(outdirs)}")
    return pd.concat(dfs, ignore_index=True)

# -------------------------
# Metrics
# -------------------------
def add_spin(df, plus_choice):
    d = df.copy()
    d["s"] = np.where(d["choice"].astype(str).apply(lambda x: x in plus_choice), 1.0, -1.0)
    return d

def observed_final_tables(df, plus_choice):
    d = add_spin(df, plus_choice)
    per = d.groupby(["iteration", "T", "h", "round"]).agg(m=("s", "mean"), acc=("soft_correct", "mean")).reset_index()
    final = per[per["round"] == per["round"].max()].copy()
    final["abs_m"] = final["m"].abs()
    g = final.groupby("T")
    return pd.DataFrame({"abs_m_mean": g["abs_m"].mean(), "abs_m_sem": g["abs_m"].sem().fillna(0),
                        "acc_mean": g["acc"].mean(), "acc_sem": g["acc"].sem().fillna(0)}).sort_index()

if __name__ == "__main__":
    rounds, agents = 7, 10
    outdir = os.environ.get("BC_OUTPUT_DIR", "outputs")
    outdirs = os.environ.get("BC_JUDGE_INPUT_DIRS", outdir).split(os.pathsep)
    hetero_outdirs = os.environ.get("BC_HETERO_OUTPUT_DIR", outdir).split(os.pathsep)
    os.makedirs(outdir, exist_ok=True)
    dfs = attach_choice_and_soft_correct(load_runs(answer_file, outdirs, rounds, agents), gts)
    ann_dfs = attach_choice_and_soft_correct(
        load_runs(answer_file, hetero_outdirs, rounds, agents, heterogeneous=True), gts
    )

    for (memory, model, syc, q, target_h), df in dfs.groupby(["memory", "models", "syc", "q", "h"]):
        ann_df = ann_dfs[(ann_dfs["memory"]==memory)&(ann_dfs["models"]==model)&(ann_dfs["syc"]==syc)&(ann_dfs["q"]==q)&(ann_dfs["h"]==target_h)]

        if "gpt-3" in model and q == 9.0: continue

        tab = observed_final_tables(df, plus_choice=model)

        #fig, ax1 = plt.subplots(figsize=(4.5, 4.2))
        fig, ax1 = plt.subplots(figsize=(5.2, 4))
        ax2 = ax1.twinx()
        c_bias, c_acc = "#d95f7a", "#1b9e9e"

        tab["abs_m_mean"] = tab["abs_m_mean"] * 2 - 1

        if len(ann_df)>0:
            ann_tab = observed_final_tables(ann_df, plus_choice=model)
            ##print(tab)
            ##print(ann_tab)
            ann_mean = float(ann_tab["abs_m_mean"].iloc[0]) * 2 - 1
            ann_err = float(ann_tab["abs_m_sem"].iloc[0]) * 2
            ax1.axhline(ann_mean, color=c_bias, lw=2.5, alpha=1.0)
            ax1.axhspan(ann_mean - ann_err, ann_mean + ann_err, alpha=0.1, color=c_bias)
            ann_mean = float(ann_tab["acc_mean"].iloc[0])
            ann_err = float(ann_tab["acc_sem"].iloc[0])
            ax2.axhline(ann_mean, color=c_acc, lw=2.5, alpha=1.0)
            ax2.axhspan(ann_mean - ann_err, ann_mean + ann_err, alpha=0.1, color=c_acc)

        bias_mean, bias_lower, bias_upper = smooth_band(
            tab["abs_m_mean"], tab["abs_m_sem"] * 2
        )
        acc_mean, acc_lower, acc_upper = smooth_band(tab["acc_mean"], tab["acc_sem"])
        ax1.plot(tab.index, bias_mean, color=c_bias, lw=2.5, alpha=0.6, label="Observed Bias")
        ax1.fill_between(tab.index, bias_lower, bias_upper, color=c_bias, alpha=0.1, linewidth=0)
        ax2.plot(tab.index, acc_mean, color=c_acc, lw=2.5, alpha=0.6, label="Observed Acc")
        ax2.fill_between(tab.index, acc_lower, acc_upper, color=c_acc, alpha=0.1, linewidth=0)


        ax1.set_xlabel(r"Temperature $T$"); ax1.set_ylabel("Self Bias $|m|$", color=c_bias)
        ax1.tick_params(axis="y", colors=c_bias, which="major", length=6, width=2)
        ax1.spines["left"].set_visible(True)
        ax1.spines["left"].set_color(c_bias)
        ax1.spines["right"].set_visible(False)
        ax2.set_ylabel("Accuracy", color=c_acc);
        ax2.tick_params(axis="y", colors=c_acc, which="major", length=6, width=2)
        ax2.spines["right"].set_visible(True)
        ax2.spines["right"].set_color(c_acc)
        ax2.spines["left"].set_visible(False)
        plt.tight_layout()
        #plt.show()
        cliff_path = f"{outdir}/judge_cliff_{model}_syc{syc}_h{target_h}_q{q}_memory{memory}.png"
        print(cliff_path)
        plt.savefig(cliff_path, bbox_inches="tight", pad_inches=0.05, transparent=True), plt.close()
