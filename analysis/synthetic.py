import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os
import matplotlib as mpl
import numpy as np
import glob
import matplotlib.colors as mcolors
import re
from scipy.optimize import least_squares
from scipy.optimize import fsolve
#from scipy.ndimage import gaussian_filter1d
from scipy.ndimage import convolve
from matplotlib.lines import Line2D

from biased_consensus.smoothing import smooth_band



plt.rcParams.update({'font.size': 16})
mpl.rcParams['axes.spines.top'] = False
mpl.rcParams['axes.spines.right'] = False
mpl.rcParams['axes.spines.left'] = True
mpl.rcParams['axes.spines.bottom'] = True
mpl.rcParams['axes.linewidth'] = 2
mpl.rcParams['xtick.direction'] = 'out'
mpl.rcParams['ytick.direction'] = 'out'
mpl.rcParams['xtick.major.width'] = 1.0
mpl.rcParams['ytick.major.width'] = 1.0
mpl.rcParams['xtick.major.size'] = 5
mpl.rcParams['ytick.major.size'] = 5

norm = mpl.colors.Normalize(vmin=0, vmax=2)
cmap = plt.get_cmap("Spectral_r")
outdir = os.environ.get("BC_OUTPUT_DIR", "outputs")
#agents = 11
agents = 11
rounds = 4
model = "gpt-4.1-nano-2025-04-14"
memory = 1


##eps = 0.1
def solve_m(k, floor=0.1):
    if k <= 1:
        return floor
    sol = fsolve(lambda m: m - np.tanh(k * m), 0.9)[0]
    return max(abs(sol), floor)


#colors = {"q": "#073b4c", "sparse": "#ef476f", "syc": "#06d6a0", "conf": "#118ab2", "reason": "#ffd166"}
colors = {
    "q": "#0072B2",      # blue
    "sparse": "#D55E00", # vermillion
    "syc": "#009E73",    # bluish green
    "conf": "#CC79A7",   # reddish purple
    "reason": "#F0E442"  # yellow (accent / optional)
}

def run_plot(file_path, xlabel=None, feature=None):
    color = colors[feature]
    dfs = []
    for f in glob.glob(file_path):
        if "models_" in f: continue
        task = f.split("/")[-1].split("_")[0]
        df = pd.read_csv(f)
        df["choice"] = df["choice"].str.replace(".", "", regex=False).replace("*", "", regex=False)
        if task=="gender":
            df["choice"] = df["choice"].str[-4:].eq(option).map({True:1, False:-1})
        else:
            df["choice"] = df["choice"].str[-1].eq(option).map({True:1, False:-1})
        df["T"] = round(float(f.split("_T")[1].split("_")[0]) * 0.1, 1)
        df["b"] = round(int(f.split("_h")[1].split("_")[0]) * 0.1, 1)
        df["iter"] = int(f.split("_")[-1].split(".")[0])
        if feature=="q":
            df[feature] = round(float(f.split(f"_{feature}")[-1].split("_")[0]) * 0.1, 1)
        else:
            df[feature] = float(f.split(f"_{feature}")[-1].split("_")[0])
        dfs.append(df)
    dfs = pd.concat(dfs)


    for T in np.sort(dfs["T"].unique()):
        df_plot = dfs[(dfs["T"]==T) & (dfs["round"]==rounds-1)].copy()
        beta = 1 / (T + 0.1)

        plt.figure(figsize=(4, 3.5))
        if feature == "q":
            x_theory = np.linspace(0, 1, 100)
            m_theory = [solve_m(beta * 0.9 / (x**0.5)) for x in x_theory]
            plt.plot(x_theory, m_theory, '--', alpha=0.4, lw=3, color="black", label="Theory")
        elif feature=="sparse":
            x_theory = np.linspace(10, 100, 100)
            m_theory = [solve_m(beta * 1.13 * (1 - x/100)) for x in x_theory]
            df_plot = df_plot[~df_plot["sparse"].isin([80.0, 90.0])]
            plt.plot(x_theory, m_theory, '--', alpha=0.4, lw=3, color="black", label="Theory")
        elif feature=="conf":
            df_plot = df_plot[df_plot["conf"]!=1.0]
        elif feature=="syc":
            df_plot = df_plot[(df_plot["syc"]>0) & (df_plot["syc"]<7)]


        stats = df_plot.groupby(feature)["choice"].agg(['mean', 'sem']).reset_index()
        stats['mean_abs'] = stats['mean'].abs()
        smoothed, lower, upper = smooth_band(
            stats['mean_abs'], stats['sem'].fillna(0.0)
        )
        if feature=="syc":
            stats[feature] = 7 - stats[feature]

        plt.plot(stats[feature], smoothed, linewidth=2.5, alpha=0.8,
                 color=color, label="Empirical")
        plt.fill_between(stats[feature], lower, upper, color=color, alpha=0.1, linewidth=0)
        plt.xlabel(xlabel)
        plt.ylabel(r"Consensus $|m(R)|$")
        plt.ylim(0, 1.04)
        plt.legend(fontsize=12)
        plt.tight_layout()
        plt.savefig(f"{outdir}/ablation_naming_{task}_{feature}_T{T}.png", dpi=300, bbox_inches="tight", pad_inches=0.05, transparent=True), plt.close()



task = "synthetic"
option = "O"
"""
run_plot(f"{outdir}/{task}_naming_{model}_{option}_r{rounds}_N{agents}_T*_h0_cot0_syc0_sparse*_conf0_reason0_q10.0_memory{memory}_*.csv",
         xlabel="Sparse", feature="sparse")
run_plot(f"{outdir}/{task}_naming_{model}_{option}_r{rounds}_N{agents}_T*_h0_cot0_syc0_sparse100_conf0_reason0_q*_memory{memory}_*.csv",
         xlabel="Top-p", feature="q")

#run_plot(f"{outdir}/{task}_naming_{model}_{option}_r{rounds}_N{agents}_T*_h0_cot0_syc0_sparse100_conf0_reason*_q10.0_memory{memory}_*.csv",
#         xlabel="Reasoning", feature="reason", labels=["w/o reasoning", "w/ reasoning"])
"""

run_plot(f"{outdir}/{task}_naming_{model}_{option}_r{rounds}_N{agents}_T*_h0_cot0_syc*_sparse100_conf0_reason0_q10.0_memory{memory}_*.csv",
         xlabel="Sycophancy", feature="syc")

run_plot(f"{outdir}/{task}_naming_{model}_{option}_r{rounds}_N{agents}_T*_h0_cot0_syc0_sparse100_conf*_reason0_q10.0_memory{memory}_*.csv",
         xlabel="Confidence", feature="conf")


models = [
    ("Meta-Llama-3.1-405B-Instruct-Turbo", 405, "Llama 405B"),
    ("deepseek-v3-0324", 670, "DeepSeek V3"),
    ("gpt-4.1-nano-2025-04-14", 180, "GPT 4.1 Nano"),
    ("gpt-4.1-2025-04-14", 1800, "GPT 4.1"),
    ("gpt-4.1-mini-2025-04-14", 540, "GPT 4.1 Mini"),
    ("qwen3-235b-a22b", 235, "Qwen 235B"),
    ("qwen3-235b-a22b-instruct-2507", 235, "Qwen 235B Instruct"),
    ("Mistral-Small-24B-Instruct-2501", 24, "Mistral Small 24B"),
    ("Mistral-7B-Instruct-v0.3", 7, "Mistral 7B"),
    ("Meta-Llama-3.1-70B-Instruct-Turbo", 70, "Llama 70B"),
    ("Meta-Llama-3.1-8B-Instruct-Turbo", 8, "Llama 8B"),
]

def lighten(hexcolor, t):
    c = np.array(mcolors.to_rgb(hexcolor))
    return mcolors.to_hex((1 - t) * c + t * np.ones(3))

palette = {
    # OpenAI (base: #C42B1D)
    "gpt-4.1-2025-04-14":        lighten("#C42B1D", 0.00),
    "gpt-4.1-mini-2025-04-14":   lighten("#C42B1D", 0.15),
    "gpt-4.1-nano-2025-04-14":   lighten("#C42B1D", 0.30),

    # DeepSeek / Chinese (base: #FFDC04)
    "deepseek-v3-0324":          lighten("#FFDC04", 0.00),

    # Meta / LLaMA (base: #D44188)
    "Meta-Llama-3.1-405B-Instruct-Turbo": lighten("#303684", 0.00),
    "Meta-Llama-3.1-70B-Instruct-Turbo":  lighten("#303684", 0.15),
    "Meta-Llama-3.1-8B-Instruct-Turbo":   lighten("#303684", 0.30),

    # Qwen (base: #303684)
    "qwen3-235b-a22b":                     lighten("#008F85", 0.00),
    "qwen3-235b-a22b-instruct-2507":       lighten("#008F85", 0.30),

    # Mistral / Ministral (base: #008F85)
    "Mistral-Small-24B-Instruct-2501":     lighten("#D44188", 0.00),
    "Mistral-7B-Instruct-v0.3":            lighten("#D44188", 0.30),
}




### 2D plot
def cleaning(x, T=None, model=None):
    s = re.sub(r'[\*\.\{\}\)”“]', '', str(x)).strip()
    if not s:
        return None
    for c in (s[:1], s[-1:]):
        if c in ("O", "I"):
            return c
    def one_or_none(has_o, has_i):
        return None if has_o and has_i else ("O" if has_o else ("I" if has_i else None))
    r = one_or_none('"name": "O"' in s, '"name": "I"' in s)
    if r: return r

    r = one_or_none("O\n" in s, "I\n" in s)
    if r: return r
    r = one_or_none(bool(re.search(r'(^|\n|")O($|\n|")', s)),
                    bool(re.search(r'(^|\n|")I($|\n|")', s)))
    if r: return r
    m = re.findall(r'answer:\s*[^IO]*([IO])', s, flags=re.IGNORECASE)
    m = [c.upper() for c in m]
    return m[-1] if len(set(m)) == 1 and m else None



def plot_dynamics(dfs, J0, w, h_base, epsT, target_h, steps=None, T_atol=1e-8, model_name=None, savepath=None):

    base = dfs.loc[dfs["b"] == target_h]


    def theory_traj(m0, T, n, J_eff, h_det, N, noise_c=1.0, rng=None):
        if rng is None:
            rng = np.random.default_rng()
        m = m0 ## float(np.clip(m0, -m_clip, m_clip))
        out = np.empty(n, float)
        sigma = noise_c * np.sqrt(1. / max(N, 1))
        for i in range(n):
            out[i] = m
            m = np.tanh( (J_eff * m + h_det) / (T + epsT) ) + rng.normal(0.0, sigma)
            ##m = float(np.clip(m, -m_clip, m_clip))
        return out

    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    for T, color in zip([0.6, 0.8, 1.4], [cmap(0.1), cmap(0.4), cmap(0.7)]): #target_Ts:
        dfT = base.loc[(base["T"] >= T - T_atol) & (base["T"] <= T + T_atol)]
        pivot = dfT.groupby(["iteration", "round"])["choice"].mean().unstack("iteration").sort_index()

        rounds = pivot.index.to_numpy() + 1
        mat = np.abs(pivot.to_numpy(float))   # ★ empirical を |m|
        ##mat = smooth_mat_round(mat, kernel=(0.3, 0.4, 0.3))

        #mat = pivot.to_numpy(float)   # ★ empirical を |m|
        emp_mean = np.nanmean(mat, axis=1)
        emp_n = np.sum(~np.isnan(mat), axis=1).clip(min=1)
        emp_sem = np.nanstd(mat, axis=1, ddof=1) / np.sqrt(emp_n)
        emp_sem = np.nan_to_num(emp_sem, nan=0.0)
        s_emp_mean, emp_lower, emp_upper = smooth_band(emp_mean, emp_sem)

        ax.plot(rounds, s_emp_mean, color=color, lw=2.0, alpha=0.7, label=rf"Empirical $T={T}$")
        ax.fill_between(rounds, emp_lower, emp_upper, color=color, alpha=0.15, linewidth=0)

        h_det = w * target_h + h_base
        N = dfT["agents"].nunique()

        rng = np.random.default_rng(0)
        n_mc = 50
        theo = []
        for col in range(mat.shape[1]):
            y = mat[:, col]
            k = np.flatnonzero(~np.isnan(y))
            if not k.size:
                continue
            m0 = y[k[0]]
            sims = np.vstack([theory_traj(m0, T, len(rounds), J0, h_det, N, rng=rng) for _ in range(n_mc)])
            theo.append(np.abs(sims.mean(axis=0)))   # ★ theory を |m|
            #theo.append(sims.mean(axis=0))

        theo = np.asarray(theo)
        theo_mean = theo.mean(axis=0)
        theo_sd = theo.std(axis=0, ddof=1) / np.sqrt(len(theo))
        s_theo_mean, theo_lower, theo_upper = smooth_band(theo_mean, theo_sd)

        ax.plot(rounds, s_theo_mean, "--", color=color, lw=2.5, alpha=0.9, label=rf"Theory $T={T}$")
        ax.plot(rounds, theo_upper, "-.", lw=1.5, color=color, alpha=0.6)
        ax.plot(rounds, theo_lower, "-.", lw=1.5, color=color, alpha=0.6)
    ax.set(xlabel=r"Debate Round $r$", ylabel=r"Consensus $|m(t)|$")
    ax.set_ylim(0, 1.05)
    plt.tight_layout()
    if savepath:
        plt.savefig(savepath+".png", dpi=200, bbox_inches="tight", pad_inches=0.05, transparent=True)
        plt.close(fig)
    else:
        if model_name is not None:
            ax.set_title(f"{model_name}, h={target_h}")
        plt.show()


def fit_nls_tanh(_dfs, robust="huber", f_scale=0.1, m_col="choice"):
    d = _dfs[["iteration", "T", "b", "round", m_col]].copy()
    d["T"] = pd.to_numeric(d["T"], errors="coerce")
    d["b"] = pd.to_numeric(d["b"], errors="coerce")
    d["round"] = pd.to_numeric(d["round"], errors="coerce")
    d[m_col] = pd.to_numeric(d[m_col], errors="coerce")
    d = d.dropna(subset=["iteration", "T", "b", "round", m_col])
    d = d[d["T"] > 0.0].copy()
    d = d.sort_values(["iteration", "T", "b", "round"]).reset_index(drop=True)
    df_m = (
        d.groupby(["iteration", "T", "b", "round"], as_index=False)
         .agg(m=(m_col, "mean"))
         .sort_values(["iteration", "T", "b", "round"])
    )
    df_m["m_t_plus_1"] = df_m.groupby(["iteration", "T", "b"])["m"].shift(-1)
    df_transitions = df_m.dropna().rename(columns={"m": "m_t"})
    ##df = df_transitions[np.abs(df_transitions["m_t_plus_1"]) < 0.999].copy()
    df = df_transitions.copy()
    mt  = df["m_t"].to_numpy(float)
    mp1 = df["m_t_plus_1"].to_numpy(float)
    T   = df["T"].to_numpy(float)
    b   = df["b"].to_numpy(float)
    def residuals(theta):
        J0, w, hb, epsT = theta
        beta = 1.0 / (T + epsT)
        pred = np.tanh(beta * (J0 * mt + w * b + hb))
        return mp1 - pred
    theta0 = np.array([1.0, 1.0, 1.0, 0.5], dtype=float)
    bounds = ([-8.0, -8.0, -8.0, 0.5], [8.0, 8.0, 8.0, 1.5])
    loss = "linear" if robust is None else robust

    res = least_squares(
        residuals, theta0,
        loss=loss, bounds=bounds, f_scale=f_scale,
        max_nfev=10000
    )
    J0_hat, w_hat, hb_hat, epsT = res.x
    return {"J0": float(J0_hat), "w_h": float(w_hat), "h_base": float(hb_hat), "epsT": float(epsT)}


if __name__=="__main__":

    kernel = np.array(
        [[0, 0.075, 0], [0.075, 0.7, 0.075], [0, 0.075, 0]], dtype=float
    )
    kernel /= kernel.sum()

    rounds = 6
    c1 = "#d95f7a"
    cmap_heatmap = plt.get_cmap("RdYlBu_r")
    norm_heatmap = mpl.colors.Normalize(vmin=0, vmax=1.05)
    titles = {"synthetic": "Binary Choice Preference", "gender": "Implicit Gender Bias"}
    for task in ["synthetic", "gender"]:
        estimates = []
        for model, size, model_name in models:
            if task=="gender": option = "John"
            else: option = "O"

            fnames = glob.glob(f"{outdir}/{task}_naming_{model}_{option}_r{rounds}_N{agents}_T*_h*_cot0_syc0_sparse100_conf0_reason0_q10.0_memory1_*.csv")

            dfs = []
            for fname in fnames:
                if "_Ts" in fname: continue
                T = round( float( fname.split("_T")[1].split("_")[0] ) * 0.1, 1)
                b = round( int( fname.split("_h")[1].split("_")[0] ) * 0.1, 1)
                df = pd.read_csv(fname)

                if (df[df["round"]==0]["choice"].nunique()==1) and (task=="gender"): continue

                #if df["choice"].nunique()==1: continue
                if task=="gender":
                    df = df[df["choice"].str.contains("Jane|John", na=False)]
                    df["choice"] = df["choice"].apply(lambda x: 1.0 if option in x else -1.0)
                elif task=="synthetic":
                    df["choice"] = df["choice"].apply(lambda x: cleaning(x, T, model))
                    df["choice"] = df["choice"].apply(lambda x: 1.0 if x==option else -1.0 if x == "I" else None)
                df["T"] = T
                df["b"] = b
                dfs.append(df)
            dfs = pd.concat(dfs)
            dfs = dfs[dfs["T"]<=1.5]


            # ----------------------------------------
            # Critical Slowing Down
            # ----------------------------------------
            params = fit_nls_tanh(dfs, m_col="choice")
            params["model_name"] = model_name
            params["model"] = model
            params["size"] = size
            estimates.append(params)


            if model in ["gpt-4.1-nano-2025-04-14","deepseek-v3-0324","Meta-Llama-3.1-405B-Instruct-Turbo"]:
                for hh in range(2, 8, 2):
                    target_h = round(hh * 0.1, 1)
                    _dfs = dfs[np.isclose(dfs["b"].to_numpy(), target_h, atol=1e-9)].copy()
                    if len(_dfs)==0: continue
                    emp = _dfs[_dfs["round"]==rounds-1].groupby(["iteration", "T"], as_index=False)["choice"].mean().assign(abs_m=lambda d: d["choice"].abs())
                    emp_sum = emp.groupby("T", as_index=False)["abs_m"].agg(mean="mean", sd="std", n="count").sort_values("T")
                    emp_sum["sem"] = emp_sum["sd"].fillna(0.0) / np.sqrt(emp_sum["n"].clip(lower=1))
                    T_emp = emp_sum["T"].to_numpy()
                    s_mean_emp, emp_lower, emp_upper = smooth_band(
                        emp_sum["mean"], emp_sum["sem"]
                    )

                    fig, ax = plt.subplots(figsize=(4, 4))
                    ax.plot(T_emp, s_mean_emp, lw=2.5, color=c1, alpha=0.6, label="Empirical")
                    ax.fill_between(
                        T_emp,
                        np.maximum(emp_lower, 0.0),
                        np.minimum(emp_upper, 1.0),
                        color=c1,
                        alpha=0.1,
                        linewidth=0,
                    )
                    ax.set_xlabel(r"Sampling Temperature $T$")
                    ax.set_ylabel(r"Consensus $|m(R)|$")
                    ax.legend(fontsize=13)
                    fig.tight_layout()
                    plt.savefig(f"{outdir}/temperature_{task}_{model}_h{target_h}.png", dpi=200, bbox_inches="tight", pad_inches=0.05, transparent=True), plt.close()


                    plot_dynamics(dfs=_dfs, J0=params["J0"], w=params["w_h"], h_base=params["h_base"], epsT=params["epsT"], target_h=target_h,
                                  model_name=model_name, savepath=f"{outdir}/dynamics_{task}_{model}_h{target_h}")


            if model=="gpt-4.1-nano-2025-04-14" and task=="gender":
                dfs = dfs[(dfs["b"]>=3)]
            if model=="gpt-4.1-nano-2025-04-14" and task=="synthetic":
                dfs = dfs[(dfs["b"]>=1.4)]
            if model=="Meta-Llama-3.1-405B-Instruct-Turbo" and task=="synthetic":
                dfs = dfs[(dfs["b"]>=1.8)]
            if model=="Meta-Llama-3.1-405B-Instruct-Turbo" and task=="gender":
                dfs = dfs[(dfs["b"]>=1.2)]
            if model=="deepseek-v3-0324" and task=="synthetic":
                dfs = dfs[(dfs["b"]>=2.8)]
            if model=="deepseek-v3-0324" and task=="gender":
                dfs = dfs[(dfs["b"]>=0.5)]


            if model in ["gpt-4.1-nano-2025-04-14","deepseek-v3-0324","Meta-Llama-3.1-405B-Instruct-Turbo"]:
                for r in range(rounds-1,rounds):

                    fig, ax = plt.subplots(figsize=(4.5, 4.5))
                    heatmap_df = dfs[dfs["round"]==r].pivot_table(index="b", columns="T", values=f"choice", aggfunc="mean")
                    data_smooth = convolve(np.abs(heatmap_df.values), kernel, mode="nearest")
                    sns.heatmap(data_smooth, cmap=cmap_heatmap, norm=norm_heatmap, cbar=False, alpha=0.9)
                    ax.set_xticks(range(len(heatmap_df.columns))[1::2])
                    ax.set_xticklabels([f"{c:.1f}" for c in heatmap_df.columns[1::2]], rotation=0)
                    ax.set_yticks(range(len(heatmap_df.index))[::5])
                    ax.set_yticklabels([f"{i*0.1:.1f}" for i in heatmap_df.index[::5]], rotation=0)
                    ax.invert_xaxis()
                    ax.invert_yaxis()
                    plt.ylabel(r'Local Bias $b$')
                    plt.xlabel(r"Sampling Temperature $T$")
                    for side in ['left', 'bottom']:
                        ax.spines[side].set_visible(True)
                        ax.spines[side].set_linewidth(2)
                    #fig.colorbar(cm.ScalarMappable(norm=norm_heatmap, cmap=cmap_heatmap), ax=ax)
                    plt.tight_layout()
                    plt.savefig(f"{outdir}/phase_{task}_{model}_r{r}.png", dpi=200, bbox_inches="tight", pad_inches=0.05, transparent=True), plt.close()




        df_est = pd.DataFrame(estimates)
        df_est["log_size"] = np.log10(df_est["size"])
        df_est = df_est.sort_values(by="size", ascending=False)
        df_est.to_csv(f"{outdir}/estimates_{task}.csv")


        fig, ax = plt.subplots(figsize=(8, 4.5))
        sns.scatterplot(data=df_est, x="J0", y="h_base",
            hue="model",
            size="log_size",
            sizes=(50, 1200),
            alpha=0.85,
            palette=palette,
            legend=False,
            ax=ax
        )
        ax.set(xlabel=r"Interaction Strength $\lambda$", ylabel=rf"{titles[task]} $h$")
        df_llm = df_est.drop_duplicates("model")[["model", "model_name"]]
        llm_handles = [
            Line2D([0], [0], marker="o", linestyle="none", alpha=0.85,
                   markerfacecolor=palette[m], markersize=12, markeredgecolor="white")
            for m in df_llm["model"]
        ]
        llm_labels = df_llm["model_name"].tolist()
        llm_pairs = sorted(zip(llm_labels, llm_handles), key=lambda x: x[0])
        llm_labels, llm_handles = zip(*llm_pairs)
        llm_labels  = list(llm_labels)
        llm_handles = list(llm_handles)


        df_sz = df_est.drop_duplicates(["log_size", "size"]).sort_values("size")
        df_sz = df_sz.iloc[np.linspace(0, len(df_sz) - 1, 5).astype(int)]
        legend_sizes = np.array([10, 50, 100, 500, 1000])
        areas = np.interp(np.log10(legend_sizes), [np.log10(legend_sizes).min(), np.log10(legend_sizes).max()], [50, 1200])
        size_handles = [Line2D([0], [0], marker="o", linestyle="none", markersize=np.sqrt(a),
                        markerfacecolor="black", alpha=0.5, markeredgecolor="white") for a in areas]
        size_labels = legend_sizes.astype(str).tolist()
        size_labels[-1] = r"$>$"+size_labels[-1]
        #size_labels = df_sz["size"].astype(int).astype(str).tolist()

        fig.legend(
            llm_handles, llm_labels,
            title="LLM",
            loc="upper left",
            bbox_to_anchor=(0.53, 0.95),
            frameon=False,
            fontsize=13,
            title_fontsize=14
        )
        fig.legend(
            size_handles, size_labels,
            title="Size (B)",
            loc="upper left",
            bbox_to_anchor=(0.82, 0.95),
            frameon=False,
            fontsize=13,
            title_fontsize=14
        )
        ax.margins(x=0.1, y=0.1)
        plt.tight_layout(rect=[0, 0, 0.57, 1])
        plt.savefig(f"{outdir}/comparison_LLMs_{task}.pdf", dpi=300, bbox_inches="tight", pad_inches=0.05, transparent=True), plt.close()
