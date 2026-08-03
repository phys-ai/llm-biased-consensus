import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from tqdm import tqdm

# -----------------------------
# Plot settings
# -----------------------------
plt.rcParams.update({'font.size': 16})
mpl.rcParams['axes.spines.top'] = False
mpl.rcParams['axes.spines.right'] = False
mpl.rcParams['axes.linewidth'] = 2
mpl.rcParams['xtick.direction'] = 'out'
mpl.rcParams['ytick.direction'] = 'out'

cmap = "RdYlBu_r"
norm = mpl.colors.Normalize(vmin=0, vmax=1.05)

# -----------------------------
# 1. Constants & parameters
# -----------------------------
N = 11
Q = 2

BETA_J_EFF_RANGE = np.linspace(0.0, 4.0, 20)
H_RANGE = np.linspace(0.0, 2.0, 30)

TRIALS = 20
STEPS = 1000
BURN_IN = 500

OUTDIR = "outputs"

# -----------------------------
# 2. Fokker-Planck terms
# -----------------------------
def D1_potts(m, beta_j_eff, h, q):
    """Drift term for mean-field Potts (order parameter dynamics)."""
    A = beta_j_eff * m + h
    expA = np.exp(A)
    m_eq = (expA - 1.0) / (expA + q - 1.0)
    return m_eq - m

def D2_approx(m, N):
    """Approx diffusion term (finite-size noise)."""
    return (1.0 / N) * (1.0 - m**2)

# -----------------------------
# 3. FP stationary solver
# -----------------------------
def fp_stationary_solver_potts(beta_j_eff, h, N, q):
    m_values = np.linspace(0.001, 0.999, 500)

    # cumulative integral of (D1/D2) dm using midpoint rule
    potentials = np.zeros_like(m_values)
    current = 0.0
    for k in range(1, len(m_values)):
        mL, mR = m_values[k - 1], m_values[k]
        mid = 0.5 * (mL + mR)
        dm = mR - mL

        d1 = D1_potts(mid, beta_j_eff, h, q)
        d2 = D2_approx(mid, N)
        val = (d1 / d2) if d2 > 1e-8 else 0.0

        current += val * dm
        potentials[k] = current

    D2_m = D2_approx(m_values, N)
    log_prob = 2.0 * potentials - np.log(D2_m + 1e-10)

    # stabilize exponentiation
    log_prob -= np.max(log_prob)
    prob = np.exp(log_prob)
    prob /= np.sum(prob)

    ##return float(np.sum(m_values * prob))
    return float(np.sum(np.abs(m_values) * prob))


# -----------------------------
# 4. Theory grid
# -----------------------------
def compute_fp_grid(N, Q, bje_range, h_range):
    fp = np.zeros((len(h_range), len(bje_range)))
    print(f"Theory: Calculating FP for N={N}, Q={Q}...")
    for i, h in enumerate(h_range):
        for j, bje in enumerate(bje_range):
            fp[i, j] = fp_stationary_solver_potts(bje, h, N, q=Q)
    return fp

# -----------------------------
# 5. Simulation grid
# -----------------------------
def run_simulation(N, Q, beta_j_eff_range, h_range, trials, steps, burn_in, seed=None):
    if seed is not None:
        np.random.seed(seed)

    sim_results = np.zeros((len(h_range), len(beta_j_eff_range)))

    for i, h in enumerate(tqdm(h_range, desc="Simulation (over h)")):
        for j, bje in enumerate(beta_j_eff_range):
            trial_means = 0.0

            for _ in range(trials):
                agents = np.random.randint(0, Q, N)
                m_sum = 0.0
                m_count = 0

                for t in range(steps):
                    rho = np.count_nonzero(agents == 0) / N
                    m_current = (Q * rho - 1.0) / (Q - 1.0)

                    if t >= burn_in:
                        m_sum += m_current
                        m_count += 1

                    A = bje * m_current + h
                    expA = np.exp(A)
                    prob_0 = expA / (expA + Q - 1.0)

                    rand_vals = np.random.rand(N)
                    chooses_0 = rand_vals < prob_0
                    agents[chooses_0] = 0

                    others_mask = ~chooses_0
                    num_others = int(np.sum(others_mask))
                    if num_others > 0:
                        if Q == 2:
                            agents[others_mask] = 1
                        else:
                            agents[others_mask] = np.random.randint(1, Q, size=num_others)

                ##trial_means += (m_sum / m_count) if m_count > 0 else 0.0
                m_trial = (m_sum / m_count) if m_count > 0 else 0.0
                trial_means += abs(m_trial)

            sim_results[i, j] = trial_means / trials

    return sim_results

# -----------------------------
# 6. Plot utilities
# -----------------------------
def critical_bje(Q):
    if Q == 2:
        return 2.0
    return 2.0 * np.log(Q - 1.0) / (Q - 2.0)

def plot_grid_contour(x, y, z, xlabel, ylabel, outpath, add_crit_line=False):
    X, Y = np.meshgrid(x, y)
    plt.figure(figsize=(3.7, 3.7))
    plt.contourf(X, Y, z, levels=20, cmap=cmap, norm=norm)

    if add_crit_line:
        cb = critical_bje(Q)
        plt.axvline(x=cb, color='gray', linestyle='--', linewidth=1.5,
                    label=(r'Critical Point ($\beta J=2$)' if Q == 2 else 'Critical Point'))
        plt.legend(loc='upper right', frameon=False)

    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(outpath, dpi=200, bbox_inches="tight", pad_inches=0.05, transparent=True)
    plt.close()

def plot_grid_imshow(x, y, z, xlabel, ylabel, outpath, add_crit_line=False):
    plt.figure(figsize=(3.7, 3.7))
    extent = [x.min(), x.max(), y.min(), y.max()]
    plt.imshow(z, extent=extent, origin='lower', aspect='auto', cmap=cmap, norm=norm)

    if add_crit_line:
        cb = critical_bje(Q)
        plt.axvline(x=cb, color='gray', linestyle='--', linewidth=1.5,
                    label=(r'Critical Point ($\beta J=2$)' if Q == 2 else 'Critical Point'))
        plt.legend(loc='upper right', frameon=False)

    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(outpath, dpi=200, bbox_inches="tight", pad_inches=0.05, transparent=True)
    plt.close()

def main():
    global N, Q
    parser = argparse.ArgumentParser(description="Generate the finite-N theory and agent simulation phase diagrams.")
    parser.add_argument("--agents", type=int, default=N)
    parser.add_argument("--states", type=int, default=Q)
    parser.add_argument("--trials", type=int, default=TRIALS)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--burn-in", type=int, default=BURN_IN)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", default=OUTDIR)
    args = parser.parse_args()

    N, Q = args.agents, args.states
    os.makedirs(args.output_dir, exist_ok=True)

    fp_results = compute_fp_grid(N, Q, BETA_J_EFF_RANGE, H_RANGE)
    theory_path = os.path.join(args.output_dir, f"theory_phase_N{N}_Q{Q}.pdf")
    simulation_path = os.path.join(args.output_dir, f"simulation_phase_N{N}_Q{Q}.pdf")
    plot_grid_contour(
        BETA_J_EFF_RANGE, H_RANGE, fp_results,
        xlabel=r'Interaction $\beta$', ylabel=r'Local Bias $h$', outpath=theory_path,
    )

    sim_data = run_simulation(
        N, Q, BETA_J_EFF_RANGE, H_RANGE, args.trials, args.steps, args.burn_in, seed=args.seed
    )
    plot_grid_imshow(
        BETA_J_EFF_RANGE, H_RANGE, sim_data,
        xlabel=r'Interaction $\beta$', ylabel=r'Local Bias $h$', outpath=simulation_path,
    )
    print(f"Saved: {theory_path}")
    print(f"Saved: {simulation_path}")


if __name__ == "__main__":
    main()
