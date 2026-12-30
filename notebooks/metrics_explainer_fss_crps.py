# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo>=0.26.0",
#     "matplotlib>=3.9",
#     "numpy>=2.0",
# ]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", app_title="FSS, CRPS & Fair CRPS Explainer")


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np

    return mo, np, plt


@app.cell
def _(mo):
    mo.md(
        r"""
        # Fractions Skill Score (FSS), CRPS & Fair CRPS

        An interactive explainer tailored to **high-resolution tree crown segmentation from 10 m Sentinel-2 imagery** (Morocco MOSS at `1.5 m` GSD).

        Pixel-wise **F1** drops sharply when a predicted tree is shifted by even 2–3 pixels (`3–4.5 m`, less than half of one S2 pixel).
        **FSS** solves this for *spatial placement* of deterministic masks; **CRPS / Fair CRPS** solves it for *stochastic ensembles* (like discrete flow matching draws).
        """
    )
    return


@app.cell
def _(np):
    def box_mean(arr: np.ndarray, radius: int) -> np.ndarray:
        """Compute local mean inside a (2*radius + 1) x (2*radius + 1) window using integral image."""
        if radius <= 0:
            return arr.astype(np.float64, copy=True)
        padded = np.pad(arr.astype(np.float64), radius, mode="edge")
        h, w = arr.shape
        k = 2 * radius + 1
        sat = np.pad(padded, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
        total = sat[k : k + h, k : k + w] - sat[:h, k : k + w] - sat[k : k + h, :w] + sat[:h, :w]
        return total / float(k * k)

    def binary_f1(gt: np.ndarray, pred: np.ndarray) -> float:
        tp = float(np.sum((gt == 1) & (pred == 1)))
        fp = float(np.sum((gt == 0) & (pred == 1)))
        fn = float(np.sum((gt == 1) & (pred == 0)))
        denom = 2.0 * tp + fp + fn
        return (2.0 * tp / denom) if denom > 0 else 0.0

    def compute_fss(gt: np.ndarray, pred: np.ndarray, radius: int) -> float:
        """Roberts & Lean (2008) Fractions Skill Score at neighborhood half-width `radius`."""
        o_frac = box_mean(gt, radius)
        m_frac = box_mean(pred, radius)
        fbs = float(np.mean((o_frac - m_frac) ** 2))
        fbs_ref = float(np.mean(o_frac**2 + m_frac**2))
        if fbs_ref == 0.0:
            return 1.0
        return 1.0 - fbs / fbs_ref

    def make_synthetic_trees(size: int = 80, n_trees: int = 28, seed: int = 7) -> np.ndarray:
        """Generate a synthetic binary canopy mask at 1.5 m/px (~120 m x 120 m tile)."""
        rng = np.random.default_rng(seed)
        yy, xx = np.ogrid[:size, :size]
        mask = np.zeros((size, size), dtype=np.int32)
        for _ in range(n_trees):
            cy = rng.integers(8, size - 8)
            cx = rng.integers(8, size - 8)
            rad = rng.uniform(1.6, 3.2)
            mask[(yy - cy) ** 2 + (xx - cx) ** 2 <= rad**2] = 1
        return mask

    def make_pred_mask(
        gt: np.ndarray, shift_px: int, bias_pct: int, seed: int = 19
    ) -> np.ndarray:
        """Shift GT diagonally by `shift_px` and optionally add/remove random tree blobs."""
        pred = np.roll(gt, shift=(shift_px, shift_px), axis=(0, 1)).copy()
        size = gt.shape[0]
        rng = np.random.default_rng(seed)
        yy, xx = np.ogrid[:size, :size]
        n_change = abs(bias_pct) // 4
        if bias_pct > 0:
            for _ in range(n_change):
                cy = rng.integers(6, size - 6)
                cx = rng.integers(6, size - 6)
                rad = rng.uniform(1.8, 3.0)
                pred[(yy - cy) ** 2 + (xx - cx) ** 2 <= rad**2] = 1
        elif bias_pct < 0:
            ys, xs = np.where(pred == 1)
            if len(ys) > 0:
                for _ in range(n_change):
                    idx = rng.integers(0, len(ys))
                    cy, cx = ys[idx], xs[idx]
                    pred[(yy - cy) ** 2 + (xx - cx) ** 2 <= 4.0**2] = 0
        return pred

    def crps_empirical(draws: np.ndarray, y: float) -> float:
        """Biased empirical CRPS (1 / K^2 spread term)."""
        term1 = float(np.mean(np.abs(draws - y)))
        diffs = np.abs(draws[:, None] - draws[None, :])
        term2 = 0.5 * float(np.mean(diffs))
        return term1 - term2

    def crps_fair(draws: np.ndarray, y: float) -> float:
        """Unbiased fair CRPS (1 / (K * (K - 1)) spread term)."""
        k = len(draws)
        term1 = float(np.mean(np.abs(draws - y)))
        if k < 2:
            return term1
        diffs = np.abs(draws[:, None] - draws[None, :])
        term2 = 0.5 * float(np.sum(diffs) / (k * (k - 1)))
        return term1 - term2

    def crps_components_fair(draws: np.ndarray, y: float) -> tuple[float, float, float]:
        k = len(draws)
        acc = float(np.mean(np.abs(draws - y)))
        if k < 2:
            return acc, 0.0, acc
        diffs = np.abs(draws[:, None] - draws[None, :])
        spread = 0.5 * float(np.sum(diffs) / (k * (k - 1)))
        return acc, spread, acc - spread

    return (
        binary_f1,
        box_mean,
        compute_fss,
        crps_components_fair,
        crps_empirical,
        crps_fair,
        make_pred_mask,
        make_synthetic_trees,
    )


@app.cell
def _(mo):
    mo.md(
        r"""
        ---
        ## 1. Fractions Skill Score (FSS)

        Instead of comparing binary pixels $O_{i,j}$ and $M_{i,j}$ directly, **FSS** averages both masks over a square neighborhood of size $n \times n$ (radius $r$, so $n = 2r+1$) to get local canopy fractions $O_{(n)}$ and $M_{(n)}$, then computes:

        $$\text{FBS}(n) = \frac{1}{N}\sum \big(O_{(n)} - M_{(n)}\big)^2, \qquad \text{FBS}_{\text{ref}}(n) = \frac{1}{N}\sum \big(O_{(n)}^2 + M_{(n)}^2\big), \qquad \text{FSS}(n) = 1 - \frac{\text{FBS}(n)}{\text{FBS}_{\text{ref}}(n)}$$

        - **Range:** `0` (no overlap / worst) to `1` (identical fractions).
        - **Useful skill threshold:** $\text{FSS}_{\text{uniform}} = 0.5 + \frac{f_0}{2}$, where $f_0$ is the tile's true canopy fraction (random uniform placement).
        - **Try this:** set *Shift = 4 px (6 m)* and increase *Radius* — watch **FSS climb toward 1** while **Pixel F1 stays near 0**. Then add *Canopy bias* to see that FSS still penalizes wrong total tree area!
        """
    )
    return


@app.cell
def _(mo):
    fss_shift = mo.ui.slider(0, 12, value=4, step=1, label="Prediction shift (px @ 1.5 m)")
    fss_radius = mo.ui.slider(0, 15, value=5, step=1, label="Neighborhood radius r (px)")
    fss_bias = mo.ui.slider(-60, 60, value=0, step=4, label="Extra / missing trees (bias)")
    mo.hstack([fss_shift, fss_radius, fss_bias], justify="start", gap=2)
    return fss_bias, fss_radius, fss_shift


@app.cell
def _(
    binary_f1,
    box_mean,
    compute_fss,
    fss_bias,
    fss_radius,
    fss_shift,
    make_pred_mask,
    make_synthetic_trees,
    mo,
):
    gt_mask = make_synthetic_trees()
    pred_mask = make_pred_mask(gt_mask, shift_px=fss_shift.value, bias_pct=fss_bias.value)
    r = fss_radius.value
    n_win = 2 * r + 1
    win_m = n_win * 1.5

    o_frac = box_mean(gt_mask, r)
    m_frac = box_mean(pred_mask, r)
    f1_val = binary_f1(gt_mask, pred_mask)
    fss_val = compute_fss(gt_mask, pred_mask, r)
    f0 = float(gt_mask.mean())
    fss_uniform = 0.5 + 0.5 * f0
    gt_pct = 100.0 * f0
    pred_pct = 100.0 * float(pred_mask.mean())

    stats_row = mo.hstack(
        [
            mo.stat(
                label="Pixel F1",
                value=f"{f1_val:.3f}",
                caption=f"Shift = {fss_shift.value * 1.5:.1f} m",
            ),
            mo.stat(
                label=f"FSS (n={n_win}px / {win_m:.1f} m)",
                value=f"{fss_val:.3f}",
                caption=f"Uniform ref = {fss_uniform:.3f}",
            ),
            mo.stat(label="GT Canopy", value=f"{gt_pct:.1f}%", caption="Synthetic tile"),
            mo.stat(
                label="Pred Canopy",
                value=f"{pred_pct:.1f}%",
                caption=f"Bias = {pred_pct - gt_pct:+.1f}%",
            ),
        ],
        justify="start",
        gap=2,
    )
    stats_row
    return f0, f1_val, fss_uniform, fss_val, gt_mask, m_frac, o_frac, pred_mask


@app.cell
def _(
    compute_fss,
    f1_val,
    fss_radius,
    fss_uniform,
    fss_val,
    gt_mask,
    m_frac,
    np,
    o_frac,
    plt,
    pred_mask,
):
    fig_fss = plt.figure(figsize=(15.5, 4.2), constrained_layout=True)
    gs = fig_fss.add_gridspec(1, 5, width_ratios=[1, 1, 1, 1, 1.55])

    ax0 = fig_fss.add_subplot(gs[0, 0])
    ax0.imshow(gt_mask, cmap="Greens", vmin=0, vmax=1, interpolation="nearest")
    ax0.set_title("GT Mask (O)")
    ax0.set_xticks([])
    ax0.set_yticks([])

    ax1 = fig_fss.add_subplot(gs[0, 1])
    ax1.imshow(pred_mask, cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
    ax1.set_title(f"Pred Mask (M)\nPixel F1 = {f1_val:.3f}")
    ax1.set_xticks([])
    ax1.set_yticks([])

    vmax = max(float(o_frac.max()), float(m_frac.max()), 0.2)
    ax2 = fig_fss.add_subplot(gs[0, 2])
    ax2.imshow(o_frac, cmap="viridis", vmin=0, vmax=vmax, interpolation="nearest")
    ax2.set_title(f"O(n)  r={fss_radius.value} px")
    ax2.set_xticks([])
    ax2.set_yticks([])

    ax3 = fig_fss.add_subplot(gs[0, 3])
    ax3.imshow(m_frac, cmap="viridis", vmin=0, vmax=vmax, interpolation="nearest")
    ax3.set_title(f"M(n)  r={fss_radius.value} px")
    ax3.set_xticks([])
    ax3.set_yticks([])

    radii = np.arange(0, 16)
    win_meters = (2 * radii + 1) * 1.5
    fss_curve = [compute_fss(gt_mask, pred_mask, int(rad)) for rad in radii]

    ax4 = fig_fss.add_subplot(gs[0, 4])
    ax4.plot(win_meters, fss_curve, marker="o", ms=4, color="#2563eb", lw=2, label="FSS(scale)")
    ax4.axhline(f1_val, color="#dc2626", ls="--", lw=1.5, label=f"Pixel F1 = {f1_val:.2f}")
    ax4.axhline(
        fss_uniform,
        color="#6b7280",
        ls=":",
        lw=1.5,
        label=f"Uniform ref = {fss_uniform:.2f}",
    )
    sel_m = (2 * fss_radius.value + 1) * 1.5
    ax4.scatter([sel_m], [fss_val], s=90, color="#f59e0b", zorder=5, edgecolor="black")
    ax4.set_xlabel("Neighborhood width (m, @ 1.5 m/px)")
    ax4.set_ylabel("Score (higher = better)")
    ax4.set_title("FSS vs. Spatial Scale")
    ax4.set_ylim(-0.02, 1.05)
    ax4.grid(alpha=0.3)
    ax4.legend(fontsize=8, loc="lower right")

    fig_fss
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        ---
        ## 2. CRPS & Fair CRPS

        For a scalar target $y$ (e.g. a tile's **canopy cover %** or **tree count**) and a predictive CDF $F(x)$:

        $$\text{CRPS}(F, y) = \int_{-\infty}^{\infty} \Big(F(x) - \mathbf{1}[x \ge y]\Big)^2\,dx$$

        Given $K$ stochastic draws $\{x_1, \dots, x_K\}$ from a generative model (like `MOSS-Flow`), there are two estimators:

        $$\text{CRPS}_{\text{emp}} = \underbrace{\frac{1}{K}\sum_{i=1}^{K} |x_i - y|}_{\text{accuracy}} - \underbrace{\frac{1}{2K^2}\sum_{i,j} |x_i - x_j|}_{\text{biased spread}}, \qquad \text{CRPS}_{\text{fair}} = \underbrace{\frac{1}{K}\sum_{i=1}^{K} |x_i - y|}_{\text{accuracy}} - \underbrace{\frac{1}{2K(K-1)}\sum_{i \neq j} |x_i - x_j|}_{\text{unbiased spread}}$$

        - **Lower is better**, in the **same units as $y$** (e.g. `% canopy cover`).
        - When $K = 1$, CRPS collapses to **MAE** $|x_1 - y|$.
        - **Why "fair"?** The $1/K^2$ term shrinks for small $K$ (because diagonal $i=j$ terms are `0`), unfairly penalizing small ensembles like $K=4$. Replacing $K^2$ with $K(K-1)$ makes the expectation **independent of $K$**.
        """
    )
    return


@app.cell
def _(mo):
    crps_k = mo.ui.slider(2, 24, value=4, step=1, label="Number of draws K")
    crps_bias = mo.ui.slider(-15.0, 15.0, value=0.0, step=0.5, label="Draw mean bias (%)")
    crps_sigma = mo.ui.slider(0.2, 20.0, value=5.0, step=0.2, label="Draw spread σ (%)")
    crps_seed = mo.ui.slider(0, 50, value=3, step=1, label="Random seed")
    mo.hstack([crps_k, crps_bias, crps_sigma, crps_seed], justify="start", gap=2)
    return crps_bias, crps_k, crps_seed, crps_sigma


@app.cell
def _(
    crps_bias,
    crps_components_fair,
    crps_empirical,
    crps_fair,
    crps_k,
    crps_seed,
    crps_sigma,
    mo,
    np,
    plt,
):
    true_y = 20.0
    rng = np.random.default_rng(crps_seed.value)
    draws = rng.normal(loc=true_y + crps_bias.value, scale=crps_sigma.value, size=crps_k.value)
    draws_sorted = np.sort(draws)

    c_emp = crps_empirical(draws, true_y)
    acc_term, spread_fair, c_fair = crps_components_fair(draws, true_y)
    mae_mean = float(abs(np.mean(draws) - true_y))
    spread_emp = acc_term - c_emp

    fig_crps, (ax_cdf, ax_dec) = plt.subplots(1, 2, figsize=(13.5, 4.2), constrained_layout=True)

    xs = np.linspace(
        min(true_y, float(draws_sorted.min())) - 6.0,
        max(true_y, float(draws_sorted.max())) + 6.0,
        600,
    )
    ecdf = np.searchsorted(draws_sorted, xs, side="right") / float(len(draws_sorted))
    step_y = (xs >= true_y).astype(np.float64)

    ax_cdf.step(xs, ecdf, where="post", color="#2563eb", lw=2.2, label=f"Empirical CDF (K={crps_k.value})")
    ax_cdf.step(xs, step_y, where="post", color="#dc2626", lw=2.0, ls="--", label=f"Truth y = {true_y:.1f}%")
    ax_cdf.fill_between(xs, ecdf, step_y, color="#93c5fd", alpha=0.45, label="Error region (CRPS = ∫Δ² dx)")
    ax_cdf.scatter(draws, np.zeros_like(draws) - 0.03, color="#2563eb", marker="|", s=140, zorder=5)
    ax_cdf.set_ylim(-0.08, 1.08)
    ax_cdf.set_xlabel("Tile canopy cover (%)")
    ax_cdf.set_ylabel("Cumulative probability")
    ax_cdf.set_title("Geometric View: Area Between CDFs")
    ax_cdf.grid(alpha=0.3)
    ax_cdf.legend(fontsize=8, loc="upper left")

    labels = ["Accuracy\nmean|x−y|", "Spread\n(emp / fair)", "CRPS\n(empirical)", "Fair CRPS", "MAE of\nmean(x)"]
    vals = [acc_term, spread_fair, c_emp, c_fair, mae_mean]
    colors = ["#64748b", "#10b981", "#f59e0b", "#2563eb", "#7c3aed"]
    bars = ax_dec.bar(labels, vals, color=colors, width=0.58)
    ax_dec.bar(["Spread\n(emp / fair)"], [spread_emp], color="#fbbf24", alpha=0.55, width=0.30, label="Empirical spread")
    for bar, v in zip(bars, vals, strict=True):
        ax_dec.text(bar.get_x() + bar.get_width() / 2, v + 0.12, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    ax_dec.set_ylabel("Canopy cover (%) — lower is better")
    ax_dec.set_title(f"Decomposition (gap emp − fair = {c_emp - c_fair:+.2f}%)")
    ax_dec.grid(axis="y", alpha=0.3)
    ax_dec.legend(fontsize=8, loc="upper right")

    crps_stats = mo.hstack(
        [
            mo.stat(label="CRPS (empirical)", value=f"{c_emp:.2f}%", caption="1 / K² spread term"),
            mo.stat(label="Fair CRPS", value=f"{c_fair:.2f}%", caption="1 / (K(K−1)) unbiased"),
            mo.stat(label="Emp − Fair gap", value=f"{c_emp - c_fair:+.2f}%", caption="Shrinks as K grows"),
            mo.stat(label="MAE of mean(x)", value=f"{mae_mean:.2f}%", caption="Ignores spread"),
        ],
        justify="start",
        gap=2,
    )
    mo.vstack([crps_stats, fig_crps])
    return (true_y,)


@app.cell
def _(crps_empirical, crps_fair, np, plt):
    # Monte Carlo demonstration: true observation y ~ N(20, 5^2), model draws x_i ~ N(20, sigma_pred^2)
    mc_rng = np.random.default_rng(42)
    n_trials = 1500
    sigma_true = 5.0
    ks = np.array([2, 3, 4, 6, 8, 12, 16, 24])

    # Asymptotic closed-form CRPS for well-calibrated Gaussian: sigma / sqrt(pi)
    crps_exact = sigma_true / np.sqrt(np.pi)

    mean_emp = []
    mean_fair = []
    for k in ks:
        ys = mc_rng.normal(20.0, sigma_true, size=n_trials)
        xs_ens = mc_rng.normal(20.0, sigma_true, size=(n_trials, k))
        mean_emp.append(np.mean([crps_empirical(xs_ens[i], float(ys[i])) for i in range(n_trials)]))
        mean_fair.append(np.mean([crps_fair(xs_ens[i], float(ys[i])) for i in range(n_trials)]))

    # Spread U-curve at K=6: sweeping sigma_pred / sigma_true
    ratios = np.linspace(0.05, 2.5, 25)
    k_u = 6
    ys_u = mc_rng.normal(20.0, sigma_true, size=n_trials)
    z_u = mc_rng.normal(0.0, 1.0, size=(n_trials, k_u))
    u_fair = []
    u_emp = []
    for ratio in ratios:
        ens = 20.0 + (ratio * sigma_true) * z_u
        u_fair.append(np.mean([crps_fair(ens[i], float(ys_u[i])) for i in range(n_trials)]))
        u_emp.append(np.mean([crps_empirical(ens[i], float(ys_u[i])) for i in range(n_trials)]))

    fig_mc, (ax_k, ax_u) = plt.subplots(1, 2, figsize=(13.5, 4.0), constrained_layout=True)

    ax_k.plot(ks, mean_emp, marker="o", color="#f59e0b", lw=2, label="Empirical CRPS (1 / K²)")
    ax_k.plot(ks, mean_fair, marker="s", color="#2563eb", lw=2, label="Fair CRPS (1 / (K(K−1)))")
    ax_k.axhline(crps_exact, color="#dc2626", ls="--", lw=1.5, label=f"True CRPS = σ/√π = {crps_exact:.2f}%")
    ax_k.set_xlabel("Ensemble size K (number of draws)")
    ax_k.set_ylabel("Expected CRPS (%)")
    ax_k.set_title("Why Fair CRPS Matters (Calibrated Gaussian, 1500 trials)")
    ax_k.grid(alpha=0.3)
    ax_k.legend(fontsize=8)

    ax_u.plot(ratios, u_emp, color="#f59e0b", lw=2, ls="--", label=f"Empirical CRPS (K={k_u})")
    ax_u.plot(ratios, u_fair, color="#2563eb", lw=2.2, label=f"Fair CRPS (K={k_u})")
    ax_u.axvline(1.0, color="#10b981", ls=":", lw=2, label="True spread (σ_pred = σ_true)")
    ax_u.set_xlabel("Spread ratio  σ_pred / σ_true")
    ax_u.set_ylabel("Expected CRPS (%)")
    ax_u.set_title("Proper Scoring Rule: Minimum Is at σ_pred = σ_true")
    ax_u.grid(alpha=0.3)
    ax_u.legend(fontsize=8)

    fig_mc
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        ---
        ## 3. Cheat-Sheet for Morocco MOSS

        | Metric | Input | Direction | What it captures | Blind spot |
        | --- | --- | :---: | --- | --- |
        | **Pixel F1** | Single binary mask | ↑ | Exact pixel overlap | Punishes 2–3 px shifts (< half an S2 pixel) |
        | **FSS($n$)** | Single binary mask | ↑ | Local canopy area in $n \times n$ neighborhood | Single draw only (ignores flow diversity) |
        | **Empirical CRPS** | $K$ scalar draws | ↓ | Accuracy + spread | Biased upward for small $K$ (e.g. $K=4$) |
        | **Fair CRPS** | $K$ scalar draws | ↓ | Unbiased accuracy + calibrated spread | Needs $K \ge 2$ draws; scalar summary |
        | **Multi-scale Pooled Fair CRPS** | $K$ masks pooled to 10/25/50 m | ↓ | **Area + approximate placement + calibration** | Doesn't distinguish 1 big blob vs. 10 small trees (pair with **tree count Fair CRPS**!) |

        **Recommended combo:** **Fair CRPS on multi-scale canopy fraction (`10/25/50 m`)** + **Fair CRPS on tree count** + **FSS curve (`5–20 m`)** + **Spread–Skill ratio**.
        """
    )
    return


if __name__ == "__main__":
    app.run()
