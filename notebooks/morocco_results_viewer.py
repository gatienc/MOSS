# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "anywidget>=0.9",
#     "marimo>=0.26.0",
#     "matplotlib>=3.9",
#     "numpy>=2.0",
#     "pandas>=2.2",
#     "pyyaml>=6.0",
#     "torch>=2.12.0",
# ]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", app_title="Morocco MOSS Results Viewer")


@app.cell
def _():
    import sys
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    import marimo as mo
    import matplotlib.pyplot as plt

    from scripts._morocco_viz import (
        DEFAULT_DATA_DIR,
        DEFAULT_RUN_ID,
        DEFAULT_RUNS_DIR,
        build_live_viewer_payload,
        discover_runs,
        evaluate_run_cached,
        plot_canopy_scatter,
        plot_multi_draw_diversity,
        plot_tile_qualitative,
        plot_training_curves,
        sample_tile_live,
        stitch_and_plot_block,
    )
    from scripts.s2_live_viewer_widget import S2LiveViewerWidget

    is_script_mode = mo.app_meta().mode == "script"
    return (
        DEFAULT_DATA_DIR,
        DEFAULT_RUN_ID,
        DEFAULT_RUNS_DIR,
        S2LiveViewerWidget,
        build_live_viewer_payload,
        discover_runs,
        evaluate_run_cached,
        is_script_mode,
        mo,
        plot_canopy_scatter,
        plot_multi_draw_diversity,
        plot_tile_qualitative,
        plot_training_curves,
        plt,
        sample_tile_live,
        stitch_and_plot_block,
    )


@app.cell
def _(DEFAULT_RUN_ID, DEFAULT_RUNS_DIR, discover_runs, mo):
    runs = discover_runs(DEFAULT_RUNS_DIR)
    mo.stop(
        not runs,
        mo.callout(f"No trained Morocco runs found in `{DEFAULT_RUNS_DIR}`.", kind="warn"),
    )

    run_options = {run.label: run.run_id for run in runs}
    default_run = next((run for run in runs if run.run_id == DEFAULT_RUN_ID), runs[0])
    default_label = default_run.label
    run_selector = mo.ui.dropdown(
        options=run_options,
        value=default_label,
        label="Trained run",
        full_width=True,
    )
    sampler_selector = mo.ui.dropdown(
        options={"Euler": "euler", "Corrector": "corrector"},
        value="Euler",
        label="Flow sampler",
    )
    steps_slider = mo.ui.slider(1, 30, value=20, step=1, label="Sampling steps")
    corrector_slider = mo.ui.slider(0.0, 15.0, value=10.0, step=0.5, label="Corrector strength")
    draws_slider = mo.ui.slider(1, 8, value=4, step=1, label="Cached eval draws (K)")

    mo.vstack(
        [
            mo.md("# Morocco Tree-Crown MOSS Results Viewer"),
            mo.md(
                "Qualitative inspector for `MOSS-Joint` / `MOSS-Flow` / `MOSS-Lite` predictions "
                "on held-out `2017–2024` Morocco blocks. Watch the calibrated Sentinel-2 time-series "
                "animation directly in the browser, hover across panels for a synchronized crosshair, "
                "and click **Generate new prediction** to draw a fresh stochastic flow sample."
            ),
            mo.hstack(
                [run_selector, sampler_selector, steps_slider, corrector_slider, draws_slider],
                widths=[2.6, 0.9, 1.0, 1.1, 1.0],
                align="end",
            ),
        ]
    )
    return (
        corrector_slider,
        draws_slider,
        run_selector,
        runs,
        sampler_selector,
        steps_slider,
    )


@app.cell
def _(mo, run_selector, runs):
    selected_run = next(r for r in runs if r.run_id == run_selector.value)
    ckpt_options = {ckpt.name: str(ckpt) for ckpt in selected_run.all_ckpts}
    ckpt_selector = mo.ui.dropdown(
        options=ckpt_options,
        value=selected_run.best_ckpt_path.name,
        label="Checkpoint",
    )
    info_line = mo.md(
        f"**Model:** `{selected_run.model_type}` · "
        f"**classes:** `{selected_run.num_classes}` · "
        f"**joint_lite:** `{selected_run.has_joint_lite}` · "
        f"**share_last_refine:** `{selected_run.share_last_refine}` · "
        f"**fold:** `{selected_run.fold}` · "
        f"**target_gsd:** `{selected_run.target_gsd} m`"
    )
    mo.hstack([ckpt_selector, info_line], align="center", justify="start", gap=1.5)
    return ckpt_selector, selected_run


@app.cell
def _(
    DEFAULT_DATA_DIR,
    ckpt_selector,
    corrector_slider,
    draws_slider,
    evaluate_run_cached,
    is_script_mode,
    mo,
    sampler_selector,
    selected_run,
    steps_slider,
):
    max_tiles = 2 if is_script_mode else 0
    eval_draws = 2 if is_script_mode else int(draws_slider.value)
    eval_steps = 3 if is_script_mode else int(steps_slider.value)

    bundle = evaluate_run_cached(
        str(selected_run.model_config_path),
        str(ckpt_selector.value),
        str(DEFAULT_DATA_DIR),
        selected_run.fold,
        selected_run.target_gsd,
        selected_run.norm_stats,
        str(sampler_selector.value),
        eval_steps,
        float(corrector_slider.value),
        eval_draws,
        max_tiles,
    )
    sm = bundle.summary
    mo.hstack(
        [
            mo.stat(
                label="Flow Pixel F1 (Draw 1)",
                value=f"{sm['flow_f1']:.4f}",
                caption=f"P={sm['flow_prec']:.3f} · R={sm['flow_rec']:.3f}",
            ),
            mo.stat(
                label="Global Canopy Cover",
                value=f"{sm['flow_global_pct']:.2f}%",
                caption=f"GT = {sm['gt_global_pct']:.2f}%",
            ),
            mo.stat(
                label="Per-Tile Canopy R² / r",
                value=f"{sm['tile_r2']:.3f} / {sm['tile_r']:.3f}",
                caption=f"MAE={sm['tile_mae']:.2f}% · bias={sm['tile_bias']:+.2f}%",
            ),
            mo.stat(
                label="Per-Block Canopy R² / r",
                value=f"{sm['block_r2']:.3f} / {sm['block_r']:.3f}",
                caption=f"MAE={sm['block_mae']:.2f}% ({len(bundle.block_df)} blocks)",
            ),
        ],
        justify="space-between",
        gap=1.0,
    )
    return (bundle,)


@app.cell
def _(bundle, mo):
    display_cols = [
        "tile_idx",
        "bound_id",
        "valid_ha",
        "gt_canopy_pct",
        "flow_canopy_pct",
        "canopy_err_pct",
        "lite_canopy_pct",
        "flow_f1",
        "flow_prec",
        "flow_rec",
    ]
    tile_table = mo.ui.table(
        bundle.tile_df[display_cols],
        selection="single",
        page_size=12,
        label="Per-tile metrics (click any row to jump to that tile)",
    )
    return (tile_table,)


@app.cell
def _(bundle, mo):
    tile_options = {
        (
            f"#{int(row['tile_idx']):02d} · {row['bound_id']} "
            f"(GT {row['gt_canopy_pct']:.1f}% vs Flow {row['flow_canopy_pct']:.1f}% | "
            f"F1={row['flow_f1']:.3f})"
        ): int(row["tile_idx"])
        for _, row in bundle.tile_df.iterrows()
    }
    first_tile_label = next(iter(tile_options))
    tile_selector = mo.ui.dropdown(
        options=tile_options,
        value=first_tile_label,
        label="Tile to inspect",
        full_width=True,
    )
    resample_button = mo.ui.button(
        value=0,
        on_click=lambda count: count + 1,
        label="Generate new prediction (new noise)",
        kind="success",
    )
    block_options = {
        (
            f"{row['bound_id']} ({int(row['n_tiles'])} tiles · {row['valid_ha']:.1f} ha · "
            f"GT {row['gt_canopy_pct']:.1f}% vs Flow {row['flow_canopy_pct']:.1f}%)"
        ): str(row["bound_id"])
        for _, row in bundle.block_df.iterrows()
    }
    first_block_label = next(iter(block_options))
    block_selector = mo.ui.dropdown(
        options=block_options,
        value=first_block_label,
        label="Full block to stitch",
        full_width=True,
    )
    s2_zoom_bar = mo.hstack(
        [
            zoom_slider := mo.ui.slider(120, 600, value=600, step=60, label="Zoom window (m)"),
            cx_slider := mo.ui.slider(0.1, 0.9, value=0.5, step=0.05, label="Center X"),
            cy_slider := mo.ui.slider(0.1, 0.9, value=0.5, step=0.05, label="Center Y"),
        ],
        align="end",
    )
    prob_mode_selector = mo.ui.dropdown(
        options={
            "MOSS-Flow K-draw mean prob": "flow_mean",
            "MOSS-Lite soft prob E[p]": "lite_prob",
            "MOSS-Lite thresholded mask": "lite_mask",
        },
        value="MOSS-Flow K-draw mean prob",
        label="2x3 Panel 6",
    )
    lite_thr_slider = mo.ui.slider(0.05, 0.50, value=0.15, step=0.05, label="Lite threshold")

    mo.vstack(
        [
            mo.hstack(
                [tile_selector, resample_button],
                widths=[3.0, 1.2],
                align="end",
            ),
            s2_zoom_bar,
        ]
    )
    return (
        block_selector,
        cx_slider,
        cy_slider,
        lite_thr_slider,
        prob_mode_selector,
        resample_button,
        tile_selector,
        zoom_slider,
    )


@app.cell
def _(bundle, tile_selector, tile_table):
    table_sel = tile_table.value
    if len(table_sel) > 0:
        active_tile_idx = int(table_sel.iloc[0]["tile_idx"])
    else:
        active_tile_idx = int(tile_selector.value)
    active_tile = next(t for t in bundle.tiles if t.tile_idx == active_tile_idx)
    return active_tile, active_tile_idx


@app.cell
def _(
    DEFAULT_DATA_DIR,
    active_tile_idx,
    ckpt_selector,
    corrector_slider,
    is_script_mode,
    resample_button,
    sample_tile_live,
    sampler_selector,
    selected_run,
    steps_slider,
):
    live_draw_num = int(resample_button.value)
    live_seed = active_tile_idx * 100_000 + live_draw_num
    live_steps = 3 if is_script_mode else int(steps_slider.value)
    live_pred = sample_tile_live(
        str(selected_run.model_config_path),
        str(ckpt_selector.value),
        str(DEFAULT_DATA_DIR),
        selected_run.fold,
        selected_run.target_gsd,
        selected_run.norm_stats,
        active_tile_idx,
        str(sampler_selector.value),
        live_steps,
        float(corrector_slider.value),
        live_seed,
    )
    return live_draw_num, live_pred, live_seed


@app.cell
def _(
    S2LiveViewerWidget,
    active_tile,
    build_live_viewer_payload,
    cx_slider,
    cy_slider,
    live_draw_num,
    live_pred,
    live_seed,
    mo,
    zoom_slider,
):
    payload = build_live_viewer_payload(
        active_tile,
        live_pred,
        draw_num=live_draw_num + 1,
        seed=live_seed,
        zoom_m=float(zoom_slider.value),
        cx_frac=float(cx_slider.value),
        cy_frac=float(cy_slider.value),
    )
    live_viewer = mo.ui.anywidget(S2LiveViewerWidget.from_payload(payload))
    mo.vstack(
        [
            mo.md(
                f"### Live Input Animation & Prediction — Tile `#{active_tile.tile_idx:02d}` "
                f"(`{active_tile.bound_id}`, `{len(active_tile.dates)}` S2 dates: "
                f"`{active_tile.dates[0]}` → `{active_tile.dates[-1]}` · "
                f"noise draw `#{live_draw_num + 1}`, `seed={live_seed}`)"
            ),
            live_viewer,
        ]
    )
    return


@app.cell
def _(
    active_tile,
    cx_slider,
    cy_slider,
    lite_thr_slider,
    live_draw_num,
    live_pred,
    mo,
    plot_tile_qualitative,
    plt,
    prob_mode_selector,
    zoom_slider,
):
    fig_tile = plot_tile_qualitative(
        active_tile,
        frame_idx=None,
        draw_idx=0,
        pred_override=live_pred,
        pred_label=f"Live Prediction (noise #{live_draw_num + 1})",
        prob_mode=str(prob_mode_selector.value),
        lite_threshold=float(lite_thr_slider.value),
        zoom_m=float(zoom_slider.value),
        cx_frac=float(cx_slider.value),
        cy_frac=float(cy_slider.value),
    )
    tile_plot_el = mo.as_html(fig_tile)
    plt.close(fig_tile)
    return (tile_plot_el,)


@app.cell
def _(active_tile, cx_slider, cy_slider, mo, plot_multi_draw_diversity, plt, zoom_slider):
    fig_div = plot_multi_draw_diversity(
        active_tile,
        zoom_m=min(float(zoom_slider.value), 360.0),
        cx_frac=float(cx_slider.value),
        cy_frac=float(cy_slider.value),
    )
    div_plot_el = mo.as_html(fig_div)
    plt.close(fig_div)
    return (div_plot_el,)


@app.cell
def _(bundle, mo, plot_canopy_scatter, plt):
    fig_scatter = plot_canopy_scatter(bundle)
    scatter_plot_el = mo.as_html(fig_scatter)
    plt.close(fig_scatter)
    return (scatter_plot_el,)


@app.cell
def _(DEFAULT_DATA_DIR, block_selector, bundle, mo, plt, stitch_and_plot_block):
    fig_block = stitch_and_plot_block(
        bundle,
        str(block_selector.value),
        draw_idx=0,
        data_dir=DEFAULT_DATA_DIR,
    )
    block_plot_el = mo.as_html(fig_block)
    plt.close(fig_block)
    return (block_plot_el,)


@app.cell
def _(mo, plot_training_curves, plt, runs):
    fig_curves = plot_training_curves(runs)
    curves_plot_el = mo.as_html(fig_curves)
    plt.close(fig_curves)
    run_summary_rows = [
        {
            "run_id": r.run_id,
            "run_name": r.run_name,
            "model": r.model_type,
            "classes": r.num_classes,
            "joint_lite": r.has_joint_lite,
            "share_last_refine": r.share_last_refine,
            "fold": r.fold,
            "gsd_m": r.target_gsd,
            "best_val_loss": round(r.best_val_loss, 4) if r.best_val_loss is not None else None,
            "best_epoch": r.best_epoch,
        }
        for r in runs
    ]
    return curves_plot_el, run_summary_rows


@app.cell
def _(
    block_plot_el,
    block_selector,
    curves_plot_el,
    div_plot_el,
    lite_thr_slider,
    mo,
    prob_mode_selector,
    run_summary_rows,
    scatter_plot_el,
    tile_plot_el,
    tile_table,
):
    tabs = mo.ui.tabs(
        {
            "Detailed 2x3 View": mo.vstack(
                [
                    mo.hstack([prob_mode_selector, lite_thr_slider], justify="start", gap=1.5),
                    tile_plot_el,
                ]
            ),
            "Multi-Draw Diversity": mo.vstack(
                [
                    mo.md(
                        "Independent cached stochastic draws from `MOSS-Flow` on the active zoom "
                        "window plus pixelwise standard deviation across all `K` draws."
                    ),
                    div_plot_el,
                ]
            ),
            "Canopy Area & Per-Tile Table": mo.vstack(
                [
                    scatter_plot_el,
                    tile_table,
                ]
            ),
            "Full-Block Stitched View": mo.vstack(
                [
                    block_selector,
                    block_plot_el,
                ]
            ),
            "Training Curves & Runs": mo.vstack(
                [
                    curves_plot_el,
                    mo.ui.table(run_summary_rows, selection=None, label="Discovered Morocco runs"),
                ]
            ),
        }
    )
    tabs
    return


if __name__ == "__main__":
    app.run()
