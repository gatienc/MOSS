# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "marimo>=0.26.1",
#     "anywidget>=0.9.18",
#     "traitlets>=5.14.0",
#     "geopandas>=1.2.1",
#     "pyogrio>=0.10.0",
#     "pillow>=11.0.0",
#     "matplotlib>=3.10.0",
#     "numpy>=2.0.0",
#     "pandas>=2.2.0",
#     "scipy>=1.14.0",
#     "shapely>=2.0.0",
# ]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="Morocco Tree Crowns — Interactive Explorer & SPOT/DFM Inspector",
)


@app.cell
def _():
    import json
    import math
    import sys
    from pathlib import Path

    repo_root = str(Path(__file__).resolve().parents[1])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    import geopandas as gpd
    import marimo as mo
    import matplotlib.colors as mcolors
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy import ndimage
    from scipy.spatial import cKDTree
    from shapely.geometry import box

    from scripts.morocco_io import (
        DEFAULT_COUNTRIES_PATH,
        DEFAULT_ZIP_PATH,
        build_leaflet_map_html,
        count_within_block_overlaps,
        load_block,
        load_dataset_tables,
        rasterize_crowns_window,
    )
    from scripts.morocco_map_widget import MoroccoMapWidget

    return (
        DEFAULT_COUNTRIES_PATH,
        DEFAULT_ZIP_PATH,
        MoroccoMapWidget,
        box,
        build_leaflet_map_html,
        cKDTree,
        count_within_block_overlaps,
        gpd,
        json,
        load_block,
        load_dataset_tables,
        math,
        mcolors,
        mo,
        mpatches,
        ndimage,
        np,
        plt,
        rasterize_crowns_window,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # Morocco Tree Crowns — Interactive Dataset Explorer & SPOT / DFM Inspector

    Click **any block on the satellite map** to inspect its vector crowns, Esri satellite alignment, provenance metadata,
    and **0.5 m / 1.5 m (SPOT Open-Canopy) / 10 m (Sentinel-2)** rasterized segmentation targets for **discrete flow matching**.
    """)
    return


@app.cell
def _(DEFAULT_ZIP_PATH, mo):
    zip_path_input = mo.ui.text(
        value=str(DEFAULT_ZIP_PATH),
        label="Dataset ZIP path",
        full_width=True,
    )
    zip_path_input
    return (zip_path_input,)


@app.cell
def _(load_dataset_tables, zip_path_input):
    blocks_gdf, crowns_df = load_dataset_tables(zip_path_input.value)
    return blocks_gdf, crowns_df


@app.cell
def _(blocks_gdf, mo):
    all_origins = sorted(blocks_gdf["origin_group"].unique().tolist())
    origin_filter = mo.ui.multiselect(
        options=all_origins,
        value=all_origins,
        label="Annotation batch (`origin_group`)",
    )
    provenance_filter = mo.ui.dropdown(
        options={
            "All blocks": "all",
            "Shared 2 km parent tile (≥2 blocks)": "shared_tile",
            "Pansharp tagged": "pansharp",
            "Clipped crowns (`clipped`)": "clipped",
            "Model-assisted (`seg_morocco`)": "model_assisted",
            "Protruding crowns (>1 m outside bound)": "protruding",
        },
        value="All blocks",
        label="Provenance / hygiene slice",
    )
    map_color_metric = mo.ui.dropdown(
        options={
            "Canopy cover (%)": "canopy_cover",
            "Crown count (log10)": "n_crowns",
            "Crown density (trees / ha)": "crowns_per_ha",
            "Median crown area (m²)": "median_crown_area_m2",
            "0.5 m raster-grid fraction": "frac_grid05",
        },
        value="Canopy cover (%)",
        label="Color map by",
    )
    exclude_duplicates = mo.ui.checkbox(
        value=True,
        label="Exclude duplicate empty bounds (b0098, b0102)",
    )
    mo.hstack(
        [origin_filter, provenance_filter, map_color_metric, exclude_duplicates],
        widths=[1.8, 1.4, 1.3, 1.2],
        align="end",
    )
    return exclude_duplicates, map_color_metric, origin_filter, provenance_filter


@app.cell
def _(blocks_gdf, crowns_df, exclude_duplicates, origin_filter, provenance_filter):
    mask = blocks_gdf["origin_group"].isin(origin_filter.value)
    if exclude_duplicates.value:
        mask = mask & blocks_gdf["duplicate_of"].isna()
    pfilt = provenance_filter.value
    if pfilt == "shared_tile":
        mask = mask & (blocks_gdf["tile_2km_block_count"] >= 2)
    elif pfilt == "pansharp":
        mask = mask & blocks_gdf["is_pansharp"]
    elif pfilt == "clipped":
        mask = mask & blocks_gdf["is_clipped"]
    elif pfilt == "model_assisted":
        mask = mask & blocks_gdf["is_model_assisted"]
    elif pfilt == "protruding":
        mask = mask & blocks_gdf["protrudes_bound"]

    filtered_blocks = blocks_gdf.loc[mask].copy()
    filtered_crowns = crowns_df[crowns_df["bound_id"].isin(filtered_blocks["bound_id"])].copy()
    return filtered_blocks, filtered_crowns


@app.cell
def _(filtered_blocks, filtered_crowns, mo, np):
    n_blocks = len(filtered_blocks)
    n_crowns_total = int(filtered_blocks["n_crowns"].sum())
    total_area_ha = float(filtered_blocks["bound_area_ha"].sum())
    weighted_cover = (
        float(filtered_blocks["crown_area_m2"].sum()) / max(total_area_ha * 1e4, 1.0) * 100.0
    )
    med_diam = (
        float(np.median(filtered_crowns["equiv_diam_m"])) if len(filtered_crowns) > 0 else 0.0
    )
    pct_sub_spot = (
        float((filtered_crowns["area_m2"] < 2.25).mean() * 100.0)
        if len(filtered_crowns) > 0
        else 0.0
    )
    pct_clump = (
        float((filtered_crowns["area_m2"] > 500.0).mean() * 100.0)
        if len(filtered_crowns) > 0
        else 0.0
    )

    mo.hstack(
        [
            mo.stat(label="Blocks", value=f"{n_blocks:,}", bordered=True),
            mo.stat(label="Tree Crowns", value=f"{n_crowns_total:,}", bordered=True),
            mo.stat(
                label="Annotated Area",
                value=f"{total_area_ha / 100.0:.2f} km²",
                caption=f"{total_area_ha:,.1f} ha",
                bordered=True,
            ),
            mo.stat(label="Area-Weighted Cover", value=f"{weighted_cover:.1f}%", bordered=True),
            mo.stat(label="Median Crown Ø", value=f"{med_diam:.2f} m", bordered=True),
            mo.stat(
                label="Crowns < 1 SPOT px",
                value=f"{pct_sub_spot:.1f}%",
                caption=f"area < 2.25 m² | clumps >500 m²: {pct_clump:.2f}%",
                bordered=True,
            ),
        ],
        widths="equal",
    )
    return


@app.cell
def _(
    DEFAULT_COUNTRIES_PATH,
    MoroccoMapWidget,
    filtered_blocks,
    gpd,
    json,
    map_color_metric,
    mcolors,
    mo,
    np,
    plt,
):
    metric_col = map_color_metric.value
    raw_vals = filtered_blocks[metric_col].to_numpy(dtype=float)
    if metric_col == "n_crowns":
        plot_vals = np.log10(np.maximum(raw_vals, 1.0))
        cbar_label = "log10(crown count)"
    elif metric_col == "canopy_cover":
        plot_vals = raw_vals * 100.0
        cbar_label = "Canopy cover (%)"
    elif metric_col == "crowns_per_ha":
        plot_vals = (
            np.minimum(raw_vals, np.nanpercentile(raw_vals, 98)) if len(raw_vals) else raw_vals
        )
        cbar_label = "Crowns / ha (clipped p98)"
    elif metric_col == "median_crown_area_m2":
        plot_vals = np.minimum(raw_vals, 60.0)
        cbar_label = "Median crown area (m², clipped 60)"
    else:
        plot_vals = raw_vals
        cbar_label = "0.5 m grid-aligned fraction"

    finite_vals = plot_vals[np.isfinite(plot_vals)]
    vmin = float(np.nanmin(finite_vals)) if len(finite_vals) else 0.0
    vmax = float(np.nanmax(finite_vals)) if len(finite_vals) else 1.0
    if vmax <= vmin:
        vmax = vmin + 1.0
    cmap = plt.get_cmap("viridis")
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)

    wgs_blocks = filtered_blocks.to_crs("EPSG:4326").reset_index(drop=True)
    poly_features = []
    centroid_features = []
    for i, feat_row in wgs_blocks.iterrows():
        val = plot_vals[i]
        hex_color = mcolors.to_hex(cmap(norm(val))) if np.isfinite(val) else "#9ca3af"
        tags = []
        if feat_row.tile_2km:
            tags.append(f"tile: {feat_row.tile_2km} ({int(feat_row.tile_2km_block_count)} blks)")
        if feat_row.is_pansharp:
            tags.append("pansharp")
        if feat_row.is_clipped:
            tags.append("clipped")
        if feat_row.is_model_assisted:
            tags.append("model-assisted")
        if feat_row.duplicate_of:
            tags.append(f"DUP of {feat_row.duplicate_of}")
        tags_html = f"<br><i>{' · '.join(tags)}</i>" if tags else ""
        popup = (
            f"<b>{feat_row.bound_id}</b> ({feat_row.origin_group})<br>"
            f"Crowns: <b>{int(feat_row.n_crowns):,}</b> | Area: {feat_row.bound_area_ha:.2f} ha<br>"
            f"Size: {feat_row.width_m:.0f} × {feat_row.height_m:.0f} m | "
            f"Cover: {feat_row.canopy_cover * 100:.1f}%<br>"
            f"Median Ø: {feat_row.median_equiv_diam_m:.2f} m | Grid-0.5m: {feat_row.frac_grid05:.0%}"
            f"{tags_html}"
        )
        poly_features.append(
            {
                "type": "Feature",
                "geometry": feat_row.geometry.__geo_interface__,
                "properties": {
                    "bound_id": feat_row.bound_id,
                    "_color": hex_color,
                    "_fill_opacity": 0.30,
                    "_popup": popup,
                },
            }
        )
        centroid_features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [float(feat_row.lon), float(feat_row.lat)],
                },
                "properties": {
                    "bound_id": feat_row.bound_id,
                    "_color": hex_color,
                    "_popup": popup,
                },
            }
        )

    default_bid = str(wgs_blocks["bound_id"].iloc[0]) if len(wgs_blocks) > 0 else "b0000"
    map_widget = mo.ui.anywidget(
        MoroccoMapWidget(
            bounds_geojson=json.dumps({"type": "FeatureCollection", "features": poly_features}),
            centroids_geojson=json.dumps(
                {"type": "FeatureCollection", "features": centroid_features}
            ),
            selected_bound_id=default_bid,
            height_px=520,
        )
    )

    fig_map, ax_map = plt.subplots(figsize=(10.5, 6.0), dpi=140)
    if DEFAULT_COUNTRIES_PATH.exists():
        countries = gpd.read_file(DEFAULT_COUNTRIES_PATH)
        neighbors = countries.cx[-14.0:1.0, 25.0:37.5]
        neighbors.plot(ax=ax_map, color="#f3f4f6", edgecolor="#9ca3af", linewidth=0.8)
        morocco = countries[countries["id"] == "MAR"]
        if len(morocco) > 0:
            morocco.plot(ax=ax_map, color="#e8efe9", edgecolor="#374151", linewidth=1.3)

    sizes = 22.0 + 38.0 * np.log1p(filtered_blocks["n_crowns"].to_numpy(dtype=float))
    sc = ax_map.scatter(
        filtered_blocks["lon"],
        filtered_blocks["lat"],
        c=plot_vals,
        s=sizes,
        cmap=cmap,
        norm=norm,
        alpha=0.85,
        edgecolors="#111827",
        linewidths=0.6,
        zorder=4,
    )
    cbar = fig_map.colorbar(sc, ax=ax_map, shrink=0.82, pad=0.02)
    cbar.set_label(cbar_label, fontsize=10)
    for top_row in filtered_blocks.nlargest(5, "n_crowns").itertuples():
        ax_map.annotate(
            f"{top_row.bound_id} ({int(top_row.n_crowns):,})",
            xy=(top_row.lon, top_row.lat),
            xytext=(7, 5),
            textcoords="offset points",
            fontsize=8,
            fontweight="bold",
            color="#111827",
            bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "#9ca3af", "alpha": 0.85},
            zorder=5,
        )
    ax_map.set_xlim(-12.5, -0.5)
    ax_map.set_ylim(27.0, 36.2)
    ax_map.set_xlabel("Longitude (°E)")
    ax_map.set_ylabel("Latitude (°N)")
    ax_map.set_title(
        f"Spatial Distribution of {len(filtered_blocks)} Blocks across Morocco "
        "(marker size ∝ log crown count)"
    )
    ax_map.grid(alpha=0.25, linestyle="--")
    fig_map.tight_layout()

    mo.ui.tabs(
        {
            "Interactive Satellite Map (Click any block to inspect)": map_widget,
            "Static Regional Map (Offline)": fig_map,
        }
    )
    return default_bid, map_widget


@app.cell
def _(mo):
    override_dd = mo.ui.dropdown(
        options={
            "Follow map click (active)": "",
            "b0000 — Hand-drawn overlapping (204 crowns)": "b0000",
            "b0002 — Clean 0.5 m raster-grid (838 crowns)": "b0002",
            "b0021 — Giant dense block (20,295 crowns)": "b0021",
            "b0110 — Large merged canopy clumps (2,824 crowns)": "b0110",
            "b0111 — Model-assisted `seg_morocco` (202 crowns)": "b0111",
            "b0142 — Dense overlapping hand-drawn (414 crowns)": "b0142",
            "b0132 — Sparse arid block (1 crown)": "b0132",
            "b0098 — Duplicate empty bound (0 crowns)": "b0098",
        },
        value="Follow map click (active)",
        label="Block selection (map click or quick preset)",
    )
    color_mode_dd = mo.ui.dropdown(
        options={
            "Crown area (log10 m²)": "area",
            "Circularity (4πA/P²)": "circularity",
            "Instance ID (qualitative)": "instance",
            "Uniform canopy green": "uniform",
        },
        value="Crown area (log10 m²)",
        label="Vector fill color",
    )
    patch_size_dd = mo.ui.dropdown(
        options={
            "96 m (64 × 64 SPOT px)": 96.0,
            "192 m (128 × 128 SPOT px)": 192.0,
            "384 m (256 × 256 SPOT px)": 384.0,
            "Full block (clamped ≤ 600 m)": 0.0,
        },
        value="192 m (128 × 128 SPOT px)",
        label="Crop window size",
    )
    x_center_slider = mo.ui.slider(0.0, 1.0, step=0.02, value=0.5, label="Crop X")
    y_center_slider = mo.ui.slider(0.0, 1.0, step=0.02, value=0.5, label="Crop Y")
    show_spot_grid = mo.ui.checkbox(value=True, label="1.5 m SPOT grid")

    mo.vstack(
        [
            mo.md("## Selected Block Inspector"),
            mo.hstack([override_dd, color_mode_dd, patch_size_dd], widths="equal"),
            mo.hstack(
                [x_center_slider, y_center_slider, show_spot_grid],
                widths=[1.4, 1.4, 1.0],
                align="end",
            ),
        ]
    )
    return (
        color_mode_dd,
        override_dd,
        patch_size_dd,
        show_spot_grid,
        x_center_slider,
        y_center_slider,
    )


@app.cell
def _(
    blocks_gdf,
    count_within_block_overlaps,
    default_bid,
    load_block,
    map_widget,
    math,
    mo,
    np,
    override_dd,
    zip_path_input,
):
    clicked_bid = map_widget.value.get("selected_bound_id") if isinstance(map_widget.value, dict) else None
    selected_bid = override_dd.value or clicked_bid or default_bid
    if selected_bid not in set(blocks_gdf["bound_id"]):
        selected_bid = default_bid

    bound_gdf, crowns_gdf = load_block(zip_path_input.value, selected_bid)
    meta = blocks_gdf[blocks_gdf["bound_id"] == selected_bid].iloc[0]

    crowns_enriched = crowns_gdf.copy()
    if len(crowns_enriched) > 0:
        c_areas = crowns_enriched.geometry.area.to_numpy(dtype=np.float64)
        c_perims = crowns_enriched.geometry.length.to_numpy(dtype=np.float64)
        crowns_enriched["area_m2"] = c_areas
        crowns_enriched["equiv_diam_m"] = 2.0 * np.sqrt(np.maximum(c_areas, 0.0) / math.pi)
        crowns_enriched["circularity"] = np.where(
            c_perims > 0, np.clip(4.0 * math.pi * c_areas / (c_perims**2), 0.0, 1.0), 0.0
        )
        crowns_enriched["instance_id"] = np.arange(1, len(crowns_enriched) + 1)
    else:
        crowns_enriched["area_m2"] = np.array([], dtype=np.float64)
        crowns_enriched["equiv_diam_m"] = np.array([], dtype=np.float64)
        crowns_enriched["circularity"] = np.array([], dtype=np.float64)
        crowns_enriched["instance_id"] = np.array([], dtype=np.int64)

    n_overlaps = count_within_block_overlaps(crowns_enriched)
    spot_w = int(round(float(meta["width_m"]) / 1.5))
    spot_h = int(round(float(meta["height_m"]) / 1.5))

    prov_bits = [f"**Batch:** `{meta['origin_group']}`"]
    if meta["batch_date"]:
        prov_bits.append(f"**Date:** `{meta['batch_date']}`")
    if meta["tile_2km"]:
        prov_bits.append(
            f"**Parent 2 km tile:** `{meta['tile_2km']}` ({int(meta['tile_2km_block_count'])} blocks share this tile)"
        )
    flag_names = [
        lbl
        for col_f, lbl in [
            ("is_pansharp", "pansharp"),
            ("is_clipped", "clipped"),
            ("is_fixed", "fixed"),
            ("is_model_assisted", "model-assisted (`seg_morocco`)"),
        ]
        if bool(meta[col_f])
    ]
    if flag_names:
        prov_bits.append("**Flags:** " + ", ".join(flag_names))
    if meta["origin"]:
        prov_bits.append(f"**Raw `origin`:** `{meta['origin']}`")
    if meta["source_file"]:
        prov_bits.append(f"**Bound `source_file`:** `{meta['source_file']}`")
    if meta["crown_source_file"]:
        prov_bits.append(f"**Crowns `source_file`:** `{meta['crown_source_file']}`")

    dup_caption = (
        f"DUPLICATE of {meta['duplicate_of']}"
        if meta["duplicate_of"] is not None
        else f"Batch: {meta['origin_group']}"
    )
    mo.vstack(
        [
            mo.hstack(
                [
                    mo.stat(label="Selected Block", value=selected_bid, caption=dup_caption, bordered=True),
                    mo.stat(
                        label="Extent (m / SPOT 1.5 m px)",
                        value=f"{meta['width_m']:.0f} × {meta['height_m']:.0f} m",
                        caption=f"{spot_w} × {spot_h} SPOT px ({meta['bound_area_ha']:.2f} ha)",
                        bordered=True,
                    ),
                    mo.stat(
                        label="Crowns",
                        value=f"{int(meta['n_crowns']):,}",
                        caption=f"{meta['crowns_per_ha']:.1f} trees/ha",
                        bordered=True,
                    ),
                    mo.stat(
                        label="Canopy Cover",
                        value=f"{meta['canopy_cover'] * 100:.1f}%",
                        caption=f"Median Ø: {meta['median_equiv_diam_m']:.2f} m"
                        if np.isfinite(meta["median_equiv_diam_m"])
                        else "Empty block",
                        bordered=True,
                    ),
                    mo.stat(
                        label="Geometry Hygiene",
                        value=f"{n_overlaps:,} overlaps",
                        caption=f"Grid-0.5m: {meta['frac_grid05']:.0%} | Protrudes: {bool(meta['protrudes_bound'])}"
                        if np.isfinite(meta["frac_grid05"])
                        else "No crowns",
                        bordered=True,
                    ),
                ],
                widths="equal",
            ),
            mo.callout(mo.md(" · ".join(prov_bits)), kind="neutral"),
        ]
    )
    return bound_gdf, crowns_enriched, meta, selected_bid


@app.cell
def _(
    bound_gdf,
    box,
    build_leaflet_map_html,
    color_mode_dd,
    crowns_enriched,
    gpd,
    json,
    math,
    mcolors,
    meta,
    mo,
    mpatches,
    np,
    patch_size_dd,
    plt,
    selected_bid,
    show_spot_grid,
    x_center_slider,
    y_center_slider,
):
    b_minx, b_miny, b_maxx, b_maxy = bound_gdf.total_bounds
    bw, bh = float(b_maxx - b_minx), float(b_maxy - b_miny)

    req_size = float(patch_size_dd.value)
    if req_size <= 0.0:
        win_w, win_h = min(bw, 600.0), min(bh, 600.0)
    else:
        win_w, win_h = min(req_size, bw), min(req_size, bh)

    cx = b_minx + win_w / 2.0 + x_center_slider.value * max(bw - win_w, 0.0)
    cy = b_miny + win_h / 2.0 + y_center_slider.value * max(bh - win_h, 0.0)
    crop_bounds = (cx - win_w / 2.0, cy - win_h / 2.0, cx + win_w / 2.0, cy + win_h / 2.0)
    crop_poly = box(*crop_bounds)

    bound_local = bound_gdf.copy()
    bound_local["geometry"] = bound_local.geometry.translate(xoff=-b_minx, yoff=-b_miny)
    crowns_local = crowns_enriched.copy()
    if len(crowns_local) > 0:
        crowns_local["geometry"] = crowns_local.geometry.translate(xoff=-b_minx, yoff=-b_miny)

    c_minx, c_miny, c_maxx, c_maxy = crop_bounds
    loc_crop = (c_minx - b_minx, c_miny - b_miny, c_maxx - b_minx, c_maxy - b_miny)
    if len(crowns_local) > 0:
        sub_idx = list(crowns_enriched.sindex.intersection(crop_bounds))
        crowns_crop = crowns_enriched.iloc[sub_idx]
        crowns_crop = crowns_crop[crowns_crop.geometry.intersects(crop_poly)].copy()
        crowns_crop_local = crowns_local.loc[crowns_crop.index].copy()
    else:
        crowns_crop = crowns_enriched.copy()
        crowns_crop_local = crowns_local.copy()

    mode = color_mode_dd.value
    fig_vec, (ax_full, ax_zoom) = plt.subplots(1, 2, figsize=(15.5, 6.4), dpi=135)

    def _plot_crowns(target_ax, gdf_plot, edge_lw: float, add_cbar: bool = False):
        if len(gdf_plot) == 0:
            return
        if mode == "uniform":
            gdf_plot.plot(ax=target_ax, facecolor="#22c55e", edgecolor="#064e3b", lw=edge_lw, alpha=0.72)
        elif mode == "instance":
            palette = plt.get_cmap("tab20")
            cols = [palette(int(k) % 20) for k in gdf_plot["instance_id"]]
            gdf_plot.plot(ax=target_ax, color=cols, edgecolor="#111827", lw=edge_lw, alpha=0.80)
        elif mode == "circularity":
            gdf_plot.plot(
                ax=target_ax,
                column="circularity",
                cmap="plasma",
                vmin=0.0,
                vmax=1.0,
                edgecolor="#111827",
                lw=edge_lw,
                alpha=0.85,
                legend=add_cbar,
                legend_kwds={"label": "Circularity 4πA/P²", "shrink": 0.78} if add_cbar else None,
            )
        else:
            log_a = np.log10(np.maximum(gdf_plot["area_m2"].to_numpy(dtype=float), 0.25))
            norm_a = mcolors.Normalize(vmin=-0.6, vmax=2.8)
            gdf_plot.plot(
                ax=target_ax,
                column=log_a,
                cmap="viridis",
                norm=norm_a,
                edgecolor="#111827",
                lw=edge_lw,
                alpha=0.85,
                legend=add_cbar,
                legend_kwds={"label": "log10(crown area m²)", "shrink": 0.78} if add_cbar else None,
            )

    bound_local.plot(ax=ax_full, facecolor="#f8fafc", edgecolor="#1e293b", lw=1.6, zorder=1)
    _plot_crowns(ax_full, crowns_local, edge_lw=0.25 if len(crowns_local) > 1000 else 0.45)
    ax_full.add_patch(
        mpatches.Rectangle(
            (loc_crop[0], loc_crop[1]),
            loc_crop[2] - loc_crop[0],
            loc_crop[3] - loc_crop[1],
            fill=False,
            edgecolor="#ef4444",
            lw=2.0,
            ls="--",
            zorder=6,
        )
    )
    ax_full.set_title(f"{selected_bid} — Full Block ({bw:.0f} × {bh:.0f} m, {len(crowns_local):,} crowns)")
    ax_full.set_xlabel("Local Easting (m)")
    ax_full.set_ylabel("Local Northing (m)")
    ax_full.set_aspect("equal")
    ax_full.grid(alpha=0.2)

    bound_local.plot(ax=ax_zoom, facecolor="#f8fafc", edgecolor="#1e293b", lw=1.6, zorder=1)
    _plot_crowns(ax_zoom, crowns_crop_local, edge_lw=0.75, add_cbar=True)
    if show_spot_grid.value and max(win_w, win_h) <= 220.0:
        gx = np.arange(math.floor(loc_crop[0] / 1.5) * 1.5, loc_crop[2] + 1.5, 1.5)
        gy = np.arange(math.floor(loc_crop[1] / 1.5) * 1.5, loc_crop[3] + 1.5, 1.5)
        ax_zoom.vlines(gx, loc_crop[1], loc_crop[3], colors="#94a3b8", lw=0.25, alpha=0.45, zorder=0)
        ax_zoom.hlines(gy, loc_crop[0], loc_crop[2], colors="#94a3b8", lw=0.25, alpha=0.45, zorder=0)
    ax_zoom.set_xlim(loc_crop[0], loc_crop[2])
    ax_zoom.set_ylim(loc_crop[1], loc_crop[3])
    ax_zoom.set_title(
        f"Zoomed Patch ({win_w:.0f} × {win_h:.0f} m ≈ {int(round(win_w / 1.5))}×{int(round(win_h / 1.5))} SPOT px | "
        f"{len(crowns_crop_local):,} crowns)"
    )
    ax_zoom.set_xlabel("Local Easting (m)")
    ax_zoom.set_ylabel("Local Northing (m)")
    ax_zoom.set_aspect("equal")
    fig_vec.tight_layout()

    # Build zoomed Esri satellite crown overlay for Tab 2.
    bound_wgs = bound_gdf.to_crs("EPSG:4326")
    bound_feat = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": bound_wgs.geometry.iloc[0].__geo_interface__,
                "properties": {
                    "_color": "#f59e0b",
                    "_fill_opacity": 0.05,
                    "_popup": f"<b>{selected_bid}</b> ({meta['origin_group']})<br>"
                    f"{int(meta['n_crowns']):,} crowns | {meta['bound_area_ha']:.2f} ha",
                },
            }
        ],
    }
    crop_wgs = gpd.GeoSeries([crop_poly], crs=bound_gdf.crs).to_crs("EPSG:4326").iloc[0]
    crop_feat = {
        "type": "FeatureCollection",
        "features": [{"type": "Feature", "geometry": crop_wgs.__geo_interface__, "properties": {}}],
    }
    if len(crowns_enriched) <= 2500:
        display_crowns = crowns_enriched
        overlay_note = f"Showing all **{len(display_crowns):,}** crowns in `{selected_bid}`."
    else:
        display_crowns = crowns_crop.iloc[:2500]
        overlay_note = (
            f"Block has {len(crowns_enriched):,} crowns — showing **{len(display_crowns):,}** "
            "crowns inside the red dashed crop window."
        )
    crowns_wgs = display_crowns.to_crs("EPSG:4326")
    crown_feats = [
        {
            "type": "Feature",
            "geometry": crow.geometry.__geo_interface__,
            "properties": {
                "_popup": f"<b>Crown #{int(crow.instance_id)}</b><br>"
                f"Area: {crow.area_m2:.2f} m² (Ø {crow.equiv_diam_m:.2f} m)<br>"
                f"Circularity: {crow.circularity:.2f}"
            },
        }
        for crow in crowns_wgs.itertuples()
    ]
    sat_html = build_leaflet_map_html(
        bounds_geojson=json.dumps(bound_feat),
        crowns_geojson=json.dumps({"type": "FeatureCollection", "features": crown_feats}),
        crop_geojson=json.dumps(crop_feat),
        height_px=500,
        center=(float(meta["lat"]), float(meta["lon"])),
        zoom=16,
        fit_bounds=True,
    )
    sat_overlay_view = mo.vstack([mo.md(overlay_note), mo.Html(sat_html)])
    return crop_bounds, crowns_crop, fig_vec, sat_overlay_view, win_h, win_w


@app.cell
def _(
    cKDTree,
    crop_bounds,
    crowns_crop,
    crowns_enriched,
    fig_vec,
    mcolors,
    mo,
    ndimage,
    np,
    plt,
    rasterize_crowns_window,
    sat_overlay_view,
    selected_bid,
    win_h,
    win_w,
):
    # Tab 3: Multi-resolution rasterization (0.5 m / 1.5 m SPOT binary & 3-class DFM / 10 m S2).
    mask_05 = rasterize_crowns_window(crowns_crop, crop_bounds, resolution_m=0.5, mode="binary")
    mask_15_bin = rasterize_crowns_window(crowns_crop, crop_bounds, resolution_m=1.5, mode="binary")
    mask_15_3c = rasterize_crowns_window(crowns_crop, crop_bounds, resolution_m=1.5, mode="3class")
    frac_10 = rasterize_crowns_window(
        crowns_crop, crop_bounds, resolution_m=10.0, mode="fractional", supersample=10
    )

    _, n_cc_05 = ndimage.label(mask_05 > 0)
    _, n_cc_15_bin = ndimage.label(mask_15_bin > 0)
    _, n_cc_15_int = ndimage.label(mask_15_3c == 1)

    n_vec = len(crowns_crop)
    n_sub_spot_crop = int((crowns_crop["area_m2"] < 2.25).sum()) if n_vec > 0 else 0
    p_bg = float((mask_15_3c == 0).mean() * 100.0)
    p_int = float((mask_15_3c == 1).mean() * 100.0)
    p_bnd = float((mask_15_3c == 2).mean() * 100.0)
    p_tree_bin = float((mask_15_bin > 0).mean() * 100.0)

    fig_res, axes_r = plt.subplots(1, 4, figsize=(16.2, 4.3), dpi=135)
    cmap_bin = mcolors.ListedColormap(["#f1f5f9", "#15803d"])
    cmap_3c = mcolors.ListedColormap(["#f1f5f9", "#16a34a", "#dc2626"])

    axes_r[0].imshow(mask_05, cmap=cmap_bin, vmin=0, vmax=1, interpolation="nearest")
    axes_r[0].set_title(
        f"0.5 m Reference ({mask_05.shape[1]}×{mask_05.shape[0]} px)\n{n_cc_05:,} connected comps"
    )
    axes_r[1].imshow(mask_15_bin, cmap=cmap_bin, vmin=0, vmax=1, interpolation="nearest")
    axes_r[1].set_title(
        f"1.5 m SPOT Binary ({mask_15_bin.shape[1]}×{mask_15_bin.shape[0]} px)\n"
        f"{n_cc_15_bin:,} comps ({p_tree_bin:.1f}% tree)"
    )
    axes_r[2].imshow(mask_15_3c, cmap=cmap_3c, vmin=0, vmax=2, interpolation="nearest")
    axes_r[2].set_title(
        f"1.5 m SPOT 3-Class (DFM)\nbg {p_bg:.1f}% | int {p_int:.1f}% | bnd {p_bnd:.1f}%"
    )
    im3 = axes_r[3].imshow(frac_10, cmap="YlGn", vmin=0.0, vmax=1.0, interpolation="nearest")
    fig_res.colorbar(im3, ax=axes_r[3], fraction=0.046, pad=0.04, label="Canopy frac")
    axes_r[3].set_title(f"10 m Sentinel-2 ({frac_10.shape[1]}×{frac_10.shape[0]} px)")
    for res_ax in axes_r:
        res_ax.set_xticks([])
        res_ax.set_yticks([])
    fig_res.suptitle(
        f"{selected_bid} — Multi-Resolution Crop ({win_w:.0f} × {win_h:.0f} m, {n_vec:,} vector crowns)",
        fontsize=11,
        fontweight="bold",
    )
    fig_res.tight_layout()

    res_callout = mo.callout(
        mo.md(
            f"**SPOT 1.5 m Discretization (Active Crop):** "
            f"Vector crowns: **{n_vec:,}** ({n_sub_spot_crop:,} smaller than 1 SPOT px = 2.25 m²) · "
            f"Connected comps: **{n_cc_05:,}** (0.5 m) → **{n_cc_15_bin:,}** (1.5 m binary) → "
            f"**{n_cc_15_int:,}** (1.5 m 3-class interiors) · "
            f"3-class pixels: bg `{p_bg:.1f}%` / int `{p_int:.1f}%` / bnd `{p_bnd:.1f}%`."
        ),
        kind="info",
    )
    res_view = mo.vstack([fig_res, res_callout])

    # Tab 4: Per-block crown diameter, nearest-neighbor spacing, and shape.
    fig_diag, (ax_d0, ax_d1, ax_d2) = plt.subplots(1, 3, figsize=(15.5, 4.3), dpi=135)
    if len(crowns_enriched) > 0:
        b_diams = crowns_enriched["equiv_diam_m"].to_numpy(dtype=float)
        b_diams_pos = b_diams[b_diams > 0.1]
        bins_bd = np.geomspace(
            max(0.4, float(b_diams_pos.min()) * 0.9),
            max(15.0, float(b_diams_pos.max()) * 1.1),
            40,
        )
        ax_d0.hist(b_diams_pos, bins=bins_bd, color="#10b981", edgecolor="#065f46", lw=0.4, alpha=0.82)
        ax_d0.set_xscale("log")
        ax_d0.axvline(1.5, color="#ef4444", ls="--", lw=1.6, label="1.5 m (SPOT)")
        ax_d0.axvline(10.0, color="#f59e0b", ls="--", lw=1.4, label="10 m (S2)")
        ax_d0.legend(fontsize=8)
        ax_d0.set_xlabel("Equivalent crown diameter (m, log)")
        ax_d0.set_ylabel("Count")
        ax_d0.set_title(f"(a) Crown Diameter in {selected_bid} (med={np.median(b_diams_pos):.2f} m)")
        ax_d0.grid(alpha=0.25, which="both")

        if len(crowns_enriched) >= 2:
            pts = np.column_stack(
                [
                    crowns_enriched.geometry.centroid.x.to_numpy(dtype=float),
                    crowns_enriched.geometry.centroid.y.to_numpy(dtype=float),
                ]
            )
            nn_dists, _ = cKDTree(pts).query(pts, k=2)
            nn1 = nn_dists[:, 1]
            ax_d1.hist(
                np.clip(nn1, 0, float(np.percentile(nn1, 99))),
                bins=40,
                color="#3b82f6",
                edgecolor="#1e3a8a",
                lw=0.4,
                alpha=0.82,
            )
            ax_d1.axvline(1.5, color="#ef4444", ls="--", lw=1.5, label="1.5 m (1 SPOT px)")
            ax_d1.axvline(3.0, color="#f97316", ls=":", lw=1.5, label="3.0 m (2 SPOT px)")
            ax_d1.legend(fontsize=8)
            ax_d1.set_title(f"(b) Nearest-Neighbor Spacing (med={np.median(nn1):.2f} m)")
        else:
            ax_d1.text(0.5, 0.5, "Need ≥ 2 crowns", ha="center", va="center", transform=ax_d1.transAxes)
            ax_d1.set_title("(b) Nearest-Neighbor Spacing")
        ax_d1.set_xlabel("Centroid distance to nearest neighbor (m)")
        ax_d1.set_ylabel("Count")
        ax_d1.grid(alpha=0.25)

        ax_d2.scatter(
            crowns_enriched["area_m2"],
            crowns_enriched["circularity"],
            s=10 if len(crowns_enriched) > 500 else 22,
            alpha=0.55,
            c="#6366f1",
            edgecolors="none",
        )
        ax_d2.set_xscale("log")
        ax_d2.axvline(2.25, color="#ef4444", ls="--", lw=1.3, label="1 SPOT px (2.25 m²)")
        ax_d2.axvline(500.0, color="#0ea5e9", ls="--", lw=1.3, label="500 m² clump")
        ax_d2.set_ylim(0, 1.05)
        ax_d2.set_xlabel("Crown area (m², log)")
        ax_d2.set_ylabel("Circularity 4πA/P²")
        ax_d2.set_title("(c) Crown Shape vs. Area")
        ax_d2.legend(fontsize=8, loc="lower left")
        ax_d2.grid(alpha=0.25, which="both")
    else:
        for empty_ax in (ax_d0, ax_d1, ax_d2):
            empty_ax.text(
                0.5, 0.5, f"No crowns in {selected_bid}", ha="center", va="center", transform=empty_ax.transAxes
            )
            empty_ax.set_xticks([])
            empty_ax.set_yticks([])
    fig_diag.tight_layout()

    mo.ui.tabs(
        {
            "Vector + Zoomed Patch (SPOT Grid)": fig_vec,
            "Satellite Crown Overlay (Esri)": sat_overlay_view,
            "Multi-Res DFM Targets (0.5 / 1.5 / 10 m)": res_view,
            "Crown Morphology & Spacing": fig_diag,
        }
    )
    return


@app.cell
def _(filtered_blocks, filtered_crowns, mo, np, plt):
    fig_dist, axes = plt.subplots(2, 2, figsize=(15.5, 9.8), dpi=135)

    # (a) Equivalent crown diameter vs satellite sensor resolution.
    ax0 = axes[0, 0]
    diams = filtered_crowns["equiv_diam_m"].to_numpy(dtype=float)
    diams_pos = diams[diams > 0.1]
    bins_d = np.geomspace(0.4, 300.0, 65)
    ax0.hist(diams_pos, bins=bins_d, color="#10b981", alpha=0.78, edgecolor="#065f46", lw=0.4)
    ax0.set_xscale("log")
    for res_m, lbl, res_color in [
        (0.5, "0.5 m (Pleiades)", "#6366f1"),
        (1.5, "1.5 m (SPOT / Open-Canopy)", "#ef4444"),
        (10.0, "10 m (Sentinel-2)", "#f59e0b"),
    ]:
        ax0.axvline(res_m, color=res_color, ls="--", lw=1.8, label=lbl)
    pct_lt_spot = float((diams_pos < 1.5).mean() * 100.0) if len(diams_pos) else 0.0
    pct_lt_2spot = float((diams_pos < 3.0).mean() * 100.0) if len(diams_pos) else 0.0
    ax0.text(
        0.97,
        0.72,
        f"Ø < 1.5 m (1 SPOT px): {pct_lt_spot:.1f}%\n"
        f"Ø < 3.0 m (2 SPOT px): {pct_lt_2spot:.1f}%\n"
        f"Median Ø: {np.median(diams_pos):.2f} m"
        if len(diams_pos)
        else "No crowns",
        transform=ax0.transAxes,
        ha="right",
        va="top",
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.35", "fc": "white", "ec": "#d1d5db", "alpha": 0.92},
    )
    ax0.set_xlabel("Equivalent crown diameter $2\\sqrt{A/\\pi}$ (m, log scale)")
    ax0.set_ylabel("Crown count")
    ax0.set_title("(a) Crown Size Distribution vs. Satellite Pixel Scale")
    ax0.legend(fontsize=8.5, loc="upper right", frameon=True)
    ax0.grid(alpha=0.25, which="both")

    # (b) Block area vs crown count (log-log) colored by canopy cover.
    ax1 = axes[0, 1]
    sc1 = ax1.scatter(
        filtered_blocks["bound_area_ha"],
        np.maximum(filtered_blocks["n_crowns"], 0.5),
        c=filtered_blocks["canopy_cover"] * 100.0,
        cmap="YlGn",
        vmin=0,
        vmax=65,
        s=48,
        edgecolors="#1f2937",
        linewidths=0.5,
        alpha=0.9,
    )
    fig_dist.colorbar(sc1, ax=ax1, label="Canopy cover (%)")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    for dens, ls in [(10, ":"), (100, "--"), (500, "-.")]:
        xs = np.geomspace(0.06, 500.0, 50)
        ax1.plot(xs, xs * dens, color="#9ca3af", ls=ls, lw=0.9, label=f"{dens} trees/ha")
    for r in filtered_blocks.nlargest(4, "n_crowns").itertuples():
        ax1.annotate(
            r.bound_id,
            (r.bound_area_ha, max(r.n_crowns, 0.5)),
            xytext=(-22, 6),
            textcoords="offset points",
            fontsize=8,
            fontweight="bold",
        )
    ax1.set_xlabel("Block area (ha, log scale)")
    ax1.set_ylabel("Crowns per block (log scale)")
    ax1.set_title("(b) Block Extent vs. Crown Count (colored by Canopy Cover)")
    ax1.legend(fontsize=8, loc="lower right", frameon=True)
    ax1.grid(alpha=0.25, which="both")

    # (c) Crown circularity vs area.
    ax2 = axes[1, 0]
    if len(filtered_crowns) > 0:
        sample_c = (
            filtered_crowns.sample(min(len(filtered_crowns), 25_000), random_state=0)
            if len(filtered_crowns) > 25_000
            else filtered_crowns
        )
        hb = ax2.hexbin(
            np.log10(np.maximum(sample_c["area_m2"].to_numpy(dtype=float), 0.1)),
            sample_c["circularity"].to_numpy(dtype=float),
            gridsize=45,
            cmap="magma_r",
            bins="log",
            mincnt=1,
        )
        fig_dist.colorbar(hb, ax=ax2, label="log10(count)")
        ax2.axvline(np.log10(2.25), color="#ef4444", ls="--", lw=1.3, label="1 SPOT px (2.25 m²)")
        ax2.axvline(np.log10(500.0), color="#2563eb", ls="--", lw=1.3, label="500 m² clump")
        ax2.legend(fontsize=8, loc="lower left", frameon=True)
    ax2.set_xlabel("$\\log_{10}(\\mathrm{Crown\\ area\\ [m^2]})$")
    ax2.set_ylabel("Polsby-Popper circularity $4\\pi A / P^2$")
    ax2.set_title("(c) Crown Shape vs. Area (Individual Trees vs. Merged Clumps)")
    ax2.set_ylim(0, 1.05)
    ax2.grid(alpha=0.25)

    # (d) Batch provenance breakdown.
    ax3 = axes[1, 1]
    grp = (
        filtered_blocks.groupby("origin_group", as_index=False)
        .agg(
            blocks=("bound_id", "count"),
            crowns=("n_crowns", "sum"),
            mean_grid05=("frac_grid05", "mean"),
        )
        .sort_values("crowns", ascending=True)
    )
    y_pos = np.arange(len(grp))
    bars = ax3.barh(
        y_pos,
        grp["crowns"],
        color="#3b82f6",
        alpha=0.82,
        edgecolor="#1e3a8a",
        lw=0.6,
    )
    ax3.set_xscale("log")
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(grp["origin_group"], fontsize=9)
    for bar, grp_row in zip(bars, grp.itertuples(), strict=True):
        grid_txt = f"{grp_row.mean_grid05:.0%} grid" if np.isfinite(grp_row.mean_grid05) else "n/a"
        ax3.text(
            max(bar.get_width(), 1.0) * 1.15,
            bar.get_y() + bar.get_height() / 2.0,
            f"{int(grp_row.blocks)} blks | {int(grp_row.crowns):,} crowns ({grid_txt})",
            va="center",
            fontsize=8,
        )
    max_c = float(grp["crowns"].max()) if len(grp) else 10.0
    ax3.set_xlim(1, max(max_c * 22.0, 100.0))
    ax3.set_xlabel("Total crowns (log scale)")
    ax3.set_title("(d) Annotation Batch Breakdown (`origin_group`)")
    ax3.grid(axis="x", alpha=0.25, which="both")

    fig_dist.tight_layout()
    mo.vstack([mo.md("## Dataset-Wide Distributions"), fig_dist])
    return


@app.cell
def _(blocks_gdf, filtered_blocks, mo):
    dup_blocks = blocks_gdf[blocks_gdf["duplicate_of"].notna()]
    protruding = blocks_gdf[blocks_gdf["protrudes_bound"]]
    shared_tiles = blocks_gdf[blocks_gdf["tile_2km_block_count"] >= 2]
    n_shared_tiles = int(shared_tiles["tile_2km"].nunique())
    model_assisted = blocks_gdf[blocks_gdf["is_model_assisted"]]
    grid_pure = blocks_gdf[blocks_gdf["frac_grid05"] > 0.95]
    hand_pure = blocks_gdf[blocks_gdf["frac_grid05"] < 0.05]

    dup_list = ", ".join(
        f"`{r.bound_id}` (0 crowns, identical to `{r.duplicate_of}`)"
        for r in dup_blocks.itertuples()
    )
    model_list = ", ".join(f"`{r.bound_id}`" for r in model_assisted.itertuples())

    audit_md = mo.callout(
        mo.md(
            f"""
            ### Data Hygiene & Provenance Takeaways (Open-Canopy + Discrete Flow Matching)

            1. **Exact duplicate empty bounds ({len(dup_blocks)} blocks):** {dup_list or "None"}. Exclude before sampling patches.
            2. **Shared 2 km parent imagery tiles ({len(shared_tiles)} blocks across {n_shared_tiles} tiles):** Multiple blocks (up to 7) come from the same 2 km tile—sometimes across different batches (`pansharp`, `newer_20261028`, `more_labels_20261112_fixed`). Group train/val splits by spatial cluster / `tile_2km` to prevent leakage.
            3. **Model-assisted block ({len(model_assisted)}):** {model_list or "None"} (`seg_morocco_D_best_1279914_dense20_1`). Verify label quality before including in validation/test.
            4. **Crowns protruding outside `bound.gpkg` ({len(protruding)} blocks):** Clip `crowns.gpkg` to `bound.gpkg` before rasterization.
            5. **Mixed label styles & scale:** {len(grid_pure)} blocks are >95% 0.5 m raster-vectorized vs {len(hand_pure)} smooth hand-drawn blocks; median crown Ø is ~3.3 m (~2.2 SPOT pixels) and ~12% of crowns are < 1 SPOT px (`2.25 m²`).
            """
        ),
        kind="warn",
    )

    display_cols = [
        "bound_id",
        "origin_group",
        "batch_date",
        "tile_2km",
        "tile_2km_block_count",
        "n_crowns",
        "bound_area_ha",
        "canopy_cover",
        "crowns_per_ha",
        "median_equiv_diam_m",
        "frac_grid05",
        "is_pansharp",
        "is_clipped",
        "is_model_assisted",
        "protrudes_bound",
        "duplicate_of",
        "origin",
        "source_file",
        "crown_source_file",
    ]
    table_df = filtered_blocks[display_cols].sort_values("n_crowns", ascending=False).copy()
    table_df["canopy_cover"] = (table_df["canopy_cover"] * 100.0).round(2)
    table_df = table_df.rename(
        columns={"canopy_cover": "canopy_cover_%", "tile_2km_block_count": "tile_blocks"}
    )
    for round_col in ["bound_area_ha", "crowns_per_ha", "median_equiv_diam_m", "frac_grid05"]:
        table_df[round_col] = table_df[round_col].round(3)

    mo.vstack(
        [
            audit_md,
            mo.md("## All Filtered Blocks & Parsed Provenance (searchable & sortable)"),
            mo.ui.table(table_df, selection=None, page_size=15),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
