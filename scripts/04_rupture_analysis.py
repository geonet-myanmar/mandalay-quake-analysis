"""
04 - Surface Rupture Characterization & Fault Geometry Analysis
Analyzes the mapped surface rupture traces and offset measurements
from the Mendeley dataset (Quanxing Luo, China Earthquake Administration).

Data structure:
  - Surface Rupture/surface rupture.shp: 1289 LineString features (rupture traces)
  - Offset Measurements/Offset.shp: 540 Point features with 'Offset' (m) column
"""

import sys
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from pathlib import Path
from shapely.geometry import Point, LineString, MultiLineString
from shapely.ops import unary_union, linemerge
from pyproj import Geod

from config import (
    MENDELEY_DIR, USGS_DIR, MIMU_DIR, FIGURES_DIR, TABLES_DIR,
    EVENT_LAT, EVENT_LON, FIG_DPI, COLOR_RUPTURE, COLOR_MAINSHOCK
)

geod = Geod(ellps="WGS84")

# Fault strike (approximate N-S for the Sagaing Fault)
FAULT_STRIKE = 355.0


def load_data():
    """Load surface rupture lines and offset measurement points separately."""
    lines_gdf = None
    points_gdf = None

    # Search recursively for shapefiles
    shp_files = list(MENDELEY_DIR.rglob("*.shp"))
    print(f"  Found {len(shp_files)} shapefile(s):")
    for f in shp_files:
        print(f"    {f.relative_to(MENDELEY_DIR)}")

    for f in shp_files:
        gdf = gpd.read_file(f)
        if gdf.crs is None:
            gdf = gdf.set_crs("EPSG:4326")
        geom_types = gdf.geometry.geom_type.unique()

        if "LineString" in geom_types or "MultiLineString" in geom_types:
            lines_gdf = gdf
            print(f"  Rupture traces: {len(gdf)} features ({f.stem})")
        elif "Point" in geom_types:
            points_gdf = gdf
            print(f"  Offset measurements: {len(gdf)} features ({f.stem})")

    return lines_gdf, points_gdf


def load_admin_boundaries():
    """Load MIMU admin boundaries for context maps."""
    path = MIMU_DIR / "myanmar_admin1.gpkg"
    if path.exists():
        return gpd.read_file(path)
    return None


# === Geometry Utilities ===

def line_length_km(geom):
    """Geodesic length of a line geometry in km."""
    if geom is None or geom.is_empty:
        return 0.0
    if geom.geom_type == "MultiLineString":
        return sum(line_length_km(g) for g in geom.geoms)
    coords = list(geom.coords)
    total = 0.0
    for i in range(len(coords) - 1):
        _, _, d = geod.inv(coords[i][0], coords[i][1],
                           coords[i + 1][0], coords[i + 1][1])
        total += d
    return total / 1000.0


def segment_strike(geom):
    """Calculate end-to-end azimuth of a line segment."""
    if geom.geom_type == "MultiLineString":
        coords = []
        for g in geom.geoms:
            coords.extend(list(g.coords))
    else:
        coords = list(geom.coords)
    if len(coords) < 2:
        return np.nan
    az, _, _ = geod.inv(coords[0][0], coords[0][1],
                        coords[-1][0], coords[-1][1])
    return az % 360


def along_strike_distance(lon, lat):
    """Signed distance along fault strike from epicenter (positive = north)."""
    az, _, dist = geod.inv(EVENT_LON, EVENT_LAT, lon, lat)
    return (dist / 1000.0) * np.cos(np.radians(az - FAULT_STRIKE))


# === Analysis Functions ===

def analyze_rupture_traces(lines):
    """Analyze line geometry: length, strike, segmentation."""
    print("\n  === RUPTURE TRACE ANALYSIS ===")

    lines = lines.copy()
    lines["length_km"] = lines.geometry.apply(line_length_km)
    lines["strike"] = lines.geometry.apply(segment_strike)

    centroids = lines.geometry.centroid
    lines["centroid_lon"] = centroids.x
    lines["centroid_lat"] = centroids.y
    lines["along_strike_km"] = [
        along_strike_distance(c.x, c.y) for c in centroids
    ]

    total_length = lines["length_km"].sum()
    lat_extent = lines.total_bounds  # [minx, miny, maxx, maxy]

    print(f"  Total segments: {len(lines)}")
    print(f"  Total trace length: {total_length:.1f} km")
    print(f"  Longest segment: {lines['length_km'].max():.2f} km")
    print(f"  Mean segment length: {lines['length_km'].mean():.3f} km")
    print(f"  Latitude extent: {lat_extent[1]:.4f}°N to {lat_extent[3]:.4f}°N")
    print(f"  Longitude extent: {lat_extent[0]:.4f}°E to {lat_extent[2]:.4f}°E")

    # End-to-end rupture length (straight line from southernmost to northernmost)
    _, _, end2end = geod.inv(
        lat_extent[0], lat_extent[1], lat_extent[2], lat_extent[3]
    )
    print(f"  End-to-end straight-line distance: {end2end/1000:.1f} km")

    # Strike statistics (circular mean for angular data)
    valid = lines["strike"].dropna()
    sin_mean = np.mean(np.sin(np.radians(valid)))
    cos_mean = np.mean(np.cos(np.radians(valid)))
    circ_mean = np.degrees(np.arctan2(sin_mean, cos_mean)) % 360
    circ_std = np.degrees(np.sqrt(-2 * np.log(np.sqrt(sin_mean**2 + cos_mean**2))))
    print(f"  Mean strike (circular): {circ_mean:.1f}° ± {circ_std:.1f}°")
    print(f"  Strike range: {valid.min():.1f}° - {valid.max():.1f}°")

    # Segment by latitude bands (every 0.5 degrees)
    lat_min = np.floor(lat_extent[1] * 2) / 2
    lat_max = np.ceil(lat_extent[3] * 2) / 2
    lat_bands = np.arange(lat_min, lat_max + 0.5, 0.5)
    print(f"\n  Rupture length by latitude band:")
    band_stats = []
    for i in range(len(lat_bands) - 1):
        band_lines = lines[
            (lines["centroid_lat"] >= lat_bands[i]) &
            (lines["centroid_lat"] < lat_bands[i + 1])
        ]
        band_len = band_lines["length_km"].sum()
        band_count = len(band_lines)
        if band_count > 0:
            band_strike = band_lines["strike"].dropna().mean()
            print(f"    {lat_bands[i]:.1f}°-{lat_bands[i+1]:.1f}°N: "
                  f"{band_len:.1f} km ({band_count} segments, strike ~{band_strike:.0f}°)")
            band_stats.append({
                "lat_min": lat_bands[i], "lat_max": lat_bands[i + 1],
                "n_segments": band_count, "total_length_km": band_len,
                "mean_strike": band_strike,
            })

    band_df = pd.DataFrame(band_stats)
    band_df.to_csv(TABLES_DIR / "rupture_lat_bands.csv", index=False)
    print(f"  Saved: rupture_lat_bands.csv")

    return lines


def analyze_offsets(points):
    """Analyze offset measurement point features."""
    print("\n  === OFFSET MEASUREMENT ANALYSIS ===")

    points = points.copy()
    print(f"  Total measurements: {len(points)}")
    print(f"  Columns: {list(points.columns)}")

    # Offset statistics
    offsets = points["Offset"].dropna()
    print(f"\n  Offset statistics (meters):")
    print(f"    Count:  {len(offsets)}")
    print(f"    Min:    {offsets.min():.2f}")
    print(f"    Max:    {offsets.max():.2f}")
    print(f"    Mean:   {offsets.mean():.2f}")
    print(f"    Median: {offsets.median():.2f}")
    print(f"    Std:    {offsets.std():.2f}")
    print(f"    Q25:    {offsets.quantile(0.25):.2f}")
    print(f"    Q75:    {offsets.quantile(0.75):.2f}")

    # By image type
    if "Image_type" in points.columns:
        print(f"\n  Offset by satellite image type:")
        for img_type, group in points.groupby("Image_type"):
            vals = group["Offset"].dropna()
            print(f"    {img_type}: n={len(vals)}, "
                  f"mean={vals.mean():.2f}m, range={vals.min():.2f}-{vals.max():.2f}m")

    # Along-strike distance
    points["along_strike_km"] = [
        along_strike_distance(row.geometry.x, row.geometry.y)
        for _, row in points.iterrows()
    ]

    # Identify max-slip zone
    top10 = points.nlargest(10, "Offset")
    print(f"\n  Top 10 largest offsets:")
    for _, row in top10.iterrows():
        print(f"    {row['Offset']:.2f}m at ({row.geometry.y:.4f}°N, {row.geometry.x:.4f}°E), "
              f"along-strike: {row['along_strike_km']:.1f} km")

    max_slip_lat = top10.geometry.y.mean()
    max_slip_lon = top10.geometry.x.mean()
    print(f"\n  Max-slip zone center: ~{max_slip_lat:.3f}°N, {max_slip_lon:.3f}°E")
    _, _, dist_epi = geod.inv(EVENT_LON, EVENT_LAT, max_slip_lon, max_slip_lat)
    print(f"  Distance from epicenter: {dist_epi/1000:.1f} km")

    # Save offset statistics
    stats = {
        "count": len(offsets),
        "mean_m": offsets.mean(), "median_m": offsets.median(),
        "std_m": offsets.std(), "min_m": offsets.min(), "max_m": offsets.max(),
        "q25_m": offsets.quantile(0.25), "q75_m": offsets.quantile(0.75),
    }
    pd.DataFrame([stats]).to_csv(TABLES_DIR / "offset_statistics.csv", index=False)
    print(f"  Saved: offset_statistics.csv")

    # Save full measurements table
    pt_df = points.drop(columns=["geometry"]).copy()
    pt_df.to_csv(TABLES_DIR / "offset_measurements.csv", index=False)
    print(f"  Saved: offset_measurements.csv")

    return points


# === Visualization Functions ===

def plot_rupture_map(lines, points, admin):
    """Overview map: rupture traces + offset measurements."""
    fig, ax = plt.subplots(figsize=(10, 16))

    if admin is not None:
        admin.plot(ax=ax, color="#f5f5f5", edgecolor="#AAAAAA", linewidth=0.6)

    # Rupture traces in red
    if lines is not None:
        lines.plot(ax=ax, color=COLOR_RUPTURE, linewidth=1.5, alpha=0.8)

    # Offset points colored by value
    if points is not None:
        sc = ax.scatter(
            points.geometry.x, points.geometry.y,
            c=points["Offset"], cmap="YlOrRd", s=25, alpha=0.8,
            edgecolors="black", linewidth=0.3, vmin=0, vmax=6,
            zorder=5
        )
        cbar = plt.colorbar(sc, ax=ax, shrink=0.4, pad=0.02)
        cbar.set_label("Lateral Offset (m)")

    # Epicenter
    ax.plot(EVENT_LON, EVENT_LAT, "*", color=COLOR_MAINSHOCK, markersize=22,
            markeredgecolor="black", markeredgewidth=1.2, zorder=10)

    legend_elements = [
        Line2D([0], [0], color=COLOR_RUPTURE, linewidth=2, label="Surface rupture trace"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor=COLOR_MAINSHOCK,
               markersize=15, markeredgecolor="black", label="Epicenter (Mw 7.7)"),
    ]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=10)

    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_title("Surface Rupture Map\n28 March 2025 Mw 7.9 Myanmar Earthquake — Sagaing Fault",
                 fontsize=13)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "rupture_map.png", dpi=FIG_DPI, bbox_inches="tight")
    plt.close()
    print("  Saved: rupture_map.png")


def plot_along_strike_profile(points, lines):
    """Displacement profile along fault strike."""
    if points is None or points.empty:
        return

    fig, axes = plt.subplots(2, 1, figsize=(14, 10), gridspec_kw={"height_ratios": [3, 1]})

    # --- Top panel: Offset vs along-strike distance ---
    ax = axes[0]
    data = points[["Offset", "along_strike_km"]].dropna().sort_values("along_strike_km")

    # Color by image type if available
    if "Image_type" in points.columns:
        for img_type, group in points.groupby("Image_type"):
            g = group[["Offset", "along_strike_km"]].dropna().sort_values("along_strike_km")
            ax.scatter(g["along_strike_km"], g["Offset"], s=20, alpha=0.7,
                      edgecolors="black", linewidth=0.2, label=img_type)
    else:
        ax.scatter(data["along_strike_km"], data["Offset"], c="red", s=20, alpha=0.7,
                  edgecolors="black", linewidth=0.2)

    # Running average
    if len(data) > 20:
        window = max(10, len(data) // 20)
        rolling = data.set_index("along_strike_km")["Offset"].rolling(
            window=window, center=True, min_periods=5
        ).mean()
        ax.plot(rolling.index, rolling.values, "k-", linewidth=2.5,
                label=f"Running average (n={window})", zorder=6)

    ax.axvline(0, color="gray", linestyle="--", alpha=0.6, linewidth=1)
    ax.annotate("Epicenter", (0, ax.get_ylim()[1] * 0.95), fontsize=9, ha="center", color="gray")

    ax.set_ylabel("Lateral Offset (m)")
    ax.set_title("Along-Strike Displacement Profile\n(Positive distance = North of epicenter)",
                 fontsize=13)
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(data["along_strike_km"].min() - 10, data["along_strike_km"].max() + 10)

    # --- Bottom panel: Measurement density along strike ---
    ax2 = axes[1]
    ax2.hist(data["along_strike_km"], bins=60, color="steelblue", edgecolor="black",
             alpha=0.7, linewidth=0.3)
    ax2.axvline(0, color="gray", linestyle="--", alpha=0.6)
    ax2.set_xlabel("Distance along strike from epicenter (km)\n← South | North →")
    ax2.set_ylabel("Measurement\ncount")
    ax2.set_xlim(ax.get_xlim())
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "along_strike_profile.png", dpi=FIG_DPI, bbox_inches="tight")
    plt.close()
    print("  Saved: along_strike_profile.png")


def plot_rose_diagram(lines):
    """Rose diagram of rupture segment strike directions."""
    if lines is None or "strike" not in lines.columns:
        return

    strikes = lines["strike"].dropna().values
    if len(strikes) == 0:
        return

    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection="polar")

    bin_width = 10
    bins = np.arange(0, 360 + bin_width, bin_width)
    counts, _ = np.histogram(strikes, bins=bins)
    # Bidirectional: fold 180-360 onto 0-180
    n_half = len(counts) // 2
    folded = counts[:n_half] + counts[n_half:]
    # Mirror for display
    display_counts = np.concatenate([folded, folded])

    theta = np.radians(np.arange(0, 360, bin_width) + bin_width / 2)
    width = np.radians(bin_width)

    bars = ax.bar(theta, display_counts, width=width, bottom=0,
                  alpha=0.7, color=COLOR_RUPTURE, edgecolor="black", linewidth=0.5)

    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_title("Rose Diagram — Rupture Strike Directions\n(bidirectional)", pad=20, fontsize=13)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "rupture_rose_diagram.png", dpi=FIG_DPI, bbox_inches="tight")
    plt.close()
    print("  Saved: rupture_rose_diagram.png")


def plot_offset_histogram(points):
    """Histogram of offset values, split by image type."""
    if points is None or points.empty:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Overall histogram
    ax = axes[0]
    offsets = points["Offset"].dropna()
    ax.hist(offsets, bins=35, color=COLOR_RUPTURE, edgecolor="black", alpha=0.7, linewidth=0.5)
    ax.axvline(offsets.mean(), color="blue", linestyle="--", linewidth=1.5,
               label=f"Mean: {offsets.mean():.2f} m")
    ax.axvline(offsets.median(), color="green", linestyle="--", linewidth=1.5,
               label=f"Median: {offsets.median():.2f} m")
    ax.set_xlabel("Lateral Offset (m)")
    ax.set_ylabel("Frequency")
    ax.set_title("Distribution of Surface Offsets (n=540)")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # By image type
    ax2 = axes[1]
    if "Image_type" in points.columns:
        img_types = points["Image_type"].unique()
        for img_type in img_types:
            vals = points[points["Image_type"] == img_type]["Offset"].dropna()
            ax2.hist(vals, bins=25, alpha=0.5, edgecolor="black", linewidth=0.3,
                    label=f"{img_type} (n={len(vals)}, μ={vals.mean():.2f}m)")
        ax2.set_xlabel("Lateral Offset (m)")
        ax2.set_ylabel("Frequency")
        ax2.set_title("Offset Distribution by Satellite Image Source")
        ax2.legend(fontsize=9)
        ax2.grid(True, alpha=0.3)
    else:
        axes[1].set_visible(False)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "offset_histogram.png", dpi=FIG_DPI, bbox_inches="tight")
    plt.close()
    print("  Saved: offset_histogram.png")


def plot_offset_vs_latitude(points):
    """Direct offset vs latitude plot (simple and clear)."""
    if points is None:
        return

    fig, ax = plt.subplots(figsize=(6, 14))

    ax.scatter(points["Offset"], points.geometry.y,
              c=points["Offset"], cmap="YlOrRd", s=20, alpha=0.7,
              edgecolors="black", linewidth=0.2, vmin=0, vmax=6)
    ax.axhline(EVENT_LAT, color="gray", linestyle="--", alpha=0.6)
    ax.annotate("Epicenter", (ax.get_xlim()[1] * 0.8, EVENT_LAT + 0.05),
               fontsize=9, color="gray", ha="center")

    ax.set_xlabel("Lateral Offset (m)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_title("Offset vs Latitude")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "offset_vs_latitude.png", dpi=FIG_DPI, bbox_inches="tight")
    plt.close()
    print("  Saved: offset_vs_latitude.png")


def plot_rupture_strike_along_fault(lines):
    """Plot how strike varies along the fault."""
    if lines is None or "strike" not in lines.columns:
        return

    fig, ax = plt.subplots(figsize=(14, 5))

    data = lines[["along_strike_km", "strike", "length_km"]].dropna()
    data = data.sort_values("along_strike_km")

    sc = ax.scatter(data["along_strike_km"], data["strike"],
                   c=data["length_km"], cmap="viridis", s=15, alpha=0.6,
                   edgecolors="black", linewidth=0.2)
    cbar = plt.colorbar(sc, ax=ax, shrink=0.7)
    cbar.set_label("Segment length (km)")

    ax.axvline(0, color="gray", linestyle="--", alpha=0.5)
    ax.axhline(FAULT_STRIKE, color="red", linestyle=":", alpha=0.5,
              label=f"Regional strike ({FAULT_STRIKE}°)")

    ax.set_xlabel("Distance along strike from epicenter (km)\n← South | North →")
    ax.set_ylabel("Segment Strike (°)")
    ax.set_title("Strike Variation Along the Sagaing Fault Rupture")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "rupture_strike_variation.png", dpi=FIG_DPI, bbox_inches="tight")
    plt.close()
    print("  Saved: rupture_strike_variation.png")


def save_rupture_segments_table(lines):
    """Save per-segment data to CSV."""
    if lines is None:
        return
    cols = [c for c in lines.columns if c != "geometry"]
    lines[cols].to_csv(TABLES_DIR / "rupture_segments.csv", index=False)
    print("  Saved: rupture_segments.csv")


# === Main ===

def main():
    print("\n" + "=" * 60)
    print("  STEP 04: Surface Rupture Characterization")
    print("=" * 60)

    lines_gdf, points_gdf = load_data()

    if lines_gdf is None and points_gdf is None:
        print("\n  No surface rupture data found in:", MENDELEY_DIR)
        print("  Please download from: https://data.mendeley.com/datasets/gvxht9gh92/3")
        return

    admin = load_admin_boundaries()

    # Analyze
    lines_analyzed = None
    points_analyzed = None

    if lines_gdf is not None:
        lines_analyzed = analyze_rupture_traces(lines_gdf)

    if points_gdf is not None:
        points_analyzed = analyze_offsets(points_gdf)

    # Generate figures
    print("\n  Generating figures...")
    plot_rupture_map(lines_analyzed, points_analyzed, admin)
    plot_along_strike_profile(points_analyzed, lines_analyzed)
    plot_rose_diagram(lines_analyzed)
    plot_offset_histogram(points_analyzed)
    plot_offset_vs_latitude(points_analyzed)
    plot_rupture_strike_along_fault(lines_analyzed)

    # Save tables
    print("\n  Saving tables...")
    save_rupture_segments_table(lines_analyzed)

    print("\n  Done.\n")


if __name__ == "__main__":
    main()
