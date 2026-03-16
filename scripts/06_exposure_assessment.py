"""
06 - Exposure & Impact Assessment
Estimates shaking intensity, identifies affected administrative units,
and performs rupture proximity analysis.
"""

import sys
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from shapely.geometry import Point, MultiPoint
from shapely.ops import unary_union
from pyproj import Geod

from config import (
    USGS_DIR, MIMU_DIR, MENDELEY_DIR, FIGURES_DIR, TABLES_DIR,
    EVENT_LAT, EVENT_LON, EVENT_MAG,
    BBOX_MINLON, BBOX_MAXLON, BBOX_MINLAT, BBOX_MAXLAT,
    FIG_DPI, COLOR_RUPTURE, COLOR_MAINSHOCK, CMAP_INTENSITY,
    SAGAING_FAULT_PATH, COLOR_FAULT
)

geod = Geod(ellps="WGS84")


def load_sagaing_fault():
    """Load the Sagaing Fault trace GeoJSON."""
    if SAGAING_FAULT_PATH.exists():
        return gpd.read_file(SAGAING_FAULT_PATH)
    return None


def load_admin_boundaries():
    """Load MIMU admin boundaries."""
    admins = {}
    for level in ["admin1", "admin2", "admin3"]:
        path = MIMU_DIR / f"myanmar_{level}.gpkg"
        if path.exists():
            gdf = gpd.read_file(path)
            if gdf.crs is None:
                gdf = gdf.set_crs("EPSG:4326")
            admins[level] = gdf
            print(f"  Loaded {level}: {len(gdf)} features")
        else:
            print(f"  WARNING: {path.name} not found")
    return admins


def load_rupture_trace():
    """Load surface rupture traces (searches subdirectories)."""
    for pattern in ["*.gpkg", "*.shp"]:
        files = list(MENDELEY_DIR.rglob(pattern))
        files = [f for f in files if "processed" not in f.stem.lower()]
        if files:
            gdfs = [gpd.read_file(f) for f in files]
            combined = gpd.GeoDataFrame(pd.concat(gdfs, ignore_index=True))
            if combined.crs is None:
                combined = combined.set_crs("EPSG:4326")
            lines = combined[combined.geometry.geom_type.isin(["LineString", "MultiLineString"])]
            if not lines.empty:
                print(f"  Loaded rupture traces: {len(lines)} features")
                return lines
    print("  WARNING: No rupture trace data found")
    return None


def estimate_mmi_from_distance(mag, dist_km):
    """
    Estimate Modified Mercalli Intensity using an IPE.
    Based on Allen et al. (2012) active crustal IPE (simplified).
    MMI = c1 + c2*M + c3*log10(R) + c4*R
    """
    c1 = 2.085
    c2 = 1.428
    c3 = -1.402
    c4 = -0.00190
    R = np.maximum(dist_km, 1.0)  # Avoid log(0)
    mmi = c1 + c2 * mag + c3 * np.log10(R) + c4 * R
    return np.clip(mmi, 1.0, 12.0)


def create_intensity_grid(rupture_trace, grid_res=0.05):
    """Create a grid of estimated MMI values."""
    print("\n  Creating intensity grid...")

    lons = np.arange(BBOX_MINLON, BBOX_MAXLON, grid_res)
    lats = np.arange(BBOX_MINLAT, BBOX_MAXLAT, grid_res)
    lon_grid, lat_grid = np.meshgrid(lons, lats)

    mmi_grid = np.zeros_like(lon_grid)

    if rupture_trace is not None and not rupture_trace.empty:
        # Use distance from rupture trace (Rjb - Joyner-Boore distance)
        rupture_union = unary_union(rupture_trace.geometry)
        for i in range(lat_grid.shape[0]):
            for j in range(lat_grid.shape[1]):
                pt = Point(lon_grid[i, j], lat_grid[i, j])
                # Approximate distance in km (using planar for speed)
                dist_deg = pt.distance(rupture_union)
                dist_km = dist_deg * 111.0  # rough conversion
                mmi_grid[i, j] = estimate_mmi_from_distance(EVENT_MAG, dist_km)
    else:
        # Use epicentral distance
        for i in range(lat_grid.shape[0]):
            for j in range(lat_grid.shape[1]):
                _, _, dist = geod.inv(EVENT_LON, EVENT_LAT,
                                      lon_grid[i, j], lat_grid[i, j])
                dist_km = dist / 1000.0
                mmi_grid[i, j] = estimate_mmi_from_distance(EVENT_MAG, dist_km)

    print(f"  Grid: {lon_grid.shape}, MMI range: {mmi_grid.min():.1f} - {mmi_grid.max():.1f}")
    return lon_grid, lat_grid, mmi_grid


def assess_admin_impact(admins, rupture_trace, lon_grid, lat_grid, mmi_grid):
    """Assess impact on each administrative unit."""
    results = {}

    for level, gdf in admins.items():
        print(f"\n  Assessing {level} impact...")
        records = []

        # Find name column
        name_col = None
        for candidate in ["ST", "DT", "TS", "NAME", "name", "ST_PCODE", "DT_PCODE",
                          "TS_PCODE", "Name", "OBJECTID"]:
            if candidate in gdf.columns:
                name_col = candidate
                break
        if name_col is None:
            name_col = gdf.columns[0] if len(gdf.columns) > 1 else "id"

        for idx, row in gdf.iterrows():
            geom = row.geometry
            if geom is None or geom.is_empty:
                continue

            record = {"name": row.get(name_col, f"unit_{idx}")}

            # Add pcode if available
            for pc in ["ST_PCODE", "DT_PCODE", "TS_PCODE"]:
                if pc in gdf.columns:
                    record["pcode"] = row[pc]
                    break

            # Distance to epicenter
            centroid = geom.centroid
            _, _, dist = geod.inv(EVENT_LON, EVENT_LAT, centroid.x, centroid.y)
            record["dist_to_epicenter_km"] = dist / 1000.0

            # Distance to rupture trace
            if rupture_trace is not None and not rupture_trace.empty:
                rupture_union = unary_union(rupture_trace.geometry)
                dist_deg = geom.distance(rupture_union)
                record["dist_to_rupture_km"] = dist_deg * 111.0
                record["rupture_passes_through"] = geom.intersects(rupture_union)
            else:
                record["dist_to_rupture_km"] = None
                record["rupture_passes_through"] = None

            # Estimate maximum MMI within the admin unit
            bounds = geom.bounds
            lat_mask = (lat_grid >= bounds[1]) & (lat_grid <= bounds[3])
            lon_mask = (lon_grid >= bounds[0]) & (lon_grid <= bounds[2])
            mask = lat_mask & lon_mask
            if mask.any():
                mmi_vals = mmi_grid[mask]
                record["max_mmi"] = mmi_vals.max()
                record["mean_mmi"] = mmi_vals.mean()
            else:
                record["max_mmi"] = estimate_mmi_from_distance(
                    EVENT_MAG, record["dist_to_epicenter_km"])
                record["mean_mmi"] = record["max_mmi"]

            # Impact classification
            mmi = record["max_mmi"]
            if mmi >= 8:
                record["impact_level"] = "Severe"
            elif mmi >= 7:
                record["impact_level"] = "Heavy"
            elif mmi >= 6:
                record["impact_level"] = "Moderate"
            else:
                record["impact_level"] = "Light"

            records.append(record)

        results[level] = pd.DataFrame(records)
        # Summary
        df = results[level]
        print(f"    Total units: {len(df)}")
        for lev in ["Severe", "Heavy", "Moderate", "Light"]:
            count = len(df[df["impact_level"] == lev])
            if count > 0:
                print(f"    {lev}: {count}")

    return results


def rupture_buffer_analysis(admins, rupture_trace):
    """Buffer analysis around rupture trace."""
    if rupture_trace is None or rupture_trace.empty:
        print("  No rupture trace for buffer analysis")
        return None

    print("\n  === RUPTURE BUFFER ANALYSIS ===")
    rupture_union = unary_union(rupture_trace.geometry)

    buffer_distances_km = [1, 5, 10, 25, 50]
    buffer_results = []

    for dist_km in buffer_distances_km:
        # Approximate buffer in degrees
        buffer_deg = dist_km / 111.0
        buffer_geom = rupture_union.buffer(buffer_deg)

        record = {"buffer_km": dist_km}

        for level, gdf in admins.items():
            intersecting = gdf[gdf.geometry.intersects(buffer_geom)]
            record[f"{level}_count"] = len(intersecting)

        buffer_results.append(record)
        print(f"    {dist_km} km buffer: {record}")

    return pd.DataFrame(buffer_results)


def plot_intensity_map(admins, lon_grid, lat_grid, mmi_grid, rupture_trace, fault_gdf=None):
    """Plot estimated intensity contour map."""
    fig, ax = plt.subplots(figsize=(11, 15))

    # Admin boundaries
    if "admin1" in admins:
        admins["admin1"].plot(ax=ax, color="none", edgecolor="#999999", linewidth=0.8)

    # Intensity contours
    levels = [5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0]
    cf = ax.contourf(lon_grid, lat_grid, mmi_grid, levels=levels,
                     cmap=CMAP_INTENSITY, alpha=0.6, extend="both")
    plt.colorbar(cf, ax=ax, label="Estimated MMI", shrink=0.5)

    contour = ax.contour(lon_grid, lat_grid, mmi_grid, levels=[6, 7, 8, 9],
                         colors="black", linewidths=0.5, alpha=0.5)
    ax.clabel(contour, fmt="MMI %.0f", fontsize=8)

    # Sagaing Fault
    if fault_gdf is not None:
        fault_gdf.plot(ax=ax, color=COLOR_FAULT, linewidth=1.0, alpha=0.6, label="Sagaing Fault")

    # Rupture trace
    if rupture_trace is not None and not rupture_trace.empty:
        rupture_trace.plot(ax=ax, color=COLOR_RUPTURE, linewidth=2.5, label="Surface rupture")

    # Epicenter
    ax.plot(EVENT_LON, EVENT_LAT, "*", color=COLOR_MAINSHOCK, markersize=22,
            markeredgecolor="black", markeredgewidth=1.5, zorder=10, label="Epicenter")

    ax.set_xlim(BBOX_MINLON, BBOX_MAXLON)
    ax.set_ylim(BBOX_MINLAT, BBOX_MAXLAT)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Estimated Shaking Intensity (MMI)\n2025 Mw 7.9 Myanmar Earthquake")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "intensity_map.png", dpi=FIG_DPI, bbox_inches="tight")
    plt.close()
    print("  Saved: intensity_map.png")


def plot_impact_zonation(admins, impact_results, fault_gdf=None):
    """Plot admin units colored by impact level."""
    for level in ["admin1", "admin2"]:
        if level not in admins or level not in impact_results:
            continue

        fig, ax = plt.subplots(figsize=(11, 15))
        gdf = admins[level].copy()
        impact_df = impact_results[level]

        # Merge impact data
        name_col = impact_df.columns[0]  # "name"
        # Try to match by index
        gdf["impact_level"] = "Light"
        gdf["max_mmi"] = 0.0

        for i, (_, impact_row) in enumerate(impact_df.iterrows()):
            if i < len(gdf):
                gdf.loc[gdf.index[i], "impact_level"] = impact_row["impact_level"]
                gdf.loc[gdf.index[i], "max_mmi"] = impact_row["max_mmi"]

        color_map = {"Severe": "#d73027", "Heavy": "#fc8d59",
                     "Moderate": "#fee08b", "Light": "#d9ef8b"}
        gdf["color"] = gdf["impact_level"].map(color_map)

        gdf.plot(ax=ax, color=gdf["color"], edgecolor="black", linewidth=0.5)

        # Sagaing Fault
        if fault_gdf is not None:
            fault_gdf.plot(ax=ax, color=COLOR_FAULT, linewidth=1.0, alpha=0.6)

        # Legend
        patches = [mpatches.Patch(color=c, label=l) for l, c in color_map.items()]
        ax.legend(handles=patches, loc="lower right", title="Impact Level")

        ax.plot(EVENT_LON, EVENT_LAT, "*", color=COLOR_MAINSHOCK, markersize=20,
                markeredgecolor="black", markeredgewidth=1.5, zorder=10)

        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.set_title(f"Impact Zonation ({level.replace('admin', 'Admin Level ')})\n"
                     f"2025 Mw 7.9 Myanmar Earthquake")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        fig.savefig(FIGURES_DIR / f"impact_zonation_{level}.png", dpi=FIG_DPI, bbox_inches="tight")
        plt.close()
        print(f"  Saved: impact_zonation_{level}.png")


def plot_affected_bar(impact_results):
    """Bar chart of affected admin units by intensity level."""
    fig, axes = plt.subplots(1, len(impact_results), figsize=(6 * len(impact_results), 6),
                             squeeze=False)

    color_map = {"Severe": "#d73027", "Heavy": "#fc8d59",
                 "Moderate": "#fee08b", "Light": "#d9ef8b"}

    for i, (level, df) in enumerate(impact_results.items()):
        ax = axes[0, i]
        counts = df["impact_level"].value_counts()
        labels = ["Severe", "Heavy", "Moderate", "Light"]
        vals = [counts.get(l, 0) for l in labels]
        colors = [color_map[l] for l in labels]

        ax.bar(labels, vals, color=colors, edgecolor="black")
        ax.set_ylabel("Number of admin units")
        ax.set_title(f"{level.replace('admin', 'Admin Level ')}")

        for j, v in enumerate(vals):
            if v > 0:
                ax.text(j, v + 0.3, str(v), ha="center", fontweight="bold")

    plt.suptitle("Affected Administrative Units by Impact Level", fontsize=14)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "affected_regions_bar.png", dpi=FIG_DPI, bbox_inches="tight")
    plt.close()
    print("  Saved: affected_regions_bar.png")


def main():
    print("\n" + "=" * 60)
    print("  STEP 06: Exposure & Impact Assessment")
    print("=" * 60)

    # Load data
    admins = load_admin_boundaries()
    if not admins:
        print("  No admin boundary data. Run 02_fetch_mimu_data.py first.")
        return

    rupture_trace = load_rupture_trace()
    fault_gdf = load_sagaing_fault()

    # Create intensity grid
    lon_grid, lat_grid, mmi_grid = create_intensity_grid(rupture_trace)

    # Assess admin impact
    impact_results = assess_admin_impact(admins, rupture_trace, lon_grid, lat_grid, mmi_grid)

    # Rupture buffer analysis
    buffer_df = rupture_buffer_analysis(admins, rupture_trace)

    # Generate figures
    print("\n  Generating figures...")
    plot_intensity_map(admins, lon_grid, lat_grid, mmi_grid, rupture_trace, fault_gdf)
    plot_impact_zonation(admins, impact_results, fault_gdf)
    plot_affected_bar(impact_results)

    # Save tables
    print("\n  Saving tables...")
    for level, df in impact_results.items():
        path = TABLES_DIR / f"affected_{level}.csv"
        df.to_csv(path, index=False)
        print(f"  Saved: {path.name}")

    if buffer_df is not None:
        buffer_df.to_csv(TABLES_DIR / "rupture_buffer_stats.csv", index=False)
        print("  Saved: rupture_buffer_stats.csv")

    print("\n  Done.\n")


if __name__ == "__main__":
    main()
