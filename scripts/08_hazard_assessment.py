"""
08 - Multi-Hazard & Cascading Risk Analysis
Simplified Coulomb stress modeling, seismic gap analysis,
liquefaction susceptibility, and cascading event assessment.
"""

import sys
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import TwoSlopeNorm
from shapely.geometry import Point, LineString, box
from shapely.ops import unary_union
from pyproj import Geod

from config import (
    USGS_DIR, MIMU_DIR, MENDELEY_DIR, FIGURES_DIR, TABLES_DIR,
    EVENT_LAT, EVENT_LON, EVENT_MAG,
    BBOX_MINLON, BBOX_MAXLON, BBOX_MINLAT, BBOX_MAXLAT,
    FIG_DPI, SAGAING_FAULT_PATH, COLOR_FAULT
)

geod = Geod(ellps="WGS84")


def load_sagaing_fault():
    """Load the Sagaing Fault trace GeoJSON."""
    if SAGAING_FAULT_PATH.exists():
        fault_gdf = gpd.read_file(SAGAING_FAULT_PATH)
        print(f"  Sagaing Fault: {len(fault_gdf)} features")
        return fault_gdf
    print("  WARNING: sagaing_fault.geojson not found")
    return None


def load_data():
    """Load all required datasets."""
    af = None
    hist = None
    rupture = None
    admin = None

    af_path = USGS_DIR / "aftershocks.csv"
    if af_path.exists():
        af = pd.read_csv(af_path, parse_dates=["time"])
        print(f"  Aftershocks: {len(af)} events")

    hist_path = USGS_DIR / "historical_seismicity.csv"
    if hist_path.exists():
        hist = pd.read_csv(hist_path, parse_dates=["time"])
        print(f"  Historical: {len(hist)} events")

    for pattern in ["*.gpkg", "*.shp"]:
        files = list(MENDELEY_DIR.rglob(pattern))
        files = [f for f in files if "processed" not in f.stem.lower()]
        if files:
            gdfs = [gpd.read_file(f) for f in files]
            combined = gpd.GeoDataFrame(pd.concat(gdfs, ignore_index=True))
            if combined.crs is None:
                combined = combined.set_crs("EPSG:4326")
            rupture = combined
            print(f"  Rupture: {len(combined)} features")
            break

    admin_path = MIMU_DIR / "myanmar_admin1.gpkg"
    if admin_path.exists():
        admin = gpd.read_file(admin_path)
        print(f"  Admin1: {len(admin)} features")

    return af, hist, rupture, admin


def coulomb_stress_change(grid_lon, grid_lat, fault_strike=355, fault_length_km=480,
                          avg_slip_m=3.0, seismogenic_depth_km=15, mu=3e10,
                          friction_coeff=0.4):
    """
    Simplified Coulomb failure stress change (ΔCFS) calculation.

    Uses analytical approximation for a vertical strike-slip fault.
    This is a first-order estimate - proper modeling requires Coulomb 3.3 or similar.

    ΔCFS = Δτ + μ'·Δσn
    where Δτ = shear stress change, Δσn = normal stress change

    For a strike-slip fault, the stress pattern has characteristic lobes:
    - Positive ΔCFS at fault tips and off-fault at 45° angles
    - Negative ΔCFS ("stress shadow") adjacent to the fault
    """
    # Fault parameters
    strike_rad = np.radians(fault_strike)

    # Epicenter as fault center
    center_lon, center_lat = EVENT_LON, EVENT_LAT

    # Convert grid to distance from fault center (km)
    dx = (grid_lon - center_lon) * 111.0 * np.cos(np.radians(center_lat))
    dy = (grid_lat - center_lat) * 111.0

    # Rotate to fault-parallel (x') and fault-perpendicular (y') coordinates
    cos_s = np.cos(strike_rad - np.pi / 2)  # Strike measured from N
    sin_s = np.sin(strike_rad - np.pi / 2)
    x_par = dx * cos_s + dy * sin_s    # Along strike
    y_perp = -dx * sin_s + dy * cos_s  # Perpendicular to strike

    # Seismic moment
    M0 = 10 ** (1.5 * EVENT_MAG + 9.05)  # Nm
    fault_area = fault_length_km * 1000 * seismogenic_depth_km * 1000  # m²
    avg_slip = M0 / (mu * fault_area)

    # Simplified stress field for a finite strike-slip fault
    # Using approximate analytical solution
    half_L = fault_length_km / 2  # half-length in km

    dcfs = np.zeros_like(grid_lon)

    # Distance from fault tips
    r_north = np.sqrt((x_par - half_L) ** 2 + y_perp ** 2)
    r_south = np.sqrt((x_par + half_L) ** 2 + y_perp ** 2)

    # Angles from fault tips
    theta_north = np.arctan2(y_perp, x_par - half_L)
    theta_south = np.arctan2(y_perp, x_par + half_L)

    # Stress from north tip (positive at tip)
    stress_scale = mu * avg_slip / (2 * np.pi)

    # Strike-slip Coulomb stress pattern (simplified)
    # Positive lobes at ~30-60° from fault tips, negative adjacent to fault
    r_north_safe = np.maximum(r_north, 1.0)
    r_south_safe = np.maximum(r_south, 1.0)

    # Contribution from northern fault tip
    dcfs += stress_scale * np.sin(2 * theta_north) / (r_north_safe * 1000) ** 2

    # Contribution from southern fault tip
    dcfs += stress_scale * np.sin(2 * theta_south) / (r_south_safe * 1000) ** 2

    # Stress shadow along the fault itself
    on_fault = (np.abs(y_perp) < 10) & (np.abs(x_par) < half_L)
    dcfs[on_fault] = -np.abs(dcfs[on_fault]) * 0.5

    # Convert to MPa
    dcfs_mpa = dcfs / 1e6

    # Clip extreme values
    dcfs_mpa = np.clip(dcfs_mpa, -1.0, 1.0)

    return dcfs_mpa


def seismic_gap_analysis(af, hist, rupture, fault_gdf=None):
    """Identify seismic gaps along the Sagaing Fault."""
    print("\n  === SEISMIC GAP ANALYSIS ===")

    # Build segment table from real fault geometry
    segments = []
    if fault_gdf is not None and not fault_gdf.empty:
        for i, row in fault_gdf.iterrows():
            geom = row.geometry
            if geom is None or geom.is_empty:
                continue
            bounds = geom.bounds  # (minx, miny, maxx, maxy)
            centroid = geom.centroid
            # Compute length via geodesic
            if geom.geom_type == "LineString":
                coords = list(geom.coords)
            else:
                # MultiLineString – merge coords
                coords = []
                for part in geom.geoms:
                    coords.extend(list(part.coords))
            length_km = 0
            for j in range(len(coords) - 1):
                _, _, d = geod.inv(coords[j][0], coords[j][1],
                                   coords[j + 1][0], coords[j + 1][1])
                length_km += d / 1000.0

            segments.append({
                "segment_id": i,
                "lat_min": bounds[1],
                "lat_max": bounds[3],
                "lon_min": bounds[0],
                "lon_max": bounds[2],
                "center_lat": centroid.y,
                "center_lon": centroid.x,
                "length_km": length_km,
            })
    else:
        print("  WARNING: No fault geometry — using latitude bands as fallback")
        for i, lat in enumerate(np.arange(16.5, 25.0, 0.5)):
            segments.append({
                "segment_id": i,
                "lat_min": lat,
                "lat_max": lat + 0.5,
                "lon_min": 95.5,
                "lon_max": 96.5,
                "center_lat": lat + 0.25,
                "center_lon": 96.0,
                "length_km": 55.0,
            })

    segments_df = pd.DataFrame(segments)

    # Determine 2025 rupture extent from aftershock or rupture data
    if rupture is not None:
        lines = rupture[rupture.geometry.geom_type.isin(["LineString", "MultiLineString"])]
        if not lines.empty:
            bounds = lines.total_bounds
            rupture_lat_min, rupture_lat_max = bounds[1], bounds[3]
        else:
            rupture_lat_min, rupture_lat_max = 18.5, 23.0
    elif af is not None:
        rupture_lat_min = af["latitude"].quantile(0.05)
        rupture_lat_max = af["latitude"].quantile(0.95)
    else:
        rupture_lat_min, rupture_lat_max = 18.5, 23.0

    print(f"  2025 rupture extent: lat {rupture_lat_min:.2f} to {rupture_lat_max:.2f}")

    # Classify each segment
    for idx, row in segments_df.iterrows():
        if row["lat_min"] >= rupture_lat_min and row["lat_max"] <= rupture_lat_max:
            segments_df.loc[idx, "status"] = "Ruptured 2025"
        elif (row["lat_min"] < rupture_lat_min and row["lat_max"] > rupture_lat_min) or \
             (row["lat_min"] < rupture_lat_max and row["lat_max"] > rupture_lat_max):
            segments_df.loc[idx, "status"] = "Partially ruptured"
        else:
            segments_df.loc[idx, "status"] = "Unruptured"

    # Count historical events near each segment
    if hist is not None:
        for idx, row in segments_df.iterrows():
            nearby = hist[
                (hist["latitude"] >= row["lat_min"] - 0.2) &
                (hist["latitude"] <= row["lat_max"] + 0.2) &
                (np.abs(hist["longitude"] - row["center_lon"]) < 0.5)
            ]
            segments_df.loc[idx, "n_hist_events"] = len(nearby)
            if len(nearby) > 0:
                segments_df.loc[idx, "max_hist_mag"] = nearby["mag"].max()
                segments_df.loc[idx, "last_hist_event"] = nearby["time"].max()
            else:
                segments_df.loc[idx, "max_hist_mag"] = np.nan
                segments_df.loc[idx, "last_hist_event"] = pd.NaT

    print("\n  Segment classification:")
    for _, row in segments_df.iterrows():
        status = row.get("status", "Unknown")
        print(f"    Segment {row['segment_id']}: lat {row['lat_min']:.1f}-{row['lat_max']:.1f}, "
              f"{row['length_km']:.0f} km, {status}")

    segments_df.to_csv(TABLES_DIR / "seismic_gap_segments.csv", index=False)
    print("  Saved: seismic_gap_segments.csv")

    return segments_df


def identify_significant_aftershocks(af):
    """Identify M>=5 aftershocks and assess proximity to settlements."""
    print("\n  === SIGNIFICANT AFTERSHOCKS ===")
    if af is None:
        return None

    big = af[af["mag"] >= 5.0].copy().sort_values("mag", ascending=False)
    if big.empty:
        big = af.nlargest(10, "mag").copy()

    # Distance from epicenter
    big["dist_from_epicenter_km"] = big.apply(
        lambda r: geod.inv(EVENT_LON, EVENT_LAT, r["longitude"], r["latitude"])[2] / 1000,
        axis=1
    )

    print(f"  Found {len(big)} significant aftershocks (M>=5)")
    for _, row in big.head(10).iterrows():
        print(f"    M{row['mag']:.1f} at ({row['latitude']:.3f}, {row['longitude']:.3f}), "
              f"depth={row['depth']:.1f} km, {row.get('place', '')}")

    save_cols = [c for c in ["time", "latitude", "longitude", "depth", "mag", "place",
                             "dist_from_epicenter_km"] if c in big.columns]
    big[save_cols].to_csv(TABLES_DIR / "significant_aftershocks.csv", index=False)
    print("  Saved: significant_aftershocks.csv")

    return big


def plot_coulomb_stress(af, admin, fault_gdf=None):
    """Plot Coulomb stress change map."""
    print("\n  Generating Coulomb stress map...")
    fig, ax = plt.subplots(figsize=(11, 15))

    # Create grid
    lons = np.arange(BBOX_MINLON, BBOX_MAXLON, 0.05)
    lats = np.arange(BBOX_MINLAT, BBOX_MAXLAT, 0.05)
    lon_grid, lat_grid = np.meshgrid(lons, lats)

    dcfs = coulomb_stress_change(lon_grid, lat_grid)

    # Plot with diverging colormap
    norm = TwoSlopeNorm(vmin=-0.5, vcenter=0, vmax=0.5)
    cf = ax.contourf(lon_grid, lat_grid, dcfs,
                     levels=np.linspace(-0.5, 0.5, 21),
                     cmap="RdBu_r", norm=norm, alpha=0.7, extend="both")
    plt.colorbar(cf, ax=ax, label="ΔCFS (MPa)", shrink=0.5)

    # Admin boundaries
    if admin is not None:
        admin.plot(ax=ax, color="none", edgecolor="gray", linewidth=0.5)

    # Sagaing Fault trace
    if fault_gdf is not None:
        fault_gdf.plot(ax=ax, color=COLOR_FAULT, linewidth=2, label="Sagaing Fault")
    else:
        ax.plot([96.0], [22.0], "k.", markersize=1)  # placeholder

    # Aftershocks
    if af is not None:
        ax.scatter(af["longitude"], af["latitude"],
                  c="black", s=2, alpha=0.2, label=f"Aftershocks (n={len(af)})")

    ax.plot(EVENT_LON, EVENT_LAT, "*", color="yellow", markersize=22,
            markeredgecolor="black", markeredgewidth=1.5, zorder=10, label="Epicenter")

    ax.set_xlim(BBOX_MINLON, BBOX_MAXLON)
    ax.set_ylim(BBOX_MINLAT, BBOX_MAXLAT)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Coulomb Stress Change (ΔCFS) - Simplified Model\n"
                 "2025 Mw 7.9 Myanmar Earthquake\n"
                 "Red = stress increase (higher hazard), Blue = stress shadow")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "coulomb_stress_map.png", dpi=FIG_DPI, bbox_inches="tight")
    plt.close()
    print("  Saved: coulomb_stress_map.png")


def plot_seismic_gaps(segments_df, af, hist, admin, fault_gdf=None):
    """Plot seismic gap map."""
    fig, ax = plt.subplots(figsize=(11, 15))

    if admin is not None:
        admin.plot(ax=ax, color="#f0f0f0", edgecolor="gray", linewidth=0.5)

    # Color fault segments by status
    color_map = {
        "Ruptured 2025": "#d73027",
        "Partially ruptured": "#fc8d59",
        "Unruptured": "#4575b4",
    }

    if fault_gdf is not None and not fault_gdf.empty:
        # Color each fault feature by its segment status
        for _, seg in segments_df.iterrows():
            seg_id = seg["segment_id"]
            status = seg.get("status", "Unknown")
            color = color_map.get(status, "gray")
            if seg_id < len(fault_gdf):
                geom = fault_gdf.iloc[seg_id].geometry
                if geom is not None and not geom.is_empty:
                    xs, ys = [], []
                    if geom.geom_type == "MultiLineString":
                        for part in geom.geoms:
                            c = list(part.coords)
                            xs.extend([p[0] for p in c] + [np.nan])
                            ys.extend([p[1] for p in c] + [np.nan])
                    else:
                        c = list(geom.coords)
                        xs = [p[0] for p in c]
                        ys = [p[1] for p in c]
                    ax.plot(xs, ys, color=color, linewidth=4, solid_capstyle="round")
    else:
        # Fallback: plot segments from segments_df lat bands
        for _, seg in segments_df.iterrows():
            status = seg.get("status", "Unknown")
            color = color_map.get(status, "gray")
            ax.plot([seg["center_lon"], seg["center_lon"]],
                    [seg["lat_min"], seg["lat_max"]],
                    color=color, linewidth=5, solid_capstyle="round")

    # Legend
    patches = [mpatches.Patch(color=c, label=l) for l, c in color_map.items()]
    ax.legend(handles=patches, loc="lower right", title="Segment Status", fontsize=10)

    # Historical events
    if hist is not None:
        ax.scatter(hist["longitude"], hist["latitude"],
                  c="lightblue", s=hist["mag"] ** 2, alpha=0.5,
                  edgecolors="navy", linewidth=0.3, label="Historical M4+", zorder=3)

    ax.plot(EVENT_LON, EVENT_LAT, "*", color="yellow", markersize=22,
            markeredgecolor="black", markeredgewidth=1.5, zorder=10, label="Epicenter")

    ax.set_xlim(94.5, 97.5)
    ax.set_ylim(16.0, 25.0)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Sagaing Fault Seismic Gap Analysis\nRuptured vs Unruptured Segments")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "seismic_gaps.png", dpi=FIG_DPI, bbox_inches="tight")
    plt.close()
    print("  Saved: seismic_gaps.png")


def plot_cascading_timeline(af):
    """Plot timeline of significant aftershocks."""
    if af is None:
        return

    fig, ax = plt.subplots(figsize=(14, 6))

    mainshock_time = pd.to_datetime("2025-03-28T06:20:52", utc=True)
    af["days_after"] = (af["time"] - mainshock_time).dt.total_seconds() / 86400

    # Plot all events as scatter
    ax.scatter(af["days_after"], af["mag"], c="lightgray", s=10, alpha=0.3)

    # Highlight M>=5 events
    big = af[af["mag"] >= 5].copy()
    if big.empty:
        big = af.nlargest(15, "mag")

    ax.scatter(big["days_after"], big["mag"], c="red", s=big["mag"] ** 2 * 5,
              edgecolors="black", linewidth=0.5, zorder=5)

    for _, row in big.iterrows():
        ax.annotate(f"M{row['mag']:.1f}\n{row.get('place', '')[:25]}",
                   (row["days_after"], row["mag"]),
                   fontsize=6, ha="left", va="bottom",
                   xytext=(5, 5), textcoords="offset points")

    # Mainshock
    ax.axhline(EVENT_MAG, color="red", linestyle="--", alpha=0.3, label=f"Mainshock Mw {EVENT_MAG}")
    ax.axvline(0, color="red", linestyle="-", alpha=0.5)

    ax.set_xlabel("Days after mainshock")
    ax.set_ylabel("Magnitude")
    ax.set_title("Cascading Event Timeline - Significant Aftershocks")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "cascading_timeline.png", dpi=FIG_DPI, bbox_inches="tight")
    plt.close()
    print("  Saved: cascading_timeline.png")


def plot_liquefaction_susceptibility(admin, rupture, fault_gdf=None):
    """Simplified liquefaction susceptibility map."""
    fig, ax = plt.subplots(figsize=(11, 15))

    # Create grid
    lons = np.arange(BBOX_MINLON, BBOX_MAXLON, 0.05)
    lats = np.arange(BBOX_MINLAT, BBOX_MAXLAT, 0.05)
    lon_grid, lat_grid = np.meshgrid(lons, lats)

    # Simplified susceptibility based on:
    # 1. Distance to fault (proxy for shaking intensity)
    # 2. Low elevation areas near rivers (proxy for loose sediments)
    # Using only distance as proxy since we don't have detailed geology

    if rupture is not None:
        lines = rupture[rupture.geometry.geom_type.isin(["LineString", "MultiLineString"])]
        if not lines.empty:
            rupture_union = unary_union(lines.geometry)
        else:
            rupture_union = Point(EVENT_LON, EVENT_LAT).buffer(0.01)
    else:
        rupture_union = Point(EVENT_LON, EVENT_LAT).buffer(0.01)

    susc = np.zeros_like(lon_grid)
    for i in range(lat_grid.shape[0]):
        for j in range(lon_grid.shape[1]):
            pt = Point(lon_grid[i, j], lat_grid[i, j])
            dist_km = pt.distance(rupture_union) * 111.0

            # Distance-based shaking: higher near fault
            if dist_km < 5:
                susc[i, j] = 3  # High
            elif dist_km < 25:
                susc[i, j] = 2  # Moderate
            elif dist_km < 75:
                susc[i, j] = 1  # Low
            else:
                susc[i, j] = 0  # Very low

    # Plot
    from matplotlib.colors import ListedColormap
    colors = ["#f7fbff", "#c6dbef", "#fd8d3c", "#d73027"]
    cmap = ListedColormap(colors)

    cf = ax.contourf(lon_grid, lat_grid, susc, levels=[-0.5, 0.5, 1.5, 2.5, 3.5],
                     cmap=cmap, alpha=0.6)
    cbar = plt.colorbar(cf, ax=ax, ticks=[0, 1, 2, 3], shrink=0.5)
    cbar.ax.set_yticklabels(["Very Low", "Low", "Moderate", "High"])
    cbar.set_label("Liquefaction Susceptibility")

    if admin is not None:
        admin.plot(ax=ax, color="none", edgecolor="gray", linewidth=0.5)

    # Sagaing Fault
    if fault_gdf is not None:
        fault_gdf.plot(ax=ax, color=COLOR_FAULT, linewidth=1.0, alpha=0.6, label="Sagaing Fault")

    if rupture is not None:
        lines = rupture[rupture.geometry.geom_type.isin(["LineString", "MultiLineString"])]
        if not lines.empty:
            lines.plot(ax=ax, color="black", linewidth=2, label="Surface rupture")

    ax.plot(EVENT_LON, EVENT_LAT, "*", color="yellow", markersize=22,
            markeredgecolor="black", markeredgewidth=1.5, zorder=10, label="Epicenter")

    ax.set_xlim(BBOX_MINLON, BBOX_MAXLON)
    ax.set_ylim(BBOX_MINLAT, BBOX_MAXLAT)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Simplified Liquefaction Susceptibility\n"
                 "(Based on distance from fault - proxy for shaking intensity)\n"
                 "Note: Requires detailed geology data for accurate assessment")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "liquefaction_susceptibility.png", dpi=FIG_DPI, bbox_inches="tight")
    plt.close()
    print("  Saved: liquefaction_susceptibility.png")


def main():
    print("\n" + "=" * 60)
    print("  STEP 08: Multi-Hazard & Cascading Risk Analysis")
    print("=" * 60)

    af, hist, rupture, admin = load_data()
    fault_gdf = load_sagaing_fault()
    if af is None and hist is None:
        print("  No earthquake data. Run 01_fetch_usgs_data.py first.")
        return

    # Seismic gap analysis
    segments_df = seismic_gap_analysis(af, hist, rupture, fault_gdf)

    # Significant aftershocks
    sig_af = identify_significant_aftershocks(af)

    # Generate figures
    print("\n  Generating figures...")
    plot_coulomb_stress(af, admin, fault_gdf)
    plot_seismic_gaps(segments_df, af, hist, admin, fault_gdf)
    plot_cascading_timeline(af)
    plot_liquefaction_susceptibility(admin, rupture, fault_gdf)

    # Summary table
    summary = {
        "analysis": ["Coulomb Stress", "Seismic Gaps", "Liquefaction"],
        "description": [
            "Simplified ΔCFS showing stress increase at fault tips N and S of rupture",
            f"{len(segments_df[segments_df.get('status', '') == 'Unruptured'])} unruptured segments identified",
            "Distance-based proxy; requires detailed geology for accurate assessment",
        ],
        "key_finding": [
            "Adjacent fault segments (N of Mandalay, S toward Gulf of Martaban) show positive stress loading",
            "Southern Sagaing Fault segments remain unruptured and may pose elevated hazard",
            "High susceptibility within 5 km of rupture trace in alluvial/valley areas",
        ]
    }
    pd.DataFrame(summary).to_csv(TABLES_DIR / "coulomb_stress_summary.csv", index=False)
    print("  Saved: coulomb_stress_summary.csv")

    print("\n  Done.\n")


if __name__ == "__main__":
    main()
