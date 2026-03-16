"""
05 - Seismicity & Aftershock Analysis
Analyzes aftershock patterns, Gutenberg-Richter statistics, Omori decay,
depth distributions, and historical seismicity comparison.
"""

import sys
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.colors import Normalize, LogNorm
from datetime import datetime, timedelta
from scipy.optimize import curve_fit
from sklearn.cluster import DBSCAN
from pyproj import Geod

from config import (
    USGS_DIR, MIMU_DIR, FIGURES_DIR, TABLES_DIR,
    EVENT_LAT, EVENT_LON, EVENT_DATE, EVENT_MAG,
    FIG_DPI, CMAP_SEISMICITY, CMAP_DEPTH,
    COLOR_MAINSHOCK, COLOR_AFTERSHOCK, COLOR_HISTORICAL,
    SAGAING_FAULT_PATH, COLOR_FAULT
)

geod = Geod(ellps="WGS84")


def load_sagaing_fault():
    """Load the Sagaing Fault trace GeoJSON."""
    if SAGAING_FAULT_PATH.exists():
        return gpd.read_file(SAGAING_FAULT_PATH)
    return None


def plot_fault_on_ax(ax, fault_gdf, label=True):
    """Overlay Sagaing Fault trace on a matplotlib axes."""
    if fault_gdf is not None:
        fault_gdf.plot(ax=ax, color=COLOR_FAULT, linewidth=1.0, alpha=0.6,
                       label="Sagaing Fault" if label else None)


def load_data():
    """Load earthquake catalogs."""
    aftershocks = None
    historical = None

    af_path = USGS_DIR / "aftershocks.csv"
    if af_path.exists():
        aftershocks = pd.read_csv(af_path, parse_dates=["time"])
        print(f"  Aftershocks loaded: {len(aftershocks)} events")
    else:
        print(f"  WARNING: {af_path} not found. Run 01_fetch_usgs_data.py first.")

    hist_path = USGS_DIR / "historical_seismicity.csv"
    if hist_path.exists():
        historical = pd.read_csv(hist_path, parse_dates=["time"])
        print(f"  Historical loaded: {len(historical)} events")

    return aftershocks, historical


def compute_distances(df):
    """Add distance columns to dataframe."""
    dists = []
    along = []
    for _, row in df.iterrows():
        _, _, d = geod.inv(EVENT_LON, EVENT_LAT, row["longitude"], row["latitude"])
        dists.append(d / 1000.0)
        # Along-strike (N-S approximate)
        az, _, _ = geod.inv(EVENT_LON, EVENT_LAT, row["longitude"], row["latitude"])
        along.append((d / 1000.0) * np.cos(np.radians(az - 355)))
    df["dist_km"] = dists
    df["along_strike_km"] = along
    return df


def aftershock_spatial_analysis(af):
    """Analyze spatial distribution of aftershocks."""
    print("\n  === AFTERSHOCK SPATIAL ANALYSIS ===")
    print(f"  Aftershock zone extent:")
    print(f"    Lat: {af['latitude'].min():.3f} to {af['latitude'].max():.3f}")
    print(f"    Lon: {af['longitude'].min():.3f} to {af['longitude'].max():.3f}")

    # Distance stats
    print(f"    Max distance from epicenter: {af['dist_km'].max():.1f} km")
    print(f"    Mean distance: {af['dist_km'].mean():.1f} km")

    # Along-strike extent
    print(f"    Along-strike extent: {af['along_strike_km'].min():.1f} to {af['along_strike_km'].max():.1f} km")
    total_extent = af["along_strike_km"].max() - af["along_strike_km"].min()
    print(f"    Total along-strike length: {total_extent:.1f} km")

    # DBSCAN clustering
    print("\n  DBSCAN Clustering:")
    coords = af[["latitude", "longitude"]].values
    # Convert to approximate km for eps parameter
    coords_km = coords.copy()
    coords_km[:, 0] *= 111.0  # lat to km
    coords_km[:, 1] *= 111.0 * np.cos(np.radians(coords[:, 0].mean()))

    db = DBSCAN(eps=15, min_samples=5).fit(coords_km)
    af["cluster"] = db.labels_
    n_clusters = len(set(db.labels_)) - (1 if -1 in db.labels_ else 0)
    n_noise = (db.labels_ == -1).sum()
    print(f"    Clusters found: {n_clusters}")
    print(f"    Noise points: {n_noise}")

    for cid in range(n_clusters):
        cluster = af[af["cluster"] == cid]
        print(f"    Cluster {cid}: {len(cluster)} events, "
              f"center=({cluster['latitude'].mean():.3f}, {cluster['longitude'].mean():.3f}), "
              f"mag range={cluster['mag'].min():.1f}-{cluster['mag'].max():.1f}")

    return af


def omori_analysis(af):
    """Fit modified Omori law to aftershock rate decay."""
    print("\n  === OMORI LAW ANALYSIS ===")

    mainshock_time = pd.to_datetime(EVENT_DATE, utc=True)
    af["days_after"] = (af["time"] - mainshock_time).dt.total_seconds() / 86400.0
    af = af[af["days_after"] > 0].copy()

    # Bin into time windows (logarithmic)
    max_days = af["days_after"].max()
    bin_edges = np.logspace(np.log10(0.01), np.log10(max_days + 1), 50)
    counts, _ = np.histogram(af["days_after"], bins=bin_edges)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    bin_widths = np.diff(bin_edges)
    rates = counts / bin_widths  # events per day

    # Filter out zero-rate bins
    mask = rates > 0
    t_fit = bin_centers[mask]
    r_fit = rates[mask]

    # Modified Omori law: n(t) = K / (t + c)^p
    def omori(t, K, c, p):
        return K / (t + c) ** p

    K_est, c_est, p_est = 100.0, 0.1, 1.0
    try:
        popt, pcov = curve_fit(omori, t_fit, r_fit, p0=[K_est, c_est, p_est],
                               maxfev=10000, bounds=([0, 0.001, 0.1], [1e6, 100, 3.0]))
        K, c, p = popt
        perr = np.sqrt(np.diag(pcov))
        print(f"  Modified Omori parameters:")
        print(f"    K = {K:.2f} ± {perr[0]:.2f}")
        print(f"    c = {c:.4f} ± {perr[1]:.4f}")
        print(f"    p = {p:.3f} ± {perr[2]:.3f}")

        # Save parameters
        omori_df = pd.DataFrame({
            "parameter": ["K", "c", "p"],
            "value": [K, c, p],
            "uncertainty": perr,
        })
        omori_df.to_csv(TABLES_DIR / "omori_parameters.csv", index=False)

        return af, t_fit, r_fit, popt
    except Exception as e:
        print(f"  Omori fit failed: {e}")
        return af, t_fit, r_fit, None


def gutenberg_richter(af):
    """Compute Gutenberg-Richter frequency-magnitude distribution."""
    print("\n  === GUTENBERG-RICHTER ANALYSIS ===")

    mags = af["mag"].dropna().values
    mags = mags[np.isfinite(mags)]

    # Magnitude bins
    mag_min = np.floor(mags.min() * 10) / 10
    mag_max = np.ceil(mags.max() * 10) / 10
    bins = np.arange(mag_min, mag_max + 0.1, 0.1)
    bin_centers = bins[:-1] + 0.05

    # Incremental and cumulative counts
    incr_counts, _ = np.histogram(mags, bins=bins)
    cum_counts = np.array([np.sum(mags >= m) for m in bin_centers])

    # Magnitude of completeness (Mc) - maximum curvature method
    mc_idx = np.argmax(incr_counts)
    Mc = bin_centers[mc_idx]
    print(f"  Magnitude of completeness (Mc): {Mc:.1f}")

    # Fit G-R relation for M >= Mc
    mask = (bin_centers >= Mc) & (cum_counts > 0)
    m_fit = bin_centers[mask]
    n_fit = cum_counts[mask]
    log_n = np.log10(n_fit)

    try:
        coeffs = np.polyfit(m_fit, log_n, 1)
        b_value = -coeffs[0]
        a_value = coeffs[1]
        print(f"  a-value: {a_value:.2f}")
        print(f"  b-value: {b_value:.2f}")

        # Save
        gr_df = pd.DataFrame({
            "parameter": ["Mc", "a", "b", "N_total"],
            "value": [Mc, a_value, b_value, len(mags)],
        })
        gr_df.to_csv(TABLES_DIR / "gutenberg_richter.csv", index=False)

        return bin_centers, incr_counts, cum_counts, Mc, a_value, b_value
    except Exception as e:
        print(f"  G-R fit failed: {e}")
        return bin_centers, incr_counts, cum_counts, Mc, None, None


def plot_aftershock_map(af, fault_gdf=None):
    """Map of aftershocks colored by magnitude."""
    fig, ax = plt.subplots(figsize=(10, 14))

    # Load admin boundaries
    admin_path = MIMU_DIR / "myanmar_admin1.gpkg"
    if admin_path.exists():
        admin = gpd.read_file(admin_path)
        admin.plot(ax=ax, color="none", edgecolor="#CCCCCC", linewidth=0.5)

    plot_fault_on_ax(ax, fault_gdf)

    scatter = ax.scatter(af["longitude"], af["latitude"],
                        c=af["mag"], cmap=CMAP_SEISMICITY,
                        s=af["mag"] ** 2 * 2, alpha=0.6,
                        edgecolors="black", linewidth=0.2)
    plt.colorbar(scatter, ax=ax, label="Magnitude", shrink=0.5)

    ax.plot(EVENT_LON, EVENT_LAT, "*", color=COLOR_MAINSHOCK, markersize=22,
            markeredgecolor="black", markeredgewidth=1.5, zorder=10, label="Epicenter (Mw 7.7)")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Aftershock Distribution\n2025 Mw 7.9 Myanmar Earthquake")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "aftershock_map.png", dpi=FIG_DPI, bbox_inches="tight")
    plt.close()
    print("  Saved: aftershock_map.png")


def plot_omori(t_fit, r_fit, popt):
    """Plot Omori decay."""
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(t_fit, r_fit, c=COLOR_AFTERSHOCK, s=20, alpha=0.7, label="Observed rate")

    if popt is not None:
        K, c, p = popt
        t_model = np.logspace(np.log10(t_fit.min()), np.log10(t_fit.max()), 200)
        r_model = K / (t_model + c) ** p
        ax.plot(t_model, r_model, "b-", linewidth=2,
                label=f"Omori fit: K={K:.1f}, c={c:.3f}, p={p:.2f}")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Days after mainshock")
    ax.set_ylabel("Aftershock rate (events/day)")
    ax.set_title("Aftershock Rate Decay - Modified Omori Law")
    ax.legend()
    ax.grid(True, alpha=0.3, which="both")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "omori_decay.png", dpi=FIG_DPI, bbox_inches="tight")
    plt.close()
    print("  Saved: omori_decay.png")


def plot_gutenberg_richter(bin_centers, incr, cum, Mc, a, b):
    """Plot frequency-magnitude distribution."""
    fig, ax = plt.subplots(figsize=(10, 7))

    mask = cum > 0
    ax.scatter(bin_centers[mask], cum[mask], c="blue", s=30, label="Cumulative (observed)", zorder=5)

    mask2 = incr > 0
    ax.bar(bin_centers[mask2], incr[mask2], width=0.08, alpha=0.4, color="gray", label="Incremental")

    if a is not None and b is not None:
        m_line = np.linspace(Mc, bin_centers.max(), 50)
        n_line = 10 ** (a - b * m_line)
        ax.plot(m_line, n_line, "r-", linewidth=2,
                label=f"G-R fit: log₁₀N = {a:.2f} - {b:.2f}M")

    ax.axvline(Mc, color="green", linestyle="--", alpha=0.7, label=f"Mc = {Mc:.1f}")
    ax.set_yscale("log")
    ax.set_xlabel("Magnitude")
    ax.set_ylabel("Number of events")
    ax.set_title("Gutenberg-Richter Frequency-Magnitude Distribution")
    ax.legend()
    ax.grid(True, alpha=0.3, which="both")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "gutenberg_richter.png", dpi=FIG_DPI, bbox_inches="tight")
    plt.close()
    print("  Saved: gutenberg_richter.png")


def plot_depth_analysis(af):
    """Depth distribution and cross-sections."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    # Depth histogram
    ax = axes[0, 0]
    af["depth"].dropna().hist(bins=40, ax=ax, color="steelblue", edgecolor="black", alpha=0.7)
    ax.set_xlabel("Depth (km)")
    ax.set_ylabel("Number of events")
    ax.set_title("Depth Distribution")
    ax.invert_xaxis()

    # Depth vs along-strike distance
    ax = axes[0, 1]
    scatter = ax.scatter(af["along_strike_km"], af["depth"],
                        c=af["mag"], cmap=CMAP_SEISMICITY, s=af["mag"] ** 2,
                        alpha=0.5, edgecolors="black", linewidth=0.2)
    ax.invert_yaxis()
    ax.set_xlabel("Along-strike distance (km)\n← South | North →")
    ax.set_ylabel("Depth (km)")
    ax.set_title("Depth vs Along-Strike Distance")
    plt.colorbar(scatter, ax=ax, label="Magnitude", shrink=0.7)

    # Longitude vs Depth (E-W cross-section)
    ax = axes[1, 0]
    scatter = ax.scatter(af["longitude"], af["depth"],
                        c=af["mag"], cmap=CMAP_SEISMICITY, s=af["mag"] ** 2,
                        alpha=0.5, edgecolors="black", linewidth=0.2)
    ax.invert_yaxis()
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Depth (km)")
    ax.set_title("E-W Depth Cross-Section")

    # Latitude vs Depth (N-S cross-section)
    ax = axes[1, 1]
    scatter = ax.scatter(af["latitude"], af["depth"],
                        c=af["mag"], cmap=CMAP_SEISMICITY, s=af["mag"] ** 2,
                        alpha=0.5, edgecolors="black", linewidth=0.2)
    ax.invert_yaxis()
    ax.set_xlabel("Latitude")
    ax.set_ylabel("Depth (km)")
    ax.set_title("N-S Depth Cross-Section")

    plt.suptitle("Depth Analysis - 2025 Myanmar Earthquake Aftershocks", fontsize=14, y=1.01)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "depth_cross_sections.png", dpi=FIG_DPI, bbox_inches="tight")
    plt.close()
    print("  Saved: depth_cross_sections.png")


def plot_spacetime(af):
    """Space-time diagram: latitude vs time."""
    fig, ax = plt.subplots(figsize=(14, 8))

    scatter = ax.scatter(af["time"], af["latitude"],
                        c=af["mag"], cmap=CMAP_SEISMICITY,
                        s=af["mag"] ** 2 * 3, alpha=0.6,
                        edgecolors="black", linewidth=0.2)
    plt.colorbar(scatter, ax=ax, label="Magnitude", shrink=0.7)

    mainshock_time = pd.to_datetime(EVENT_DATE, utc=True)
    ax.axhline(EVENT_LAT, color="gray", linestyle="--", alpha=0.5)
    ax.axvline(mainshock_time, color="gray", linestyle="--", alpha=0.5)
    ax.plot(mainshock_time, EVENT_LAT, "*", color=COLOR_MAINSHOCK, markersize=20,
            markeredgecolor="black", markeredgewidth=1.5, zorder=10, label="Mainshock")

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    plt.xticks(rotation=45)
    ax.set_xlabel("Time")
    ax.set_ylabel("Latitude")
    ax.set_title("Space-Time Diagram: Aftershock Migration")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "spacetime_diagram.png", dpi=FIG_DPI, bbox_inches="tight")
    plt.close()
    print("  Saved: spacetime_diagram.png")


def plot_cumulative(af):
    """Cumulative event count over time."""
    fig, ax = plt.subplots(figsize=(12, 6))

    sorted_af = af.sort_values("time")
    ax.plot(sorted_af["time"], range(1, len(sorted_af) + 1), color=COLOR_AFTERSHOCK, linewidth=1.5)

    # Mark M>=5 events
    big = sorted_af[sorted_af["mag"] >= 5]
    for _, row in big.iterrows():
        idx = sorted_af.index.get_loc(row.name) + 1
        ax.axvline(row["time"], color="red", alpha=0.3, linewidth=0.5)
        ax.annotate(f"M{row['mag']:.1f}", (row["time"], idx),
                   fontsize=7, rotation=45, ha="left")

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    plt.xticks(rotation=45)
    ax.set_xlabel("Time")
    ax.set_ylabel("Cumulative number of events")
    ax.set_title("Cumulative Aftershock Count Over Time")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "cumulative_events.png", dpi=FIG_DPI, bbox_inches="tight")
    plt.close()
    print("  Saved: cumulative_events.png")


def plot_historical_comparison(af, hist, fault_gdf=None):
    """Compare historical seismicity with aftershock zone."""
    fig, ax = plt.subplots(figsize=(10, 14))

    admin_path = MIMU_DIR / "myanmar_admin1.gpkg"
    if admin_path.exists():
        admin = gpd.read_file(admin_path)
        admin.plot(ax=ax, color="none", edgecolor="#CCCCCC", linewidth=0.5)

    plot_fault_on_ax(ax, fault_gdf)

    if hist is not None:
        ax.scatter(hist["longitude"], hist["latitude"],
                  c=COLOR_HISTORICAL, s=hist["mag"] ** 2, alpha=0.5,
                  edgecolors="black", linewidth=0.2, label=f"Historical (2005-2025, n={len(hist)})")

    ax.scatter(af["longitude"], af["latitude"],
              c=COLOR_AFTERSHOCK, s=af["mag"] ** 2, alpha=0.5,
              edgecolors="black", linewidth=0.2, label=f"Aftershocks (n={len(af)})")

    ax.plot(EVENT_LON, EVENT_LAT, "*", color=COLOR_MAINSHOCK, markersize=22,
            markeredgecolor="black", markeredgewidth=1.5, zorder=10, label="Epicenter")

    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Historical Seismicity vs 2025 Aftershock Zone")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "historical_comparison.png", dpi=FIG_DPI, bbox_inches="tight")
    plt.close()
    print("  Saved: historical_comparison.png")


def plot_clusters(af, fault_gdf=None):
    """Plot DBSCAN clustering results."""
    if "cluster" not in af.columns:
        return

    fig, ax = plt.subplots(figsize=(10, 14))

    admin_path = MIMU_DIR / "myanmar_admin1.gpkg"
    if admin_path.exists():
        admin = gpd.read_file(admin_path)
        admin.plot(ax=ax, color="none", edgecolor="#CCCCCC", linewidth=0.5)

    plot_fault_on_ax(ax, fault_gdf)

    # Plot noise in gray
    noise = af[af["cluster"] == -1]
    if not noise.empty:
        ax.scatter(noise["longitude"], noise["latitude"],
                  c="lightgray", s=5, alpha=0.3, label="Noise")

    # Plot clusters
    clusters = af[af["cluster"] >= 0]
    if not clusters.empty:
        scatter = ax.scatter(clusters["longitude"], clusters["latitude"],
                            c=clusters["cluster"], cmap="tab20",
                            s=clusters["mag"] ** 2 * 2, alpha=0.7,
                            edgecolors="black", linewidth=0.2)

    ax.plot(EVENT_LON, EVENT_LAT, "*", color=COLOR_MAINSHOCK, markersize=22,
            markeredgecolor="black", markeredgewidth=1.5, zorder=10, label="Epicenter")

    n_clusters = af["cluster"].max() + 1 if af["cluster"].max() >= 0 else 0
    ax.set_title(f"Aftershock Clusters (DBSCAN, n={n_clusters})")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "aftershock_clusters.png", dpi=FIG_DPI, bbox_inches="tight")
    plt.close()
    print("  Saved: aftershock_clusters.png")


def save_summary_stats(af):
    """Save summary statistics table."""
    mainshock_time = pd.to_datetime(EVENT_DATE, utc=True)
    stats = {
        "total_aftershocks": len(af),
        "min_magnitude": af["mag"].min(),
        "max_magnitude": af["mag"].max(),
        "mean_magnitude": af["mag"].mean(),
        "min_depth_km": af["depth"].min(),
        "max_depth_km": af["depth"].max(),
        "mean_depth_km": af["depth"].mean(),
        "lat_min": af["latitude"].min(),
        "lat_max": af["latitude"].max(),
        "lon_min": af["longitude"].min(),
        "lon_max": af["longitude"].max(),
        "max_dist_from_epicenter_km": af["dist_km"].max(),
        "along_strike_extent_km": af["along_strike_km"].max() - af["along_strike_km"].min(),
        "time_span_days": (af["time"].max() - mainshock_time).total_seconds() / 86400,
        "n_events_M5plus": len(af[af["mag"] >= 5]),
        "n_events_M4plus": len(af[af["mag"] >= 4]),
    }
    stats_df = pd.DataFrame([stats])
    stats_df.to_csv(TABLES_DIR / "aftershock_statistics.csv", index=False)
    print("  Saved: aftershock_statistics.csv")


def main():
    print("\n" + "=" * 60)
    print("  STEP 05: Seismicity & Aftershock Analysis")
    print("=" * 60)

    af, hist = load_data()
    if af is None:
        print("  No aftershock data. Exiting.")
        return

    fault_gdf = load_sagaing_fault()
    if fault_gdf is not None:
        print(f"  Sagaing Fault loaded: {len(fault_gdf)} segments")

    # Add distance columns
    print("\n  Computing distances...")
    af = compute_distances(af)

    # Spatial analysis with clustering
    af = aftershock_spatial_analysis(af)

    # Omori decay
    af, t_fit, r_fit, omori_params = omori_analysis(af)

    # Gutenberg-Richter
    gr_result = gutenberg_richter(af)

    # Generate all figures
    print("\n  Generating figures...")
    plot_aftershock_map(af, fault_gdf)
    plot_omori(t_fit, r_fit, omori_params)
    if gr_result:
        plot_gutenberg_richter(*gr_result)
    plot_depth_analysis(af)
    plot_spacetime(af)
    plot_cumulative(af)
    plot_historical_comparison(af, hist, fault_gdf)
    plot_clusters(af, fault_gdf)

    # Save stats
    save_summary_stats(af)

    # Depth statistics
    depth_stats = af["depth"].describe()
    depth_stats.to_csv(TABLES_DIR / "depth_statistics.csv")
    print("  Saved: depth_statistics.csv")

    print("\n  Done.\n")


if __name__ == "__main__":
    main()
