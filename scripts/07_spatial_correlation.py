"""
07 - Spatial Correlation & Ground Motion Analysis
Analyzes PGA/intensity decay with distance, aftershock density,
and correlations between slip and seismicity patterns.
"""

import sys
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from scipy.stats import gaussian_kde
from scipy.optimize import curve_fit
from shapely.geometry import Point, LineString
from shapely.ops import unary_union
from pyproj import Geod

from config import (
    USGS_DIR, MENDELEY_DIR, MIMU_DIR, FIGURES_DIR, TABLES_DIR,
    EVENT_LAT, EVENT_LON, EVENT_MAG, EVENT_DEPTH_KM,
    BBOX_MINLON, BBOX_MAXLON, BBOX_MINLAT, BBOX_MAXLAT,
    FIG_DPI, CMAP_INTENSITY, COLOR_RUPTURE,
    SAGAING_FAULT_PATH, COLOR_FAULT
)

geod = Geod(ellps="WGS84")


def load_sagaing_fault():
    """Load the Sagaing Fault trace GeoJSON."""
    if SAGAING_FAULT_PATH.exists():
        return gpd.read_file(SAGAING_FAULT_PATH)
    return None


def load_data():
    """Load aftershock and rupture data."""
    af = None
    rupture = None

    af_path = USGS_DIR / "aftershocks.csv"
    if af_path.exists():
        af = pd.read_csv(af_path, parse_dates=["time"])
        print(f"  Aftershocks: {len(af)} events")

    for pattern in ["*.gpkg", "*.shp"]:
        files = list(MENDELEY_DIR.rglob(pattern))
        files = [f for f in files if "processed" not in f.stem.lower()]
        if files:
            gdfs = [gpd.read_file(f) for f in files]
            combined = gpd.GeoDataFrame(pd.concat(gdfs, ignore_index=True))
            if combined.crs is None:
                combined = combined.set_crs("EPSG:4326")
            rupture = combined
            print(f"  Rupture data: {len(combined)} features")
            break

    return af, rupture


def boore_atkinson_pga(mag, rjb, depth=10.0):
    """
    Simplified Boore-Atkinson (2008) NGA GMPE for PGA.
    Returns ln(PGA) in g. Simplified for Vs30=760 m/s (rock).
    """
    # Simplified coefficients for strike-slip, rock site
    e1 = 0.0  # Period-independent term
    c1 = -0.66050
    c2 = 0.11970
    c3 = -0.01151
    h = 1.35  # Near-source saturation
    mref = 4.5
    rref = 1.0

    R = np.sqrt(rjb ** 2 + h ** 2)
    dm = mag - mref

    # Distance scaling
    ln_pga = (c1 + c2 * dm + c3 * dm ** 2
              + (-0.84 + 0.09 * dm) * np.log(R / rref)
              + (-0.0035) * (R - rref))

    pga = np.exp(ln_pga)
    return np.clip(pga, 0.001, 5.0)


def pga_to_mmi(pga_g):
    """
    Convert PGA (g) to MMI using Worden et al. (2012).
    """
    log_pga = np.log10(pga_g * 980.665)  # Convert to cm/s²
    mmi = np.where(
        log_pga <= 1.57,
        1.78 + 1.55 * log_pga,
        -1.60 + 3.70 * log_pga
    )
    return np.clip(mmi, 1.0, 12.0)


def compute_distance_to_rupture(lon, lat, rupture_union):
    """Compute approximate distance to rupture in km."""
    pt = Point(lon, lat)
    dist_deg = pt.distance(rupture_union)
    return dist_deg * 111.0  # approximate km


def distance_decay_analysis(af, rupture):
    """Analyze ground motion decay with distance."""
    print("\n  === DISTANCE-DECAY ANALYSIS ===")

    # Create distance array
    distances = np.logspace(0, 3, 200)  # 1 to 1000 km

    # Predicted PGA and MMI vs distance
    pga_pred = boore_atkinson_pga(EVENT_MAG, distances)
    mmi_pred = pga_to_mmi(pga_pred)

    # Save distance-decay data
    dd_df = pd.DataFrame({
        "distance_km": distances,
        "predicted_PGA_g": pga_pred,
        "predicted_MMI": mmi_pred,
    })
    dd_df.to_csv(TABLES_DIR / "distance_decay_data.csv", index=False)
    print("  Saved: distance_decay_data.csv")

    # Aftershock distances
    if af is not None and rupture is not None:
        lines = rupture[rupture.geometry.geom_type.isin(["LineString", "MultiLineString"])]
        if not lines.empty:
            rupture_union = unary_union(lines.geometry)
            af["dist_to_rupture_km"] = af.apply(
                lambda r: compute_distance_to_rupture(r["longitude"], r["latitude"], rupture_union),
                axis=1
            )

    return distances, pga_pred, mmi_pred


def aftershock_density_analysis(af):
    """Compute aftershock kernel density estimation."""
    print("\n  === AFTERSHOCK DENSITY ANALYSIS ===")
    if af is None or len(af) < 10:
        return None, None, None

    # KDE
    lon = af["longitude"].values
    lat = af["latitude"].values
    coords = np.vstack([lon, lat])

    try:
        kde = gaussian_kde(coords, bw_method=0.05)

        # Create grid
        lon_grid = np.linspace(BBOX_MINLON, BBOX_MAXLON, 200)
        lat_grid = np.linspace(BBOX_MINLAT, BBOX_MAXLAT, 300)
        lon_mesh, lat_mesh = np.meshgrid(lon_grid, lat_grid)
        grid_coords = np.vstack([lon_mesh.ravel(), lat_mesh.ravel()])

        density = kde(grid_coords).reshape(lon_mesh.shape)
        print(f"  KDE computed: grid {lon_mesh.shape}, max density: {density.max():.4f}")

        return lon_mesh, lat_mesh, density
    except Exception as e:
        print(f"  KDE failed: {e}")
        return None, None, None


def perpendicular_transects(af, rupture, n_transects=8):
    """Create perpendicular transect profiles."""
    print("\n  === PERPENDICULAR TRANSECTS ===")
    if af is None or rupture is None:
        return None

    lines = rupture[rupture.geometry.geom_type.isin(["LineString", "MultiLineString"])]
    if lines.empty:
        return None

    rupture_union = unary_union(lines.geometry)

    # Define transect positions along latitude range
    lat_range = np.linspace(af["latitude"].min() + 0.5, af["latitude"].max() - 0.5, n_transects)

    profiles = []
    for center_lat in lat_range:
        # Find events within ±0.2 degrees latitude of this transect
        nearby = af[(af["latitude"] >= center_lat - 0.3) &
                    (af["latitude"] <= center_lat + 0.3)].copy()
        if len(nearby) < 3:
            continue

        # Perpendicular distance to rupture
        nearby["perp_dist"] = nearby.apply(
            lambda r: compute_distance_to_rupture(r["longitude"], r["latitude"], rupture_union),
            axis=1
        )
        # Sign: east of fault = positive
        nearby["perp_dist_signed"] = nearby.apply(
            lambda r: r["perp_dist"] * (1 if r["longitude"] > 96.0 else -1), axis=1
        )

        profiles.append({
            "center_lat": center_lat,
            "n_events": len(nearby),
            "data": nearby,
        })

    print(f"  Created {len(profiles)} transect profiles")
    return profiles


def plot_pga_contour(rupture, fault_gdf=None):
    """Plot predicted PGA contour map."""
    print("\n  Generating PGA contour map...")
    fig, ax = plt.subplots(figsize=(11, 15))

    # Admin boundaries
    admin_path = MIMU_DIR / "myanmar_admin1.gpkg"
    if admin_path.exists():
        admin = gpd.read_file(admin_path)
        admin.plot(ax=ax, color="none", edgecolor="#CCCCCC", linewidth=0.5)

    # Create PGA grid
    lons = np.arange(BBOX_MINLON, BBOX_MAXLON, 0.05)
    lats = np.arange(BBOX_MINLAT, BBOX_MAXLAT, 0.05)
    lon_grid, lat_grid = np.meshgrid(lons, lats)

    if rupture is not None:
        lines = rupture[rupture.geometry.geom_type.isin(["LineString", "MultiLineString"])]
        if not lines.empty:
            rupture_union = unary_union(lines.geometry)
            pga_grid = np.zeros_like(lon_grid)
            for i in range(lat_grid.shape[0]):
                for j in range(lat_grid.shape[1]):
                    dist = compute_distance_to_rupture(lon_grid[i, j], lat_grid[i, j], rupture_union)
                    pga_grid[i, j] = boore_atkinson_pga(EVENT_MAG, max(dist, 0.1))
        else:
            pga_grid = np.zeros_like(lon_grid)
            for i in range(lat_grid.shape[0]):
                for j in range(lat_grid.shape[1]):
                    _, _, d = geod.inv(EVENT_LON, EVENT_LAT, lon_grid[i, j], lat_grid[i, j])
                    pga_grid[i, j] = boore_atkinson_pga(EVENT_MAG, max(d / 1000, 0.1))
    else:
        pga_grid = np.zeros_like(lon_grid)
        for i in range(lat_grid.shape[0]):
            for j in range(lat_grid.shape[1]):
                _, _, d = geod.inv(EVENT_LON, EVENT_LAT, lon_grid[i, j], lat_grid[i, j])
                pga_grid[i, j] = boore_atkinson_pga(EVENT_MAG, max(d / 1000, 0.1))

    cf = ax.contourf(lon_grid, lat_grid, pga_grid,
                     levels=[0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0],
                     cmap="YlOrRd", alpha=0.7, extend="both")
    plt.colorbar(cf, ax=ax, label="Predicted PGA (g)", shrink=0.5)

    # Sagaing Fault
    if fault_gdf is not None:
        fault_gdf.plot(ax=ax, color=COLOR_FAULT, linewidth=1.0, alpha=0.6, label="Sagaing Fault")

    if rupture is not None:
        lines = rupture[rupture.geometry.geom_type.isin(["LineString", "MultiLineString"])]
        if not lines.empty:
            lines.plot(ax=ax, color=COLOR_RUPTURE, linewidth=2, label="Surface rupture")

    ax.plot(EVENT_LON, EVENT_LAT, "*", color="white", markersize=22,
            markeredgecolor="black", markeredgewidth=1.5, zorder=10, label="Epicenter")

    ax.set_xlim(BBOX_MINLON, BBOX_MAXLON)
    ax.set_ylim(BBOX_MINLAT, BBOX_MAXLAT)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Predicted Peak Ground Acceleration (PGA)\n2025 Mw 7.9 Myanmar Earthquake")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "pga_contour_map.png", dpi=FIG_DPI, bbox_inches="tight")
    plt.close()
    print("  Saved: pga_contour_map.png")


def plot_distance_decay(distances, pga_pred, mmi_pred):
    """Plot distance decay curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # PGA vs distance
    ax1.loglog(distances, pga_pred, "r-", linewidth=2, label=f"Mw {EVENT_MAG}")
    ax1.axhline(0.1, color="gray", linestyle="--", alpha=0.5, label="0.1g (moderate damage)")
    ax1.axhline(0.3, color="orange", linestyle="--", alpha=0.5, label="0.3g (heavy damage)")
    ax1.set_xlabel("Distance from rupture (km)")
    ax1.set_ylabel("PGA (g)")
    ax1.set_title("PGA Distance Decay")
    ax1.legend()
    ax1.grid(True, alpha=0.3, which="both")

    # MMI vs distance
    ax2.semilogx(distances, mmi_pred, "b-", linewidth=2, label=f"Mw {EVENT_MAG}")
    for mmi_lev, label in [(6, "MMI VI"), (7, "MMI VII"), (8, "MMI VIII"), (9, "MMI IX")]:
        ax2.axhline(mmi_lev, color="gray", linestyle=":", alpha=0.4)
        ax2.text(distances[-1] * 0.9, mmi_lev + 0.1, label, fontsize=8, ha="right")
    ax2.set_xlabel("Distance from rupture (km)")
    ax2.set_ylabel("Estimated MMI")
    ax2.set_title("MMI Distance Decay")
    ax2.legend()
    ax2.grid(True, alpha=0.3, which="both")

    plt.suptitle("Ground Motion Attenuation - 2025 Myanmar Earthquake", fontsize=14)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "distance_decay.png", dpi=FIG_DPI, bbox_inches="tight")
    plt.close()
    print("  Saved: distance_decay.png")


def plot_aftershock_density(lon_mesh, lat_mesh, density, rupture, fault_gdf=None):
    """Plot aftershock density heatmap."""
    if lon_mesh is None:
        return

    fig, ax = plt.subplots(figsize=(11, 15))

    admin_path = MIMU_DIR / "myanmar_admin1.gpkg"
    if admin_path.exists():
        admin = gpd.read_file(admin_path)
        admin.plot(ax=ax, color="none", edgecolor="#CCCCCC", linewidth=0.5)

    cf = ax.contourf(lon_mesh, lat_mesh, density, levels=20,
                     cmap="hot_r", alpha=0.7)
    plt.colorbar(cf, ax=ax, label="Aftershock density", shrink=0.5)

    # Sagaing Fault
    if fault_gdf is not None:
        fault_gdf.plot(ax=ax, color=COLOR_FAULT, linewidth=1.0, alpha=0.6, label="Sagaing Fault")

    if rupture is not None:
        lines = rupture[rupture.geometry.geom_type.isin(["LineString", "MultiLineString"])]
        if not lines.empty:
            lines.plot(ax=ax, color="cyan", linewidth=2, label="Surface rupture")

    ax.plot(EVENT_LON, EVENT_LAT, "*", color="white", markersize=22,
            markeredgecolor="black", markeredgewidth=1.5, zorder=10, label="Epicenter")

    ax.set_xlim(BBOX_MINLON, BBOX_MAXLON)
    ax.set_ylim(BBOX_MINLAT, BBOX_MAXLAT)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Aftershock Density (KDE)\n2025 Mw 7.9 Myanmar Earthquake")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "aftershock_density.png", dpi=FIG_DPI, bbox_inches="tight")
    plt.close()
    print("  Saved: aftershock_density.png")


def plot_perpendicular_transects(profiles):
    """Plot fault-perpendicular shaking transects."""
    if not profiles:
        return

    n = len(profiles)
    rows = (n + 1) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(14, 4 * rows), squeeze=False)

    for i, profile in enumerate(profiles):
        ax = axes[i // 2, i % 2]
        data = profile["data"]

        # Histogram of events vs perpendicular distance
        ax.hist(data["perp_dist_signed"], bins=20, color="steelblue",
                edgecolor="black", alpha=0.7)
        ax.axvline(0, color="red", linestyle="--", linewidth=2, label="Fault trace")
        ax.set_xlabel("Perpendicular distance from fault (km)\n← West | East →")
        ax.set_ylabel("Number of aftershocks")
        ax.set_title(f"Transect at lat {profile['center_lat']:.1f}° "
                     f"(n={profile['n_events']})")
        ax.legend()
        ax.grid(True, alpha=0.3)

    # Hide unused axes
    for i in range(n, rows * 2):
        axes[i // 2, i % 2].set_visible(False)

    plt.suptitle("Fault-Perpendicular Aftershock Distribution", fontsize=14)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "perpendicular_transects.png", dpi=FIG_DPI, bbox_inches="tight")
    plt.close()
    print("  Saved: perpendicular_transects.png")


def main():
    print("\n" + "=" * 60)
    print("  STEP 07: Spatial Correlation & Ground Motion Analysis")
    print("=" * 60)

    af, rupture = load_data()
    fault_gdf = load_sagaing_fault()
    if af is None:
        print("  No aftershock data. Run 01_fetch_usgs_data.py first.")
        return

    # Distance decay analysis
    distances, pga_pred, mmi_pred = distance_decay_analysis(af, rupture)

    # Aftershock density
    lon_mesh, lat_mesh, density = aftershock_density_analysis(af)

    # Perpendicular transects
    profiles = perpendicular_transects(af, rupture)

    # Generate figures
    print("\n  Generating figures...")
    plot_pga_contour(rupture, fault_gdf)
    plot_distance_decay(distances, pga_pred, mmi_pred)
    plot_aftershock_density(lon_mesh, lat_mesh, density, rupture, fault_gdf)
    plot_perpendicular_transects(profiles)

    print("\n  Done.\n")


if __name__ == "__main__":
    main()
