"""
01 - Fetch USGS Earthquake Catalog Data
Downloads mainshock details, aftershocks, and historical seismicity
for the 28 March 2025 Mw 7.9 Myanmar earthquake.
"""

import json
import sys
import pandas as pd
import geopandas as gpd
import requests
from shapely.geometry import Point
from datetime import datetime

from config import (
    USGS_API_URL, USGS_DIR,
    MAINSHOCK_PARAMS, AFTERSHOCK_PARAMS, HISTORICAL_PARAMS,
    EVENT_LAT, EVENT_LON, EVENT_DATE
)


def fetch_usgs_data(params, description):
    """Fetch earthquake data from USGS FDSN API."""
    print(f"  Fetching {description}...")
    try:
        resp = requests.get(USGS_API_URL, params=params, timeout=120)
        resp.raise_for_status()
        data = resp.json()
        # Single-event query returns a Feature; catalog queries return FeatureCollection
        if data.get("type") == "Feature":
            print(f"    Retrieved 1 event (single feature)")
        else:
            count = data.get("metadata", {}).get("count", len(data.get("features", [])))
            print(f"    Retrieved {count} events")
        return data
    except requests.exceptions.RequestException as e:
        print(f"    ERROR: {e}")
        return None


def geojson_to_geodataframe(geojson_data):
    """Convert USGS GeoJSON response to a clean GeoDataFrame."""
    features = geojson_data.get("features", [])
    if not features:
        return gpd.GeoDataFrame()

    rows = []
    for f in features:
        props = f["properties"]
        coords = f["geometry"]["coordinates"]  # [lon, lat, depth]
        rows.append({
            "id": f["id"],
            "time": pd.to_datetime(props["time"], unit="ms", utc=True),
            "latitude": coords[1],
            "longitude": coords[0],
            "depth": coords[2],
            "mag": props.get("mag"),
            "magType": props.get("magType"),
            "place": props.get("place"),
            "type": props.get("type"),
            "status": props.get("status"),
            "tsunami": props.get("tsunami"),
            "sig": props.get("sig"),
            "nst": props.get("nst"),
            "gap": props.get("gap"),
            "rms": props.get("rms"),
            "mmi": props.get("mmi"),
            "alert": props.get("alert"),
            "felt": props.get("felt"),
            "cdi": props.get("cdi"),
            "geometry": Point(coords[0], coords[1]),
        })

    gdf = gpd.GeoDataFrame(rows, crs="EPSG:4326")
    return gdf


def save_dataset(geojson_data, gdf, name):
    """Save dataset as raw GeoJSON, processed GeoJSON, and CSV."""
    # Raw GeoJSON
    raw_path = USGS_DIR / f"{name}_raw.geojson"
    with open(raw_path, "w") as f:
        json.dump(geojson_data, f)
    print(f"    Saved raw GeoJSON: {raw_path.name}")

    if gdf.empty:
        print(f"    No features to save for {name}")
        return

    # Processed GeoJSON
    geojson_path = USGS_DIR / f"{name}.geojson"
    gdf.to_file(geojson_path, driver="GeoJSON")
    print(f"    Saved processed GeoJSON: {geojson_path.name}")

    # CSV (without geometry column)
    csv_path = USGS_DIR / f"{name}.csv"
    df = gdf.drop(columns=["geometry"])
    df.to_csv(csv_path, index=False)
    print(f"    Saved CSV: {csv_path.name}")


def print_summary(gdf, name):
    """Print summary statistics for a dataset."""
    if gdf.empty:
        print(f"  {name}: No data")
        return

    print(f"\n  === {name.upper()} SUMMARY ===")
    print(f"  Events:     {len(gdf)}")
    print(f"  Mag range:  {gdf['mag'].min():.1f} - {gdf['mag'].max():.1f}")
    print(f"  Depth range: {gdf['depth'].min():.1f} - {gdf['depth'].max():.1f} km")
    print(f"  Lat range:  {gdf['latitude'].min():.3f} - {gdf['latitude'].max():.3f}")
    print(f"  Lon range:  {gdf['longitude'].min():.3f} - {gdf['longitude'].max():.3f}")
    print(f"  Time span:  {gdf['time'].min()} to {gdf['time'].max()}")

    # Magnitude distribution
    mag_bins = [2, 3, 4, 5, 6, 7, 8]
    print(f"  Magnitude distribution:")
    for i in range(len(mag_bins) - 1):
        count = len(gdf[(gdf['mag'] >= mag_bins[i]) & (gdf['mag'] < mag_bins[i+1])])
        if count > 0:
            print(f"    M{mag_bins[i]}-{mag_bins[i+1]}: {count}")
    count_ge7 = len(gdf[gdf['mag'] >= 7])
    if count_ge7 > 0:
        print(f"    M>=7:  {count_ge7}")


def main():
    print("\n" + "=" * 60)
    print("  STEP 01: Fetch USGS Earthquake Catalog Data")
    print("=" * 60)

    # 1. Mainshock details
    print("\n[1/3] Mainshock details")
    mainshock_data = fetch_usgs_data(MAINSHOCK_PARAMS, "mainshock detail")
    if mainshock_data:
        # Single event - wrap in FeatureCollection if needed
        if mainshock_data.get("type") == "Feature":
            mainshock_fc = {
                "type": "FeatureCollection",
                "features": [mainshock_data],
                "metadata": {"count": 1}
            }
        else:
            mainshock_fc = mainshock_data
        mainshock_gdf = geojson_to_geodataframe(mainshock_fc)
        save_dataset(mainshock_fc, mainshock_gdf, "mainshock_detail")
        print_summary(mainshock_gdf, "Mainshock")
    else:
        print("  Failed to fetch mainshock data")

    # 2. Aftershocks
    print("\n[2/3] Aftershock catalog")
    aftershock_data = fetch_usgs_data(AFTERSHOCK_PARAMS, "aftershocks")
    if aftershock_data:
        aftershock_gdf = geojson_to_geodataframe(aftershock_data)
        save_dataset(aftershock_data, aftershock_gdf, "aftershocks")
        print_summary(aftershock_gdf, "Aftershocks")
    else:
        print("  Failed to fetch aftershock data")

    # 3. Historical seismicity
    print("\n[3/3] Historical seismicity")
    historical_data = fetch_usgs_data(HISTORICAL_PARAMS, "historical seismicity")
    if historical_data:
        historical_gdf = geojson_to_geodataframe(historical_data)
        save_dataset(historical_data, historical_gdf, "historical_seismicity")
        print_summary(historical_gdf, "Historical Seismicity")
    else:
        print("  Failed to fetch historical data")

    print("\n  Data saved to:", USGS_DIR)
    print("  Done.\n")


if __name__ == "__main__":
    main()
