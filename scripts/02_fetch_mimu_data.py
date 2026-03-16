"""
02 - Fetch MIMU GeoNode Administrative Boundary Data
Downloads Myanmar administrative boundaries via WFS for impact assessment.
"""

import sys
import geopandas as gpd
import requests
from io import BytesIO

from config import MIMU_WFS_URL, MIMU_DIR, MIMU_LAYERS


def fetch_wfs_layer(type_name, output_name):
    """Download a WFS layer as GeoJSON and save as GeoPackage."""

    # Try WFS GeoJSON request
    params = {
        "service": "WFS",
        "version": "1.0.0",
        "request": "GetFeature",
        "typeName": type_name,
        "outputFormat": "application/json",
        "srsName": "EPSG:4326",
    }

    print(f"  Requesting: {type_name}")
    try:
        resp = requests.get(MIMU_WFS_URL, params=params, timeout=120)
        resp.raise_for_status()

        # Try to parse as GeoJSON
        try:
            gdf = gpd.GeoDataFrame.from_features(resp.json()["features"], crs="EPSG:4326")
        except (KeyError, ValueError):
            # Try GML fallback
            print(f"    JSON failed, trying GML...")
            params["outputFormat"] = "GML2"
            resp = requests.get(MIMU_WFS_URL, params=params, timeout=120)
            resp.raise_for_status()
            gdf = gpd.read_file(BytesIO(resp.content))

        if gdf.crs is None:
            gdf = gdf.set_crs("EPSG:4326")
        elif gdf.crs.to_epsg() != 4326:
            gdf = gdf.to_crs("EPSG:4326")

        return gdf

    except requests.exceptions.RequestException as e:
        print(f"    HTTP Error: {e}")
        return None
    except Exception as e:
        print(f"    Parse Error: {e}")
        return None


def try_discover_additional_layers():
    """Try to discover additional layers from WFS GetCapabilities."""
    print("\n  Discovering additional layers via GetCapabilities...")
    params = {
        "service": "WFS",
        "version": "1.0.0",
        "request": "GetCapabilities",
    }
    try:
        resp = requests.get(MIMU_WFS_URL, params=params, timeout=60)
        resp.raise_for_status()

        # Parse XML to find layer names
        import xml.etree.ElementTree as ET
        root = ET.fromstring(resp.content)

        # Find all FeatureType elements
        ns = {"wfs": "http://www.opengis.net/wfs"}
        layers = []

        for ft in root.iter():
            if ft.tag.endswith("FeatureType") or ft.tag == "{http://www.opengis.net/wfs}FeatureType":
                name_elem = ft.find("{http://www.opengis.net/wfs}Name")
                if name_elem is None:
                    name_elem = ft.find("Name")
                title_elem = ft.find("{http://www.opengis.net/wfs}Title")
                if title_elem is None:
                    title_elem = ft.find("Title")

                if name_elem is not None:
                    name = name_elem.text
                    title = title_elem.text if title_elem is not None else ""
                    layers.append((name, title))

        # Filter for infrastructure-related layers
        keywords = ["road", "river", "town", "village", "place", "transport",
                     "railway", "bridge", "hospital", "school", "water", "land"]
        additional = {}
        for name, title in layers:
            combined = (name + " " + title).lower()
            for kw in keywords:
                if kw in combined and name not in MIMU_LAYERS.values():
                    safe_name = name.replace("geonode:", "").replace(":", "_")
                    additional[safe_name] = name
                    break

        print(f"    Found {len(layers)} total layers, {len(additional)} infrastructure-related")
        for safe, full in additional.items():
            print(f"      - {full}")

        return additional

    except Exception as e:
        print(f"    Could not discover layers: {e}")
        return {}


def main():
    print("\n" + "=" * 60)
    print("  STEP 02: Fetch MIMU GeoNode Data")
    print("=" * 60)

    # Download core admin boundary layers
    for layer_name, type_name in MIMU_LAYERS.items():
        print(f"\n[{layer_name}] Downloading {type_name}...")
        gdf = fetch_wfs_layer(type_name, layer_name)

        if gdf is not None and not gdf.empty:
            # Save as GeoPackage
            gpkg_path = MIMU_DIR / f"myanmar_{layer_name}.gpkg"
            gdf.to_file(gpkg_path, driver="GPKG")
            print(f"    Saved: {gpkg_path.name}")
            print(f"    Features: {len(gdf)}")
            print(f"    Geometry: {gdf.geometry.geom_type.unique()}")
            print(f"    CRS: {gdf.crs}")
            print(f"    Columns: {list(gdf.columns)}")

            # Show sample attribute values
            non_geom_cols = [c for c in gdf.columns if c != "geometry"]
            if non_geom_cols:
                print(f"    Sample (first row):")
                for col in non_geom_cols[:5]:
                    val = gdf[col].iloc[0] if len(gdf) > 0 else "N/A"
                    try:
                        print(f"      {col}: {val}")
                    except UnicodeEncodeError:
                        print(f"      {col}: [contains non-ASCII characters]")
        else:
            print(f"    FAILED to download {layer_name}")

    # Try to discover and download additional layers
    additional = try_discover_additional_layers()
    if additional:
        print("\n  Downloading additional infrastructure layers...")
        for safe_name, type_name in list(additional.items())[:10]:  # Limit to 10
            print(f"\n[{safe_name}] Downloading {type_name}...")
            gdf = fetch_wfs_layer(type_name, safe_name)
            if gdf is not None and not gdf.empty:
                gpkg_path = MIMU_DIR / f"{safe_name}.gpkg"
                gdf.to_file(gpkg_path, driver="GPKG")
                print(f"    Saved: {gpkg_path.name} ({len(gdf)} features)")
            else:
                print(f"    Failed to download {safe_name}")

    print(f"\n  Data saved to: {MIMU_DIR}")
    print("  Done.\n")


if __name__ == "__main__":
    main()
