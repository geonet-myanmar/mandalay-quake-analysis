"""
03 - Fetch/Process Mendeley Surface Rupture Data
Downloads (or processes locally available) the surface rupture shapefile
from Mendeley Data for the 28 March 2025 Myanmar earthquake.

Dataset: https://data.mendeley.com/datasets/gvxht9gh92/3
Author: Quanxing Luo, China Earthquake Administration
License: CC BY 4.0
"""

import sys
import zipfile
import glob
import geopandas as gpd
import requests
from pathlib import Path
from io import BytesIO

from config import MENDELEY_DIR


DATASET_URL = "https://data.mendeley.com/datasets/gvxht9gh92/3"

# Known download URL patterns for Mendeley datasets
DOWNLOAD_URLS = [
    "https://prod-dcd-datasets-cache-zipfiles.s3.eu-west-1.amazonaws.com/gvxht9gh92-3.zip",
    "https://data.mendeley.com/public-files/datasets/gvxht9gh92/files/",
]


def try_download():
    """Attempt to download the dataset automatically."""
    for url in DOWNLOAD_URLS:
        print(f"  Trying: {url[:80]}...")
        try:
            resp = requests.get(url, timeout=120, stream=True, allow_redirects=True)
            if resp.status_code == 200:
                content_type = resp.headers.get("Content-Type", "")
                if "zip" in content_type or "octet" in content_type or url.endswith(".zip"):
                    zip_path = MENDELEY_DIR / "surface_rupture_data.zip"
                    with open(zip_path, "wb") as f:
                        for chunk in resp.iter_content(chunk_size=8192):
                            f.write(chunk)
                    print(f"    Downloaded: {zip_path.name} ({zip_path.stat().st_size / 1024:.0f} KB)")
                    return zip_path
                else:
                    # Might be an API listing page
                    try:
                        data = resp.json()
                        # Look for file download links in API response
                        if isinstance(data, list):
                            for item in data:
                                if isinstance(item, dict) and "download_url" in item:
                                    file_url = item["download_url"]
                                    print(f"    Found file link: {file_url[:60]}...")
                                    file_resp = requests.get(file_url, timeout=120, stream=True)
                                    if file_resp.status_code == 200:
                                        fname = item.get("filename", "data.zip")
                                        fpath = MENDELEY_DIR / fname
                                        with open(fpath, "wb") as f:
                                            for chunk in file_resp.iter_content(8192):
                                                f.write(chunk)
                                        print(f"    Downloaded: {fname}")
                                        return fpath
                    except Exception:
                        pass
            else:
                print(f"    HTTP {resp.status_code}")
        except requests.exceptions.RequestException as e:
            print(f"    Failed: {e}")

    return None


def extract_zip(zip_path):
    """Extract a zip file to MENDELEY_DIR."""
    print(f"  Extracting {zip_path.name}...")
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(MENDELEY_DIR)
            names = zf.namelist()
            print(f"    Extracted {len(names)} files")
            for n in names[:20]:
                print(f"      - {n}")
            if len(names) > 20:
                print(f"      ... and {len(names) - 20} more")
        return True
    except zipfile.BadZipFile:
        print(f"    Error: Not a valid zip file")
        return False


def find_and_process_shapefiles():
    """Find all shapefiles in MENDELEY_DIR and process them."""
    # Search recursively for .shp files
    shp_pattern = str(MENDELEY_DIR / "**" / "*.shp")
    shp_files = glob.glob(shp_pattern, recursive=True)

    # Also check for .gpkg files
    gpkg_pattern = str(MENDELEY_DIR / "**" / "*.gpkg")
    gpkg_files = glob.glob(gpkg_pattern, recursive=True)

    all_files = [(f, "shp") for f in shp_files] + [(f, "gpkg") for f in gpkg_files]

    if not all_files:
        return []

    print(f"\n  Found {len(all_files)} geospatial file(s):")
    processed = []

    for filepath, ftype in all_files:
        filepath = Path(filepath)
        print(f"\n  Processing: {filepath.name}")

        try:
            gdf = gpd.read_file(filepath)
            print(f"    Features:  {len(gdf)}")
            print(f"    Geometry:  {gdf.geometry.geom_type.unique()}")
            print(f"    CRS:       {gdf.crs}")
            print(f"    Columns:   {list(gdf.columns)}")

            # Show sample attribute values
            non_geom = [c for c in gdf.columns if c != "geometry"]
            if non_geom and len(gdf) > 0:
                print(f"    Sample values (first feature):")
                for col in non_geom[:8]:
                    print(f"      {col}: {gdf[col].iloc[0]}")

            # Show numeric column statistics
            num_cols = gdf.select_dtypes(include=["number"]).columns.tolist()
            if num_cols:
                print(f"    Numeric statistics:")
                for col in num_cols[:5]:
                    vals = gdf[col].dropna()
                    if len(vals) > 0:
                        print(f"      {col}: min={vals.min():.3f}, max={vals.max():.3f}, "
                              f"mean={vals.mean():.3f}, std={vals.std():.3f}")

            # Reproject to WGS84 if needed
            if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
                print(f"    Reprojecting from {gdf.crs} to EPSG:4326...")
                gdf = gdf.to_crs("EPSG:4326")

            # Save as GeoPackage
            stem = filepath.stem
            out_path = MENDELEY_DIR / f"{stem}.gpkg"
            if ftype == "shp":
                gdf.to_file(out_path, driver="GPKG")
                print(f"    Saved as: {out_path.name}")

            # Spatial extent
            bounds = gdf.total_bounds
            print(f"    Extent: [{bounds[0]:.4f}, {bounds[1]:.4f}] to [{bounds[2]:.4f}, {bounds[3]:.4f}]")

            processed.append((filepath.name, gdf))

        except Exception as e:
            print(f"    Error processing {filepath.name}: {e}")

    return processed


def main():
    print("\n" + "=" * 60)
    print("  STEP 03: Fetch/Process Mendeley Surface Rupture Data")
    print("=" * 60)

    # Check if data already exists
    existing = find_and_process_shapefiles()
    if existing:
        print(f"\n  Found {len(existing)} existing dataset(s) - processing complete.")
        return

    # Try automatic download
    print("\n  Attempting automatic download...")
    downloaded = try_download()

    if downloaded:
        # Extract if zip
        if str(downloaded).endswith(".zip"):
            success = extract_zip(downloaded)
            if success:
                processed = find_and_process_shapefiles()
                if processed:
                    print(f"\n  Successfully processed {len(processed)} dataset(s).")
                    return

    # Manual download instructions
    print("\n" + "-" * 60)
    print("  MANUAL DOWNLOAD REQUIRED")
    print("-" * 60)
    print(f"""
  The automatic download was not successful. Please download
  the dataset manually:

  1. Visit: {DATASET_URL}
  2. Download all shapefile(s) (.shp, .shx, .dbf, .prj files)
  3. Place them in: {MENDELEY_DIR}
  4. Re-run this script: python 03_fetch_mendeley_data.py

  The dataset contains mapped surface ruptures and offset
  measurements from the 28 March 2025 Mw 7.9 Myanmar earthquake,
  derived from high-resolution satellite imagery.

  Author: Quanxing Luo (China Earthquake Administration)
  License: CC BY 4.0
""")

    print("  Done.\n")


if __name__ == "__main__":
    main()
