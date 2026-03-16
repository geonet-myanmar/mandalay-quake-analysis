"""
Shared configuration for Myanmar Earthquake Analysis Project.
28 March 2025 Mw 7.9 Myanmar (Mandalay) Earthquake - Sagaing Fault
"""

import os
from pathlib import Path

# === Project Paths ===
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
USGS_DIR = DATA_DIR / "usgs"
MIMU_DIR = DATA_DIR / "mimu"
MENDELEY_DIR = DATA_DIR / "mendeley"
SAGAING_FAULT_PATH = DATA_DIR / "sagaing_fault.geojson"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"
TABLES_DIR = OUTPUT_DIR / "tables"

for d in [USGS_DIR, MIMU_DIR, MENDELEY_DIR, FIGURES_DIR, TABLES_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# === Earthquake Parameters ===
EVENT_ID = "us7000pn9s"  # USGS event ID for the 2025-03-28 Myanmar earthquake
EVENT_DATE = "2025-03-28T06:20:52"  # UTC
EVENT_LAT = 21.966
EVENT_LON = 95.926
EVENT_DEPTH_KM = 10.0
EVENT_MAG = 7.7  # USGS Mw (reported as 7.7-7.9 by different agencies)

# === Spatial Extent (bounding box around Sagaing Fault rupture zone) ===
# The rupture extends ~480-525 km along the Sagaing Fault
# Approximate bounding box covering the full rupture + buffer
BBOX_MINLON = 94.0
BBOX_MAXLON = 97.5
BBOX_MINLAT = 17.5  # Southern end of rupture
BBOX_MAXLAT = 23.5  # Northern end (north of Mandalay)

# === USGS API Configuration ===
USGS_API_URL = "https://earthquake.usgs.gov/fdsnws/event/1/query"

# Mainshock query
MAINSHOCK_PARAMS = {
    "format": "geojson",
    "eventid": EVENT_ID,
}

# Aftershock query: events within study area from mainshock to present
AFTERSHOCK_PARAMS = {
    "format": "geojson",
    "starttime": "2025-03-28",
    "endtime": "2026-03-16",
    "minlatitude": BBOX_MINLAT,
    "maxlatitude": BBOX_MAXLAT,
    "minlongitude": BBOX_MINLON,
    "maxlongitude": BBOX_MAXLON,
    "minmagnitude": 2.5,
    "orderby": "time",
    "limit": 20000,
}

# Historical seismicity: 20 years prior
HISTORICAL_PARAMS = {
    "format": "geojson",
    "starttime": "2005-01-01",
    "endtime": "2025-03-28",
    "minlatitude": BBOX_MINLAT,
    "maxlatitude": BBOX_MAXLAT,
    "minlongitude": BBOX_MINLON,
    "maxlongitude": BBOX_MAXLON,
    "minmagnitude": 4.0,
    "orderby": "time",
    "limit": 20000,
}

# === MIMU GeoNode WFS Configuration ===
MIMU_WFS_URL = "https://geonode.themimu.info/geoserver/wfs"

# Key MIMU layers to download
MIMU_LAYERS = {
    "admin0": "geonode:mmr_polbnda_adm0_250k_mimu_1",   # National boundary
    "admin1": "geonode:mmr_polbnda_adm1_250k_mimu_1",   # State/Region
    "admin2": "geonode:mmr_polbnda_adm2_250k_mimu",     # District
    "admin3": "geonode:mmr_polbnda_adm3_250k_mimu_1",   # Township
}

# === Visualization Settings ===
FIG_DPI = 150
FIG_FORMAT = "png"
CMAP_SEISMICITY = "YlOrRd"
CMAP_INTENSITY = "RdYlGn_r"
CMAP_DEPTH = "viridis_r"

# Color palette
COLOR_MAINSHOCK = "#FF0000"
COLOR_AFTERSHOCK = "#FF6B35"
COLOR_HISTORICAL = "#4A90D9"
COLOR_RUPTURE = "#E63946"
COLOR_FAULT = "#2D2D2D"
COLOR_ADMIN = "#666666"
