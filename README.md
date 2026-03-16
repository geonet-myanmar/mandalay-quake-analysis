# Mandalay Earthquake Analysis

**Geospatial and Seismological Analysis of the 28 March 2025 Mw 7.7 Myanmar (Mandalay) Earthquake**

[![GitHub Pages](https://img.shields.io/badge/Report-GitHub%20Pages-blue)](https://geonet-myanmar.github.io/mandalay-quake-analysis/)

## Overview

On 28 March 2025 at 06:20:52 UTC, a devastating Mw 7.7 earthquake struck the Mandalay Region of Myanmar along the Sagaing Fault, one of Southeast Asia's most seismically active transform boundaries. This project provides a comprehensive geospatial and seismological analysis of the event, integrating multiple data sources to characterize the earthquake's rupture, seismicity, ground motion, and multi-hazard impacts.

**[View the full analysis report](https://geonet-myanmar.github.io/mandalay-quake-analysis/)**

## Key Findings

- **Surface Rupture**: ~122 km of mapped surface rupture trace with 1,289 segments spanning 419 km end-to-end along the Sagaing Fault
- **Offset Measurements**: Mean lateral offset of 2.68 m (max 5.57 m) from 540 satellite-derived measurements
- **Aftershock Sequence**: 109 aftershocks (M3.4–7.7) distributed over a 549 km along-strike zone, with 4 distinct spatial clusters
- **Omori Decay**: Modified Omori law p-value of 1.05, consistent with typical tectonic aftershock sequences
- **Gutenberg-Richter**: b-value of 0.45 (Mc = 4.5), below global average, suggesting high-stress mainshock-dominated sequence
- **Impact Assessment**: 14 of 15 states/regions classified as "Severe" impact (MMI ≥ 8)
- **Seismic Gaps**: Unruptured fault segments identified north of Mandalay and south toward the Gulf of Martaban, with positive Coulomb stress loading

## Data Sources

| Source | Description | Access |
|--------|-------------|--------|
| **USGS Earthquake Catalog** | Mainshock parameters, aftershock catalog, historical seismicity | [earthquake.usgs.gov](https://earthquake.usgs.gov/earthquakes/search/) |
| **MIMU GeoNode** | Myanmar administrative boundaries, infrastructure, health facilities | [geonode.themimu.info](https://geonode.themimu.info/) |
| **Mendeley Data** | Satellite-derived surface rupture traces and offset measurements | [doi:10.17632/gvxht9gh92.3](https://data.mendeley.com/datasets/gvxht9gh92/3) |
| **Sagaing Fault Trace** | Digitized fault geometry (75 segments, GeoJSON) | Included in `data/` |

## Project Structure

```
mandalay-quake-analysis/
├── scripts/                 # Analysis scripts
│   ├── config.py            # Shared configuration
│   ├── run_all.py           # Master runner
│   ├── 01_fetch_usgs_data.py
│   ├── 02_fetch_mimu_data.py
│   ├── 03_fetch_mendeley_data.py
│   ├── 04_rupture_analysis.py
│   ├── 05_seismicity_analysis.py
│   ├── 06_exposure_assessment.py
│   ├── 07_spatial_correlation.py
│   └── 08_hazard_assessment.py
├── data/                    # Input datasets (not tracked in git)
│   ├── usgs/                # USGS earthquake catalog
│   ├── mimu/                # MIMU admin boundaries
│   ├── mendeley/            # Surface rupture shapefiles
│   └── sagaing_fault.geojson
├── outputs/
│   ├── figures/             # Generated maps and charts
│   └── tables/              # Analysis result CSVs
├── docs/                    # GitHub Pages report
│   └── index.html
├── requirements.txt
└── README.md
```

## Analysis Pipeline

| Step | Script | Analysis |
|------|--------|----------|
| 01 | `01_fetch_usgs_data.py` | Fetch mainshock, aftershock, and historical seismicity data from USGS FDSN API |
| 02 | `02_fetch_mimu_data.py` | Download Myanmar administrative boundaries and infrastructure via WFS |
| 03 | `03_fetch_mendeley_data.py` | Acquire Mendeley surface rupture and offset datasets |
| 04 | `04_rupture_analysis.py` | Surface rupture mapping, along-strike profiling, offset statistics, rose diagrams |
| 05 | `05_seismicity_analysis.py` | Aftershock spatial analysis, DBSCAN clustering, Omori law, Gutenberg-Richter, depth analysis |
| 06 | `06_exposure_assessment.py` | MMI intensity estimation (Allen et al. IPE), administrative impact assessment, rupture buffer analysis |
| 07 | `07_spatial_correlation.py` | PGA prediction (Boore-Atkinson GMPE), distance decay, aftershock KDE density, fault-perpendicular transects |
| 08 | `08_hazard_assessment.py` | Coulomb stress change, seismic gap analysis, liquefaction susceptibility, cascading event timeline |

## Setup and Usage

### Requirements

```
Python 3.10+
numpy
pandas
geopandas
matplotlib
scipy
shapely
pyproj
owslib
requests
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### Running the Analysis

```bash
# Run everything (fetch data + analyze)
python scripts/run_all.py

# Fetch data only
python scripts/run_all.py fetch

# Run analyses only (assumes data already downloaded)
python scripts/run_all.py analyze

# Run specific steps
python scripts/run_all.py 04 05 06
```

## Outputs

The pipeline generates **26 figures** and **16 CSV tables** covering rupture characterization, seismicity patterns, exposure assessment, ground motion analysis, and multi-hazard assessment.

## License

This project is for academic and research purposes. Data sources retain their respective licenses:
- USGS data: Public domain
- MIMU data: Subject to MIMU terms of use
- Mendeley data: CC BY 4.0

## Citation

If you use this analysis, please cite the data sources:

> USGS Earthquake Hazards Program. (2025). M 7.7 - 2025 Mandalay, Burma (Myanmar) Earthquake. Event ID: us7000pn9s.

> Surface rupture and offset measurements dataset: Mendeley Data, V3, doi:10.17632/gvxht9gh92.3

> Myanmar Information Management Unit (MIMU). Administrative boundaries and infrastructure GIS data. https://geonode.themimu.info/
