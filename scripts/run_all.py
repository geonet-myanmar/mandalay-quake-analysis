"""
Master runner script for Myanmar Earthquake Analysis Project.
28 March 2025 Mw 7.9 Myanmar (Mandalay) Earthquake - Sagaing Fault

Usage:
    python run_all.py              # Run all steps
    python run_all.py fetch        # Only fetch data
    python run_all.py analyze      # Only run analyses (assumes data exists)
    python run_all.py 01 03 05     # Run specific scripts by number
"""

import sys
import subprocess
import time
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent

# Ordered list of all analysis scripts
ALL_SCRIPTS = [
    ("01", "01_fetch_usgs_data.py", "Fetching USGS earthquake catalog data"),
    ("02", "02_fetch_mimu_data.py", "Fetching MIMU GeoNode administrative boundaries"),
    ("03", "03_fetch_mendeley_data.py", "Fetching/processing Mendeley surface rupture data"),
    ("04", "04_rupture_analysis.py", "Analyzing surface rupture characteristics"),
    ("05", "05_seismicity_analysis.py", "Analyzing seismicity and aftershock patterns"),
    ("06", "06_exposure_assessment.py", "Assessing exposure and impact on admin units"),
    ("07", "07_spatial_correlation.py", "Analyzing spatial correlations and ground motion"),
    ("08", "08_hazard_assessment.py", "Performing multi-hazard and stress analysis"),
]

FETCH_SCRIPTS = ["01", "02", "03"]
ANALYSIS_SCRIPTS = ["04", "05", "06", "07", "08"]


def run_script(num, filename, description):
    """Run a single analysis script and report status."""
    script_path = SCRIPTS_DIR / filename
    if not script_path.exists():
        print(f"  [SKIP] {filename} not found")
        return False

    print(f"\n{'='*70}")
    print(f"  [{num}/08] {description}")
    print(f"  Script: {filename}")
    print(f"{'='*70}")

    start = time.time()
    try:
        result = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=str(SCRIPTS_DIR),
            capture_output=False,
            timeout=600,  # 10 minute timeout per script
        )
        elapsed = time.time() - start

        if result.returncode == 0:
            print(f"\n  [OK] {filename} completed in {elapsed:.1f}s")
            return True
        else:
            print(f"\n  [FAIL] {filename} exited with code {result.returncode} ({elapsed:.1f}s)")
            return False

    except subprocess.TimeoutExpired:
        print(f"\n  [TIMEOUT] {filename} exceeded 10 minute limit")
        return False
    except Exception as e:
        print(f"\n  [ERROR] {filename}: {e}")
        return False


def main():
    print("=" * 70)
    print("  MYANMAR EARTHQUAKE ANALYSIS PROJECT")
    print("  28 March 2025 Mw 7.9 - Sagaing Fault, Mandalay Region")
    print("=" * 70)

    args = sys.argv[1:]

    if not args:
        scripts_to_run = ALL_SCRIPTS
    elif args[0] == "fetch":
        scripts_to_run = [s for s in ALL_SCRIPTS if s[0] in FETCH_SCRIPTS]
    elif args[0] == "analyze":
        scripts_to_run = [s for s in ALL_SCRIPTS if s[0] in ANALYSIS_SCRIPTS]
    else:
        # Run specific scripts by number
        scripts_to_run = [s for s in ALL_SCRIPTS if s[0] in args]

    if not scripts_to_run:
        print("No matching scripts found. Usage:")
        print("  python run_all.py              # Run all")
        print("  python run_all.py fetch        # Data acquisition only")
        print("  python run_all.py analyze      # Analysis only")
        print("  python run_all.py 01 05 06     # Specific scripts")
        sys.exit(1)

    print(f"\nWill run {len(scripts_to_run)} script(s):")
    for num, filename, desc in scripts_to_run:
        print(f"  [{num}] {desc}")

    total_start = time.time()
    results = []

    for num, filename, desc in scripts_to_run:
        success = run_script(num, filename, desc)
        results.append((num, filename, success))

    # Summary
    total_elapsed = time.time() - total_start
    passed = sum(1 for _, _, s in results if s)
    failed = sum(1 for _, _, s in results if not s)

    print(f"\n{'='*70}")
    print(f"  SUMMARY  ({total_elapsed:.1f}s total)")
    print(f"{'='*70}")
    for num, filename, success in results:
        status = "OK" if success else "FAIL"
        print(f"  [{status:4s}] {filename}")
    print(f"\n  Passed: {passed}/{len(results)}  |  Failed: {failed}/{len(results)}")

    if failed > 0:
        print("\n  Note: Some scripts may have failed due to missing data.")
        print("  Run 'python run_all.py fetch' first to download all datasets.")
    print()


if __name__ == "__main__":
    main()
