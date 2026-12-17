#!/usr/bin/env python3


# python script to download all dependencies

# the following will be downloaded
# camb
# healpy
# matplotlib
# numpy
# pandas
# scipy
# wheel

# As well as the Planck data (map, mask) from the Planck Legacy Archive
# to download the FFP10 noise variance maps, see the Read Me file.



import os
import subprocess
import urllib.request
from pathlib import Path

# ----------------------------
# Define packages and files
# ----------------------------

REQUIRED_PACKAGES = [
    "camb",
    "healpy",
    "matplotlib",
    "numpy",
    "pandas",
    "scipy",
    "wheel"
]

PLANCK_DATA_URLS = {
    "COM_CMB_IQU-commander_2048_R3.00_full.fits": "https://pla.esac.esa.int/pla/slcache/COM_CMB_IQU-commander_2048_R3.00_full.fits",
    "COM_Mask_CMB-common-Mask-Int_2048_R3.00.fits": "https://pla.esac.esa.int/pla/slcache/COM_Mask_CMB-common-Mask-Int_2048_R3.00.fits",
    "COM_PowerSpect_CMB-base-plikHM-TTTEEE-lowl-lowE-lensing-minimum-theory_R3.01.txt" : "https://pla.esac.esa.int/pla/slcache/COM_PowerSpect_CMB-base-plikHM-TTTEEE-lowl-lowE-lensing-minimum-theory_R3.01.txt"
}

DATA_DIR = Path("data")


# ----------------------------
# Helper functions
# ----------------------------

def install_packages(packages):
    print("\n Installing required Python packages...\n")
    for pkg in packages:
        print(f"  Installing: {pkg}")
        subprocess.check_call(["pip", "install", pkg])
    print("\n Package installation complete.\n")


def download_file(url, dest_path):
    print(f"  Downloading {url}")
    try:
        urllib.request.urlretrieve(url, dest_path)
        print(f"Downloaded to {dest_path}")
    except Exception as e:
        print(f"❌ Failed to download {url}.\nError: {e}")


def download_planck_data():
    print("\n Downloading Planck Commander map and mask...\n")
    DATA_DIR.mkdir(exist_ok=True)
    for name, url in PLANCK_DATA_URLS.items():
        filename = url.split("/")[-1]
        dest = DATA_DIR / filename
        if dest.exists():
            print(f"  {filename} already exists. Skipping.")
        else:
            download_file(url, dest)
    print("\n Planck data download complete.\n")


# ----------------------------
# Main execution
# ----------------------------

def main():
    print(" Setting up your CMB analysis environment...\n")
    install_packages(REQUIRED_PACKAGES)
    download_planck_data()
    print(" Setup complete! You are ready to run your analysis.\n")


if __name__ == "__main__":
    main()
