<p align="center">
  <img src="https://raw.githubusercontent.com/mojo3112/floppy/main/docs/floppy_logo.png" alt="floppy logo" width="320">
</p>

<h1 align="center">floppy</h1>
<p align="center"><b>FiLtering OPtimally using PYthon</b><br>
Optimal filtering for bubble-collision signatures in CMB temperature and polarisation data</p>

<p align="center">
  <a href="https://github.com/mojo3112/floppy/actions/workflows/tests.yml"><img src="https://github.com/mojo3112/floppy/actions/workflows/tests.yml/badge.svg" alt="tests"></a>
  <img src="https://img.shields.io/badge/python-%E2%89%A53.10-blue" alt="python">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="license">
</p>

| | |
|---|---|
| **Package (PyPI name)** | `floppy-cmb` &nbsp;(imported as `import floppy`) |
| **Version** | 2.0.1 |
| **Latest release** | December 2026 |
| **Author** | Jahanvi Maheshwari (UNSW) |
| **Contact** | j.maheshwari@unsw.edu.au |

> **Note on naming.** The name `floppy` on PyPI belongs to an unrelated project, so the distribution is published as `floppy-cmb`. The Python import name remains `floppy`.

---

## Table of contents

1. [Overview](#overview)
2. [Installation](#installation)
3. [Required data](#required-data)
4. [Quick start](#quick-start)
5. [Noise simulation](#noise-simulation)
6. [Package contents](#package-contents)
7. [Tutorials](#tutorials)
8. [Testing](#testing)
9. [Citation and acknowledgements](#citation-and-acknowledgements)
10. [License and contact](#license-and-contact)

---

## Overview

`floppy` is a Python package for searching for the imprints of cosmic bubble collisions in Cosmic Microwave Background (CMB) data. It provides a complete pipeline, from simulation through detection to statistical significance:

- **Simulation.** Gaussian CMB realisations from CAMB power spectra (temperature and polarisation), optional true lensing via `lenspyx`, FFP10-like pixel-weighted noise, and bubble-collision templates in both temperature and polarisation.
- **Optimal filtering.** Matched filters for thermal (temperature) and polarisation (E-mode) collision signatures, applied on the sphere in harmonic space with HEALPix.
- **Significance and detection.** Significance maps relative to Gaussian simulations, thresholding, blob extraction, signal-to-noise estimation and adjacency/p-value analysis of candidate features.
- **Inference.** An external [Cobaya](https://cobaya.readthedocs.io) likelihood for the temperature collision profile.

`floppy` is a Python adaptation of the optimal-filtering approach of McEwen et al. (originally implemented in Fortran), with additional functionality. See [Citation and acknowledgements](#citation-and-acknowledgements).

---

## Installation

`floppy` requires **Python 3.10 or newer**. Core dependencies (`numpy`, `scipy`, `healpy`, `camb`, `matplotlib`, `pandas`, `joblib`) are installed automatically by `pip`. Use of a virtual environment is recommended.

### From GitHub (available now)

```bash
pip install "git+https://github.com/mojo3112/floppy.git"
```

With optional extras (see below):

```bash
pip install "floppy-cmb[lensing,cobaya] @ git+https://github.com/mojo3112/floppy.git"
```

### From PyPI (planned; official publication 2028)

```bash
pip install floppy-cmb                  # lite install: core functionality
pip install "floppy-cmb[lensing,cobaya]"   # adds lenspyx and cobaya
```

### Optional extras

| Extra | Installs | Needed for |
|---|---|---|
| `lensing` | `lenspyx` | `CMB_Simulator.lensed_map_gen` (true, non-Gaussian lensing) |
| `cobaya` | `cobaya` | `floppy.bubblelikelihood` (MCMC likelihood runs) |
| `dev` | `pytest` | running the test suite |
| `all` | all of the above | |

The lite install provides all simulation, filtering and significance functionality, but not true lensing or Cobaya likelihood runs.

### From source (for development)

```bash
git clone https://github.com/mojo3112/floppy.git
cd floppy
pip install -e ".[dev,lensing,cobaya]"
```

### Verify the installation

```bash
python -c "import floppy; print(floppy.__version__)"
```

A script, `standalone_dependencies_install.py`, is also included in the repository to install dependencies and download the Planck data files in one step.

---

## Required data

The package code runs without any data files, but analysis of real data requires the following products from the [Planck Legacy Archive (PLA)](https://pla.esac.esa.int):

- Planck 2018 (PR3) **Commander CMB map**: `COM_CMB_IQU-commander_2048_R3.00_full.fits`
- Planck 2018 **common intensity mask**: `COM_Mask_CMB-common-Mask-Int_2048_R3.00.fits`
- Planck 2018 **best-fit CMB power spectrum** (e.g. `COM_PowerSpect_CMB-base-plikHM-TTTEEE-lowl-lowE-lensing-minimum-theory_R3.01.txt`)

Place these in a `data/` folder, or pass explicit file paths to the relevant functions.

The Commander-like noise variance maps used by `Noise_Simulator` are provided in the `data/` folder of the GitHub repository. Downloading and extracting the whole `data/` folder is recommended.

> **Note.** On first use, recent versions of `healpy` download HEALPix pixel-window files, so the first simulation requires an internet connection.

---

## Quick start

Simulate a CMB map, inject a thermal bubble-collision signature, filter, and compute the maximum significance:

```python
import numpy as np
from floppy import CMB_Simulator, BlobTemp_Gen, TempBlob_Detect, TempBlob_Signifi

nside = 256
R = np.radians(15)                       # angular size of the collision (radians)

# 1. CMB realisation from a CAMB power spectrum
sim = CMB_Simulator(nside)
cls = sim.gauss_power_spec_gen()
cmb = sim.simulate(cls, iter_num=1)      # iter_num is the random seed

# 2. Inject a collision: size, colatitude, longitude (radians), amplitude
blob = BlobTemp_Gen(nside).blob_map_func(R, np.radians(100), np.radians(40), 1e-4)
data = cmb + blob

# 3. Build the optimal filter and apply it
detector = TempBlob_Detect(nside, R, cls)
psi_lms = detector.make_psi_lms()
filtered = TempBlob_Detect.filter_apply(data, psi_lms, nside)

# 4. Significance relative to the Gaussian (mean, std) maps for this R
sig = TempBlob_Signifi.signifi(filtered, np.zeros_like(filtered),
                               np.full_like(filtered, filtered.std()), nside)
peak, pixel, theta, phi = TempBlob_Signifi.max_signifi(nside, sig)
```

In real analyses the mean and standard deviation maps come from a large ensemble of Gaussian simulations at each filter scale `R`, rather than from the single map as in this illustration. All angles are in **radians** unless stated otherwise.

---

## Noise simulation

`Noise_Simulator` produces FFP10-like noise, `H_X = G_X · F_X` for X in {T, E, B}, where `F_X` are isotropic Gaussian fields and `G_X` is the normalised pixel weighting derived from the noise variance maps. The spectra `F_cls` must be solved once for a given resolution and variance map; this does not require an existing simulator instance.

```python
from floppy import Noise_Simulator

var_map = "ffp10_var_map_100ghz_IEB_fullres.fits"

# One-off: solve for F_cls given the weighting G and the target average spectra
G = Noise_Simulator.make_G(var_map)
Noise_Simulator.generate_F_cls(G, "target_Hcls.txt", save_path="F_cls.txt")

# Simulate
sim = Noise_Simulator("F_cls.txt", var_map, nside=2048)
maps = sim.noise_simulate(seed=1)                   # [T, E, B] maps
iqu  = sim.noise_simulate(seed=1, output="IQU")     # [T, Q, U], to add to a CMB map
```

The target spectra must be in the order `[TT, EE, BB, (TE, EB, TB)]`, with `lmax = 3*nside - 1`, and in consistent units (K² for the spectra, with a dimensionless `G`). At `nside = 2048` the solver is memory-intensive (the Legendre matrices occupy roughly 450 MB each).

---

## Package contents

| Module | Main class | Purpose |
|---|---|---|
| `cambsims` | `CMB_Simulator` | Gaussian and lensed CMB simulations (T, or T/Q/U), masking |
| `noise_sim` | `Noise_Simulator` | FFP10-like noise simulation and `F_cls` solver |
| `blobtemp` | `BlobTemp_Gen` | Thermal (temperature) bubble-collision profiles and maps |
| `blobpol` | `BlobPolGen` | Polarisation bubble-collision profiles (Q, U, E, B) |
| `thermal_blob_filter` | `TempBlob_Detect` | Optimal filter construction and application (temperature) |
| `pol_blob_filter` | `PolBlob_Detect` | Optimal filter construction and application (E-mode) |
| `thermal_significance` | `TempBlob_Signifi` | Significance maps, thresholding, blob extraction, SNR |
| `adjacency_analysis` | `Adjacent_evals` | Adjacency, p-value and confidence-interval analysis of candidates |
| `bubblelikelihood` | `MyLikelihood` | Cobaya external likelihood (requires the `cobaya` extra) |
| `utils` | `Utils` | Plotting (Mollweide, Cartesian, 3-D) and masking helpers |

---

## Tutorials

Five tutorial notebooks, in suggested order, are provided in the `tutorials/` folder:

1. **`basicrun_tutorial.ipynb`**: map generation (with and without noise, CMB and collisions); blob detection with the current filters; significance and thresholded map generation. Depends on the files `avg for R=10.fits`, `std for R=10.fits` and `thresholds arr 0.8.txt`.
2. **`planck_tutorial.ipynb`**: an out-of-the-box run on the Planck Commander data.
3. **`snr_tutorial.ipynb`**: signal-to-noise ratio calculation.
4. **`sensitivity_tutorial.ipynb`**: construction of sensitivity grid plots.
5. **`cobaya_tutorial.ipynb`**: runs with Cobaya using `bubblelikelihood.py` and `bubble.yaml`. These describe the temperature collision profile; additional likelihoods and `.yaml` files for other use cases are planned for future versions. External likelihoods can be run from the shell or any Cobaya-compatible interpreter (see the Cobaya documentation).

---

## Testing

```bash
pip install -e ".[dev,lensing]"
pytest             # fast tests (a few seconds)
pytest -m slow     # CAMB and polarisation tests
```

Tests run at low resolution and are also executed by continuous integration on every push.

---

## Citation and acknowledgements

If you use any part of this code, please cite the following (documentation paper will be released with PyPI availability):

```bibtex
@article{Maheshwari2026floppycmb,
  title={floppy-cmb github},
  author={Maheshwari, Jahanvi},
  journal={tbaX},
  year={2026},
  url={https:/github.com/mojo3112/floppy.git}
}
```


If you use `floppy` on Planck 2018 (PR3) data, please also cite:

> Planck Collaboration, *Planck 2018 results. I. Overview and the cosmological legacy of Planck*. [INSPIRE record](https://inspirehep.net/literature/1682875)

`floppy` is a Python adaptation of the optimal bubble-collision filtering code of McEwen et al. [reference TBA], with extended functionality.

---

## License and contact

Released under the [MIT License](LICENSE). Copyright © 2025–2026 Jahanvi Maheshwari.

To report a bug, please open an [issue](https://github.com/mojo3112/floppy/issues). To propose changes to the source code, or for any other enquiry, contact j.maheshwari@unsw.edu.au.
