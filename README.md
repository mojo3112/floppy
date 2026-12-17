![Package Logo](./floppylogo(201).png)


FiLtering OPtimally using PYthon (`floppy-cmb`) v0.8.1 
____________________________________________________________________________________________________________________________________________________

Version: 2.0.1
Latest Release: December 2026
Patch Updates: major bug and dependency fixes, addition of two new tutorials and function classes, noise simulator online, polarisation simulator online

----------------------------------------------------------------------------------------------------------------------------------------------------
License and Copyright Information

Copyright: Jahanvi Maheshwari 
Release Year (v1.0.0): 2025
Release Year (v2.0.1): 2026

If you are using any part of this code, please cite the documentation paper:
[TBA]

The comprehensive documentation is found at the following link:
[TBA]

If you are using this code on the Planck 2018 data (PR3), please cite the following paper:
[Planck 2018 results. I. Overview](https://inspirehep.net/literature/1682875)

This is an open to public resource and can be used. If you would like to make changes to the source code, please contact us at: j.maheshwari@unsw.edu.au

----------------------------------------------------------------------------------------------------------------------------------------------------

Code Dependencies

To use `floppy-cmb` successfully, you will need to download the following codes:
`camb`, `cobaya`, `healpy`, `matplotlib`, `numpy`, `pandas`, `scipy`, and `wheel`.

The installation instructions can be found at their respective documentations. (Recommended to download all dependencies individually, the below setup file is if you are running the `git clone`.)

Alternatively, running the `standalone_dependencies_install.py` script should download all dependencies for this code.

Also note that downloading the `floppy-cmb` package should be sufficient if your goal is to run it out of the box. If you wish to alter the code, we suggest git cloning the repository.

You will also need to download the Planck Commander map, the HFI mask, and CMB Power Spectrum from the PLA into the data folder for callable functions - or change the source code to add file path for data files.

For the Commander-like noise variance maps, you can download the files contained in the `data` folder and utilise them in the `NoiseSimulator` code. 

Alternatively, downloading and extracting all files from the `data` folder works too. (Recommended)

-----------------------------------------------------------------------------------------------------------------------------------------------------
Installation Instructions

The distribution name on PyPI is `floppy-cmb` (the name `floppy` belongs to an unrelated project). You still call `import floppy` to use it via interactive notebooks.

via pip (GitHub, works today)
    pip install "git+https://github.com/mojo3112/floppy.git"
    pip install "floppy-cmb[lensing] @ git+https://github.com/mojo3112/floppy.git"   # + true lensing (lenspyx)

via pip (PyPI, once published (2028 official publication))
    pip install floppy-cmb   # This install a lite version which allows basic functionality, but no `cobaya` or `lenspyx` functionality.
    pip install "floppy-cmb[lensing,cobaya]"  # This installs the `lenspyx` and `cobaya` dependencies which are not available in the lite version.

via git clone (if you want to edit the code)
    git clone https://github.com/mojo3112/floppy.git
    cd floppy
    pip install -e ".[dev,lensing,cobaya]"
    pytest            # fast tests
    pytest -m slow    # CAMB / polarisation tests

Quick check
    python -c "import floppy; print(floppy.__version__)"

Noise simulation: solving F_cls
    from floppy import Noise_Simulator
    G = Noise_Simulator.make_G("ffp10_var_map_100ghz_IEB_fullres.fits")
    Noise_Simulator.generate_F_cls(G, "target_Hcls.txt", save_path="F_cls.txt")
    sim = Noise_Simulator("F_cls.txt", "ffp10_var_map_100ghz_IEB_fullres.fits", nside=2048)
    maps = sim.noise_simulate(seed=1)

-----------------------------------------------------------------------------------------------------------------------------------------------------

Tutorials
This package comes with **five** tutorial files in order:
-> basicrun_tutorial.ipynb : this notebook walks through the following:
    1. map generation (w and wo noise, w and wo cmb, w and wo blobs) - done
    2. blob detection tutorial - done with current filters (to be updated in later version)
    3. significance map generation - done - this has dependence on the 'avg for R=10.fits'; 'std for R=10.fits' and 'thresholds arr 0.8.txt' files.
        3.1 thresholded map generation - done


-> planck_tutorial.ipynb : this notebook is a run out of the box file that can be run on Planck Commander data (run kind of executable, .py) 

-> snr_tutorial.ipynb :  this notebook walks through generation of signal to noise ratio tutorial file

-> sensitivity_tutorial.ipynb :  notebook to construct sensitivity grid plots tutorial file 

-> cobaya_tutorial.ipynb : We  provide the likelihood python script and .yaml files with this package to allow for runs with Cobaya labelled: bubblelikelihood.py and bubble.yaml. Note these are for the temperature bubble universe collision profile, and future versions of floppy will provide additional likelihood + yaml files for different use cases. Note: these can be run via shell or via any Python interpretors that are compatible with Cobaya. See the Cobaya documentation for more information about external likelihoods.

-----------------------------------------------------------------------------------------------------------------------------------------------------
Copyright Jahanvi Maheshwari (2025).









End floppy READ_ME
____________________________________________________________________________________________________________________________________________________
