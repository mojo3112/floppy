![Package Logo](./floppy v0.8.1 logo.png)


TO DO STILL
Write up proper documentation and upload to the arXiv and add links below, and add installation instructions in this file
to fix github repo link in setup.py and to double check file, and to edit _init_.py once all classes are live
to test the installation process once complete!
(OPTIONAL) upload to PyPi through registration
also make sure to cite McEwen paper as this is just a python adaptation of their fortran code- with extra functionalities
finalise filter function and add snr and planck application tutorials




FiLtering OPtimally using PYthon (floppy) v0.8.1 
____________________________________________________________________________________________________________________________________________________

Version: 0.8.1
Latest Release: October 2025
Patch Updates: major bug and dependency fixes, addition of two new tutorials and function classes

----------------------------------------------------------------------------------------------------------------------------------------------------
License and Copyright Information

Copyright: Jahanvi Maheshwari 
Release Year: 2025

If you are using any part of this code, please cite the documentation paper:
The comprehensive documentation is found at the following link:


If you are using this code on the Planck 2018 data (DR4), please cite the following paper:

This is an open to public resource and can be used. If you would like to make changes to the source code, please contact us at: j.maheshwari@unsw.edu.au

----------------------------------------------------------------------------------------------------------------------------------------------------

Code Dependencies

To use floppy successfully, you will need to download the following codes:
CAMB, Cobaya, HEALpy, Matplotlib, NumPy, Pandas, SciPy, and Wheel.

The installation instructions can be found at their respective documentations. (Recommended to download all dependencies individually, the below setup file is if you are running the git clone.)

Alternatively, running the standalone_dependencies_install.py script should download all dependencies for this code.

Also note that downloading the floppy package should be sufficient if your goal is to run it out of the box. If you wish to alter the code, we suggest git cloning the repository.

You will also need to download the Planck Commander map, the HFI mask, and CMB Power Spectrum from the PLA into the data folder for callable functions - or change the source code to add file path for data files.

For the FFP10 noise variance maps, you can download the file contained in the data folder in the floppy repository. 

Alternatively, downloading and extracting all files from the data folder works too. (Recommended)

-----------------------------------------------------------------------------------------------------------------------------------------------------
Installation Instructions

The distribution name on PyPI is `floppy-cmb` (the name `floppy` belongs to an unrelated project). You still `import floppy`.

via pip (GitHub, works today)
    pip install "git+https://github.com/mojo3112/floppy.git"
    pip install "floppy-cmb[lensing] @ git+https://github.com/mojo3112/floppy.git"   # + true lensing (lenspyx)

via pip (PyPI, once published)
    pip install floppy-cmb
    pip install "floppy-cmb[lensing,cobaya]"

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

Class updates:

cambsims.py: the gaussian map simulator- done no further changes required
utils.py: the plot generator and masked function (all irrelevant functions that do not need to be associated with a specific class) - in progress
blobtemp.py: the map simulator for thermal bubble universe collision signatures using temperature profiles - done no further changes required
thermal_blob_filter.py: the filter generator for thermal bubble universe collision signatures- done- changes required once filter finalised
thermal_signficance.py: the significance algorithm generator for thermal bubble universe collision signatures - done no further changes required (independent of filter function_)












End floppy READ_ME
____________________________________________________________________________________________________________________________________________________
