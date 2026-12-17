"""Polarisation blob tests. CAMB + a dense profile table make these slow -> `pytest -m slow`."""
import numpy as np
import healpy as hp
import pytest
from floppy import BlobPolGen, PolBlob_Detect

pytestmark = pytest.mark.slow
NS = 16


def test_integral_alpha_support():
    gen = BlobPolGen(NS)
    out = BlobPolGen.integral_alpha(gen.vis_z, gen.alpha, 1.0, np.cos(0.3))
    assert out.shape == gen.alpha.shape and np.all(np.isfinite(out)) and np.all(out >= 0)


def test_pol_filter_kernel_and_map():
    det = PolBlob_Detect(NS, 20.0, 1e-10 / (np.arange(3 * NS + 1) + 1.0) ** 2)
    psi = det.make_psi_lmE()
    assert psi.shape == (hp.Alm.getsize(2 * NS),)
    assert np.all(np.isfinite(psi))

    gen = BlobPolGen(NS)
    almE, almB, Q, U = gen.E_B_almsnmaps(np.radians(20), 1e-4, 1.0, 1.0, returnQU=True)
    assert Q.shape == U.shape == (hp.nside2npix(NS),)
