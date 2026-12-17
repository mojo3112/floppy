import numpy as np
import healpy as hp
from floppy import Utils


def test_maskfunc_masks_zero_pixels():
    nside = 8
    m = np.arange(hp.nside2npix(nside), dtype=float)
    mask = np.ones_like(m); mask[:10] = 0
    out = Utils.maskfunc(m, mask)
    assert out.mask.sum() == 10


def test_smooth_map_preserves_monopole():
    nside = 16
    m = np.ones(hp.nside2npix(nside)) * 3.0
    s = Utils.smooth_map(m, fwhm=60)
    np.testing.assert_allclose(s, 3.0, rtol=1e-2)  # healpy quadrature error ~0.3%


def test_simpleplotter_saves(tmp_path):
    nside = 8
    m = np.random.default_rng(0).normal(size=hp.nside2npix(nside))
    out = tmp_path / "p.png"
    Utils.simpleplotter(m, title="t", save_path=str(out))
    assert out.exists()
