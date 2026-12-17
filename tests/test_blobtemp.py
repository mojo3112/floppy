import numpy as np
import healpy as hp
from floppy import BlobTemp_Gen


def test_profile_limits():
    tc = 0.3
    assert np.isclose(BlobTemp_Gen.just_taus_make(tc, 0.0), 1.0)           # unit amplitude at centre
    assert np.isclose(BlobTemp_Gen.just_taus_make(tc, tc * 1.5), 0.0)      # zero outside the bubble
    inside = BlobTemp_Gen.just_taus_make(tc, np.linspace(0, tc * 0.99, 20))
    assert np.all(np.diff(inside) < 0)                                      # monotonically decreasing


def test_bubble_amplitude_scales_with_z0():
    a1 = BlobTemp_Gen.bubble_amplitude(0.3, 1.0, 0.1)
    a2 = BlobTemp_Gen.bubble_amplitude(0.3, 2.5, 0.1)
    assert np.isclose(a2, 2.5 * a1)


def test_blob_map(nside):
    gen = BlobTemp_Gen(nside)
    theta0, phi0, tc, z0 = 1.0, 2.0, 0.4, 1e-4
    m = gen.blob_map_func(tc, theta0, phi0, z0)
    assert m.shape == (hp.nside2npix(nside),)
    assert 0 < m.max() <= z0 * (1 + 1e-9)
    # peak sits next to the requested centre
    peak = hp.pix2vec(nside, int(np.argmax(m)))
    assert hp.rotator.angdist(peak, hp.ang2vec(theta0, phi0)) < 2 * hp.nside2resol(nside)
    # nothing outside the disc
    centre = hp.ang2vec(theta0, phi0)
    outside = np.setdiff1d(np.arange(m.size), hp.query_disc(nside, centre, tc))
    assert np.all(m[outside] == 0)
