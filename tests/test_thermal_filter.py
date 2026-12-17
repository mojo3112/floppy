import numpy as np
import healpy as hp
import pytest
from floppy import BlobTemp_Gen, TempBlob_Detect, TempBlob_Signifi

R = 0.35  # radians


@pytest.fixture(scope="module")
def det(nside, toy_cls):
    return TempBlob_Detect(nside, R, toy_cls)


def test_tau_blob(det, nside):
    tau = det.make_tau_blob()
    assert tau.shape == (hp.nside2npix(nside),)
    assert np.isclose(tau.max(), 1.0, atol=0.05)


def test_psi_lms_normalisation(det, nside):
    psi = det.make_psi_lms()
    assert psi.shape == (hp.Alm.getsize(2 * nside),)
    assert np.all(psi[:2] == 0)                 # monopole/dipole excluded
    assert np.all(np.isfinite(psi))


def test_filter_recovers_blob_location(det, nside):
    gen = BlobTemp_Gen(nside)
    theta0, phi0 = 1.2, 3.0
    blob = gen.blob_map_func(R, theta0, phi0, 1e-3)
    out = TempBlob_Detect.filter_apply(blob, det.make_psi_lms(), nside)
    assert out.shape == blob.shape
    peak = hp.pix2vec(nside, int(np.argmax(out)))
    sep = hp.rotator.angdist(peak, hp.ang2vec(theta0, phi0))
    assert sep < 3 * hp.nside2resol(nside)


def test_filter_is_linear(det, nside):
    psi = det.make_psi_lms()
    rng = np.random.default_rng(0)
    m = rng.normal(size=hp.nside2npix(nside))
    a = TempBlob_Detect.filter_apply(m, psi, nside)
    b = TempBlob_Detect.filter_apply(3.0 * m, psi, nside)
    np.testing.assert_allclose(b, 3.0 * a, atol=1e-8 * np.abs(b).max())


def test_signifi_and_threshold(nside):
    npix = hp.nside2npix(nside)
    rng = np.random.default_rng(1)
    filt = rng.normal(size=npix)
    s = TempBlob_Signifi.signifi(filt, np.zeros(npix), np.ones(npix), nside)
    np.testing.assert_allclose(s, np.abs(filt))

    wmax, pix, th, ph = TempBlob_Signifi.max_signifi(nside, s)
    assert wmax == s.max() and pix == np.argmax(s)
    assert 0 <= th <= np.pi and 0 <= ph < 2 * np.pi

    thr = np.percentile(s, 90)
    t = TempBlob_Signifi.thres_sig_map(thr, s, nside)
    assert np.all((t == 0) | (t > thr))
    assert np.count_nonzero(t) == np.count_nonzero(s > thr)


def test_extract_blob_maps_terminates(nside):
    npix = hp.nside2npix(nside)
    sig = np.zeros(npix)
    sig[10] = 5.0
    sig[npix // 2] = 4.0
    blobs = TempBlob_Signifi.extract_blob_maps(nside, sig.copy(), 0.1, 3.0)
    assert len(blobs) == 2
    assert blobs[0].max() == 5.0 and blobs[1].max() == 4.0


def test_alpha_and_snr(nside, toy_cls):
    alpha = TempBlob_Signifi.get_alpha(toy_cls, R, nside)
    assert alpha > 0
    assert np.isclose(TempBlob_Signifi.SNR_R(alpha, np.array([0.0, 2.0])), np.sqrt(alpha) * 2.0)
