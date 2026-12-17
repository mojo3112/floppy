import numpy as np
import healpy as hp
import pytest
from floppy import CMB_Simulator

NS = 16


@pytest.fixture(scope="module")
def sim_T():
    return CMB_Simulator(NS, pol=False)


@pytest.fixture(scope="module")
def sim_P():
    return CMB_Simulator(NS, pol=True)


@pytest.fixture(scope="module")
def cl_T(sim_T):
    return sim_T.gauss_power_spec_gen()


@pytest.fixture(scope="module")
def cl_P(sim_P):
    return sim_P.gauss_power_spec_gen()


def test_power_spectra(cl_T, cl_P):
    assert cl_T.shape[0] >= 3 * NS  # CAMB may return extra ells
    assert np.all(cl_T[:2] == 0) and np.all(cl_T[2:] > 0)
    assert len(cl_P) == 4                       # TT EE BB TE
    np.testing.assert_allclose(cl_P[0], cl_T)


def test_temperature_simulation(sim_T, cl_T):
    m1 = sim_T.simulate(cl_T, iter_num=5)
    m2 = sim_T.simulate(cl_T, iter_num=5)
    m3 = sim_T.simulate(cl_T, iter_num=6)
    assert m1.shape == (hp.nside2npix(NS),)
    np.testing.assert_allclose(m1, m2)
    assert not np.allclose(m1, m3)
    assert abs(np.mean(m1)) < 1e-5              # dipole/monopole removed


def test_polarised_simulation(sim_P, cl_P):
    m = sim_P.simulate(cl_P, iter_num=1)
    assert m.shape == (3, hp.nside2npix(NS))
    out = sim_P.simulate(cl_P, iter_num=1, return_EB=True)
    assert len(out) == 5


def test_cells_required_for_unlensed(sim_T):
    with pytest.raises(ValueError):
        sim_T.simulate(None)


def test_mask(tmp_path, cl_T):
    mask = np.ones(hp.nside2npix(NS)); mask[:50] = 0
    p = tmp_path / "mask.fits"
    hp.write_map(str(p), mask)
    sim = CMB_Simulator(NS, mask=str(p))
    m = sim.simulate(cl_T, iter_num=0, apply_mask=True)
    assert m.mask.sum() == 50


def test_lensed_needs_lenspyx_or_works():
    lenspyx = pytest.importorskip("lenspyx")
    sim = CMB_Simulator(NS, pol=False)
    spectra = sim.unlensed_power_spec_gen()
    assert len(spectra) == 2
    m = sim.simulate(spectra, iter_num=2, lensed=True)
    assert m.shape == (hp.nside2npix(NS),)


def test_lensed_without_lenspyx_gives_helpful_error(monkeypatch):
    import builtins
    real = builtins.__import__
    def fake(name, *a, **k):
        if name == "lenspyx":
            raise ImportError("no lenspyx")
        return real(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", fake)
    sim = CMB_Simulator(NS, pol=False)
    with pytest.raises(ImportError, match="floppy-cmb\\[lensing\\]"):
        sim.lensed_map_gen(spectra=[np.zeros(3 * NS), np.zeros(3 * NS)], seed=1)
