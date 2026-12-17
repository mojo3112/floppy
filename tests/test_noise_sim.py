import numpy as np
import healpy as hp
import pytest
from floppy import Noise_Simulator

NS = 8
LMAX = 3 * NS - 1
NPIX = hp.nside2npix(NS)


def _var_maps(seed=0):
    rng = np.random.default_rng(seed)
    return 1e-12 * (1.0 + 0.3 * rng.random((3, NPIX)))   # smooth-ish positive variances


def _target_cls():
    ell = np.arange(LMAX + 1, dtype=float)
    base = 1e-12 / (ell + 1.0) ** 0.5
    return np.array([base, 0.5 * base, 0.2 * base])


def test_make_G_normalised():
    G = Noise_Simulator.make_G(_var_maps())
    assert G.shape == (3, NPIX)
    np.testing.assert_allclose(G.mean(axis=1), 1.0)


def test_make_G_rejects_bad_shape():
    with pytest.raises(ValueError):
        Noise_Simulator.make_G(np.ones((2, NPIX)))


def test_generate_F_cls_uniform_G_returns_target():
    """If G == 1 everywhere the weighting is the identity, so F_cls must equal the target."""
    G = np.ones((3, NPIX))
    h = _target_cls()
    F = Noise_Simulator.generate_F_cls(G, h, verbose=False)
    assert F.shape == (6, LMAX + 1)
    np.testing.assert_allclose(F[:3], h, rtol=1e-3, atol=1e-18)
    assert np.all(F[3:] == 0)


def test_generate_F_cls_nonuniform_G():
    G = Noise_Simulator.make_G(_var_maps())
    h = _target_cls()
    F = Noise_Simulator.generate_F_cls(G, h, verbose=False)
    assert np.all(F >= 0)                                    # NNLS: non-negative spectra
    # since mean(G)=1 and G is nearly flat, F should be close to the target
    np.testing.assert_allclose(F[0][2:], h[0][2:], rtol=0.2)


def test_generate_F_cls_from_files_and_save(tmp_path):
    G = Noise_Simulator.make_G(_var_maps())
    hfile = tmp_path / "hcls.txt"
    np.savetxt(hfile, np.vstack([_target_cls(), np.zeros((3, LMAX + 1))]))
    out = tmp_path / "F_cls.txt"
    F = Noise_Simulator.generate_F_cls(G, str(hfile), save_path=out, verbose=False)
    np.testing.assert_allclose(np.loadtxt(out), F)
    # a directory also works
    Noise_Simulator.generate_F_cls(G, str(hfile), save_path=tmp_path, verbose=False)


def test_generate_F_cls_input_validation():
    with pytest.raises(ValueError):
        Noise_Simulator.generate_F_cls(np.ones(NPIX), _target_cls())
    with pytest.raises(ValueError):
        Noise_Simulator.generate_F_cls(np.ones((3, NPIX)), np.ones(LMAX + 1))


@pytest.fixture(scope="module")
def sim():
    G_var = _var_maps()
    F = Noise_Simulator.generate_F_cls(Noise_Simulator.make_G(G_var), _target_cls(), verbose=False)
    return Noise_Simulator(F, G_var, nside=NS)


def test_instance_without_fcls_cannot_simulate_but_can_solve():
    s = Noise_Simulator(None, _var_maps(), nside=NS)
    with pytest.raises(ValueError):
        s.noise_simulate(1)
    F = s.generate_F_cls(s.G, _target_cls(), verbose=False)      # callable from the instance too
    assert F.shape == (6, LMAX + 1)


def test_wrong_shapes_rejected():
    with pytest.raises(ValueError):
        Noise_Simulator(np.zeros((6, 10)), _var_maps(), nside=NS)
    with pytest.raises(ValueError):
        Noise_Simulator(np.zeros((6, LMAX + 1)), _var_maps(), nside=16)


def test_noise_simulate_reproducible_and_shapes(sim):
    a = sim.noise_simulate(7)
    b = sim.noise_simulate(7)
    c = sim.noise_simulate(8)
    assert a.shape == (3, NPIX)
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a, c)
    iqu = sim.noise_simulate(7, output="IQU")
    assert iqu.shape == (3, NPIX)
    with pytest.raises(ValueError):
        sim.noise_simulate(7, output="XYZ")


def test_noise_simulate_cls_and_save(sim, tmp_path):
    maps, cls = sim.noise_simulate(3, return_cls=True, save_path=tmp_path)
    assert len(cls) == 6 and len(cls[0]) == LMAX + 1
    assert (tmp_path / "noise_sim_IEB_00003.fits").exists()
    back = hp.read_map(str(tmp_path / "noise_sim_IEB_00003.fits"), field=(0, 1, 2))
    np.testing.assert_allclose(back, maps, rtol=1e-5, atol=1e-18)
