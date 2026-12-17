import matplotlib
matplotlib.use("Agg")  # no display needed in CI
import numpy as np
import pytest

NSIDE = 16


@pytest.fixture(scope="session")
def nside():
    return NSIDE


@pytest.fixture(scope="session")
def toy_cls():
    """A smooth, positive toy spectrum, long enough for lmax = 3*nside."""
    ell = np.arange(3 * NSIDE + 1, dtype=float)
    cl = 1e-10 / (ell + 1.0) ** 2
    cl[:2] = 0.0
    return cl


@pytest.fixture(scope="session", autouse=True)
def _offline_pixwin():
    """healpy >= 1.16 downloads pixel-window files on first use. If that is impossible
    (offline CI / sandbox), stub them with 1s so the rest of the pipeline is still tested."""
    import healpy as hp
    import healpy.sphtfunc as sph
    try:
        hp.pixwin(NSIDE, pol=True)
        yield
    except Exception:
        mp = pytest.MonkeyPatch()
        mp.setattr(sph, "pixwin",
                   lambda nside, pol=False, lmax=None: (np.ones((2, 3 * nside)) if pol else np.ones(3 * nside)) if lmax is None
                   else (np.ones((2, lmax + 1)) if pol else np.ones(lmax + 1)))
        yield
        mp.undo()
