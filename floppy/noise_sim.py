# ffp10-like noise simulation module
import numpy as np
import healpy as hp
from pathlib import Path
from numpy.polynomial.legendre import leggauss, legvander
from scipy.optimize import nnls


def _as_array(x, loader):
    """Accept either an in-memory array or a path to a file."""
    if isinstance(x, (str, Path)):
        return loader(str(x))
    return np.asarray(x)


class Noise_Simulator:
    """
    FFP10-like 100 GHz noise simulator:  H_X = G_X * F_X  for X in {T, E, B},
    where F_X are isotropic Gaussian fields with the pre-solved spectra F_cls and
    G_X = sqrt(variance map) / mean(sqrt(variance map)).

    The F_cls are tied to the nside and variance maps they were solved with, so
    this class only runs at that nside (re-solve F_cls to use another one).

    Workflow
    --------
    1. Solve F_cls ONCE (no instance needed):
           G = Noise_Simulator.make_G("ffp10_var_map_100ghz_IEB_fullres.fits")
           Noise_Simulator.generate_F_cls(G, "target_Hcls.txt", save_path="F_cls.txt")
    2. Simulate:
           sim = Noise_Simulator("F_cls.txt", "ffp10_var_map_100ghz_IEB_fullres.fits", nside=2048)
           maps = sim.noise_simulate(seed=1)
    """

    def __init__(self, fcls_path, var_map_path, nside=2048):
        """
        fcls_path / var_map_path may be file paths or in-memory arrays
        (F_cls: (6, 3*nside); variance maps: (3, npix) for I, E, B).
        fcls_path=None builds the instance (G map only) without simulating, e.g. to
        call self.generate_F_cls(self.G, hcls) -- though the static call works too.
        """
        self.nside = nside
        self.lmax = 3 * nside - 1

        self.G = self.make_G(var_map_path, nside=nside)   # (3, npix)

        self.fcls = None
        if fcls_path is not None:
            # F_cls in healpy "new" order [TT, EE, BB, TE, EB, TB], shape (6, lmax+1)
            fcls = _as_array(fcls_path, np.loadtxt)
            if fcls.shape != (6, self.lmax + 1):
                raise ValueError(f"F_cls has shape {fcls.shape}, expected (6, {self.lmax + 1}). "
                                 "They must be solved at this nside (lmax = 3*nside-1).")
            self.fcls = fcls

    # ------------------------------------------------------------------
    @staticmethod
    def make_G(var_map, nside=None):
        """
        Build the pixel weighting G_X = sqrt(var_X) / mean(sqrt(var_X)).

        var_map : path to a FITS file with fields (I, E, B), or a (3, npix) array.
        nside   : if given, checked against the map's nside.
        Returns (3, npix) array.
        """
        # field=(0,1,2) is required, otherwise read_map returns only the first map
        var = _as_array(var_map, lambda p: hp.read_map(p, field=(0, 1, 2)))
        if var.ndim != 2 or var.shape[0] != 3:
            raise ValueError(f"variance map must have shape (3, npix), got {var.shape}")
        if nside is not None and hp.get_nside(var[0]) != nside:
            raise ValueError(f"variance map is nside {hp.get_nside(var[0])}, expected {nside}.")
        std = np.sqrt(var)
        return std / np.mean(std, axis=1, keepdims=True)

    # ------------------------------------------------------------------
    def noise_simulate(self, seed, output="IEB", save_path=None, return_cls=False):
        """
        Simulate one FFP10-like noise realisation for a given random seed.

        output : "IEB" -> [H_T, H_E, H_B], scalar maps (the model's native output)
                 "IQU" -> T, Q, U maps built from the weighted T/E/B alm (use this to add to a CMB map)
        save_path : directory to write the maps to (filename includes output type and seed)
        return_cls : also return the six spectra [TT, EE, BB, TE, EB, TB] of this realisation

        Returns maps, or (maps, cls) if return_cls=True.
        """
        if output not in ("IEB", "IQU"):
            raise ValueError("output must be 'IEB' or 'IQU'")
        if self.fcls is None:
            raise ValueError("No F_cls loaded: pass fcls_path to the constructor "
                             "(solve them first with Noise_Simulator.generate_F_cls).")

        np.random.seed(seed)                                    # healpy draws from the global numpy RNG
        alm = hp.synalm(self.fcls, lmax=self.lmax, new=True)    # rows: T, E, B

        F = [hp.alm2map(a, self.nside, lmax=self.lmax) for a in alm]
        H = [f * g for f, g in zip(F, self.G)]                  # H_X = G_X * F_X

        # the weighted alm are needed for the spectra and for the IQU conversion
        hlm = None
        if return_cls or output == "IQU":
            hlm = [hp.map2alm(h, lmax=self.lmax, iter=3) for h in H]

        if output == "IQU":
            maps = hp.alm2map(hlm, self.nside, lmax=self.lmax, pol=True)   # (3, npix): T, Q, U
        else:
            maps = np.array(H)                                            # (3, npix): T, E, B

        # save BEFORE returning, so save_path works together with return_cls
        if save_path is not None:
            fname = Path(save_path) / f"noise_sim_{output}_{seed:05d}.fits"
            hp.write_map(str(fname), maps, overwrite=True)
            print(f"Saved noise simulation to: {fname}")

        if return_cls:
            return maps, hp.alm2cl(hlm)                         # [TT, EE, BB, TE, EB, TB]
        return maps

    # ------------------------------------------------------------------
    @staticmethod
    def generate_F_cls(G_map, h_cls, save_path=None, verbose=True):
        """
        Solve for the isotropic spectra F_cls such that the pixel-weighted field
        H = G * F has (average) power spectrum equal to the target h_cls.

        This is a staticmethod: you do NOT need an instance (and so do not need
        F_cls to already exist) -- just give it the G map and the target H_cls.
        It also works from an instance:  sim.generate_F_cls(sim.G, hcls).

        Inputs:
        - G_map : (3, npix) array (as returned by Noise_Simulator.make_G) -- or a list of 3
                  maps. The nside is inferred from it.
        - h_cls : target average FFP10 spectra, either a path to a text file or an array,
                  in [TT, EE, BB, (TE, EB, TB)] order, shape (>=3, lmax+1). Only TT/EE/BB are used.
                  To use the result with Noise_Simulator, lmax must be 3*nside-1.
        - save_path : optional. File path (or directory, in which case 'F_cls.txt' is used)
                  to save the (6, lmax+1) result with np.savetxt.
        - verbose : print per-field solve diagnostics.

        Outputs:
        - F_cls : (6, lmax+1) array, [TT, EE, BB, TE, EB, TB]; TE/EB/TB are zero.

        NOTE: Make sure everything is in the same units. If h_cls are in K^2, G is
        dimensionless (as built by make_G) and F_cls come out in K^2.
        NOTE: memory: the Legendre matrices are ~(2*lmax x lmax) doubles; at nside=2048 that is ~450 MB each.
        """
        G_map = np.asarray(G_map, dtype=float)
        if G_map.ndim != 2 or G_map.shape[0] != 3:
            raise ValueError(f"G_map must have shape (3, npix), got {G_map.shape}")
        nside = hp.npix2nside(G_map.shape[1])

        h_cls = _as_array(h_cls, np.loadtxt)
        if h_cls.ndim != 2 or h_cls.shape[0] < 3:
            raise ValueError(f"h_cls must have shape (>=3, lmax+1) in [TT, EE, BB, ...] order, got {h_cls.shape}")
        lmax = h_cls.shape[1] - 1
        lmax_g = 3 * nside - 1

        mu, w = leggauss((2 * lmax + lmax_g) // 2 + 2)
        lg = np.arange(lmax_g + 1)
        P = legvander(mu, lmax)                       # built once
        Pg = legvander(mu, lmax_g)
        fac = (2 * np.arange(lmax + 1) + 1)[None, :] / 2

        def coupling(G):
            W = hp.anafast(G, lmax=lmax_g)
            xi = Pg @ ((2 * lg + 1) / (4 * np.pi) * W)
            return (P.T * (w * xi)) @ P * fac         # full (lmax+1) x (lmax+1), l = 0..lmax

        def solve_F(G, target, name):
            M = coupling(G)
            f, rnorm = nnls(M, target, maxiter=10 * (lmax + 1))   # all ell, C^F >= 0
            if verbose:
                pred = M @ f
                ok = target > 0                                    # avoid dividing by zero targets
                print(name,
                      "| zeros in C^F:", int(np.sum(f == 0)),
                      "| max rel residual (target>0):", np.max(np.abs(pred[ok] / target[ok] - 1)),
                      "| l=0,1 target:", target[:2], "pred:", pred[:2],
                      "| rnorm:", rnorm)
            return f

        tt_F = solve_F(G_map[0], h_cls[0], "TT")
        ee_F = solve_F(G_map[1], h_cls[1], "EE")
        bb_F = solve_F(G_map[2], h_cls[2], "BB")
        zeros = np.zeros(lmax + 1)

        F_cls = np.array([tt_F, ee_F, bb_F, zeros, zeros, zeros])

        if save_path is not None:
            save_path = Path(save_path)
            if save_path.is_dir():
                save_path = save_path / "F_cls.txt"
            np.savetxt(save_path, F_cls)
            if verbose:
                print(f"Saved noise F_cls to: {save_path}")

        return F_cls
