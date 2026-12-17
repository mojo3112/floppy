import numpy as np
import healpy as hp
import camb


def _import_lenspyx():
    # lenspyx is only needed for true lensing, so import it lazily (pip install floppy-cmb[lensing])
    try:
        import lenspyx
    except ImportError as e:
        raise ImportError("True lensing needs lenspyx: pip install 'floppy-cmb[lensing]'") from e
    return lenspyx


class CMB_Simulator:
    """
    Gaussian CMB simulator using CAMB + Healpy (with optional true lensing via lenspyx).
    """

    def __init__(self, nside, H0=67.32, ombh2=0.022383, omch2=0.12011,
                 mnu=0.06, omk=0.0, tau=0.0543, ns=0.96605, As=2.1e-9,
                 mask=None, pol=False):
        """
        Initialise the simulator.

        Inputs:
        - nside : int
            Healpy map resolution.
        - H0, ombh2, omch2, mnu, omk, tau, ns, As : float
            Cosmological parameters. Default values set to Planck results.
        - mask : str or None
            Path to mask FITS file (optional).
        - pol : bool
            Whether to generate polarization (T, Q, U) maps.
        """
        self.nside = nside
        self.lmax = 3 * nside - 1
        self.pol = pol

        # Cosmology
        self.H0 = H0
        self.ombh2 = ombh2
        self.omch2 = omch2
        self.mnu = mnu
        self.omk = omk
        self.tau = tau
        self.ns = ns
        self.As = As
        self.T0 = 2.7255   # <- Planck ref temperature

        # # Variance map(s)
        # if var_map is not None:
        #     if self.pol:
        #         if not isinstance(var_map, (list, tuple)) or len(var_map) != 3:
        #             raise ValueError("pol=True requires var_map to be a list of 3 paths [var_T, var_Q, var_U].")
        #         self.var_map = [hp.ud_grade(hp.read_map(v), nside) for v in var_map]
        #     else:
        #         if isinstance(var_map, (list, tuple)):
        #             raise ValueError("pol=False requires a single var_map, not a list.")
        #         self.var_map = hp.ud_grade(hp.read_map(var_map), nside)
        # else:
        #     self.var_map = None

        # Mask
        self.mask = hp.ud_grade(hp.read_map(mask), nside) if mask else None

    # -------------------------------
    def gauss_power_spec_gen(self, return_Dls=False):
        """
        Generate CAMB C_ell spectra (TT only or TT+EE+BB+TE).
        These are the LENSED ("total") spectra, i.e. lensing is only present at
        the power-spectrum level (use lensed_map_gen for true lensing).

        - Returns:
        Cl_TT : ndarray
            If pol=False.
        [Cl_TT, Cl_EE, Cl_BB, Cl_TE] : list of ndarray
            If pol=True.
        [Cl_TT, Cl_EE, Cl_BB, Cl_TE, Dl_TT, Dl_EE, Dl_BB, Dl_TE] : list of ndarray
            If return_Dls = True.
        """
        pars = camb.CAMBparams()
        pars.set_cosmology(H0=self.H0, ombh2=self.ombh2, omch2=self.omch2,
                           mnu=self.mnu, omk=self.omk, tau=self.tau)
        pars.InitPower.set_params(ns=self.ns, As=self.As, r=0)
        pars.set_for_lmax(self.lmax, lens_potential_accuracy=0)

        results = camb.get_results(pars)
        powers = results.get_cmb_power_spectra(pars, CMB_unit="K")
        total = powers["total"]  # shape (lmax+1, 4)

        ell = np.arange(total.shape[0])

        def Dl_to_Cl(Dl):
            Cl = np.zeros_like(Dl)
            Cl[1:] = Dl[1:] * (2 * np.pi) / (ell[1:] * (ell[1:] + 1))
            return Cl

        Cl_TT = Dl_to_Cl(total[:, 0])

        if not self.pol:
            return Cl_TT

        Cl_EE = Dl_to_Cl(total[:, 1])
        Cl_BB = Dl_to_Cl(total[:, 2])
        Cl_TE = Dl_to_Cl(total[:, 3])

        if return_Dls:
            return [Cl_TT, Cl_EE, Cl_BB, Cl_TE, total.T[0], total.T[1], total.T[2], total.T[3]]

        else:
            return [Cl_TT, Cl_EE, Cl_BB, Cl_TE]

    # -------------------------------
    def unlensed_power_spec_gen(self):
        """
        Generate the UNLENSED CAMB C_ell spectra plus the lensing potential spectrum.
        Needed as input to lensed_map_gen.

        - Returns:
        [Cl_TT, Cl_pp] : list of ndarray
            If pol=False.
        [Cl_TT, Cl_EE, Cl_BB, Cl_TE, Cl_pp] : list of ndarray
            If pol=True.

        Cl_pp is the plain C_ell^{phi phi} of the lensing potential.
        All arrays have length lmax+1 with ell=0,1 set to zero.
        """
        pars = camb.CAMBparams()
        pars.set_cosmology(H0=self.H0, ombh2=self.ombh2, omch2=self.omch2,
                           mnu=self.mnu, omk=self.omk, tau=self.tau)
        pars.InitPower.set_params(ns=self.ns, As=self.As, r=0)
        # accuracy 1 (not 0): the lensing potential needs to be accurate to small scales
        pars.set_for_lmax(self.lmax, lens_potential_accuracy=1)

        results = camb.get_results(pars)

        # raw_cl=True -> plain C_ell (no ell(ell+1)/2pi factor), so no Dl_to_Cl needed
        powers = results.get_cmb_power_spectra(pars, CMB_unit="K", raw_cl=True)
        unl = powers["unlensed_scalar"]  # columns: TT, EE, BB, TE
        clpp = results.get_lens_potential_cls(lmax=self.lmax, raw_cl=True)[:, 0]  # phi-phi

        def _fix(cl):
            out = np.zeros(self.lmax + 1)
            n = min(len(cl), self.lmax + 1)
            out[:n] = cl[:n]
            # out[:2] = 0.0   # explicitly remove monopole and dipole
            return out

        Cl_pp = _fix(clpp)
        Cl_TT = _fix(unl[:, 0])

        if not self.pol:
            return [Cl_TT, Cl_pp]

        return [Cl_TT, _fix(unl[:, 1]), _fix(unl[:, 2]), _fix(unl[:, 3]), Cl_pp]

    # -------------------------------
    def lensed_map_gen(self, spectra=None, seed=None, epsilon=1e-7):
        """
        Generate a CMB realization with true (non-Gaussian) lensing applied.

        Procedure:
          1. Draw Gaussian UNLENSED a_lm (T, E, B) with hp.synalm.
          2. Draw Gaussian phi_lm from C_ell^{phi phi}, convert to the deflection
             field d_lm = sqrt(l(l+1)) phi_lm.
          3. Remap the unlensed fields by the deflection with lenspyx.
          4. Apply the 5 arcmin (Commander) beam smoothing.

        Inputs:
        - spectra : list or None
            Output of unlensed_power_spec_gen (NOT gauss_power_spec_gen, which is
            already lensed). Generate once and reuse across realisations. If None,
            they are computed here (slow if called in a loop).
        - seed : int or None
            Random seed.
        - epsilon : float
            lenspyx interpolation accuracy.

        Returns:
        - maps : ndarray
            T map (npix,) if pol=False, (T, Q, U) maps (3, npix) if pol=True.
        """
        lenspyx = _import_lenspyx()
        rng = np.random.default_rng(seed)
        np.random.seed(int(rng.integers(0, 2**31)))  # healpy uses np.random internally

        lmax = self.lmax
        ell = np.arange(lmax + 1)
        fwhm = np.radians(5.0 / 60.0)

        if spectra is None:
            spectra = self.unlensed_power_spec_gen()

        expected = 5 if self.pol else 2
        if not isinstance(spectra, (list, tuple)) or len(spectra) != expected:
            raise ValueError(
                f"lensed_map_gen needs the output of unlensed_power_spec_gen "
                f"({expected} spectra for pol={self.pol}), not gauss_power_spec_gen."
            )
        Cl_pp = spectra[-1]

        # Gaussian lensing potential -> gradient deflection field
        # (phi-T / ISW-lensing correlation is neglected)
        phi_lm = hp.synalm(Cl_pp, lmax=lmax, new=True)
        dlm = hp.almxfl(phi_lm, np.sqrt(ell * (ell + 1.0)))

        geom = ('healpix', {'nside': self.nside})

        if not self.pol:
            alm_T = hp.synalm(spectra[0], lmax=lmax, new=True)
            T_len = lenspyx.alm2lenmap(alm_T, dlm, geometry=geom, epsilon=epsilon, verbose=0)
            # apply smoothing (same as the pol branch and gaussian_no_foreg_s2f)
            return hp.smoothing(T_len, fwhm=fwhm)

        Cl_TT, Cl_EE, Cl_BB, Cl_TE, _ = spectra
        zeros = np.zeros_like(Cl_TT)
        # healpy new=True order: TT, EE, BB, TE, EB, TB
        alm_T, alm_E, alm_B = hp.synalm(
            [Cl_TT, Cl_EE, Cl_BB, Cl_TE, zeros, zeros], lmax=lmax, new=True
        )

        T_len = lenspyx.alm2lenmap(alm_T, dlm, geometry=geom, epsilon=epsilon, verbose=0)

        Q_len, U_len = lenspyx.alm2lenmap_spin([alm_E, alm_B], dlm, 2,
                                               geometry=geom, epsilon=epsilon, verbose=0)
        # apply smoothing
        T_len = hp.smoothing(T_len, fwhm=fwhm)
        Q_len = hp.smoothing(Q_len, fwhm=fwhm)
        U_len = hp.smoothing(U_len, fwhm=fwhm)

        return np.array([T_len, Q_len, U_len])

    # -------------------------------
    def gaussian_no_foreg_s2f(self, Cells, seed=None):
        """
        Generate a Gaussian realization from given C_ell(s).

        Inputs:
        - Cells : ndarray or list
            C_ell(s) from gauss_power_spec_gen.
        - seed : int or None
            Random seed.

        Returns:
        - maps : ndarray
            T map (npix,) if pol=False, (T, Q, U) maps (3, npix) if pol=True.
        """

        rng = np.random.default_rng(seed)
        healpy_seed = int(rng.integers(0, 2**31))
        np.random.seed(healpy_seed)  # hp.synfast uses np.random internally

        if self.pol:
            # hp.synfast with new=True expects [Cl_TT, Cl_EE, Cl_BB, Cl_TE]
            # Cells should already be in this order from gauss_power_spec_gen
            maps = hp.synfast(
                Cells,               # [Cl_TT, Cl_EE, Cl_BB, Cl_TE]
                nside=self.nside,
                lmax=self.lmax,
                pol=True,
                pixwin=True,        #<- needed for not 2048 resolutions, as pixel windows affect generation
                fwhm=0.0,
                new=True,            # <- fixes the spectrum ordering convention
            )
        else:
            maps = hp.synfast(
                Cells,               # just Cl_TT
                nside=self.nside,
                lmax=self.lmax,
                pol=False,
                pixwin=True,
                fwhm=0.0,
                new=True,
            )

        return hp.smoothing(maps, fwhm=np.radians(5.0 / 60.0))  # apply commander smoothing

    # -------------------------------
    @staticmethod
    def maskfunc(maps, mask):
        """
        Apply mask to map(s).

        Returns:
        - masked : masked array
            Masked T map or (T, Q, U) maps.
        """
        # if self.mask is None:
        #     raise ValueError("Mask is not defined.")

        masked = hp.ma(maps)
        masked.mask = np.logical_not(mask)
        return masked

    # -------------------------------
    def simulate(self, Cells=None, iter_num=0, apply_mask=False, return_EB=False,
                 optimise_mem=False, lensed=False):
        """
        Generate a full CMB realization, with optional lensing and mask.

        Inputs:
        - Cells : ndarray or list
            If lensed=False: C_ell(s) from gauss_power_spec_gen.
            If lensed=True: spectra from unlensed_power_spec_gen (generate once and reuse).
        - iter_num : int
            Iteration number used as random seed.
        - apply_mask : bool
            Whether to apply mask (requires mask). (Keep this False if generating E and B mode maps as it interferes with map2alm routine- will be fixed in future version)
        - return_EB  : bool
            Whether to return E and B mode maps (only used when pol=True)
        - optimise_mem : bool
            If enabled, will only return the E and B mode maps (note: return_EB must also be True for this to work)
        - lensed : bool
            If True, generate the map with true lensing (lensed_map_gen) instead of
            a Gaussian realization of the lensed power spectra. Pass the output of
            unlensed_power_spec_gen as Cells in this case.

        Returns:
        - maps : ndarray
            T map (npix,) if pol=False, (T, Q, U) maps (3, npix) if pol=True, (T,Q,U,E,B) maps if return_EB=True
            if optimise_mem=True, only returns E and B maps.

        Note: the monopole/dipole is removed from the intensity (T) map in all cases
        (lensed or not, pol or not). Q and U are left untouched.
        """
        # ---- 1. generate the raw maps ----
        if lensed:
            maps = self.lensed_map_gen(spectra=Cells, seed=iter_num)
        else:
            if Cells is None:
                raise ValueError("Cells must be provided when lensed=False.")
            maps = self.gaussian_no_foreg_s2f(Cells, seed=iter_num)

        # ---- 2. dipole removal (outside the lensed check, so it always happens) ----
        if self.pol:
            # maps has shape (3, npix): only remove the dipole from T
            maps = np.array([hp.remove_dipole(maps[0]), maps[1], maps[2]])
        else:
            # maps has shape (npix,): it is the T map itself
            maps = hp.remove_dipole(maps)

        # ---- 3. optional mask ----
        if apply_mask and self.mask is not None:
            maps = self.maskfunc(maps, self.mask)

        # ---- 4. return ----
        if self.pol:
            if return_EB:
                almE, almB = hp.map2alm_spin([maps[1], maps[2]], spin=2)
                E_map = hp.alm2map(almE, self.nside)
                B_map = hp.alm2map(almB, self.nside)  # dont need to smooth this again- already the QU maps are smoothed.

                if optimise_mem:
                    return E_map, B_map
                else:
                    return maps[0], maps[1], maps[2], E_map, B_map

            return maps

        # pol=False: single T map
        return maps