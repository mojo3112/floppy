# the filter generation class for polarisation blobs
import healpy as hp, numpy as np, scipy as sp, scipy.interpolate, camb

_trapz = getattr(np, 'trapezoid', None) or np.trapz  # np.trapz removed in numpy>=2.4

class PolBlob_Detect:

    def __init__(self, nside, R_value, Cls):

        self.R = R_value
        self.Cls = Cls

        self.mu_c = np.cos(np.radians(self.R))


        self.zarrays = np.arange(0,3000,1)
        self.nside = nside
        self.npix = hp.nside2npix(self.nside)
        self.z_arrays = np.arange(0,3000,1)
        self.pars = camb.set_params(H0=67.32, 
                                    ombh2=0.022383, 
                                    omch2=0.12011,
                                    As=2.1006e-9, 
                                    ns=0.96605, 
                                    zrei=7.68)
        self.pars.WantTransfer = True
        self.results = camb.get_results(self.pars)
        
        self.bg      = self.results.get_background_redshift_evolution(
                      self.z_arrays, vars=['visibility'], format='array')
        self.vis_z   = self.bg.T[0]
        self.chi_arr = self.results.comoving_radial_distance(self.z_arrays)
        # Hz_arr  = results.h_of_z(z_arrays) #this already gives units in terms of MPc^-1
        # c_kms   = 2.998e5
        # g_chi   = vis_z * Hz_arr #don't end up having to do this as the code gives g(z) already in MPc^-1 units
        
        # plt.plot(vis_z)
        # plt.xscale('log')
        # plt.yscale('log')
        # plt.xlabel('Redshift (z)')
        # plt.ylabel('g(D) = g(z) *H(z)/c')
        # # plt.ylim(1e-15)
        # # plt.plot(vis_z)
        
        self.z_dc = 2000 #results.get_derived_params()['zstar']
        self.chi_re  = self.results.comoving_radial_distance(7.68)
        self.chi_dc  = self.results.comoving_radial_distance(self.z_dc)

        self.alpha = self.chi_arr/self.chi_dc

        self.T0 = 2.7255 


    
    def integral_alpha(self, mu_i):
        """
        A function to calculate the integrand with respect to alpha
        Inputs:
        - g      : the visibility function (output from CAMB, or other); 1D array
        - alpha  : the values over which we want the integrand to be evaluated; 1D array or value
        - mu_i   : the angular distance from centre of collision signature in radians; float
        - mu_c   : the angular size of collision signature in radians; float
    
    
        Returns:
        - 1d array- the integrand to be integrated over alpha
        """
    
        step_annulus = (np.abs(mu_i * self.alpha - self.mu_c) < (1 - self.alpha)).astype(float)
        # step_annulus = (((mu_i * alpha - mu_c) > -(1 - alpha)) & (mu_i < 1)).astype(float)
    
        return (
            self.vis_z
            * (1 - self.alpha)
            * (1 - ((self.mu_c - self.alpha * mu_i)/(1 - self.alpha))**2)**2
            * step_annulus
        )

    def make_dimless_Q(self, return_almB=False):
        """
        A function to make the Q profile dimensionless blob profile which we make the filter from.

        Returns:
        - norm_almE : complex valued array of spherical harmonics of the dimensionless blob template for E mode.
        if return_almB = True : 2d complex valued array of spherical harmonics of the dimensionless blob template for E and B mode.

        """
        # define all necessary constants
        ts = np.arange(0,181,0.01)
        mus = np.cos(np.radians(ts))
    
        theta0 = 0
        phi0 = 0


        # so make the dimensionless normalised Q first
        Q_n = []
        for mu in mus:
            integrand = self.integral_alpha(mu)
        
            integrated_factor = _trapz(integrand, self.alpha) 
        
            prefactor = 3/64 * (1-mu**2)/(1-self.mu_c) * self.chi_dc # <- removed the delT_T0 factor here since we normalise according to that
        
            Q_n.append(prefactor*integrated_factor)


        # convert this to a q map and plot
        
        pix = np.arange(self.npix)
        vecs = hp.pix2vec(self.nside, pix)
        thetas = np.radians(np.arange(0,181,0.01))#np.arange(1,181,0.01))

        theta, phi = hp.pix2ang(self.nside, pix) #get all the locations in a map

        #theta0, phi0 and z0 should all be already defined
        vec0_n = hp.ang2vec(0, 0) # need this vector to do some vector math later #<- here for a filter it should be 0,0

        # get the angular separations on the sky
        cosang_n = np.dot(vec0_n, vecs)
        ang_n = np.arccos(np.clip(cosang_n, -1,1)) #radians

        # now to convert the Q_theta we have to a blob
        # need to use interpolation to fill the rest of map with 0s unless inside blob
        Q_interp_norm = sp.interpolate.interp1d(thetas, Q_n, bounds_error=False, fill_value=0.0)

        # apply to all pixels
        norm_Q = Q_interp_norm(ang_n)
        
        # hp.mollview(norm_Q, cmap='turbo') # sanity check plot
        
        norm_U = np.sin(0)* norm_Q


        # now we have to use the filter oriented at the north pole, not at whatever angle- this could cause ringing effects
        
        # get projection angle to calculate e_r
        proj_n = vec0_n[:, None] - cosang_n*vecs
        
        norm_n = np.linalg.norm(proj_n, axis=0)
        
        er_n = proj_n/norm_n
        # here er is the local radial direction on the sphere (great circle direction)

        # np.shape(er)
        
        # get the healpy basis vectors
        theta, phi = hp.pix2ang(self.nside, pix)
        
        e_theta_n = np.array([
            np.cos(theta)*np.cos(phi),
            np.cos(theta)*np.sin(phi),
            -np.sin(theta)
        ]) # spherical radial coordinates
        
        e_phi_n = np.array([
            -np.sin(phi),
            np.cos(phi),
            np.zeros_like(phi)
        ]) # just x and y components, no z direction (spherical radial)
        
        # compute the rotation angle using cos_psi = e_r . e_theta, and sin_phi = e_r . e_phi
        cospsi_n = np.sum(er_n * e_theta_n, axis=0)
        sinpsi_n = np.sum(er_n * e_phi_n, axis=0)
        
        # and so psi is (the rotation angle in coordinate space)
        psi_n = np.arctan2(sinpsi_n, cospsi_n)
        
        # converting to global then the radial direction changes entirely at each pixel so the angle varies with the sky
        
        global_norm_Q = norm_Q*np.cos(2*psi_n) - norm_U*np.sin(2*psi_n)
        global_norm_U = norm_Q*np.sin(2*psi_n) + norm_U*np.cos(2*psi_n)
        
        # convert this to alms
        norm_almE, norm_almB = hp.map2alm_spin([norm_Q, norm_U], spin=2)

       
        if return_almB:
            return norm_almE, norm_almB
        
        else:
            return norm_almE


    def make_psi_lmE(self, return_alpha=False):
        """
        A function to make the blob map and convert it to alms to get the filter kernel.
        return_alpha: bool
            if True: will retirn psi_lmE and alpha

        Returns:
        - psi_lmE : 1d array, complex valued filter kernel.

        """
        # first we generate the norm_almEs

        
        # now we can make a filter for this
        tau_lmEE = self.make_dimless_Q(return_almB=False)
        # norm_almE # because that is what this is anyway
        
        # we apply smoothing as per Planck's window function 100Ghz
        tau_lmEE_smoothed = hp.smoothalm(tau_lmEE, mmax = 0, fwhm=np.radians(9.66/60.))
        
        # then we need to make the alpha
        lmax = int(2*self.nside)
        
        alphaEE = 0.
        for ell in range(2,lmax+1):
            alphaEE += (np.abs(tau_lmEE_smoothed[ell])**2)/self.Cls[ell]
        
        alpha_inv = 1.0/alphaEE
        print(alphaEE) # sanity check print out
        
        # then we can make the psi_lms
        psi_lmEE = np.zeros(hp.Alm.getsize(lmax), dtype=np.complex128)
        
        
        for ell in range(2,lmax+1):
            #     idx = hp.Alm.getidx(lmax, ell,0)
            psi_lmEE[ell] = (tau_lmEE_smoothed[ell]/self.Cls[ell])*alpha_inv

        if return_alpha:
            return psi_lmEE, alphaEE

        else:
            return psi_lmEE

    @staticmethod #this needs to be called outside the class instance, 
    # initialising the class generates the filter, but calling this will do filtering of a map given a filter
    
    def filter_apply(input_map, psi_lms, nside): #<- has to change with new filter function-----
        """
        A function that will use the input constructed filters that we haver loaded in and then 
        do the ellmax extender to it and apply it to the input map alms
        
        input_map = the map we want to filtering on
        psis = opt_filter output from the filter creation function (make_psis)
    
        Returns: final filtered map (1d array like) (UNMASKED)
        """
        # convert input map (the one to be filtered) to lms
        in_alms = hp.map2alm(input_map)
        
        # initialise the filtered_map lms using the length of the input map lms
        filtered_map_lm = np.zeros(len(in_alms), dtype=np.complex128)

        ellmax = 3*nside-1 # this ellmax is different to the lmax used to construct the filter (self.lmax)- since the input map has this max resolution ellmax
        # very important point!!!!
        lmax = int(2*nside) #since this is a static method we have to redefine this!

        for i in range(0, len(in_alms)): #iterate over all the ls in total map
            ell = hp.Alm.getlm(ellmax, i)[0] 

            if ell <= lmax:
                filtered_map_lm[i] = np.sqrt(4.*np.pi/(2*ell + 1.)) * in_alms[i] * np.conj(psi_lms[ell]) #critical difference here!!!! use ell for psi_lms and not i
            else:
                filtered_map_lm[i] = 0.

        # then convert this to a map and return this filtered map
        final_map = hp.alm2map(filtered_map_lm, nside)

        
        return final_map

        
