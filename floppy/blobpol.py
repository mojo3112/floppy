# a class to generate polarisation blob maps
import healpy as hp, numpy as np, scipy as sp, scipy.interpolate, camb, matplotlib.pyplot as plt

_trapz = getattr(np, 'trapezoid', None) or np.trapz  # np.trapz removed in numpy>=2.4

class BlobPolGen:

    def __init__(self, nside):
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

        self.T0 = 2.7255                                             # \pm 0.006 in K <- from 1807.06209 (Fixsen 2009)- used in Planck VI 2018
        




    @staticmethod
    def integral_alpha(g, alpha, mu_i, mu_c):
        """
        A @staticmethod function to calculate the integrand with respect to alpha
        Inputs:
        - g      : the visibility function (output from CAMB, or other); 1D array
        - alpha  : the values over which we want the integrand to be evaluated; 1D array or value
        - mu_i   : the angular distance from centre of collision signature (angle in radians); float
        - mu_c   : the angular size of collision signature (angle in radians); float
    
    
        Returns:
        Q : 1d array- the integrand to be integrated over alpha
        """
    
        step_annulus = (np.abs(mu_i * alpha - mu_c) < (1 - alpha)).astype(float)
        # step_annulus = (((mu_i * alpha - mu_c) > -(1 - alpha)) & (mu_i < 1)).astype(float)
    
        return (
            g
            * (1 - alpha)
            * (1 - ((mu_c - alpha * mu_i)/(1 - alpha))**2)**2
            * step_annulus
        )

    def Qtheta_gen(self, theta_crit, z0):
        """
        A function to generate the Q profile in local frame
        Inputs:
        - self
        - theta_crit: the size of the signature (in radians)
        - z0        : the amplitude of the signature (in Kelvin)

        Returns:
        - Q: 1d array, the profile ranging for thetas of 1-181 degrees from the centre of the blob.

        """

        ts = np.arange(0,181,0.01)
        mus = np.cos(np.radians(ts))
    
        muc = np.cos(theta_crit)
  
        
        Q = []
        
        for mu in mus:
            integrand = BlobPolGen.integral_alpha(self.vis_z, self.alpha, mu, muc)
        
            integrated_factor = _trapz(integrand, self.alpha) 
        
            prefactor = 3/64 * z0/self.T0* (1-mu**2)/(1-muc) * self.chi_dc
        
            Q.append(self.T0*prefactor*integrated_factor) # <- this Q will have units of T (not be dimensionless)... to match data

        return Q


    def Q_U_globalmaps(self, theta_crit, z0, theta0, phi0):
        """
        A function to create the local Q and U maps, and then convert them to global Q and U maps
        Inputs:
        - self
        - theta_crit: the size of the signature (in radians)
        - z0        : the amplitude of the signature (in Kelvin)
        - theta0    : location of the blob (in radians)
        - phi0      : location of the blob (in radians)


        Returns:
        - Q map and U map : 2d array of Q and U maps in global healpy frame (unmasked)

        """
        # make the Q profile first
        Q = self.Qtheta_gen(theta_crit, z0)

        
        # then convert it to the local map
        pix = np.arange(self.npix)
        vecs = hp.pix2vec(self.nside, pix)
        thetas = np.radians(np.arange(0,181,0.01))

        theta, phi = hp.pix2ang(self.nside, pix) # get all the locations in a map

        # theta0, phi0 and z0 should all be already defined
        vec0 = hp.ang2vec(theta0, phi0) # need this vector to do some vector math later

        # get the angular separations on the sky
        cosang = np.dot(vec0, vecs)
        ang = np.arccos(np.clip(cosang, -1,1)) #radians
        
        # now to convert the Q_theta we have to a blob
        # need to use interpolation to fill the rest of map with 0s unless inside blob
        Q_interp = sp.interpolate.interp1d(thetas, Q, bounds_error=False, fill_value=0.0)

        # apply to all pixels
        Q_map = Q_interp(ang)
        
        U_map = Q_map * np.sin(0)  # <- local maps


        # convert to global coordinates (healpy global frame)

        # get projection angle to calculate e_r
        proj = vec0[:, None] - cosang*vecs

        norm = np.linalg.norm(proj, axis=0)

        er = proj/norm
        # here er is the local radial direction on the sphere (great circle direction)

        # np.shape(er)

        # get the healpy basis vectors
        theta, phi = hp.pix2ang(self.nside, pix) # already did this above- save computation time
        
        e_theta = np.array([
            np.cos(theta)*np.cos(phi),
            np.cos(theta)*np.sin(phi),
            -np.sin(theta)
        ]) # spherical radial coordinates
        
        e_phi = np.array([
            -np.sin(phi),
            np.cos(phi),
            np.zeros_like(phi)
        ]) # just x and y components, no z direction (spherical radial)
        
        # compute the rotation angle using cos_psi = e_r . e_theta, and sin_phi = e_r . e_phi
        cospsi = np.sum(er * e_theta, axis=0)
        sinpsi = np.sum(er * e_phi, axis=0)
        
        # and so psi is (the rotation angle in coordinate space)
        psi = np.arctan2(sinpsi, cospsi)
        
        # converting to global then the radial direction changes entirely at each pixel so the angle varies with the sky
        # i.e. U_global is non-trivial
        Q_global = Q_map * np.cos(2*psi) - U_map * np.sin(2*psi)
        U_global = Q_map * np.sin(2*psi) + U_map * np.cos(2*psi)

        return Q_global, U_global


    def E_B_almsnmaps(self, theta_crit, z0, theta0, phi0, returnQU=False, returnEBmaps=False):
        """
        A function to generate E and B alms from global Q and U maps, with optional return of maps (Q, U, E and B)
        Inputs:
        - self
        - theta_crit: the size of the signature (in radians)
        - z0        : the amplitude of the signature (in Kelvin)
        - theta0    : location of the blob (in radians)
        - phi0      : location of the blob (in radians)


        Returns:
        - E_alms, B_alms : spherical harmonics of the input Q and U maps (global healpy frame)
        if returnQU= True : returns the Q and U global maps (default=False)
        if returnEBmaps = True : returns the E and B maps as well as Q and U global maps (default=False)
        """
        # generate the Q and U global maps first
        Q_global, U_global = self.Q_U_globalmaps(theta_crit, z0, theta0, phi0)

        almE, almB = hp.map2alm_spin([Q_global, U_global], spin=2)


        if returnQU:
            return almE, almB, Q_global, U_global

        elif returnEBmaps:
            # convert the alms to maps and return them
            E = hp.alm2map(almE, self.nside)
            B = hp.alm2map(almB, self.nside)
            return almE, almB, Q_global, U_global, E, B

        else:
            return almE, almB
                