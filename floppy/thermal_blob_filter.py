# finalised version of filter function- working and ready to be used!!
import healpy as hp, numpy as np, scipy as sp
from .blobtemp import BlobTemp_Gen #this one is to import the schwartz step etc functions i.e. the dot means import from same package
from .utils import Utils

# now to write a class to do filtering of blobs - this will change once finalised
import healpy as hp, numpy as np, scipy as sp
# from .blobtemp import BlobTemp_Gen #this one is to import the schwartz step etc functions i.e. the dot means import from same package
# from .utils import Utils

class TempBlob_Detect:
    """
    A class to conduct the optimal filtering on bubble universe collision signals in temperature CMB data files.
    """

    def __init__(self, nside, R_value, Cls):
        self.nside = nside
        self.R_value = R_value
        # self.fwhm = fwhm #add this functionality in later
        self.Cls = Cls #the theoretical power spectrum needed to generate filters (can be Planck or CAMB generated)
        self.generator = BlobTemp_Gen(nside) #this is needed to be able to use the schwartz step functions etc for filter construction
        self.lmax = 2*self.nside


    def make_tau_blob(self): #filter construction blob make
        """
        Inputs: R_value (size of filtering blob) (in RADIANS)
    
        Returns: 1d array with blob profile
        """
        
        filter_blob = np.zeros(hp.nside2npix(self.nside)) #make an empty array to populate with values in the for loop
        #since only the amplitude of the collision and where it takes place will have actual values, rest will be 0
    
        for i in range(0,hp.nside2npix(self.nside)):
            #most pixels are 0 so we only set the ones that arent to amplitude values
            
            # if (hp.pix2ang(self.nside, i)[0] < 1.0*self.R_value):
                filter_blob[i] = BlobTemp_Gen.just_taus_make(self.R_value, hp.pix2ang(self.nside,i)[0]) #set it to the blob amplitude
    
        return filter_blob 

    
    def make_psi_lms(self):
        """
        Cls are the CAMB power spectra cls that we have to feed in individually.
        NOTE fwhm must be in arcmin
        
        Returns: the tau_lms we need to then apply the filter onto an input map (1d array, map-like)
        """
        
        #make the filter blob
        tau_blob = self.make_tau_blob()
        
        # make the tau lms for this
        tau_lm_raw = hp.map2alm(tau_blob, lmax=self.lmax, mmax=0)
        
        #smooth the alms- just cause (can be removed if want to)
        # fwhm = np.radians(7.22/60.) #the fwhm as defined by Planck Legacy for 100 GHz
        
        tau_lm = hp.smoothalm(tau_lm_raw, mmax = 0, fwhm=np.radians(9.66/60.))

        # get alpha
        alpha = 0.
        
        for ell in range(2, self.lmax+1):
            alpha += (np.abs(tau_lm[ell]**2)/self.Cls[ell])

        alpha_inv = 1.0/alpha # just cause it is easier to multiply later

        print('alpha for filter:', alpha)
       

        psi_lm = np.zeros(hp.Alm.getsize(self.lmax), dtype=np.complex128)

        #fill the first [2:2048] part of the array
        for ell in range(2, self.lmax+1):
            psi_lm[ell] = (tau_lm[ell]/self.Cls[ell]) * alpha_inv


        print(psi_lm)
        return psi_lm


    #function to apply the above filter onto an input map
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
