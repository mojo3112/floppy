# now to adapt significance algorithms <- no further changes required for this- independent of the filter function
import healpy as hp, numpy as np, scipy as sp, camb, math, matplotlib.pyplot as plt
from .blobtemp import BlobTemp_Gen
from .thermal_blob_filter import TempBlob_Detect

class TempBlob_Signifi:
    """
    A class to generate the significance and thresholded maps of filtered maps given a threshold array/value for a particular R-value filter.
    Note all the functions in this class are also stand-alones so no need to initialise the class, just run the functions with desired inputs.
    As well as functions to generate signal-to-noise plots.
    """
    
    @staticmethod
    def signifi(filtered_map, avg_map, std_map, nside):
        """
        A function to get the significance map given a filtered map and Gaussian simulated average and standard deviation maps
        Inputs:
        filtered_map: the input map after it has been filtered
        gauss_avg: the average for that particular R-value from the 3000 iterations
        gauss_var: the variance for the R-value from the 3000 iterations
    
        Returns: significance array- which we can plot.
        """

        #make sure that the maps are at same nside
        avg_map = hp.ud_grade(avg_map, nside)
        std_map = hp.ud_grade(std_map, nside)

        signifi = np.abs(filtered_map - avg_map)/std_map #note the absolute value ensure the filter output is positive.
    
        return signifi

    #define function to find maximum significances for one input map
    @staticmethod
    def max_signifi(nside, input_map):
        '''
        nside: resolution of the entire pipeline
        signifi_map: the significance map after applying signifi on it
    
        Returns: a vector with the 0th component being the maximum significance, the 1st component being the location of max in pixel num
        and the 2nd component being the location of the maximal significance (theta)
        and 3rd component being the location of maximal significance (phi)
        '''
        whtmax = np.amax(input_map) #gives what the max significance is
        whrmax = np.argmax(input_map) #finds which pixel has the highest value
        whrang = hp.pix2ang(nside, whrmax, nest=False, lonlat=False) #finds the angle that corresponds to the pixel which has maximum value
    
        print('max significance value is:', whtmax)
        #print('max significance is at (pixel num):', whrmax)
        #print('position of max significance is (in deg):', [np.degrees(whrang[0]), np.degrees(whrang[1])])
    
        
        return whtmax, whrmax, whrang[0], whrang[1]


    #the thresholding new map make function- pure thresholding function for adjacent compares
    @staticmethod
    def thres_sig_map(threshold, sig_map, nside):
        """
        Function that sets all values of the significance map to zero unless they are above the threshold that we specify
        threshold: the value we get from running the automation threshold code
        sig_map: the significance map
    
        Returns: 1D array (map-like) where all values are 0 unless above the threshold
        """
    
        test_sigs = np.zeros(hp.nside2npix(nside)) #basically want anything that is not above threshold to be 0 so we make the entire array 0 and then only
        #append the values that are non-zero
    
        for i in range(0, hp.nside2npix(nside)):
            if sig_map[i]> threshold: #if above threshold then append value of og map to new map
                test_sigs[i] = sig_map[i]
    
    
        return test_sigs

    #function to split the map based on threshold- i.e. splits map by making a disc of filter size (R) around and repeat until max value in
    #map falls below the specified threshold
    @staticmethod 
    def extract_blob_maps(nside, sig_map, R_value, threshold):
        """
        Function that will cycle through the input map (significance map) and identify the max significance, and 
        make a disc of R- radius around it
        function to extract a blob from the input map 
        and store it in an array of arrays, and
        then repeat until the maximal highlighted pixel falls below the specified threshold
        This function is used prior to intersection checking
    
        nside: resolution
        sig_map: the significance map to input (can be masked or unmasked)
        R_value: the size of the filter, in radians
        threshold: the threshold to do the threshold cycling over
    
        Returns: an array of arrays with each array being a 1d map-like containing only one blob each at different locations
        """
        npix = hp.nside2npix(nside)
        
        arr_o_arrs = [] #empty array of arrays that we will populate with split maps
        
        #npix = hp.nside2npix(nside) #need to find num pixels to make empty maps
    
        
        while np.amax(sig_map) >=threshold:
            #find where the max value is
            max_whr = np.argmax(sig_map)
    
            #now turn this into a vec for the centre of the disc
            centre = hp.pix2vec(nside, max_whr)
            
            disc_map = np.zeros(npix) #empty map which we only populate with the disc extracted from the input_map
    
            disc_pix = hp.query_disc(nside, centre, R_value) #now find all pixels around this of radius
    
            disc_map[disc_pix] = sig_map[disc_pix] #make the map
    
            #now we have to minus the disc from the input significance map
            sig_map = sig_map - disc_map #minus the disc map from the input map
            
            arr_o_arrs.append(disc_map) #append the blob map to the array of arrays
    
            #and now repeat until the max pixel value is less than threshold value
    
        return arr_o_arrs


    @staticmethod
    def get_alpha(Cls, R_value, nside):
        """
        A function to get only the alpha of a given realisation

        Inputs:
        Cls: the CAMB power spectrum to a certain nside
        R_value: the R we are looking at (in RADIANS!)

        Outputs:
        The alpha value to input into SNR definition
        """

        lmax = 2*nside

        # make a test blob after initialising the thing
        test_blob_init = TempBlob_Detect(nside, R_value, Cls)
        
        test_blob = test_blob_init.make_tau_blob()

        
        # make the tau lms for this
        tau_lm_raw = hp.map2alm(test_blob, lmax=lmax, mmax=0)
        
        #smooth the alms- just cause (can be removed if want to)
        # fwhm = np.radians(7.22/60.) #the fwhm as defined by Planck Legacy for 143 GHz
        
        tau_lm = hp.smoothalm(tau_lm_raw, mmax = 0, fwhm=np.radians(7.22/60.))

        # get alpha
        alpha = 0.
        
        for ell in range(2, lmax+1):
            alpha += (np.abs(tau_lm[ell]**2)/Cls[ell])

        print('alpha for filter:', alpha)

        return alpha

    @staticmethod
    def SNR_R(alpha, filtered_map):
        """
        A function to generate the SNRs for a given R value
        Inputs:
        alpha: the alpha for a given R-filter
        filtered_map: the filtered_map for a given input map with signal


        Outputs:
        A ratio- a number and NOT an array!

        """

        # A = 1e6 #normalisation factor to balance units
        snr = alpha**(1/2) * np.amax(filtered_map) #A * 

        print('snr is: ',snr)

        return snr
