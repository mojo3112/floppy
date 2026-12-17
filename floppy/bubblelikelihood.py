from cobaya.likelihood import Likelihood
import numpy as np
import healpy as hp


class MyLikelihood(Likelihood):

    def initialize(self):
        """
        load data files etc"
        """
        filepaths = 'floppy/data/' #'/your/data/filepath/here' (must end with a slash)

        self.data_map = hp.ud_grade(hp.read_map(filepaths+'COM_CMB_IQU-commander_2048_R3.00_full.fits'), 256)
        self.noise_map = hp.ud_grade(hp.read_map(filepaths+'10000 std total.fits'), 256)
        self.mask = hp.ud_grade(hp.read_map(filepaths+'COM_Mask_CMB-common-Mask-Int_2048_R3.00.fits'),256)

        #do the masking on the planck map so that you dont have to keep doing it in the function later
        self.masked_map = hp.ma(self.data_map)
        self.masked_map.mask = np.logical_not(self.mask)


    def get_requirements(self):
        """
        specify quantities needed by a theory code
        """
        params = {'x_1':None, 'x_2': None, 'x_3':None, 'x_4':None}
           #   
    
        
        return params

    

    
    def logp(self, **params_values):
        """
        return some log likelihood taking a dictionary
        """

        print(params_values)
        #get the 'nuisance' parameters
        theta0 = np.radians(params_values['x_1']) #np.radians(109.47122063449068) #
        phi0 = np.radians(params_values['x_2']) #np.radians(263.856798) #
        theta_crit = np.radians(params_values['x_3'])
        z0 = params_values['x_4'] #0.0001776813 #
        nside=256

        npix = hp.nside2npix(nside)
        
        lmax = 3*nside # band-limit. Should be 2*nside < lmax < 4*nside to get information content.    
        collision_centre = hp.ang2vec(theta0, phi0) #i will be using this as feeding into theta for angular distance
    
        #getting pixels of circle size theta_crit
        ipix_disc = hp.query_disc(nside=nside, vec=collision_centre, radius= theta_crit) #this gets pixels within specified size
    
        pix_ang_dist = hp.pixelfunc.pix2ang(nside, ipix_disc, nest=False, lonlat=False) #this gets the coordinates of the pixels identified above
    
        #now have to convert the pixels to vectors (like collision centre)
        coord_vals = pix_ang_dist[0:] #gives the theta and phi vals

        #now I will need to combine them into vectors into an array
        coord_vec_arr = np.vstack((coord_vals)).T #this combines the theta and phi vals into 2d vector
        dist_test = [] #empty array to populate with the angular distances
    
        for vec in coord_vec_arr:
            dist_test.append(hp.rotator.angdist(collision_centre, vec, lonlat=False))
    
        amplitude=[] #empty array to populate
        for dist in dist_test:
            k=1000
            schwartz = 0.5*(1. - np.tanh(k*(dist - theta_crit)))
    
            just_taus = (1. - ((1.0 - np.cos(dist))/(1.0 - np.cos(theta_crit))))*schwartz
    
        
            delT_on_Tb = z0*just_taus*schwartz
            
            amplitude.append(delT_on_Tb)
        #amplitude #testing
        #IT WORKS!, now to make this array of arrays into one list
        amplitude_list = np.concatenate((amplitude)) #now we have a 1d array with all the fluctuation amplitude values
        #amplitude_list #testing
    
        #need to replace certain values in existing empty array
        empty_arr = np.zeros(npix)
        empty_arr[ipix_disc] = amplitude_list #this replaces the pixels with assigned amplitudes

        model_value = empty_arr
        

        #do something with the nuisance parameters
        #model_value = z0*(theta0**2 + phi0**2 - theta_crit*0.2)
        #need to do masking on the data map
        
        #observed_value = self.data_map
        observed_value = self.masked_map
        noise_value = self.noise_map


        #need to do cutouts now
            
        #then make disc of specified size

        #id_col_cen_cut = hp.pixelfunc.ang2vec(theta0, phi0, lonlat=False)#make input centre into vectors
            
        #make disc
        #ipix_disc_cut = hp.query_disc(nside=nside, vec=id_col_cen_cut, radius = 1.1*theta_crit)
            
        #generate new map with just disc
        #new_cut_map_obs = np.zeros(npix)
        #new_cut_map_noise = np.zeros(npix)
            
        #new_cut_map_obs[ipix_disc_cut] = self.data_map[ipix_disc_cut]
        #new_cut_map_noise[ipix_disc_cut] = self.noise_map[ipix_disc_cut]

        #observed_value = new_cut_map_obs
        #noise_value = new_cut_map_noise

        chi2 = (observed_value- model_value)**2/noise_value**2

        chi2sum = -0.5*np.sum(chi2)
        #print(chi2sum)

        loglikes = chi2sum +np.log(np.abs(np.sin(theta0)))
        print(loglikes)

        return loglikes

        