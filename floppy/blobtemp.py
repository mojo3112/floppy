# the blob generator class here
# to generate blobs into the maps
import healpy as hp, numpy as np, scipy as sp, camb

class BlobTemp_Gen:
    """
    A class to generate bubble universe collision signature temperature profiles, as well as Healpy maps using these.
    """
    
    def __init__(self, nside):
        self.nside = nside
        self.npix = hp.nside2npix(nside)
        self.lmax = 2 * nside  # band-limit

    @staticmethod
    def schwartz_step(theta_crit, theta, k=100000):
        '''
        A function that only depends on k and theta, where theta_crit is the outer boundary of the function
        schwartz = 1/(1+np.exp(-2*k*theta))
    
        NOTE: all angles in radians!
        NOTE II: we set k- value to 100000 by default- this can be changed if desired in the function definition.
        '''
        k=100000 #essentially makes this a kink drop off and removes that little negative dip that we had before
        schwartz = 0.5*(1. - np.tanh(k*(theta - theta_crit)))
    
        return schwartz

    @staticmethod
    def just_taus_make(theta_crit, theta):
        """
        Tau profile function independent of collision center.
        NOTE that this profile is independent of the center of collision.
        
        k = the scaling constant for schwartz- needs to be sufficiently large- do a study on this
        theta_crit = the size of the bubble
        theta = our changing variable- the angular distance from the sky
    
        NOTE: All angles in radians
        NOTE: we use the model in which the N_s =0 but this can be changed if looking at exotic SM extensions. 
        We are looking at only Lambda CMD
        """
            
        #k=350
        just_taus = (1. - ((1.0 - np.cos(theta))/(1.0 - np.cos(theta_crit))))*BlobTemp_Gen.schwartz_step(theta_crit, theta)
       
        return just_taus

    @staticmethod
    def bubble_amplitude(theta_crit, z0, theta):
        """
        Amplitude profile of the bubble map.
        NOTE that this new profile is independent of the center of collision.

        Inputs:
        k = the scaling constant for schwartz- needs to be sufficiently large- do a study on this
        theta_crit = the size of the bubble
        theta0 = bubble collision centre position
        phi0 = bubble collision centre position
        theta = our changing variable- the angular distance from the sky
        z0 =  amplitude of collision modulation at the centre (arbitrary)
        z_crit = discontinuity of temp at the causal boundary at theta=theta_crit
    
        NOTE: we have to multiply by the normalisation constant in this as well!!
    
        NOTE: All angles in radians
        NOTE: we use the model in which the N_s =0 but this can be changed if looking at exotic SM extensions. 
        We are looking at only Lambda CMD
        """
       
        delT_on_Tb = z0*BlobTemp_Gen.just_taus_make(theta_crit, theta)#*BlobTemp_Gen.schwartz_step(theta_crit, theta)
   
        return delT_on_Tb
        

    # @staticmethod
    def blob_map_func(self,theta_crit, theta0, phi0, z0):
        """
        Generate a blob map centered at (theta0, phi0) with given parameters. The original generate test blob map function- 
        Which we use to generate our test dataset at specified location of theta0 and phi0, with 
        amplitude z0 and central response theta_crit for a specified nside.

        Inputs:
        theta_crit: angular size of the bubble (radians)
        theta0: polar angle of bubble center (radians)
        phi0: azimuthal angle of bubble center (radians)
        z0: amplitude at center

    

        Returns: a 1d array map with blob as specified by parameters

        NOTE: All angles MUST BE IN RADIANS for this function!!!
        """
    
     
        collision_centre = hp.ang2vec(theta0, phi0) #i will be using this as feeding into theta for angular distance
    
        #getting pixels of circle size theta_crit
        ipix_disc = hp.query_disc(nside=self.nside, vec=collision_centre, radius= theta_crit) #this gets pixels within specified size

        pix_ang_dist = hp.pixelfunc.pix2ang(self.nside, ipix_disc, nest=False, lonlat=False) #this gets the coordinates of the pixels identified above

        #now have to convert the pixels to vectors (like collision centre)
        #lets try it for one of the above
        coord_vals = pix_ang_dist[0:] #gives the theta and phi vals
        #phi_vals = pix_ang_dist[1:] #gives just the phi values

        #now I will need to combine them into vectors into an array so that when I call an array element, it calls a set of coordinates
        coord_vec_arr = np.vstack((coord_vals)).T #this combines the theta and phi vals into 2d vector format which I can then input into the next step

        dist_test = [] #empty array to populate with the angular distances
    
        for vec in coord_vec_arr:
            dist_test.append(hp.rotator.angdist(collision_centre, vec, lonlat=False))

        amplitude=[] #empty array to populate
    
        for dist in dist_test:
            amplitude.append(BlobTemp_Gen.bubble_amplitude(theta_crit, z0, dist))
        #amplitude #testing
        #IT WORKS!, now to make this array of arrays into one list
        amplitude_list = np.concatenate((amplitude)) #now we have a 1d array with all the fluctuation amplitude values
        #amplitude_list #testing
    
        #need to replace certain values in existing empty array
        empty_arr = np.zeros(self.npix)
        empty_arr[ipix_disc] = amplitude_list #this replaces the pixels with assigned amplitudes

        #final_map #testing
        blob_map = empty_arr #better to store it in a new variable so as to not affect original
    
        return blob_map #returns just the blob map- not as a mollview though, just an array of sky coordinates. 