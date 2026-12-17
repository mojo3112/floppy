# any general plotting functions like mollview and 3d plots class here

# a class for all plotting functions like mollview plots, cartview plots and 3d sphere plots- 
# since they do not need to be associated with specific classes
import numpy as np
import healpy as hp
import scipy as sp
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import colors
import matplotlib.patches as patches

class Utils:
    """
    A utility class to do plotting functions like mollview, cartview, 3d sphere plots
    Also including the function to allow masking of any input map with any user provided mask for a given nside resolution
    """

    @staticmethod #this helps python realise that it does not depend on the instance or the class so can be run independently
    def simpleplotter(input_map, mask=None, cmap = None, title="user_specified_plot_title", save_path=None):
        """
        Plot the input map using healpy's mollview.
        If mask is provided, the map is masked before plotting.
        Optionally save the plot to a file.
    
        Inputs:
        input_map: the map to plot (1D array)
        mask: boolean mask (same length as input_map), optional
        title: plot title string- user specified
        save_path: if specified (string), save the plot to this file path (e.g. 'plot.png')
        """
        
        if mask is not None:
            masked_map = hp.ma(input_map)
            masked_map.mask = np.logical_not(mask)
        else:
            masked_map = input_map
    
        hp.mollview(masked_map, title=title, unit="K", cmap=cmap) #, norm='hist')
    
        if save_path:
            plt.savefig(save_path)
            print(f"Plot saved to {save_path}")
            plt.close()  # close the figure to free memory
        # else:
        #     plt.show()

    @staticmethod
    def maskfunc(input_map, mask): #this is here incase we have to do some filtering without masks in above simulations-
        '''
        Function to take an input map and apply a mask
        Returns: masked array 
        '''
        
        #in which case you remove the mask argument in above function and use this function after analysis
        maskedmap = hp.ma(input_map)
        maskedmap.mask = np.logical_not(mask)
    
        return maskedmap


    #a function to do the smoothing
    @staticmethod
    def smooth_map(input_map, fwhm):
        '''
        Function to apply smoothing to the filter map before constructing tau_lms
        input_map = the theoretical map that we input before making tau_lms
        fwhm = the smallest beam width from the Planck Legacy paper over all frequencies in arcmin (for our purpose this is ~ sqrt(24.4)
    
        Returns: smoothed map (shouldnt make a difference if it is smoothed or not- but put it in there for completeness of analysis)
    
        '''
        fwhm = fwhm*(np.pi/60/180) #convert the fwhm in arcmin to radians
    
        smoothed_map = hp.sphtfunc.smoothing(input_map, sigma=fwhm) #make smoothed map
    
        return smoothed_map

        #function to get spherical plots

    @staticmethod
    def plot_healpy_map_3d(hp_map, ring_radius=1.0, cmap=None, cbarlabel='cbarlabel', title='healpix_3d', save=False):
        """
        Plot a HEALPix map on a 3D sphere.
    
        Parameters:
            hp_map: 1D array of HEALPix values (RING or NESTED ordering)
            ring_radius: radius of the sphere (scales the physical size)
            cmap: matplotlib colormap
            title: title / filename for saving
            save: whether to save the plot as a PDF
        """
    
        # Get the number of pixels
        n_pixels = len(hp_map)
    
        # Get theta (colatitude), phi (longitude) of each pixel
        theta, phi = hp.pix2ang(hp.npix2nside(n_pixels), np.arange(n_pixels))
    
        # Convert to Cartesian coordinates (scaled by ring_radius)
        x = ring_radius * np.sin(theta) * np.cos(phi)
        y = ring_radius * np.sin(theta) * np.sin(phi)
        z = ring_radius * np.cos(theta)
    
        # Normalize values for colormap
        norm = plt.Normalize(vmin=np.nanmin(hp_map), vmax=np.nanmax(hp_map))
        colors = plt.get_cmap(cmap)(norm(hp_map))
    
        # Create the figure
        fig = plt.figure(figsize=(10, 10))
        ax = fig.add_subplot(111, projection='3d')
    
        # Plot each point on the sphere as a small colored dot
        ax.scatter(x, y, z, c=colors, s=1, marker='o', linewidth=0)
    
        # Set axis limits and aspect ratio
        ax.set_xlim([-ring_radius, ring_radius])
        ax.set_ylim([-ring_radius, ring_radius])
        ax.set_zlim([-ring_radius, ring_radius])
        ax.set_box_aspect([1, 1, 1])
        
    
        # Hide axis ticks
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        plt.axis('off')
    
        mappable = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        mappable.set_array(hp_map)  # Now it's tied to the actual data
        cbar = fig.colorbar(mappable, ax=ax, shrink=0.6, pad=0, orientation='horizontal')
        cbar.set_label(cbarlabel, fontsize=14)
    
        # # Add colorbar manually
        # mappable = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        # mappable.set_array([])
        # cbar = fig.colorbar(mappable, shrink=0.6, pad=0.1)
        # cbar.set_label('Map value')
    
        # Save if needed
        if save:
            plt.savefig(f'{title}.pdf', bbox_inches='tight', dpi=300)
    
        plt.show()

    @staticmethod
    def plot_healpy_maps_3d_row(hp_maps, ring_radius=1.0, cmap=None,
                                 titles=None, suptitle=None, save=False, filename='healpix_3d_row'):

        """
        A function to do a row plot of healpy maps in 3d projection- with option to save it
        NOTE: this has no cbars displayed. Typically used to visualise filters. Not advised to use this function if cbars are required.
        """
        
        n = len(hp_maps)
        if titles is None:
            titles = [f'Map {i+1}' for i in range(n)]
    
        colormap = plt.get_cmap(cmap)
        fig = plt.figure(figsize=(5 * n, 5))
    
        for i, hp_map in enumerate(hp_maps):
            n_pixels = len(hp_map)
            nside = hp.npix2nside(n_pixels)
            theta, phi = hp.pix2ang(nside, np.arange(n_pixels))
    
            x = ring_radius * np.sin(theta) * np.cos(phi)
            y = ring_radius * np.sin(theta) * np.sin(phi)
            z = ring_radius * np.cos(theta)
    
            norm = plt.Normalize(vmin=np.nanmin(hp_map), vmax=np.nanmax(hp_map))
            colors = colormap(norm(hp_map))
    
            ax = fig.add_subplot(1, n, i + 1, projection='3d')
            ax.scatter(x, y, z, c=colors, s=1, marker='o', linewidth=0)
    
            ax.set_xlim([-ring_radius, ring_radius])
            ax.set_ylim([-ring_radius, ring_radius])
            ax.set_zlim([-ring_radius, ring_radius])
            ax.set_box_aspect([1, 1, 1])
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_zticks([])
            ax.set_title(titles[i], fontsize=13, pad=4)
            ax.axis('off')
    
        if suptitle:
            fig.suptitle(suptitle, fontsize=15, y=1.01)
    
        plt.subplots_adjust(wspace=0.0)
    
        if save:
            plt.savefig(f'{filename}.pdf', bbox_inches='tight', dpi=300)
    
        plt.show()
    

    @staticmethod
    #function to do the fitting and make a plot
    def get_fitted_plot(data, p_value):
        '''
        Function to make a fitted plot and display the mean significance value
        Parameters:
        - data: input array (e.g. for maximum significances)
        - pvalue: the value (percentage) that we want to cut-off the measurement (e.g 0.8 pvalue significances)
    
        Returns: a plot of fitted data displayed. Returns pdf as a variable.
        '''
    
        alpha, eta, omega = sp.stats.skewnorm.fit(data)
    
        #get upper bound (threshold)
        upper = sp.stats.skewnorm.ppf(p_value, alpha, eta, omega)
    
        #try plotting a skewed fit
        plt.hist(data, bins=100, density=True, alpha=0.5, color='k', label='Sig Vals')
        #note here alpha is how visible the histogram is- max value is 1- I keep it to 0.5
    
    
        #get the gaussian pdf skewed ver
        x = np.linspace(min(data), max(data), int(len(data)))
        pdf = sp.stats.skewnorm.pdf(x, alpha, eta, omega) #does the fitting
    
        #also want to get the root mean square error - not using this for the time being so ignore- fix in v2 floppy
        # rmse = root_means(data, pdf)
    
        #and now plot
        #plt.plot(x, pdf, 'r-', lw=1, label='Fitted Skewed Gaussian')
        #also show the threshold selected
        #plt.axvline(upper, color='g', label='Threshold: '+str(round(upper,3)))
        #plt.title('Skew Fit')
        #plt.xlabel('Sig vals (3 d.p.)')
        #plt.ylabel('Density')
        #plt.legend()
        #plt.show()
    
        # print('Root Mean Square error (skewnorm): '+str(rmse))
        print('Threshold estimate: '+str(upper))
    
        return upper #rmse, 


    @staticmethod
    def planckplot(nside, pixelnum, theta_crit, feature_colour):#, featurenum):
        '''
        A function to plot a healpy map of the cmb overlayed with a detected feature at input pixel num and size (all angles in radians)
    
        nside: resolution of map
        pixelnum: the number of the pixel
        theta_crit: the size of the blob we want at that pixel
        feature_color: color index (or arbitrary unique number) for the feature
        Returns: a map with feature color values at the specified region
        '''
    
        npix = hp.nside2npix(nside)
    
        #break the pixel into angles
        collision_centre = hp.pix2vec(nside, pixelnum)
    
        vec = hp.pix2ang(nside, pixelnum)
    
        theta0 = vec[0]
        phi0 = vec[1]
        
        lmax = 3*nside # band-limit. Should be 2*nside < lmax < 4*nside to get information content.    
            
        #getting pixels of circle size theta_crit
        ipix_disc = hp.query_disc(nside=nside, vec=collision_centre, radius= theta_crit) #this gets pixels within specified size
    
        blob_map = np.zeros(npix) #create array of size to append the feature colour to
        #final_map #testing
        blob_map[ipix_disc] = feature_colour #assign only the disc of thetacrit size with colour
    
        return blob_map #returns just the blob map (1d array)

    @staticmethod
    def PlanckFinPlt(nside, pixel_arr, sizes, mask, save=False):
        '''
        A function to give the final output plot when we feed in our results as an array of pixels and sizes.
    
        nside: the resolution
        pixel_arr: the array of pixels of detections
        sizes: the sizes we want the blobs to be
        mask: the input mask
        save: bool- whether to save the plot or not
    
        Returns: the summed array that can be fed into further pipeline
        '''
        feature_maps = []
        feature_colors = [1, 2, 3, 4]#, 5, 6, 7, 8]  # Assign 8 unique colors (or feature IDs) to each feature
    
        # Specify the color for each feature (in RGB or hex format)
        color_map = {
            1: 'thistle',  # Red for feature 1
            2: 'pink',  # Green for feature 2
            # 3: '#0000FF',  # Blue for feature 3
            # 4: '#FFFF00',  # Yellow for feature 4
            3: 'magenta',  # Magenta for feature 5
            # 6: '#00FFFF',  # Cyan for feature 6
            # 7: '#FF7F00',  # Orange for feature 7
            # 4: 'purple'   # Purple for feature 4
        }
    
        # for i in range(len(pixel_arr)):
        #     # Assign a unique feature color to each feature
        #     feature_maps.append(planckplot(nside, pixel_arr[i], np.radians(sizes[i]), feature_colors[i]))
    
        # # Sum all feature maps
        # sum_features = np.sum(feature_maps, axis=0)
    
        # Prepare the Planck map (empty ones array as before)
        planck = np.ones(hp.nside2npix(nside))/10  # Just an empty background for Planck map
    
        # Mask the Planck map
        maskdg = hp.ud_grade(mask, nside)
        planck_masked = Utils.maskfunc(planck, maskdg)
    
        # Sum the features and Planck map together
        sums = planck_masked #+ sum_features
    
        # Plot the final map
        plt.figure(figsize=(10, 6))
    
        # Set the Planck map to grey by using a constant colormap (light grey)
        grey_cmap = colors.ListedColormap(['floralwhite'])  # Light grey color
    
        # Plot the Planck map in grey
        hp.mollview(planck_masked, cmap=grey_cmap, cbar=False, title=' ', hold=True)
    
        # Now overlay the features with their specified colors
        for i in range(len(pixel_arr)):
            # Get the pixels and corresponding angular coordinates for each feature
            feature_map = Utils.planckplot(nside, pixel_arr[i], np.radians(sizes[i]), feature_colors[i])
            
            # Get the pixel indices for the current feature
            ipix_disc = hp.query_disc(nside, hp.pix2vec(nside, pixel_arr[i]), np.radians(sizes[i]))
    
            # Convert pixel indices to angular coordinates (theta, phi)
            theta, phi = hp.pix2ang(nside, ipix_disc)
    
            # Plot the feature using projplot, with the color assigned to this feature
            hp.projplot(theta, phi, color=color_map[feature_colors[i]], marker='o', markersize=2)
    
        # Create the legend
        legend_labels = ['Feature 1', 'Feature 2', 'Feature 3']#, 'Feature 4']#, 'Feature 5', 'Feature 6', 'Feature 7', 'Feature 8']
        legend_patches = [patches.Patch(color=color_map[i], label=legend_labels[i-1]) for i in range(1, 4)]
    
        # Add the legend to the plot
        plt.legend(handles=legend_patches, loc='upper right')
    
    
        if save:
            plt.savefig('Final Planck outputs (v8).pdf')
        # Show the plot with the overlaid features and the legend
        plt.show()
    
        return sums

    @staticmethod
    def plot_pol_vectors(Q_map, U_map, nside_down=32, step=2,
                         theta0=None, phi0=None, patch_deg=40):
        """
        A function to plot polarisation vectors over a cartview map. Deprecated plotting function. See Utils.plot_pol_vectors_full for latest version (floppy >1.2.0)
    
        Inputs:
        - Q_map, U_map : HEALPix maps in global frame
        - E_map, B_map : HEALPix maps 
        - nside_down   : int   - downgrade resolution for quiver (optional, default 32)
        - step         : int   - plot every nth vector (optional, default 2)
        - theta0       : float - if provided, zoom in on this polar angle (radians)
        - phi0         : float - if provided, zoom in on this azimuthal angle (radians)
        - patch_deg    : float - full width of zoomed patch in degrees (default 40)

        Returns:
        A Cartview represntation plot with quiver plot of the polarisation vectors.
        """
        Q_down = hp.ud_grade(Q_map, nside_down)
        U_down = hp.ud_grade(U_map, nside_down)
    
        npix_down = hp.nside2npix(nside_down)
        pix_all   = np.arange(npix_down)
    
        theta_pix, phi_pix = hp.pix2ang(nside_down, pix_all)
        lat_pix = 90 - np.degrees(theta_pix)
        lon_pix = np.degrees(phi_pix)
        lon_pix[lon_pix > 180] -= 360
    
        psi = 0.5 * np.arctan2(U_down, Q_down)
        amp = np.sqrt(Q_down**2 + U_down**2)
        dx  = amp * np.cos(psi)
        dy  = amp * np.sin(psi)
    
        if theta0 is not None and phi0 is not None:
            lon0 = np.degrees(phi0)
            lat0 = 90 - np.degrees(theta0)
            half = patch_deg / 2
            lonra    = [-half, half]
            latra    = [-half, half]
            rot      = [lon0, lat0, 0]
            lon_plot = lon_pix - lon0
            lat_plot = lat_pix - lat0
        else:
            lonra    = [-180, 180]
            latra    = [-90, 90]
            rot      = None
            lon_plot = lon_pix
            lat_plot = lat_pix
    
        fig = plt.figure(figsize=(12, 6))
    
        hp.cartview(np.sqrt(Q_map**2 + U_map**2), rot=rot, lonra=lonra, latra=latra,
                    cmap='turbo', title='Polarisation vectors',
                    hold=True, fig=fig.number)
        hp.graticule()
    
        ax = plt.gca()
    
        ax.quiver(lon_plot[::step], lat_plot[::step],
                   dx[::step],  dy[::step],
                  color='k', scale=None, pivot='middle', headwidth=0, headlength=0, headaxislength=0)
        ax.quiver(lon_plot[::step], lat_plot[::step],
                  -dx[::step], -dy[::step],
                  color='k', scale=None, pivot='middle', headwidth=0, headlength=0, headaxislength=0)
    
        plt.tight_layout()
        plt.show()

    @staticmethod
    def plot_3d_quiver(Q_map, U_map, E_map, B_map, ring_radius=1.0, cmap=None, cbarlabel='cbarlabel', 
                       title='healpix_3d', save=False, 
                       show_quiver=False, nside_down=32, step=5, vector_scale=0.04,
                       show_graticule=False, elev=0, azim=0):
        """
        Plot a HEALPix map on a 3D sphere with optional polarisation quiver vectors.
    
        Inputs:
            Q_map        : 1D array of HEALPix Q values
            U_map        : 1D array of HEALPix U values
            ring_radius  : radius of the sphere (scales the physical size)
            cmap         : matplotlib colormap
            cbarlabel    : colorbar label
            title        : title / filename for saving
            save         : whether to save the plot as a PDF
            show_quiver  : whether to overlay polarisation vectors (default False)
            nside_down   : downgrade resolution for quiver (default 32)
            step         : plot every nth vector (default 5)
            vector_scale : length scaling for quiver arrows (default 0.04)
            show_graticule: whether to show graticule lines (default False)
            elev         : camera elevation angle in degrees (default 0)
                            - increasing moves camera up to north pole (elev=0 at equator, 
                            elev=90 at north pole)
            azim         : camera azimuthal angle in degrees (default 0) 
                            - increasing rotates camera counterclockwise (azim=0 looks from 
                            positive x-direction, azim=90 looks at positive y-direction, 
                            azim=180 from -x and azim=270 from -y)
        Returns:
        A 3D quiver plot of polarisation amplitude and polarisation vectors
        """
        n_pixels = len(Q_map)
        nside    = hp.npix2nside(n_pixels)
    
        theta, phi = hp.pix2ang(nside, np.arange(n_pixels))
    
        x = ring_radius * np.sin(theta) * np.cos(phi)
        y = ring_radius * np.sin(theta) * np.sin(phi)
        z = ring_radius * np.cos(theta)
    
        amp    = np.sqrt(Q_map**2 + U_map**2)
        norm   = plt.Normalize(vmin=np.nanmin(amp), vmax=np.nanmax(amp))
        colors = plt.get_cmap(cmap)(norm(amp))
    
        fig = plt.figure(figsize=(10, 10))
        ax  = fig.add_subplot(111, projection='3d')
        ax.view_init(elev=elev, azim=azim)
    
        # --- octant mask ---
        # replace the octant mask with camera-facing mask
        elev_r = np.radians(elev)
        azim_r = np.radians(azim)
        cam = np.array([
            np.cos(elev_r) * np.cos(azim_r),
            np.cos(elev_r) * np.sin(azim_r),
            np.sin(elev_r)
        ])
        
        # only show pixels facing the camera
        facing = x * cam[0] + y * cam[1] + z * cam[2]
        front  = facing > 0
        
        ax.scatter(x[front], y[front], z[front], c=colors[front], s=1, marker='o', linewidth=0)
    
        # --- cut planes ---
        r = np.linspace(0, ring_radius, 50)   # only positive quadrant
        R1, R2 = np.meshgrid(r, r)
    
        # xy plane (z=0)
        mask = (R1**2 + R2**2) <= ring_radius**2
        ax.plot_surface(np.where(mask, R1, np.nan),
                        np.where(mask, R2, np.nan),
                        np.zeros_like(R1), alpha=0.15, color='gray')
        # xz plane (y=0)
        ax.plot_surface(np.where(mask, R1, np.nan),
                        np.zeros_like(R1),
                        np.where(mask, R2, np.nan), alpha=0.15, color='gray')
        # yz plane (x=0)
        ax.plot_surface(np.zeros_like(R1),
                        np.where(mask, R1, np.nan),
                        np.where(mask, R2, np.nan), alpha=0.15, color='gray')
    
        # --- optional quiver ---
        if show_quiver:
            Q_down = hp.ud_grade(Q_map, nside_down)
            U_down = hp.ud_grade(U_map, nside_down)
    
            npix_down          = hp.nside2npix(nside_down)
            pix_all            = np.arange(npix_down)
            theta_pix, phi_pix = hp.pix2ang(nside_down, pix_all)
    
            xq = ring_radius * np.sin(theta_pix) * np.cos(phi_pix)
            yq = ring_radius * np.sin(theta_pix) * np.sin(phi_pix)
            zq = ring_radius * np.cos(theta_pix)
    
            e_theta = np.array([
                np.cos(theta_pix) * np.cos(phi_pix),
                np.cos(theta_pix) * np.sin(phi_pix),
                -np.sin(theta_pix)
            ])
            e_phi = np.array([
                -np.sin(phi_pix),
                 np.cos(phi_pix),
                 np.zeros_like(phi_pix)
            ])
    
            psi = 0.5 * np.arctan2(U_down, Q_down) + np.pi/2 #plus pi/2 here cause otherwise sign error
            vec = np.cos(psi) * e_theta + np.sin(psi) * e_phi
            vec *= vector_scale
    
            facing_q = xq * cam[0] + yq * cam[1] + zq * cam[2]
            front_q  = facing_q > 0
            s       = slice(None, None, step)
            front_s = front_q[s]
    
            ax.quiver(xq[s][front_s], yq[s][front_s], zq[s][front_s],
                       vec[0][s][front_s],  vec[1][s][front_s],  vec[2][s][front_s],
                      color='k', length=1, normalize=False,
                      arrow_length_ratio=0, linewidth=0.8)
            ax.quiver(xq[s][front_s], yq[s][front_s], zq[s][front_s],
                      -vec[0][s][front_s], -vec[1][s][front_s], -vec[2][s][front_s],
                      color='k', length=1, normalize=False,
                      arrow_length_ratio=0, linewidth=0.8)
    
        # --- optional graticule (octant only) ---
        if show_graticule:
            for phi_g in np.radians(np.arange(0, 360, 30)):
                theta_g = np.linspace(0, np.pi, 100)
                xg = ring_radius * np.sin(theta_g) * np.cos(phi_g)
                yg = ring_radius * np.sin(theta_g) * np.sin(phi_g)
                zg = ring_radius * np.cos(theta_g)
                # mask to camera-facing
                facing_g = xg * cam[0] + yg * cam[1] + zg * cam[2]
                xg[facing_g < 0] = np.nan
                yg[facing_g < 0] = np.nan
                ax.plot(xg, yg, zg, color='gray', linewidth=0.5, alpha=0.5)
        
            for theta_g in np.radians(np.arange(0, 181, 30)):
                phi_g = np.linspace(0, 2 * np.pi, 100)
                xg = ring_radius * np.sin(theta_g) * np.cos(phi_g)
                yg = ring_radius * np.sin(theta_g) * np.sin(phi_g)
                zg = ring_radius * np.cos(theta_g) * np.ones_like(phi_g)
                facing_g = xg * cam[0] + yg * cam[1] + zg * cam[2]
                xg[facing_g < 0] = np.nan
                yg[facing_g < 0] = np.nan
                ax.plot(xg, yg, zg, color='gray', linewidth=0.5, alpha=0.5)
    
        # --- formatting ---
        # ax.set_xlim([0, ring_radius])   # only positive octant
        # ax.set_ylim([0, ring_radius])
        # ax.set_zlim([0, ring_radius])
        ax.set_box_aspect([1, 1, 1])
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        plt.axis('off')
    
        mappable = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        mappable.set_array(amp)
        cbar = fig.colorbar(mappable, ax=ax, shrink=0.6, pad=0, orientation='horizontal')
        cbar.set_label(cbarlabel, fontsize=14)
    
        if save:
            plt.savefig(f'{title}.pdf', bbox_inches='tight', dpi=300)
    
        plt.show()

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