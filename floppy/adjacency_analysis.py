# all important libraries
import healpy as hp, scipy as sp, numpy as np, camb, matplotlib.pyplot as plt, math, pandas as pd
import ast
import sys, os, joblib

# assume your dataframe is called df
# replace 'Pixel Num' and 'Max sig.' with your actual column names if different
class Adjacent_evals():
    def __init__(self):
        # Initialize any instance variables or configurations here if needed 
        # none needed
        pass

        
    @staticmethod
    def safe_eval_list(s):
        """Evaluate np.int64(...) or np.float64(...) strings into real Python numbers"""
        if isinstance(s, str) and s.strip() != "[]":
            return eval(s, {"np": np})
        elif isinstance(s, list):
            return s
        else:
            return []  # keep empty lists as empty

    @staticmethod
    def flag_trues(seed_df):
        """
        A function to see if a detection is a real detection or a duplicate
        Inputs:
        seed_df: The df we want to compare
    
        Returns:
        Added column of True or Falses per seed so that we can then count and histogram it
        """
            #try it true until proven false
        nside = 1024
        for index in range(len(seed_df)):
                
            #check if the flag is not false:
            trufal = seed_df.iloc[index, 5]
            
            if trufal== False: #if the thing is false no need to recheck it
                continue
            
            #only proceeds with the rest if the thing is true
            #get the stats for this index value
            R = seed_df.iloc[index, 2] #load the R
            # R
            pix1 = seed_df.iloc[index, 3]
            # pix1
            sig1 = seed_df.iloc[index,4]
            
            #make the vec for this one
            vec1 = hp.pix2vec(nside, pix1)
            
            #also make the threshold for angular distance compares
            ang_thres = 1/10 *np.radians(R)
            
            #now we look at next row down
            for jndex in range(index+1, len(seed_df)):
                
                Rplus = seed_df.iloc[jndex, 2]
            
                #check that R and Rplus are not the same- cause no point if they are filter would have flagged that already
                if Rplus == R:
                    continue #to the next R value down
            
                #if not the same then load stats for this
                pix2 = seed_df.iloc[jndex,3]
                sig2 = seed_df.iloc[jndex,4]
                #make the vector
                vec2 = hp.pix2vec(nside, pix2)
            
                #then we get angdist between vec 1 and vec 2
                ang_dist = hp.rotator.angdist(vec1,vec2, lonlat=False)
            
                #then we see if angdist is above the ang_thres or not
                if ang_dist <= ang_thres:
                    if sig1>=sig2:
                        seed_df.iloc[jndex,5] = False #so if sig of og is higher than new, then it makes the new flag a false
                        continue
                        #this also helps so that we dont have to count this in the next iteration- makes things faster and more efficient
                    else:
                        seed_df.iloc[index,5] = False #if sig of new is higher than og, then og flag is False
                        continue
                
                else:
                    continue
    
        #need to add a section that if the seed_df is empty then we just return the seed_df
        if len(seed_df)==0:
            return seed_df
            
        #try to figure out how to put the last row in- do i just need another loop to check the last row with the other true rows?
        last_index = -1
        R_last = seed_df.iloc[last_index, 2]
        # print(R_last)
        #load the rest of stats
        pix_last = seed_df.iloc[last_index, 3]
        sig_last = seed_df.iloc[last_index, 4]
        
        #make the vector
        vec_last = hp.pix2vec(nside, pix_last)
        
        #make the threshold checker
        ang_thres_last = 1/10*np.radians(R_last)
        
        #then we make a new temp df with just trues in the seed_df
        new_temp_df = seed_df[seed_df["True Falses"] == True]
        # new_temp_df
        
        #and then go through the list of pixels and get angdist between them
        for index in range(len(new_temp_df)-1): #we do len -1 here cause the last element is the thing we consider
            #get the R, max pix and sig for this
            R_compare = new_temp_df.iloc[index, 2]
            #print(R_compare)
            pix_compare = new_temp_df.iloc[index, 3]
            sig_compare = new_temp_df.iloc[index, 4]
            #make the vector
            vec_compare = hp.pix2vec(nside, pix_compare)
        
            #now get the angdist
            ang_dist = hp.rotator.angdist(vec_last, vec_compare, lonlat=False)
        
            #now compare
            if ang_dist <= ang_thres_last: #if within bounds then we compare sigs
                if sig_last >=sig_compare:
                    seed_df.iloc[index,5] = False #so if sig of last is higher than compares previous true, then it makes the new flag a false
                    continue
                else:
                    seed_df.iloc[last_index,5] = False #if sig of new is higher than last, then last flag is False
                    continue
            else:
                continue #it just continues to go through the thing if not within overlapping region so that it does not change already classed Trues
    
    
        return seed_df

    @staticmethod
    def p_valstat(pvals_df, R, observed_num, alpha):
        """
        A function that takes input df and R-value to look for, as well as observed features in real data for that R-value and gives the final p-value.
        Can also adjust the alpha value, but default is 5%.
        
        Inputs:
        pvals_df = the input df after all the simulations
        R_value = the R-value we want to get the statistic for (in degrees and integer input)
        observed_num = the observed number of features in real data
        alpha = the statistic for analysis, default is 0.05, can be changed in source code.
    
        Returns:
        None
    
        """
    
        #R = 4
        #observed_num = 1
        
        filtered_df = pvals_df[pvals_df["R"]==R]
        nums = filtered_df['Num Features'].to_numpy()
        nums 
        
        newtemp = []
        for i in nums:
            if i > 0:
                newtemp.append(i)
        
        pnum_theory = np.sum(newtemp)
        
        #pnum_theory
        
        print("For R = "+str(R)+" theory num features = "+str(pnum_theory))
        
        if pnum_theory >= observed_num:
            print('Theory num greater than observed num, printing p statstic...')
        else:
            print('Theory num not greater than observed num, unable to proceed.')
            return
            
        #and now we get the actual p-value
        pval = (pnum_theory +1)/(10000+1)
        print('p-value is: ', pval)
            
        #now if the p-value is less than alpha, we reject null hypothesis- i.e planck map has too many detections to be
        #explained by cmb bgs alone
        #if p-value above alpha, then null hypothesis is favourable.
        #alpha = 0.05
        #we need to account for bias in the alpha by introducing a corrected alpha
        corrected_alpha = alpha/10000
            
        #and then compare
        if pval < corrected_alpha:
            print('p-value much less than corrected alpha of: ', corrected_alpha)
            print('Null hypothesis rejected.')
            print('Features with R = '+str(R)+' significant.')
        if pval > corrected_alpha:
            print('p-value greater than corrected alpha of: ', corrected_alpha)
            print('Null hypothesis favoured.')
            print('Features with R = '+str(R)+' not significant.')
        
        return

    @staticmethod
    def convert_numbers(row):
        '''
        Function to convert rows from a dataframe that are strings to integers- extracting rows even those saved as '[]' strings.
        Inputs:
        row : string representation of a list.

        Returns:
        list of floats or None if the conversion fails.
        
        '''
        try:
            # Safely convert the string to a list using ast.literal_eval
            parsed_row = ast.literal_eval(row)
            
            # Check if the list is empty
            if not parsed_row:
                return None  # or [] if you prefer to return an empty list instead of None
            
            # Convert each element to a float
            return [float(num) for num in parsed_row]
        
        except (ValueError, SyntaxError):  # Handle invalid string format
            return None  # You can also return [] if you prefer

    @staticmethod
    def CI_features(pvals_df, R, CI_lvl, observed_num, observed_sig, observed_pixel):
        """
        A function to tell us the confidence interval for difference between observed and theoretical number of features
    
        Inputs:
        pvals_df = the dataframe with all the simulations feature details
        R = the value of R that you want to find the significance and CI stats for (in degrees, integer)
        CI_lvl = the percentile you want to split the dataset into (integer, decimal between 0 and 1, not inclusive)
        observed_num = the observed number of features for this R
        observed_sig = the observed significance values for this R
        observed_pixel = the pixel number of observed feature at this R
        
        Returns:
        The CI statistic and whether null hypothesis is favoured or not
        Gives statistics for the number of features, the maximal significance values as well as a plot of locations and where the detected
        feature sits in the distribution compared to simulations
    
        """
        #main thing is to check if the input CI_lvl is in the given range
        if CI_lvl<0 or CI_lvl>1:
            print('CI_lvl out of bounds. Unable to proceed. Please provide a number between 0 and 1.')
            return
    
        else:
            #firstly filter the input df to just have the R value
            filtered_df = pvals_df[pvals_df["R"]==R]
            
            #now convert the num features column to an array and sum to get final number
            nums = filtered_df['Num Features'].to_numpy()
        
            #also do this for sigs arrays
            #the issue with the sigs and pixels dfs is that each row is also an array itself, so we need to extract that into one array entirely
            #the below should solve it
            sigs = []
            
            for row in filtered_df['Max sigs']:
                sigs.extend(row)
        
            
            #also do this for pixel arrays
            sim_pixels = []
            for row in filtered_df['Max pixels']:
                sim_pixels.extend(row)
        
        
            #now do the stats thing
            #For number of features
            lower_nums = np.percentile(nums, 2.5)
            upper_nums = np.percentile(nums, 97.5)
            
            print('95% CI for num features: ', [lower_nums, upper_nums])
            
            print('Observed num features: ', observed_num)
            #now compare the two
            print('Num features outside CI?', not (lower_nums <= observed_num <= upper_nums))
        
            #for significances
            lower_sigs = np.percentile(sigs, 2.5)
            upper_sigs = np.percentile(sigs, 97.5)
            
            print('95% CI for max sigs: ', [lower_sigs, upper_sigs])
            
            #observed_sig = 4
            
            print('Observed max sig:', observed_sig)
            print('Max sig outside CI?', not (lower_sigs <= observed_sig <= upper_sigs))
        
            #now also do for pixels and give a plot for this one too
            #plot the histogram of pixel locations
            plt.hist(sim_pixels, bins=range(min(sim_pixels)-1, max(sim_pixels)+2), alpha=0.7, color='skyblue', edgecolor='black')
            plt.axvline(observed_pixel, color='red', linestyle='dashed', linewidth=1, label='Observed')
            plt.xlabel('Max pixel nums')
            plt.ylabel('Simulation count')
            plt.title('Distribution of strongest feature pixel in sims')
            plt.legend()
            plt.show()
            
            #we also want to check if the location of the pixel is among common pixel nums from simulations
            mean_pix = np.mean(sim_pixels)
            std_pix = np.std(sim_pixels)
            print('Mean pixel in sims: '+str(mean_pix)+', Std pixel: '+str(std_pix))
            
            within_range = (mean_pix-std_pix)<= observed_pixel <= (mean_pix+std_pix)
            print('Is data pixel within 1 std dev of simulations?', within_range)
    
        return

    @staticmethod
    def root_means(data, predictors):
        '''
        Function to get the root mean square error
        data= input data
        predictors = the predicted value from the model
    
        Returns: number- the Root mean square error
        '''
        #make sure to sort the data in increasing order before putting it into the root means
        flat = data.flatten()
        flat.sort()
        
        rmse = np.sqrt(np.mean((flat-predictors)**2))
    
        return rmse

    @staticmethod
    def get_fitted_plot(data, p_value, observed_sig, colours, title, save_fig=False):
        '''
        Function to make a fitted plot and display the mean significance value
        data = input significances array
        observed_sig: the signficance of observed planck features (an array)
        colours: the array of colours you want the lines to be
        title: to save the image later, and to display on the plot
    
        Returns: a plot of fitted data displayed. Returns pdf as a variable.
        '''
    
        # alpha, eta, omega = sp.stats.skewnorm.fit(data)
    
        lower_sigs = np.nanpercentile(data, 16)
        upper_sigs = np.nanpercentile(data, 100-16)
        
        lower_sigs2 = np.nanpercentile(data, 2.5)
        upper_sigs2 = np.nanpercentile(data, 100-2.5)
    
        #get upper bound (threshold)
        # upper = sp.stats.skewnorm.ppf(p_value, alpha, eta, omega)
        plt.figure(figsize=(10,8))
        #try plotting a skewed fit
        counts, bins, patches = plt.hist(data, bins=30, density=True, alpha=0.8, color='grey')#, label='Sig Vals')
        #note here alpha is how visible the histogram is- max value is 1- I keep it to 0.5
        # counts, bins, patches = plt.hist(max_sigs, bins=30, alpha=0.7)
    
        # Get current xticks
        xticks = plt.xticks()[0]
    
        # Add 'σ' to all xtick labels (format floats nicely)
        new_labels = [f'{x:.2f}$\\sigma$' for x in xticks]
    
        # Apply new tick labels
        plt.xticks(xticks, new_labels)
        # plt.title('10000 Significance distribution')
        plt.xlabel('Local significance of most significant feature', fontsize=20)
        plt.ylabel('Frequency', fontsize=20)
        plt.yticks([])
        
        #get the gaussian pdf skewed ver
        # x = np.linspace(min(data), max(data), int(len(data)))
        # pdf = sp.stats.skewnorm.pdf(x, alpha, eta, omega) #does the fitting
    
        #also want to get the root mean square error
        # rmse = root_means(data, pdf)
        
        #and now plot
        #plt.plot(x, pdf, 'r-', lw=1, label='Fitted Skewed Gaussian')
        #also show the threshold selected
        for obs_sig,colour in zip(observed_sig, colours):
            plt.axvline(obs_sig, color=colour, linestyle='--', label='Feature: '+str(observed_sig.index(obs_sig)+1)) #figure this line out 
    
        
    
        
        plt.tick_params(axis='both', which='major', labelsize=18) 
        plt.title(title)
        #plt.axvline(lower_sigs, color='r',label='68% lower')
        plt.axvline(upper_sigs, color='orange', label='68% upper')
        #plt.axvline(lower_sigs2, color='g',label='95% lower')
        plt.axvline(upper_sigs2, color='red', label='95% upper')
        plt.axvline(np.nanmean(data), color='green', label='Mean:'+str(round(np.nanmean(data),3)))
        plt.legend(fontsize=18)
        # plt.xlim(3.00,7.00)
        if save_fig == True:
            plt.savefig('10000sim sig histoplot p-val analysis final.pdf')
        
        plt.show()
    
        #print('Root Mean Square error (skewnorm): '+str(rmse))
        #print('Threshold estimate: '+str(upper))
        
        return #rmse, upper

    @staticmethod
    def half_skewed_gaussian(x, alpha, eta, omega):
        '''
        Half-skewed Gaussian function, only returns values for x >= 0.
        x = input array
        alpha = skewness parameter
        eta = location parameter
        omega = scale parameter (standard deviation)
        '''
        return sp.stats.skewnorm.pdf(x, alpha, eta, omega) * (x >= 0)  # x >= 0 for truncation

  
    @staticmethod
    def get_fitted_plot_half(data, observed_sig):
        '''
        Function to make a fitted plot and display the mean significance value
        data = input significances array
        observed_sig: the signficance of observed planck feature
    
        Returns: a plot of fitted data displayed. Returns pdf as a variable.
        '''
    
        # alpha, eta, omega = sp.stats.skewnorm.fit(data)
    
        #lower_sigs = np.percentile(data, 16)
        upper_sigs = np.percentile(data, 100-16)
        
        #lower_sigs2 = np.percentile(data, 2.5)
        upper_sigs2 = np.percentile(data, 100-2.5)
    
        #get upper bound (threshold)
        #upper = sp.stats.skewnorm.ppf(p_value, alpha, eta, omega)
        
        #try plotting a skewed fit
        # plt.hist(data, bins=np.arange(0,20,1), density=True, alpha=0.8, color='grey')#, label='Sim nums')
        #note here alpha is how visible the histogram is- max value is 1- I keep it to 0.5
        # data = removed_at_last
        bins = np.arange(data.min(), data.max() + 2) - 0.5  # bins centered on integers
        
        # Get histogram counts for each bin
        counts, bin_edges = np.histogram(data, bins=bins)
        
        # The x positions (bin centers)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        plt.figure(figsize=(10,10))
        # Plot bar chart
        plt.bar(bin_centers, counts, width=1, alpha=0.8, color='grey')
        
            
        
        #get the gaussian pdf skewed ver
        # x = np.linspace(min(data), max(data), int(len(data)))
        #pdf = sp.stats.skewnorm.pdf(x, alpha, eta, omega) #does the fitting
        # pdf = half_skewed_gaussian(x, alpha, eta, omega)
    
        
        #also want to get the root mean square error
        #rmse = root_means(data, pdf)
        
        #and now plot
        #plt.plot(x, pdf, 'r-', lw=1, label='Fitted Skewed Gaussian')
        #also show the threshold selected
        plt.axvline(observed_sig, color='darkblue', linestyle='--', label='Observed: '+str(round(observed_sig,3)))
        # plt.title('Num features distribution pre adjacency')
        plt.xlabel('Detected candidate', fontsize=20)
        plt.ylabel('Frequency', fontsize=20)
        plt.yticks([])
        plt.xticks(fontsize=18)
        #plt.axvline(lower_sigs, color='r',label='68% lower')
        plt.axvline(upper_sigs, color='orange', label='68% upper')
        #plt.axvline(lower_sigs2, color='g',label='95% lower')
        plt.axvline(upper_sigs2, color='r', label='95% upper')
        plt.axvline(np.nanmean(data), color='g',label='Mean:'+str(round(np.mean(data), 3)))
        plt.legend(fontsize=18)
        # plt.savefig('10000 sim FINAL GAUSSIAN FITTED.pdf')
        # plt.savefig('FFP10 sim FINAL GAUSSIAN FITTED.pdf')
        plt.show()
    
        #print('Root Mean Square error (skewnorm): '+str(rmse))
        #print('Threshold estimate: '+str(upper))
        
        return #rmse#, upper
