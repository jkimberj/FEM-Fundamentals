# -*- coding: utf-8 -*-
"""
Spyder Editor

This is a temporary script file.

"""

import numpy as np
import matplotlib.pyplot as plt


"""" 
plot_shape_func(i) will plot 1D shape functions on [-1,1] 

i = 0 is linear

i = 1 is quadratic

"""

def plot_shape_func(i):
    
    x = np.linspace(-1,1,100)
    
    # Local Linear shape functions [-1,1]
    def linshape(x):
        N = [1/2*(1-x),1/2*(1+x)]
        return np.array(N)

    # Gradient of the shape functions
    def lingradshape(x): 
        dN = [-1/2,1/2]
        return np.array(dN)
    

    # Localized quadratic Shape functions [-1,1]
    def quadshape(x): 
        N = [1/2*x*(x-1), 1 - x**2, 1/2*x*(x+1)]
        return np.array(N)

    #Gradient of the shape functions
    def quadgradshape(x): 
        dN = [x-1/2,-2*x,x+1/2]
        return np.array(dN)
    
 
    if i == 0: 
        N_values = np.array([linshape(xi) for xi in x]) #Generate y values for each shape function 
    elif i == 1:
        N_values = np.array([quadshape(xi) for xi in x])
        
        
# N_values.shape gives the dimensions of the array, (100,3)
# Each column represents the y-values for N1,N2, and N3 
# To plot we want to iterate and plot the values in each column

    N_values.shape[1] #this retrieves the second element in the dimension so 3

    plt.xlabel('x')
    plt.ylabel('y')
    plt.title('Quadratic Shape Functions for a single element')
    plt.legend()

    for i in range(N_values.shape[1]):
        plt.plot(x, N_values[:,i])
 
    plt.show()
    
plot_shape_func(1)
    




