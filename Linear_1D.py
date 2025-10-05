# -*- coding: utf-8 -*-
"""
Created on Wed Jun  5 13:06:42 2024

@author: joshu
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_bvp

# Enter coefficients for a 2nd order ODE:    
# ay'' + by' + cy = d 

a,b,c,d = 2,2,32,0

#Number of elements
n= 25

# Enter the interval [x_1,x_2]
x_1 = 0
x_2 = np.pi

# BCs where y(x1) = y0 and y'(x2) = dy0
y_o = 2
dy_o = 0

# Localized Shape functions on [-1,1] 
def shape(x):
    N = [1/2*(1-x),1/2*(1+x)]
    return np.array(N)

# Gradient of the shape functions
def gradshape(x): 
    dN = [-1/2,1/2]
    return np.array(dN)

# Define a "mesh" but since we are only in one dimension it will be a line
"""
- mesh_ex is the number of elements 
- mesh_nx is the number of nodes
- L is the length of the interval
- h is the length of each element
- s is for "shift" if we are not starting at x=0
"""
mesh_ex = n
mesh_nx = mesh_ex + 1 
L = abs(x_2-x_1)
h = L/mesh_ex 
nodes = []
s = x_1

# Create list of node values
for x in np.linspace(0,L,mesh_nx):
    nodes.append(x+s)
    
# Create Stiffness matrix K 
K = np.zeros((mesh_nx,mesh_nx))

# Construct Matrices A,B,C,and D (These are the computed integrals for FEM)
A = (1/h)*np.array([[1,-1],[-1,1]])

B = (1/2)*np.array([[-1,1],[-1,1]])

C = (h/6)*np.array([[2,1],[1,2]])

D = (h/2)*np.array([[1],[1]])

# Compute entries of stiffness matrix
q = a*A - b*B - c*C

# Append entries to the stiffness matrix
for i in range(mesh_nx-1):
    K[i, i] += q[0, 0]
    K[i, i + 1] = q[0, 1] 
    K[i + 1, i] = q[1, 0] 
    K[i + 1, i + 1] = q[1, 1] 
    
    
# Construct the Force vector and factor in "d" coefficient
F = np.zeros(mesh_nx)
v = -d*D       

# Apply BCs based on starting point (x1) and end point (x2)
F[1:,] = v[0]+v[1]
F[mesh_nx-1] = v[1] + a*dy_o  
    
# Apply BC to the second entry in F 
F[1]+= -y_o*K[1,0]
        
# Reduce system to be (n-1)x(n-1) to solve
K1 = K[1:,1:]
F1 = F[1:]

u = np.linalg.solve(K1,F1)
u = np.insert(u,0,y_o) # Insert initial condition as the first entry in solution vector

print(f"Solution Vector {u}")

    
def piecewise_approximation(x, u, nodes, elem):
    xi = np.linspace(nodes[elem], nodes[elem + 1], 100)
    N1 = (nodes[elem+1]- xi) / h
    N2 = (xi - nodes[elem]) / h
    
    return u[elem] * N1 + u[elem+1] * N2


# Define the system of first-order ODEs
def system(x, Y, a, b, c, d):
    y1, y2 = Y  # Unpack values
    dy1_dx = y2
    if a!= 0:
        dy2_dx = (d - b * y2 - c * y1) / a
    else:
        dy2_dx = (d - b * y2 - c * y1)
        
    return np.vstack([dy1_dx, dy2_dx])

# Define boundary conditions at x1 and x2
def bc(Ya, Yb):
    return np.array([Ya[0] - y_o, Yb[1] - dy_o])  


# Initial guess for the solution
x_vals = np.linspace(x_1, x_2, 100)
y_guess = np.zeros((2, x_vals.size))  # Initial guess

# Solve the BVP
sol = solve_bvp(lambda x, Y: system(x, Y, a, b, c, d), bc, x_vals, y_guess)

#Plot the shape functions
for elem in range(mesh_ex):
    xi = np.linspace(nodes[elem], nodes[elem + 1], 100)
    plt.plot(xi, piecewise_approximation(xi, u, nodes, elem), color="k")


# Plot the nodes 
plt.plot(nodes, u, 'ko', label='FEM Solution')
# Plot exact solution
plt.plot(sol.x, sol.y[0], label="BVP Solution", color="b", linestyle='--')
plt.xlabel('x')
plt.ylabel('y')
plt.title('Linear FEM Solution') 
plt.legend()
plt.grid(True)
plt.show()


def l2_norm_error(u, sol, nodes, mesh_ex):
    error = 0.0
    for elem in range(mesh_ex):
        xi = np.linspace(nodes[elem], nodes[elem + 1], 100)
        fem_values = piecewise_approximation(xi, u, nodes, elem)
        exact_values = sol.sol(xi)[0]
        error += np.sum((fem_values - exact_values) ** 2) * (nodes[elem + 1] - nodes[elem]) / 100
    return np.sqrt(error)

l2_error = l2_norm_error(u, sol, nodes, mesh_ex)
print(f"L2 Norm Error: {l2_error}")    
  






    

