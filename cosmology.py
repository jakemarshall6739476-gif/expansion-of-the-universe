import numpy as np
from scipy.integrate import quad

c = 299792.458 #speed of light in km/s

#friedmann equation for the expansion of the universe
#the equation ive used is more effective for this project as (8piG/3) is Om in this case as the model is based off of a flat universe
def H(z, H0, Om):
    return H0 * np.sqrt(Om*(1+z)**3 +(1-Om))

def inverse_H(z, H0, Om):
    return 1 / H(z, H0, Om)

#using quad for the integral in luminosity distance
def luminosity_distance(z, H0, Om):
    area, error = quad(inverse_H, 0, z, args= (H0, Om))
    comoving = c * area
    return (1+z) * comoving

def distance_modulus(z, H0, Om):
    d = luminosity_distance(z,H0,Om)
    return 5 * np.log10(d) + 25
