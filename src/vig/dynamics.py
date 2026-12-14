"""Illustrative prescribed spacelike tube in ingoing Vaidya.
Not a solved maximal hypersurface or semiclassical evaporation model.
"""
import math
from scipy.integrate import quad
def vaidya_rate(M,Mprime):
    if M<=0 or 1/3+3*Mprime<=0:raise ValueError("tube not spacelike or invalid mass")
    return 9*math.pi*M*M*math.sqrt(1/3+3*Mprime)
def linear_mass(M0,rate,duration):
    if duration<0 or min(M0,M0+rate*duration)<=0:raise ValueError("invalid mass history")
    return quad(lambda v:vaidya_rate(M0+rate*v,rate),0,duration)[0]
