"""
SpectralNetworkStokes: A comprehensive software package for computing spectral networks 
and extracting Stokes data for polynomial potentials in quantum mechanics.
"""

__version__ = "1.0.0"
__author__ = "Research Team"

from .SpectralNetwork import SpectralNetwork
from .StokesAutomorphism import StokesAutomorphism
from .ExactWKB import ExactWKB
from .NumericalResurgence import NumericalResurgence

__all__ = [
    "SpectralNetwork",
    "StokesAutomorphism", 
    "ExactWKB",
    "NumericalResurgence"
]