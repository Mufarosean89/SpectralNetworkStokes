"""
Example script demonstrating the use of the SpectralNetworkStokes package.
"""

import numpy as np
import matplotlib.pyplot as plt

from SpectralNetwork import SpectralNetwork
from StokesAutomorphism import StokesAutomorphism
from ExactWKB import ExactWKB
from NumericalResurgence import NumericalResurgence

def main():
    """
    Main example demonstrating the complete pipeline:
    1. Spectral network generation
    2. Exact WKB analysis
    3. Stokes automorphism computation
    4. Numerical resurgence verification
    """
    
    print("SpectralNetworkStokes Package Example")
    print("=" * 40)
    
    # Parameters for the Weber equation
    lambda_param = 1.0
    hbar = 0.1
    
    print(f"Analyzing Weber equation with λ = {lambda_param}, ℏ = {hbar}")
    
    # 1. Spectral Network Analysis
    print("\n1. Generating spectral network...")
    sn = SpectralNetwork(potential_type="Weber", lambda_param=lambda_param, hbar=hbar)
    
    # Compute Stokes multiplier using spectral network approach
    s_spectral = sn.compute_stokes_multiplier()
    print(f"Stokes multiplier (spectral network): {s_spectral}")
    
    # Compute instanton action
    S_inst = sn.compute_instanton_action()
    print(f"Instanton action: {S_inst}")
    
    # Generate and plot spectral network
    walls = sn.generate_spectral_network()
    sn.plot_spectral_network(walls)
    plt.show()
    
    # 2. Exact WKB Analysis
    print("\n2. Performing exact WKB analysis...")
    wkb = ExactWKB(potential_type="Weber", lambda_param=lambda_param, hbar=hbar)
    
    # Compute Voros symbols
    log_X, X_gamma = wkb.compute_voros_symbol("instanton")
    print(f"Log Voros symbol: {log_X}")
    print(f"Voros symbol: {X_gamma}")
    
    # Compute Stokes multiplier using exact WKB
    s_wkb = wkb.connection_formula()
    print(f"Stokes multiplier (exact WKB): {s_wkb}")
    
    # 3. Stokes Automorphism
    print("\n3. Computing Stokes automorphism...")
    sa = StokesAutomorphism()
    
    # Compute resurgence structure
    res_data = sa.resurgence_structure(hbar, lambda_param, S_inst)
    print(f"Stokes constant σ: {res_data['sigma']}")
    print(f"ℏ power b: {res_data['b']}")
    print(f"Instanton factor: {res_data['instanton_factor']}")
    print(f"ℏ power factor: {res_data['hbar_power']}")
    
    # Apply wall-crossing formula
    s_transformed = sa.stokes_automorphism(1.0, X_gamma, 1, 1)
    print(f"Transformed Stokes multiplier: {s_transformed}")
    
    # 4. Numerical Resurgence Verification
    print("\n4. Numerical resurgence verification...")
    nr = NumericalResurgence()
    
    # Compute perturbative coefficients
    coeffs = nr.perturbative_coefficients(lambda_param, max_order=20)
    print(f"First 5 perturbative coefficients: {coeffs[:5]}")
    
    # Verify factorial growth
    verification = nr.factorial_growth_verification(coeffs, S_inst)
    print(f"Factorial growth verification - Mean ratio: {verification['mean_ratio']:.4f}")
    
    # Plot verification
    nr.plot_factorial_growth(verification)
    plt.show()
    
    # Check resurgence relation
    hbar_values = np.logspace(-2, -0.3, 15)
    resurgence_check = nr.resurgence_relation_check(hbar_values, lambda_param, S_inst)
    
    # Compare exact and computed Stokes multipliers
    print("\n5. Comparison of results...")
    print(f"Exact Stokes multiplier: {s_wkb}")
    print(f"Spectral network result: {s_spectral}")
    print(f"Difference: {abs(s_wkb - s_spectral)}")
    
    # Summary
    print("\n6. Summary")
    print("-" * 20)
    print("The package successfully demonstrates:")
    print("1. Spectral network generation for polynomial potentials")
    print("2. Exact WKB analysis with Voros symbol computation")
    print("3. Kontsevich-Soibelman wall-crossing formula implementation")
    print("4. Numerical verification of resurgence predictions")
    print("5. Complete pipeline from spectral networks to Stokes data")

if __name__ == "__main__":
    main()