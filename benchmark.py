"""
Benchmark script for the SpectralNetworkStokes package.
"""

import numpy as np
import time
import matplotlib.pyplot as plt

from SpectralNetwork import SpectralNetwork
from StokesAutomorphism import StokesAutomorphism
from ExactWKB import ExactWKB
from NumericalResurgence import NumericalResurgence

def benchmark_spectral_network():
    """Benchmark spectral network generation."""
    print("Benchmarking Spectral Network Generation...")
    
    # Test different system sizes
    lambda_values = [0.5, 1.0, 2.0, 5.0]
    times = []
    
    for lambda_param in lambda_values:
        start_time = time.time()
        sn = SpectralNetwork(potential_type="Weber", lambda_param=lambda_param, hbar=0.1)
        walls = sn.generate_spectral_network(num_directions=3)
        end_time = time.time()
        times.append(end_time - start_time)
        print(f"  λ = {lambda_param}: {end_time - start_time:.4f} seconds")
    
    return lambda_values, times

def benchmark_exact_wkb():
    """Benchmark exact WKB computations."""
    print("\nBenchmarking Exact WKB Computations...")
    
    hbar_values = [0.01, 0.05, 0.1, 0.5, 1.0]
    times = []
    
    for hbar in hbar_values:
        start_time = time.time()
        wkb = ExactWKB(potential_type="Weber", lambda_param=1.0, hbar=hbar)
        s = wkb.connection_formula()
        voros_terms = wkb.compute_voros_period("instanton")
        end_time = time.time()
        times.append(end_time - start_time)
        print(f"  ℏ = {hbar}: {end_time - start_time:.4f} seconds")
    
    return hbar_values, times

def benchmark_numerical_resurgence():
    """Benchmark numerical resurgence computations."""
    print("\nBenchmarking Numerical Resurgence Computations...")
    
    max_orders = [10, 20, 30, 40, 50]
    times = []
    
    nr = NumericalResurgence()
    
    for max_order in max_orders:
        start_time = time.time()
        coeffs = nr.perturbative_coefficients(1.0, max_order)
        verification = nr.factorial_growth_verification(coeffs, np.pi)
        end_time = time.time()
        times.append(end_time - start_time)
        print(f"  Order = {max_order}: {end_time - start_time:.4f} seconds")
    
    return max_orders, times

def benchmark_stokes_automorphism():
    """Benchmark Stokes automorphism computations."""
    print("\nBenchmarking Stokes Automorphism Computations...")
    
    num_evaluations = [100, 500, 1000, 2000, 5000]
    times = []
    
    sa = StokesAutomorphism()
    
    for n in num_evaluations:
        start_time = time.time()
        for i in range(n):
            X_gamma = sa.compute_voros_symbol(np.pi, 0.1, 0.0)
            sigma = sa.compute_stokes_constant(0.1, 1.0)
        end_time = time.time()
        times.append((end_time - start_time) / n)  # Average time per evaluation
        print(f"  {n} evaluations: {(end_time - start_time):.4f} seconds total, {((end_time - start_time) / n):.6f} seconds per evaluation")
    
    return num_evaluations, times

def main():
    """Run all benchmarks and create performance plots."""
    print("SpectralNetworkStokes Package Benchmark")
    print("=" * 40)
    
    # Run benchmarks
    lambda_vals, sn_times = benchmark_spectral_network()
    hbar_vals, wkb_times = benchmark_exact_wkb()
    orders, nr_times = benchmark_numerical_resurgence()
    evals, sa_times = benchmark_stokes_automorphism()
    
    # Create performance plots
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 10))
    
    # Spectral Network benchmark
    ax1.plot(lambda_vals, sn_times, 'bo-')
    ax1.set_xlabel('λ parameter')
    ax1.set_ylabel('Time (seconds)')
    ax1.set_title('Spectral Network Generation Time')
    ax1.grid(True, alpha=0.3)
    
    # Exact WKB benchmark
    ax2.plot(hbar_vals, wkb_times, 'ro-')
    ax2.set_xlabel('ℏ parameter')
    ax2.set_ylabel('Time (seconds)')
    ax2.set_title('Exact WKB Computation Time')
    ax2.grid(True, alpha=0.3)
    
    # Numerical Resurgence benchmark
    ax3.plot(orders, nr_times, 'go-')
    ax3.set_xlabel('Perturbative Order')
    ax3.set_ylabel('Time (seconds)')
    ax3.set_title('Numerical Resurgence Computation Time')
    ax3.grid(True, alpha=0.3)
    
    # Stokes Automorphism benchmark
    ax4.plot(evals, sa_times, 'mo-')
    ax4.set_xlabel('Number of Evaluations')
    ax4.set_ylabel('Average Time per Evaluation (seconds)')
    ax4.set_title('Stokes Automorphism Evaluation Time')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # Summary
    print("\nBenchmark Summary:")
    print("-" * 20)
    print(f"Fastest Spectral Network generation: {min(sn_times):.4f} seconds")
    print(f"Fastest Exact WKB computation: {min(wkb_times):.4f} seconds")
    print(f"Fastest Numerical Resurgence computation: {min(nr_times):.4f} seconds")
    print(f"Fastest Stokes Automorphism evaluation: {min(sa_times):.6f} seconds per call")

if __name__ == "__main__":
    main()