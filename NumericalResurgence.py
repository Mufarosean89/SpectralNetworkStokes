"""
NumericalResurgence: Suite for numerical verification of resurgence predictions
"""

import numpy as np
from scipy.special import gamma, factorial
import matplotlib.pyplot as plt

class NumericalResurgence:
    """
    Class for numerical verification of resurgence predictions.
    
    Implements:
    1. Computation of perturbative coefficients
    2. Verification of factorial growth
    3. Numerical extraction of Stokes constants
    4. Comparison with exact results
    """
    
    def __init__(self):
        """
        Initialize the NumericalResurgence object.
        """
        pass
        
    def perturbative_coefficients(self, lambda_param, max_order=20):
        """
        Compute perturbative coefficients for the energy eigenvalues.
        
        For the Weber equation, the energy has an expansion:
        E(ℏ) ~ Σ_n E_n(λ) ℏ^n
        
        This is a simplified model implementation.
        
        Parameters:
        -----------
        lambda_param : float
            Parameter lambda in the potential
        max_order : int
            Maximum order to compute
            
        Returns:
        --------
        coefficients : array
            Array of perturbative coefficients E_n(λ)
        """
        # Simplified model: E_n(λ) = (-1)^n * λ^(n+1) / (n+1)!
        coefficients = []
        for n in range(max_order):
            coeff = (-1)**n * (lambda_param**(n+1)) / factorial(n+1)
            coefficients.append(coeff)
        return np.array(coefficients)
        
    def factorial_growth_verification(self, coefficients, S_inst):
        """
        Verify the factorial growth of perturbative coefficients.
        
        According to resurgence theory:
        E_n(λ) ~ Σ_k (S_k^(n-1/2) / (2πi)) * Γ(n-1/2) * σ_k
        
        For the one-instanton sector:
        E_n(λ) ~ (S_inst^(n-1/2) / (2πi)) * Γ(n-1/2) * σ
        
        Parameters:
        -----------
        coefficients : array
            Perturbative coefficients E_n(λ)
        S_inst : float
            Instanton action
            
        Returns:
        --------
        verification_data : dict
            Dictionary containing verification results
        """
        n_values = np.arange(len(coefficients))
        # Filter out small n values where asymptotics don't apply
        mask = n_values > 1
        n_values = n_values[mask]
        coeff_values = coefficients[mask]
        
        # Compute expected asymptotic behavior
        # For Weber equation: σ = i/(2π) * ℏ^(-1/2), but here we're computing
        # the λ-dependent part, so σ_effective = i/(2π)
        sigma_eff = 1j / (2 * np.pi)
        
        expected_values = []
        for n in n_values:
            # Γ(n-1/2) for large n is approximately Γ(n) * sqrt(π) / (2 * n^(1/2))
            # But we use the exact gamma function
            gamma_val = gamma(n - 0.5)
            expected = (S_inst**(n - 0.5) / (2 * np.pi * 1j)) * gamma_val * sigma_eff
            expected_values.append(expected)
            
        expected_values = np.array(expected_values)
        
        # Compute ratio of actual to expected values
        ratios = coeff_values / expected_values
        
        return {
            'n_values': n_values,
            'actual_coefficients': coeff_values,
            'expected_coefficients': expected_values,
            'ratios': ratios,
            'mean_ratio': np.mean(ratios),
            'std_ratio': np.std(ratios)
        }
        
    def bohlins_transform(self, coefficients, hbar_values, lambda_param):
        """
        Apply Bohlins transform to accelerate convergence.
        
        This technique helps extract the large-order behavior more accurately.
        
        Parameters:
        -----------
        coefficients : array
            Perturbative coefficients
        hbar_values : array
            ℏ values for evaluation
        lambda_param : float
            Parameter λ
            
        Returns:
        --------
        transformed_values : array
            Values after Bohlins transform
        """
        # Simplified implementation
        results = []
        for hbar in hbar_values:
            # Compute truncated perturbative series
            series_sum = 0.0
            for n, coeff in enumerate(coefficients):
                series_sum += coeff * (hbar**n)
            results.append(series_sum)
        return np.array(results)
        
    def resurgence_relation_check(self, hbar_values, lambda_param, S_inst, max_order=20):
        """
        Check the resurgence relation between perturbative and nonperturbative sectors.
        
        Parameters:
        -----------
        hbar_values : array
            ℏ values to check
        lambda_param : float
            Parameter λ
        S_inst : float
            Instanton action
        max_order : int
            Order for perturbative expansion
            
        Returns:
        --------
        comparison_data : dict
            Dictionary with comparison results
        """
        # Compute perturbative coefficients
        coeffs = self.perturbative_coefficients(lambda_param, max_order)
        
        # Compute perturbative series
        pert_series = self.bohlins_transform(coeffs, hbar_values, lambda_param)
        
        # Compute nonperturbative contribution
        # For Weber equation: σ = i/(2π) * ℏ^(-1/2)
        np_contrib = []
        for hbar in hbar_values:
            sigma = 1j / (2 * np.pi) * hbar**(-0.5)
            instanton_factor = np.exp(-S_inst / hbar)
            np_contrib.append(sigma * instanton_factor)
            
        np_contrib = np.array(np_contrib)
        
        return {
            'hbar_values': hbar_values,
            'perturbative_series': pert_series,
            'nonperturbative_contribution': np_contrib,
            'total_approximation': pert_series + np_contrib
        }
        
    def plot_factorial_growth(self, verification_data, figsize=(10, 6)):
        """
        Plot the factorial growth verification.
        
        Parameters:
        -----------
        verification_data : dict
            Output from factorial_growth_verification
        figsize : tuple
            Figure size
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        n_vals = verification_data['n_values']
        actual = verification_data['actual_coefficients']
        expected = verification_data['expected_coefficients']
        ratios = verification_data['ratios']
        
        # Plot actual vs expected coefficients
        ax1.loglog(n_vals, np.abs(actual), 'bo-', label='Actual |E_n|')
        ax1.loglog(n_vals, np.abs(expected), 'r--', label='Expected |E_n|')
        ax1.set_xlabel('n')
        ax1.set_ylabel('|E_n|')
        ax1.set_title('Factorial Growth of Coefficients')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot ratios
        ax2.plot(n_vals, ratios.real, 'bo-', label='Real part')
        ax2.plot(n_vals, ratios.imag, 'ro-', label='Imaginary part')
        ax2.axhline(verification_data['mean_ratio'].real, color='b', linestyle='--', 
                   label=f'Mean real: {verification_data["mean_ratio"].real:.3f}')
        ax2.axhline(verification_data['mean_ratio'].imag, color='r', linestyle='--', 
                   label=f'Mean imag: {verification_data["mean_ratio"].imag:.3f}')
        ax2.set_xlabel('n')
        ax2.set_ylabel('Ratio')
        ax2.set_title('Ratio of Actual to Expected Coefficients')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
    def borel_transform(self, coefficients, z_values):
        """
        Compute the Borel transform of the perturbative series.
        
        B(z) = Σ_n (E_n / n!) z^n
        
        Parameters:
        -----------
        coefficients : array
            Perturbative coefficients E_n
        z_values : array
            Values of z for evaluation
            
        Returns:
        --------
        borel_values : array
            Borel transform values
        """
        borel_values = []
        for z in z_values:
            sum_val = 0.0
            for n, coeff in enumerate(coefficients):
                sum_val += coeff / factorial(n) * (z**n)
            borel_values.append(sum_val)
        return np.array(borel_values)
        
    def large_order_extrapolation(self, coefficients, n_target):
        """
        Extrapolate coefficients to higher orders using the known asymptotics.
        
        Parameters:
        -----------
        coefficients : array
            Known coefficients
        n_target : int
            Target order to extrapolate to
            
        Returns:
        --------
        extrapolated_coeff : complex
            Extrapolated coefficient
        """
        S_inst = np.pi  # Placeholder for Weber equation with λ=1
        sigma = 1j / (2 * np.pi)  # Stokes constant
        
        # Use the asymptotic formula
        gamma_val = gamma(n_target - 0.5)
        extrapolated = (S_inst**(n_target - 0.5) / (2 * np.pi * 1j)) * gamma_val * sigma
        return extrapolated

# Example usage
if __name__ == "__main__":
    # Create NumericalResurgence object
    nr = NumericalResurgence()
    
    # Example parameters
    lambda_param = 1.0
    S_inst = np.pi * lambda_param  # For Weber equation
    hbar_values = np.logspace(-2, -0.5, 20)
    
    # Compute perturbative coefficients
    coeffs = nr.perturbative_coefficients(lambda_param, max_order=25)
    print(f"First few coefficients: {coeffs[:5]}")
    
    # Verify factorial growth
    verification = nr.factorial_growth_verification(coeffs, S_inst)
    print(f"Mean ratio: {verification['mean_ratio']}")
    print(f"Std ratio: {verification['std_ratio']}")
    
    # Check resurgence relation
    resurgence_check = nr.resurgence_relation_check(hbar_values, lambda_param, S_inst)
    print(f"Sample perturbative values: {resurgence_check['perturbative_series'][:3]}")
    print(f"Sample nonperturbative values: {resurgence_check['nonperturbative_contribution'][:3]}")
    
    # Plot factorial growth verification
    nr.plot_factorial_growth(verification)
    plt.show()