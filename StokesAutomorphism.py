"""
StokesAutomorphism: Implementation of the Kontsevich-Soibelman wall-crossing formula
"""

import numpy as np
from scipy.special import gamma
import sympy as sp

class StokesAutomorphism:
    """
    Class for implementing the Kontsevich-Soibelman wall-crossing formula and 
    computing Stokes automorphisms.
    
    The KS wall-crossing formula governs how Voros symbols change across walls
    of marginal stability in the BPS spectrum.
    """
    
    def __init__(self):
        """
        Initialize the StokesAutomorphism object.
        """
        pass
        
    def ks_automorphism(self, X_beta, X_gamma, Omega_gamma, pairing):
        """
        Apply the Kontsevich-Soibelman automorphism:
        X_beta -> X_beta * (1 + X_gamma)^(<beta,gamma> * Omega_gamma)
        
        Parameters:
        -----------
        X_beta : complex
            Voros symbol for cycle beta
        X_gamma : complex
            Voros symbol for cycle gamma (BPS state)
        Omega_gamma : int
            BPS index for cycle gamma
        pairing : int
            Intersection pairing <beta, gamma>
            
        Returns:
        --------
        X_beta_new : complex
            Transformed Voros symbol for cycle beta
        """
        exponent = pairing * Omega_gamma
        return X_beta * (1 + X_gamma)**exponent
        
    def stokes_automorphism(self, s, X_gamma, Omega_gamma, pairing):
        """
        Compute the Stokes automorphism for the Stokes multiplier.
        
        Parameters:
        -----------
        s : complex
            Original Stokes multiplier
        X_gamma : complex
            Voros symbol for the instanton cycle
        Omega_gamma : int
            BPS index (typically 1 for simple cases)
        pairing : int
            Intersection pairing (typically 1 for dual cycles)
            
        Returns:
        --------
        s_new : complex
            Transformed Stokes multiplier
        """
        # For <beta, gamma> = 1 and Omega_gamma = 1:
        # s -> s * (1 + X_gamma)
        if pairing == 1 and Omega_gamma == 1:
            return s * (1 + X_gamma)
        else:
            return self.ks_automorphism(s, X_gamma, Omega_gamma, pairing)
            
    def compute_voros_symbol(self, S_inst, hbar, phase=0.0):
        """
        Compute the multiplicative Voros symbol X_gamma = exp(-V_gamma).
        
        For the leading order:
        V_gamma = S_inst/hbar + i*phase
        X_gamma = exp(-S_inst/hbar - i*phase)
        
        Parameters:
        -----------
        S_inst : float
            Instanton action
        hbar : float
            Planck constant
        phase : float
            Additional phase factor
            
        Returns:
        --------
        X_gamma : complex
            Multiplicative Voros symbol
        """
        V_gamma = S_inst / hbar + 1j * phase
        return np.exp(-V_gamma)
        
    def wall_crossing_formula(self, X_symbols, BPS_spectrum):
        """
        Apply the general wall-crossing formula for multiple BPS states.
        
        Parameters:
        -----------
        X_symbols : dict
            Dictionary of Voros symbols {cycle_name: X_value}
        BPS_spectrum : list
            List of BPS states, each being a dict with keys:
            {'cycle', 'index', 'X_symbol'}
            
        Returns:
        --------
        X_transformed : dict
            Transformed Voros symbols
        """
        X_transformed = X_symbols.copy()
        
        # Apply transformations in order (simplified ordering)
        for bps_state in BPS_spectrum:
            gamma = bps_state['cycle']
            Omega_gamma = bps_state['index']
            X_gamma = bps_state['X_symbol']
            
            # For each other cycle, apply the KS transformation
            for cycle_name, X_beta in X_transformed.items():
                if cycle_name != gamma:
                    # Simplified pairing assumption
                    pairing = 1 if cycle_name.startswith('beta') and gamma.startswith('gamma') else 0
                    if pairing != 0:
                        X_transformed[cycle_name] = self.ks_automorphism(
                            X_beta, X_gamma, Omega_gamma, pairing)
                            
        return X_transformed
        
    def compute_stokes_constant(self, hbar, lambda_param):
        """
        Compute the Stokes constant sigma for the one-instanton sector.
        
        sigma = i/(2π) * ℏ^(-1/2)
        
        Parameters:
        -----------
        hbar : float
            Planck constant
        lambda_param : float
            Parameter lambda in the potential
            
        Returns:
        --------
        sigma : complex
            Stokes constant
        """
        return 1j / (2 * np.pi) * hbar**(-0.5)
        
    def resurgence_structure(self, hbar, lambda_param, S_inst):
        """
        Compute the resurgence structure of the transseries.
        
        F(ℏ) = Φ^(0)(ℏ) + σ * exp(-S_inst/ℏ) * ℏ^b * Φ^(1)(ℏ) + ...
        
        Parameters:
        -----------
        hbar : float
            Planck constant
        lambda_param : float
            Parameter lambda
        S_inst : float
            Instanton action
            
        Returns:
        --------
        transseries_data : dict
            Dictionary containing transseries components
        """
        sigma = self.compute_stokes_constant(hbar, lambda_param)
        b = -0.5  # Power of ℏ for the Weber equation
        
        instanton_factor = np.exp(-S_inst / hbar)
        hbar_power = hbar**b
        
        return {
            'sigma': sigma,
            'b': b,
            'instanton_factor': instanton_factor,
            'hbar_power': hbar_power,
            'S_inst': S_inst
        }

# Example usage
if __name__ == "__main__":
    # Create Stokes automorphism object
    sa = StokesAutomorphism()
    
    # Example parameters
    hbar = 0.1
    lambda_param = 1.0
    S_inst = np.pi * lambda_param  # For Weber equation
    
    # Compute Voros symbol
    X_gamma = sa.compute_voros_symbol(S_inst, hbar, phase=-np.pi/2)
    print(f"Voros symbol X_γ: {X_gamma}")
    
    # Compute Stokes constant
    sigma = sa.compute_stokes_constant(hbar, lambda_param)
    print(f"Stokes constant σ: {sigma}")
    
    # Apply Stokes automorphism
    s_original = 1.0 + 0j  # Placeholder original Stokes multiplier
    s_transformed = sa.stokes_automorphism(s_original, X_gamma, 1, 1)
    print(f"Transformed Stokes multiplier: {s_transformed}")
    
    # Compute resurgence structure
    res_data = sa.resurgence_structure(hbar, lambda_param, S_inst)
    print(f"Resurgence structure: {res_data}")