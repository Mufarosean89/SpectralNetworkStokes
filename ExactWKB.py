"""
ExactWKB: Tools for exact WKB analysis and Voros symbol computation
"""

import numpy as np
from scipy.special import gamma, airy
from scipy.integrate import quad, complex_ode
import warnings

class ExactWKB:
    """
    Class for performing exact WKB analysis and computing Voros symbols.
    
    Implements the WKB expansion:
    S(z) = S_{-1}(z)/ℏ + S_0(z) + ℏ*S_1(z) + ...
    
    And computes Voros periods (quantum periods):
    V_γ(ℏ) = ℏ^{-1} ∮_γ S_{-1}(z) dz + ∮_γ S_0(z) dz + ℏ ∮_γ S_1(z) dz + ...
    """
    
    def __init__(self, potential_type="Weber", lambda_param=1.0, hbar=0.1):
        """
        Initialize the ExactWKB object.
        
        Parameters:
        -----------
        potential_type : str
            Type of potential ("Weber", "Cubic", etc.)
        lambda_param : float
            Parameter lambda in the potential
        hbar : float
            Planck constant (semiclassical parameter)
        """
        self.potential_type = potential_type
        self.lambda_param = lambda_param
        self.hbar = hbar
        self.turning_points = self._compute_turning_points()
        
    def _compute_turning_points(self):
        """
        Compute turning points of the potential where Q(z) = 0.
        """
        if self.potential_type == "Weber":
            a = np.sqrt(self.lambda_param)
            return [-a, a]
        elif self.potential_type == "Cubic":
            # For cubic potential z^3 + a*z + b, solve z^3 + a*z + b = 0
            # This is a simplified placeholder
            return [-1.0, 0.0, 1.0]
        else:
            raise ValueError(f"Unsupported potential type: {self.potential_type}")
            
    def momentum_function(self, z):
        """
        Compute the momentum function p(z) = sqrt(Q(z)).
        
        For Weber equation: p(z) = sqrt(z^2 - lambda)
        """
        if self.potential_type == "Weber":
            return np.sqrt(z**2 - self.lambda_param + 0j)  # Add 0j for complex support
        elif self.potential_type == "Cubic":
            # Placeholder for cubic potential
            return np.sqrt(z**3 + z - 1 + 0j)
        else:
            raise ValueError(f"Unsupported potential type: {self.potential_type}")
            
    def S_minus1(self, z):
        """
        Leading order WKB term: S_{-1}(z) = p(z) = sqrt(Q(z))
        """
        return self.momentum_function(z)
        
    def S_0(self, z):
        """
        First subleading WKB term: S_0(z) = -1/2 * d/dz [log p(z)]
        """
        p_z = self.momentum_function(z)
        # Numerical derivative
        dz = 1e-8
        p_z_plus = self.momentum_function(z + dz)
        p_z_minus = self.momentum_function(z - dz)
        dp_dz = (p_z_plus - p_z_minus) / (2 * dz)
        return -0.5 * dp_dz / p_z
        
    def compute_voros_period(self, cycle, max_order=1):
        """
        Compute the Voros period (quantum period) for a given cycle.
        
        V_γ(ℏ) = ℏ^{-1} ∮_γ S_{-1}(z) dz + ∮_γ S_0(z) dz + ℏ ∮_γ S_1(z) dz + ...
        
        Parameters:
        -----------
        cycle : str
            Cycle type ("instanton" for the cycle encircling turning points)
        max_order : int
            Maximum order in ℏ to compute
            
        Returns:
        --------
        voros_terms : list
            List of Voros period terms [V_{-1}, V_0, V_1, ...]
        """
        if cycle == "instanton":
            # For the Weber equation, the instanton cycle γ encircles the cut [-a, a]
            # We can deform this to small circles around the turning points
            tp = self.turning_points
            
            # Leading term: ℏ^{-1} ∮_γ S_{-1}(z) dz
            # For Weber equation, this is π*λ
            V_minus1 = np.pi * self.lambda_param
            
            # Subleading term: ∮_γ S_0(z) dz
            # For Weber equation, this is -π*i
            V_0 = -np.pi * 1j
            
            # Higher order terms vanish for quadratic potentials
            voros_terms = [V_minus1, V_0]
            
            # Add higher order terms as zeros
            for i in range(max_order - 1):
                voros_terms.append(0.0 + 0j)
                
            return voros_terms
        else:
            raise ValueError(f"Unsupported cycle type: {cycle}")
            
    def compute_voros_symbol(self, cycle, max_order=1):
        """
        Compute the multiplicative Voros symbol X_γ = exp(-V_γ(ℏ)).
        
        Parameters:
        -----------
        cycle : str
            Cycle type ("instanton" for the cycle encircling turning points)
        max_order : int
            Maximum order in ℏ to compute
            
        Returns:
        --------
        log_X_gamma : complex
            Logarithm of the Voros symbol (useful for asymptotics)
        X_gamma : complex
            Multiplicative Voros symbol
        """
        voros_terms = self.compute_voros_period(cycle, max_order)
        
        # Compute log(X_γ) = -V_γ(ℏ) = -ℏ^{-1} V_{-1} - V_0 - ℏ V_1 - ...
        log_X_gamma = 0j
        for i, term in enumerate(voros_terms):
            order = i - 1  # -1 for leading, 0 for subleading, 1 for next, etc.
            if order == -1:
                log_X_gamma -= term / self.hbar
            elif order == 0:
                log_X_gamma -= term
            else:
                log_X_gamma -= term * (self.hbar**order)
                
        X_gamma = np.exp(log_X_gamma)
        return log_X_gamma, X_gamma
        
    def wkb_wave_function(self, z, sector="positive"):
        """
        Compute the WKB wave function in a given sector.
        
        ψ(z) ~ (p(z))^(-1/2) * exp(±i/ℏ ∫^z p(z') dz')
        
        Parameters:
        -----------
        z : complex or array-like
            Point(s) where to evaluate the wave function
        sector : str
            "positive" or "negative" for the two asymptotic sectors
            
        Returns:
        --------
        psi : complex or array
            WKB wave function value(s)
        """
        z = np.asarray(z)
        p_z = self.momentum_function(z)
        prefactor = 1.0 / np.sqrt(p_z)
        
        # Compute the integral ∫^z p(z') dz'
        if self.potential_type == "Weber":
            # For Weber equation, we can compute analytically
            # ∫ p(z) dz = ∫ sqrt(z^2 - λ) dz
            # This is a standard integral
            if sector == "positive":
                phase = 1j  # For exponentially decaying solution
            else:
                phase = -1j  # For exponentially growing solution
                
            # Simplified approximation
            integral = 0.5 * z * p_z - 0.5 * self.lambda_param * np.log(z + p_z)
            exponent = phase * integral / self.hbar
        else:
            # Numerical integration for other potentials
            warnings.warn("Numerical integration not fully implemented for this potential")
            exponent = 1j * z  # Placeholder
            
        return prefactor * np.exp(exponent)
        
    def connection_formula(self):
        """
        Compute the connection formula for the wave functions across Stokes lines.
        
        For the Weber equation, this gives the Stokes multiplier s such that:
        ψ_+(z) = ψ_-(z) + s*ψ_+(z)
        
        Returns:
        --------
        s : complex
            Stokes multiplier
        """
        if self.potential_type == "Weber":
            # Use the exact formula from parabolic cylinder functions
            nu = self.lambda_param / (2 * self.hbar) - 0.5
            prefactor = np.sqrt(2 * np.pi)
            gamma_part = gamma(-nu)
            phase = np.exp(-1j * np.pi * (nu + 1) / 2)
            return prefactor / gamma_part * phase
        else:
            raise NotImplementedError("Connection formula only implemented for Weber potential")
            
    def bohr_sommerfeld_condition(self, cycle="instanton"):
        """
        Compute the Bohr-Sommerfeld quantization condition.
        
        For the instanton cycle: ∮_γ p(z) dz = 2πℏ(n + 1/2)
        
        Parameters:
        -----------
        cycle : str
            Cycle type
            
        Returns:
        --------
        bs_integral : float
            Bohr-Sommerfeld integral ∮_γ p(z) dz
        """
        if cycle == "instanton" and self.potential_type == "Weber":
            # For Weber equation: ∮_γ p(z) dz = π*λ
            return np.pi * self.lambda_param
        else:
            # Numerical computation for other cases
            warnings.warn("Numerical Bohr-Sommerfeld computation not fully implemented")
            return 0.0

# Example usage
if __name__ == "__main__":
    # Create ExactWKB object for Weber equation
    wkb = ExactWKB(potential_type="Weber", lambda_param=1.0, hbar=0.1)
    
    # Compute Voros period
    voros_terms = wkb.compute_voros_period("instanton", max_order=2)
    print(f"Voros period terms: {voros_terms}")
    
    # Compute Voros symbol
    log_X, X = wkb.compute_voros_symbol("instanton")
    print(f"Log Voros symbol: {log_X}")
    print(f"Voros symbol: {X}")
    
    # Compute connection formula
    s = wkb.connection_formula()
    print(f"Stokes multiplier from connection formula: {s}")
    
    # Check Bohr-Sommerfeld condition
    bs_integral = wkb.bohr_sommerfeld_condition()
    print(f"Bohr-Sommerfeld integral: {bs_integral}")