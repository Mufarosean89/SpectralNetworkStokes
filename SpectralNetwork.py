"""
SpectralNetwork: Core algorithms for generating spectral networks for polynomial potentials
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint, complex_ode
from scipy.special import gamma
import warnings

class SpectralNetwork:
    """
    Class for generating spectral networks and computing Stokes data for polynomial potentials.
    
    The spectral network consists of Stokes curves (S-walls) emanating from turning points
    of the potential. These walls are computed by solving the differential equation:
    dz/dt = i * exp(-i*theta) * p(z)
    where p(z) = sqrt(Q(z)) is the Seiberg-Witten differential.
    """
    
    def __init__(self, potential_type="Weber", lambda_param=1.0, hbar=0.1):
        """
        Initialize the SpectralNetwork object.
        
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
        
        For Weber equation: Q(z) = z^2 - lambda
        Turning points at z = ±sqrt(lambda)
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
            
    def s_wall_equation(self, z, t, theta):
        """
        Differential equation for S-walls:
        dz/dt = i * exp(-i*theta) * p(z)
        """
        p_z = self.momentum_function(z)
        return 1j * np.exp(-1j * theta) * p_z
        
    def compute_s_wall(self, start_point, theta, t_max=10, num_points=1000):
        """
        Compute an S-wall starting from a turning point.
        
        Parameters:
        -----------
        start_point : complex
            Starting point (turning point)
        theta : float
            Phase parameter
        t_max : float
            Maximum integration time
        num_points : int
            Number of points in the solution
            
        Returns:
        --------
        t : array
            Time points
        z : array
            Complex positions along the S-wall
        """
        # Small perturbation away from the turning point to avoid singularity
        epsilon = 1e-6
        if np.real(start_point) > 0:
            z0 = start_point + epsilon
        else:
            z0 = start_point - epsilon
            
        t = np.linspace(0, t_max, num_points)
        
        # Solve the differential equation
        try:
            # Using complex_ode for complex valued problems
            solver = complex_ode(self.s_wall_equation)
            solver.set_initial_value(z0, 0).set_f_params(theta)
            
            z_solution = [z0]
            for i in range(1, len(t)):
                z_new = solver.integrate(t[i])
                z_solution.append(z_new)
                # Stop if we're getting too close to another turning point
                for tp in self.turning_points:
                    if abs(z_new - tp) < 1e-3 and abs(z_new - start_point) > 0.1:
                        # Truncate solution at this point
                        z_solution = z_solution[:i+1]
                        t = t[:i+1]
                        break
                else:
                    continue
                break
                
            return t, np.array(z_solution)
        except Exception as e:
            warnings.warn(f"Failed to compute S-wall: {e}")
            return t, np.full_like(t, z0)
            
    def generate_spectral_network(self, theta_values=None, num_directions=3):
        """
        Generate the full spectral network by computing S-walls from all turning points.
        
        Parameters:
        -----------
        theta_values : array-like, optional
            Specific theta values to compute S-walls for
        num_directions : int
            Number of directions (separated by 2π/num_directions) from each turning point
            
        Returns:
        --------
        walls : dict
            Dictionary containing S-walls for each turning point and theta value
        """
        if theta_values is None:
            # Default: three directions separated by 120 degrees (2π/3)
            theta_values = np.linspace(0, 2*np.pi, num_directions, endpoint=False)
            
        walls = {}
        for i, tp in enumerate(self.turning_points):
            walls[f"turning_point_{i}"] = {}
            for j, theta in enumerate(theta_values):
                t, z = self.compute_s_wall(tp, theta)
                walls[f"turning_point_{i}"][f"theta_{j}"] = {"t": t, "z": z}
                
        return walls
        
    def plot_spectral_network(self, walls=None, figsize=(10, 8)):
        """
        Plot the spectral network.
        
        Parameters:
        -----------
        walls : dict, optional
            Precomputed spectral network. If None, generate a new one.
        figsize : tuple
            Figure size for the plot
        """
        if walls is None:
            walls = self.generate_spectral_network()
            
        plt.figure(figsize=figsize)
        
        # Plot S-walls
        for tp_key, tp_walls in walls.items():
            for theta_key, wall_data in tp_walls.items():
                z = wall_data["z"]
                plt.plot(z.real, z.imag, '-', linewidth=1, alpha=0.7)
                
        # Plot turning points
        tp_points = np.array(self.turning_points)
        plt.plot(tp_points.real, tp_points.imag, 'ro', markersize=8, label='Turning Points')
        
        plt.xlabel('Re(z)')
        plt.ylabel('Im(z)')
        plt.title(f'Spectral Network for {self.potential_type} Potential (λ = {self.lambda_param})')
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.axis('equal')
        plt.tight_layout()
        
    def compute_stokes_multiplier(self):
        """
        Compute the exact Stokes multiplier for the Weber equation.
        
        For the Weber equation, the exact Stokes multiplier is:
        s = sqrt(2π) / Γ(1/2 - λ/(2ℏ)) * exp(-πiλ/(4ℏ) - πi/4)
        
        Returns:
        --------
        s : complex
            The Stokes multiplier
        """
        if self.potential_type != "Weber":
            raise NotImplementedError("Stokes multiplier computation only implemented for Weber potential")
            
        nu = self.lambda_param / (2 * self.hbar) - 1/2
        prefactor = np.sqrt(2 * np.pi)
        gamma_part = gamma(1/2 - self.lambda_param / (2 * self.hbar))
        phase = np.exp(-1j * np.pi * self.lambda_param / (4 * self.hbar) - 1j * np.pi / 4)
        
        return prefactor / gamma_part * phase
        
    def compute_instanton_action(self):
        """
        Compute the instanton action for the potential.
        
        For Weber equation: S_inst = πλ
        """
        if self.potential_type == "Weber":
            return np.pi * self.lambda_param
        else:
            # Numerical integration for other potentials
            # This is a simplified approximation
            tp = self.turning_points
            if len(tp) >= 2:
                # Integrate |p(z)| between first two turning points
                z_vals = np.linspace(tp[0], tp[1], 1000)
                p_vals = [abs(self.momentum_function(z)) for z in z_vals]
                action = np.trapz(p_vals, z_vals)
                return 2 * action  # Factor of 2 for the full instanton
            else:
                return 0.0

# Example usage
if __name__ == "__main__":
    # Create spectral network for Weber equation
    sn = SpectralNetwork(potential_type="Weber", lambda_param=1.0, hbar=0.1)
    
    # Compute and print Stokes multiplier
    s = sn.compute_stokes_multiplier()
    print(f"Stokes multiplier: {s}")
    
    # Compute instanton action
    S_inst = sn.compute_instanton_action()
    print(f"Instanton action: {S_inst}")
    
    # Generate and plot spectral network
    walls = sn.generate_spectral_network()
    sn.plot_spectral_network(walls)
    plt.show()