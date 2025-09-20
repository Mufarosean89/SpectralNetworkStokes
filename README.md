# SpectralNetworkStokes

A comprehensive software package for computing spectral networks and extracting Stokes data for polynomial potentials in quantum mechanics.

## Features

- **SpectralNetwork**: Core algorithms for generating spectral networks for polynomial potentials
- **StokesAutomorphism**: Implementation of the Kontsevich-Soibelman wall-crossing formula
- **ExactWKB**: Tools for exact WKB analysis and Voros symbol computation
- **NumericalResurgence**: Suite for numerical verification of resurgence predictions

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```python
from SpectralNetwork import SpectralNetwork
from StokesAutomorphism import StokesAutomorphism
from ExactWKB import ExactWKB
from NumericalResurgence import NumericalResurgence

# Example usage for Weber equation
# Create spectral network
sn = SpectralNetwork(potential_type="Weber", lambda_param=1.0)

# Compute Stokes data
stokes_data = sn.compute_stokes_multiplier()

# Apply wall-crossing formula
sa = StokesAutomorphism()
wall_crossing_result = sa.apply_wall_crossing(stokes_data)

# Exact WKB analysis
wkb = ExactWKB(potential_type="Weber", lambda_param=1.0)
voros_symbols = wkb.compute_voros_symbols()

# Numerical verification
nr = NumericalResurgence()
verification = nr.verify_resurgence(stokes_data)
```

## Documentation

See the [documentation](docs/) for detailed usage instructions and API reference.

## License

MIT License