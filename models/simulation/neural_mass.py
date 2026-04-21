import numpy as np
import torch
import torch.nn as nn
from scipy.integrate import solve_ivp
from ..model_registry import ModelRegistry


@ModelRegistry.register("neural_mass")
class NeuralMassModel(nn.Module):
    """
    Neural mass model for simulating brain region activity and connectivity.
    Implements the Jansen-Rit model for generating realistic EEG-like signals.

    This model simulates the mean activity of neural populations using 
    coupled differential equations. It can be used to study brain dynamics,
    oscillations, and epileptic seizure formation.
    """

    def __init__(self, num_regions=1, connectivity_matrix=None, params=None):
        super().__init__()

        # Default model parameters (from literature)
        self.params = {
            'A': 3.25,  # Amplitude of excitatory PSP [mV]
            'B': 22.0,  # Amplitude of inhibitory PSP [mV]
            'a': 100.0,  # Inverse time constant - excitatory [1/s]
            'b': 50.0,  # Inverse time constant - inhibitory [1/s]
            'C': 135.0,  # Connectivity constant
            'C1': 1.0,  # Strength of synaptic connection (pyramidal to excitatory)
            'C2': 0.8,  # Strength of synaptic connection (excitatory to pyramidal)
            'C3': 0.25,  # Strength of synaptic connection (pyramidal to inhibitory)
            'C4': 0.25,  # Strength of synaptic connection (inhibitory to pyramidal)
            'v0': 6.0,  # Sigmoid threshold parameter [mV]
            'r': 0.56,  # Sigmoid slope parameter [mV^-1]
            'noise_std': 5.0  # Standard deviation of input noise
        }

        # Override with user-provided params
        if params is not None:
            for key, value in params.items():
                if key in self.params:
                    self.params[key] = value

        # Number of regions to simulate
        self.num_regions = num_regions

        # Connectivity matrix (default: no connectivity between regions)
        if connectivity_matrix is None:
            self.connectivity = np.zeros((num_regions, num_regions))
        else:
            assert connectivity_matrix.shape == (num_regions, num_regions), "Connectivity matrix shape mismatch"
            self.connectivity = connectivity_matrix

        # Convert parameters to PyTorch tensors for efficient computation
        for key, value in self.params.items():
            self.register_buffer(f"_{key}", torch.tensor(value, dtype=torch.float32))

    def sigmoid(self, v):
        """Sigmoid function for neural activation."""
        return 2 * self.params['v0'] / (1 + torch.exp(self.params['r'] * (self.params['v0'] - v)))

    def jansen_rit_equations(self, t, y, p, region_idx=0):
        """
        Jansen-Rit neural mass model differential equations.

        Arguments:
            t: Time point
            y: State variables [y0, y1, y2, y3, y4, y5]
            p: External input to pyramidal cells
            region_idx: Index of the brain region being simulated

        Returns:
            dydt: Derivatives of state variables
        """
        # Unpack state variables (membrane potentials and derivatives)
        A, B, a, b = self.params['A'], self.params['B'], self.params['a'], self.params['b']
        C, C1, C2, C3, C4 = self.params['C'], self.params['C1'], self.params['C2'], self.params['C3'], self.params['C4']

        # Calculate input based on connectivity matrix if multiple regions
        external_input = p
        if self.num_regions > 1:
            for j in range(self.num_regions):
                if j != region_idx:  # Skip self-connection
                    # Use y0-y2 as the output from pyramidal cells of other regions
                    external_input += self.connectivity[j, region_idx] * (y[j * 6] - y[j * 6 + 2])

        # Current model input including external input and feedback from other populations
        v_pyr = y[0] - y[2] + external_input

        # Calculate the membrane potentials
        v_exc = C2 * self.sigmoid(C * y[0] - y[2])
        v_inh = C4 * self.sigmoid(C3 * y[4])
        v_pyr_out = C1 * self.sigmoid(v_pyr)

        # Differential equations for state variables
        dydt = np.zeros(6)
        dydt[0] = y[1]
        dydt[1] = A * a * v_exc - 2 * a * y[1] - a ** 2 * y[0]

        dydt[2] = y[3]
        dydt[3] = B * b * v_inh - 2 * b * y[3] - b ** 2 * y[2]

        dydt[4] = y[5]
        dydt[5] = A * a * v_pyr_out - 2 * a * y[5] - a ** 2 * y[4]

        return dydt

    def simulate(self, duration=10.0, dt=0.001, input_signal=None, initial_state=None):
        """
        Simulate the model dynamics for a specified duration.

        Arguments:
            duration: Simulation duration in seconds
            dt: Time step for output
            input_signal: External input to the model (None = use random noise)
            initial_state: Initial state of the system (None = zeros)

        Returns:
            t: Time points
            y: Model states over time
            eeg: Simulated EEG signal (pyramidal membrane potential)
        """
        t_span = (0, duration)
        t_eval = np.arange(0, duration, dt)
        num_steps = len(t_eval)

        # Create initial state (6 variables per region)
        if initial_state is None:
            initial_state = np.zeros(6 * self.num_regions)

        # Create input signal if not provided (white noise)
        if input_signal is None:
            input_signal = self.params['noise_std'] * np.random.randn(num_steps)

        # Simulate for each region
        results = []
        for region_idx in range(self.num_regions):
            # Solve ODE system
            def ode_wrapper(t, y):
                # Find the input value at the current time
                idx = min(int(t / dt), num_steps - 1)
                p = input_signal[idx]
                return self.jansen_rit_equations(t, y, p, region_idx)

            # Extract initial state for this region
            region_state = initial_state[region_idx * 6:(region_idx + 1) * 6]

            sol = solve_ivp(
                ode_wrapper,
                t_span,
                region_state,
                method='RK45',
                t_eval=t_eval
            )

            results.append(sol.y)

        # Post-process results
        t = sol.t
        y = np.hstack(results) if self.num_regions > 1 else results[0]

        # EEG is approximated by the difference between membrane potentials
        eeg = np.zeros((self.num_regions, num_steps))
        for i in range(self.num_regions):
            eeg[i] = y[i * 6] - y[i * 6 + 2]

        return t, y, eeg

    def forward(self, input_signal=None, duration=1.0, dt=0.001):
        """
        PyTorch forward method - runs simulation and returns EEG output.

        Arguments:
            input_signal: External input tensor [batch_size, num_steps]
            duration: Simulation duration in seconds
            dt: Time step

        Returns:
            eeg_output: Simulated EEG output tensor [batch_size, num_regions, num_steps]
        """
        # Handle batched inputs
        if input_signal is not None:
            batch_size = input_signal.shape[0]
            num_steps = input_signal.shape[1]
        else:
            batch_size = 1
            num_steps = int(duration / dt)

        # Output tensor
        eeg_output = torch.zeros(batch_size, self.num_regions, num_steps)

        # Run simulation for each batch
        for b in range(batch_size):
            input_np = None
            if input_signal is not None:
                input_np = input_signal[b].cpu().numpy()

            # Run simulation
            _, _, eeg = self.simulate(duration, dt, input_np)

            eeg_output[b] = torch.tensor(eeg, dtype=torch.float32)

        return eeg_output
