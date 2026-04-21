"""
TVB Simulation Agent with real-time streaming support
Handles brain network simulations using The Virtual Brain framework
"""

import asyncio
import numpy as np
from typing import AsyncGenerator, Dict, List, Optional, Any, Tuple
import logging
import uuid
from datetime import datetime, timedelta
from sqlalchemy.orm import Session
import json

# Import base agent
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from agents.base_agent import BaseAgent

# Scientific computing
from scipy.fft import fft, fftfreq
from scipy.signal import hilbert, butter, filtfilt
from scipy.stats import pearsonr

logger = logging.getLogger(__name__)


class TVBSimulationAgent(BaseAgent):
    """
    TVB Simulation Agent with real-time streaming support
    Handles brain network simulations and streams results in real-time
    """

    def __init__(self):
        super().__init__()
        self.agent_name = "TVBSimulationAgent"
        self.agent_description = "Performs brain network simulations using The Virtual Brain"
        self.required_tools = ["tvb_simulator", "connectivity_extractor", "stream_processor"]

        # Simulation parameters
        self.default_dt = 0.1  # Integration step in ms
        self.default_sampling_period = 1.0  # Sampling period in ms
        self.stream_fps = 20  # Target streaming frame rate

    async def process(self, task_input: Dict[str, Any], context: Optional[Dict] = None) -> Dict[str, Any]:
        """
        Main processing method for TVB simulations
        """
        action = task_input.get("action", "simulate")

        if action == "simulate":
            return await self.run_simulation(task_input, context)
        elif action == "extract_connectivity":
            return await self.extract_connectivity(task_input, context)
        elif action == "compare_with_real":
            return await self.compare_with_real_data(task_input, context)
        elif action == "parameter_sweep":
            return await self.run_parameter_sweep(task_input, context)
        else:
            return {"error": f"Unknown action: {action}"}

    async def stream_simulation(
        self,
        simulation_id: str,
        config: Dict[str, Any]
    ) -> AsyncGenerator[Dict, None]:
        """
        Stream simulation frames in real-time
        Yields frames at ~20-30 FPS for smooth visualization
        """
        try:
            logger.info(f"Starting streaming simulation: {simulation_id}")

            # Extract simulation parameters
            model_type = config.get("model", "jansen-rit")
            duration = config.get("duration", 10000)  # ms
            dt = config.get("dt", self.default_dt)
            sampling_period = config.get("sampling_period", self.default_sampling_period)

            # Initialize simulation
            simulator_data = self._initialize_simulator(model_type, config)
            num_regions = simulator_data["num_regions"]

            # Calculate number of time steps
            num_steps = int(duration / dt)
            sample_steps = int(sampling_period / dt)

            # Frame timing control
            frame_interval = 1.0 / self.stream_fps  # seconds per frame
            last_yield_time = asyncio.get_event_loop().time()
            frame_count = 0

            # Simulate and stream
            current_state = simulator_data["initial_state"]
            time_buffer = []
            data_buffer = []

            for step in range(num_steps):
                current_time = step * dt

                # Simulate one step
                current_state = self._simulate_step(
                    current_state,
                    simulator_data,
                    step,
                    dt
                )

                # Sample at specified rate
                if step % sample_steps == 0:
                    time_buffer.append(current_time)
                    data_buffer.append(current_state.copy())

                    # Process and yield frame every N samples
                    if len(time_buffer) >= 10:  # Process every 10 samples
                        # Calculate metrics for this batch
                        batch_data = np.array(data_buffer)

                        # Get the latest frame
                        latest_frame_data = batch_data[-1]

                        # Calculate per-region activation
                        region_activations = self._calculate_activations(
                            latest_frame_data,
                            num_regions
                        )

                        # Calculate global metrics
                        metrics = self._calculate_global_metrics(
                            batch_data,
                            sampling_period
                        )

                        # Create frame
                        frame = {
                            "time": float(current_time),
                            "activations": region_activations,
                            "metrics": metrics,
                            "frameNumber": frame_count
                        }

                        yield frame
                        frame_count += 1

                        # Control frame rate
                        current_loop_time = asyncio.get_event_loop().time()
                        elapsed = current_loop_time - last_yield_time
                        if elapsed < frame_interval:
                            await asyncio.sleep(frame_interval - elapsed)
                        last_yield_time = asyncio.get_event_loop().time()

                        # Clear buffers but keep last few samples for continuity
                        time_buffer = time_buffer[-5:]
                        data_buffer = data_buffer[-5:]

            # Yield final frame if there's remaining data
            if len(data_buffer) > 0:
                batch_data = np.array(data_buffer)
                latest_frame_data = batch_data[-1]

                region_activations = self._calculate_activations(
                    latest_frame_data,
                    num_regions
                )

                metrics = self._calculate_global_metrics(
                    batch_data,
                    sampling_period
                )

                yield {
                    "time": float(duration),
                    "activations": region_activations,
                    "metrics": metrics,
                    "frameNumber": frame_count,
                    "isFinal": True
                }

            logger.info(f"Completed simulation {simulation_id}: {frame_count} frames streamed")

        except Exception as e:
            logger.error(f"Error streaming simulation {simulation_id}: {str(e)}")
            yield {
                "error": str(e),
                "time": 0,
                "activations": {},
                "metrics": {}
            }

    def _initialize_simulator(self, model_type: str, config: Dict) -> Dict:
        """
        Initialize the TVB simulator with given model and parameters
        """
        # Get number of regions from connectivity or use default
        num_regions = config.get("num_regions", 8)

        # Initialize model parameters based on type
        if model_type == "jansen-rit":
            params = self._get_jansen_rit_params()
        elif model_type == "wilson-cowan":
            params = self._get_wilson_cowan_params()
        elif model_type == "generic-2d":
            params = self._get_generic_2d_params()
        else:
            params = self._get_default_params()

        # Override with custom parameters
        params.update(config.get("parameters", {}))

        # Initialize state variables
        initial_state = self._initialize_state(model_type, num_regions)

        # Create connectivity matrix (placeholder - should load from database)
        connectivity = self._create_connectivity_matrix(num_regions)

        # Global coupling strength
        coupling_strength = config.get("coupling_strength", 0.05)

        return {
            "model_type": model_type,
            "parameters": params,
            "num_regions": num_regions,
            "connectivity": connectivity,
            "coupling_strength": coupling_strength,
            "initial_state": initial_state,
            "noise_amplitude": config.get("noise_amplitude", 0.001)
        }

    def _simulate_step(
        self,
        current_state: np.ndarray,
        simulator_data: Dict,
        step: int,
        dt: float
    ) -> np.ndarray:
        """
        Simulate one time step of the neural mass model
        """
        model_type = simulator_data["model_type"]
        params = simulator_data["parameters"]
        connectivity = simulator_data["connectivity"]
        coupling_strength = simulator_data["coupling_strength"]
        noise_amplitude = simulator_data["noise_amplitude"]

        # Add coupling term
        coupling = coupling_strength * np.dot(connectivity, current_state)

        # Add noise
        noise = noise_amplitude * np.random.randn(*current_state.shape)

        # Model-specific dynamics
        if model_type == "jansen-rit":
            derivative = self._jansen_rit_dynamics(current_state, params, coupling)
        elif model_type == "wilson-cowan":
            derivative = self._wilson_cowan_dynamics(current_state, params, coupling)
        else:
            # Generic oscillator dynamics
            derivative = self._generic_dynamics(current_state, params, coupling)

        # Euler integration
        new_state = current_state + dt * (derivative + noise)

        return new_state

    def _jansen_rit_dynamics(self, state: np.ndarray, params: Dict, coupling: np.ndarray) -> np.ndarray:
        """
        Jansen-Rit model dynamics
        """
        # Simplified Jansen-Rit dynamics
        A = params["A"]  # Excitatory amplitude
        B = params["B"]  # Inhibitory amplitude
        a = params["a"]  # Excitatory rate constant
        b = params["b"]  # Inhibitory rate constant

        # Sigmoid function
        def sigmoid(v, v0=params["v0"], r=params["r"], nu_max=params["nu_max"]):
            return nu_max / (1.0 + np.exp(r * (v0 - v)))

        # Calculate derivatives (simplified)
        derivative = np.zeros_like(state)
        num_regions = len(state)

        for i in range(num_regions):
            # Excitatory feedback
            exc_feedback = A * a * sigmoid(state[i])
            # Inhibitory feedback
            inh_feedback = B * b * sigmoid(state[i])
            # Total derivative
            derivative[i] = exc_feedback - inh_feedback + coupling[i]

        return derivative

    def _wilson_cowan_dynamics(self, state: np.ndarray, params: Dict, coupling: np.ndarray) -> np.ndarray:
        """
        Wilson-Cowan model dynamics
        """
        tau_e = params["tau_e"]
        tau_i = params["tau_i"]

        # Simplified dynamics
        derivative = (-state + coupling) / tau_e

        return derivative

    def _generic_dynamics(self, state: np.ndarray, params: Dict, coupling: np.ndarray) -> np.ndarray:
        """
        Generic oscillator dynamics
        """
        # Simple oscillator with coupling
        omega = params.get("omega", 2 * np.pi * 10 / 1000)  # 10 Hz in rad/ms
        damping = params.get("damping", 0.1)

        derivative = -damping * state - omega**2 * state + coupling

        return derivative

    def _initialize_state(self, model_type: str, num_regions: int) -> np.ndarray:
        """
        Initialize state variables for the model
        """
        # Random initial conditions near equilibrium
        if model_type == "jansen-rit":
            # Multiple state variables per region
            return 0.1 * np.random.randn(num_regions)
        else:
            return 0.1 * np.random.randn(num_regions)

    def _create_connectivity_matrix(self, num_regions: int) -> np.ndarray:
        """
        Create a placeholder connectivity matrix
        TODO: Load actual connectivity from database
        """
        # Create a simple connectivity matrix with exponential distance decay
        connectivity = np.zeros((num_regions, num_regions))

        for i in range(num_regions):
            for j in range(num_regions):
                if i != j:
                    distance = abs(i - j)
                    connectivity[i, j] = np.exp(-distance / 2.0) * (0.5 + 0.5 * np.random.rand())

        # Normalize
        connectivity = connectivity / np.max(connectivity)

        return connectivity

    def _calculate_activations(self, data: np.ndarray, num_regions: int) -> Dict[str, float]:
        """
        Convert raw simulation data to normalized activations per region
        """
        activations = {}

        # Ensure data is 1D or extract relevant dimension
        if data.ndim > 1:
            data = data.mean(axis=0)

        # Normalize to 0-1 range
        data_min = np.min(data)
        data_max = np.max(data)
        data_range = data_max - data_min + 1e-10

        for i in range(min(num_regions, len(data))):
            normalized = float((data[i] - data_min) / data_range)
            activations[f"region_{i}"] = normalized

        return activations

    def _calculate_global_metrics(self, data: np.ndarray, sampling_period: float) -> Dict[str, float]:
        """
        Calculate global brain metrics from simulation data
        """
        try:
            # Flatten if needed
            if data.ndim > 2:
                data = data.reshape(data.shape[0], -1)
            elif data.ndim == 1:
                data = data.reshape(-1, 1)

            # Calculate mean activity
            mean_activity = float(np.mean(np.abs(data)))

            # Calculate synchrony (simplified Kuramoto order parameter)
            if data.shape[0] > 1:
                # Use correlation as a proxy for synchrony
                if data.shape[1] > 1:
                    corr_matrix = np.corrcoef(data.T)
                    # Remove diagonal and calculate mean correlation
                    mask = ~np.eye(corr_matrix.shape[0], dtype=bool)
                    synchrony = float(np.mean(np.abs(corr_matrix[mask])))
                else:
                    synchrony = 1.0
            else:
                synchrony = 0.0

            # Calculate dominant frequency
            if data.shape[0] > 10:
                # Use mean signal for frequency analysis
                mean_signal = np.mean(data, axis=1)
                sampling_rate = 1000.0 / sampling_period  # Hz
                fft_vals = np.abs(fft(mean_signal))
                freqs = fftfreq(len(mean_signal), d=1/sampling_rate)
                positive_freqs = freqs[:len(freqs)//2]
                positive_fft = fft_vals[:len(fft_vals)//2]

                if len(positive_fft) > 0:
                    peak_idx = np.argmax(positive_fft[1:]) + 1  # Skip DC component
                    dominant_freq = float(positive_freqs[peak_idx])
                else:
                    dominant_freq = 0.0
            else:
                dominant_freq = 0.0

            # Calculate complexity (simplified)
            complexity = float(np.std(data))

            return {
                "meanActivity": mean_activity,
                "synchrony": synchrony,
                "dominantFrequency": dominant_freq,
                "complexity": complexity
            }

        except Exception as e:
            logger.error(f"Error calculating global metrics: {str(e)}")
            return {
                "meanActivity": 0.0,
                "synchrony": 0.0,
                "dominantFrequency": 0.0,
                "complexity": 0.0
            }

    def _get_jansen_rit_params(self) -> Dict:
        """
        Get default Jansen-Rit model parameters
        """
        return {
            "A": 3.25,      # mV, Excitatory PSP amplitude
            "B": 22.0,      # mV, Inhibitory PSP amplitude
            "a": 100.0,     # 1/s, Excitatory rate constant
            "b": 50.0,      # 1/s, Inhibitory rate constant
            "v0": 6.0,      # mV, Firing threshold
            "nu_max": 0.0025,  # 1/s, Maximum firing rate
            "r": 0.56,      # 1/mV, Sigmoid slope
            "C": 135.0,     # Connectivity constant
        }

    def _get_wilson_cowan_params(self) -> Dict:
        """
        Get default Wilson-Cowan model parameters
        """
        return {
            "c_ee": 12.0,   # E-E coupling
            "c_ei": 4.0,    # E-I coupling
            "c_ie": 13.0,   # I-E coupling
            "c_ii": 11.0,   # I-I coupling
            "tau_e": 10.0,  # ms, E time constant
            "tau_i": 10.0,  # ms, I time constant
            "a_e": 1.2,     # E gain
            "a_i": 1.0,     # I gain
            "b_e": 2.8,     # E threshold
            "b_i": 4.0,     # I threshold
        }

    def _get_generic_2d_params(self) -> Dict:
        """
        Get default Generic 2D oscillator parameters
        """
        return {
            "omega": 0.1,    # Natural frequency
            "damping": 0.05,  # Damping coefficient
            "a": -2.0,       # Bifurcation parameter
            "b": -10.0,      # Scaling parameter
        }

    def _get_default_params(self) -> Dict:
        """
        Get default parameters for unknown models
        """
        return {
            "omega": 0.1,
            "damping": 0.1
        }

    async def run_simulation(self, task_input: Dict, context: Optional[Dict] = None) -> Dict:
        """
        Run a complete simulation (non-streaming)
        """
        simulation_id = task_input.get("simulation_id", str(uuid.uuid4()))
        config = task_input.get("config", {})

        logger.info(f"Running simulation {simulation_id}")

        results = []
        async for frame in self.stream_simulation(simulation_id, config):
            results.append(frame)

        return {
            "simulation_id": simulation_id,
            "status": "completed",
            "num_frames": len(results),
            "final_metrics": results[-1]["metrics"] if results else {},
            "message": f"Simulation completed with {len(results)} frames"
        }

    async def extract_connectivity(self, task_input: Dict, context: Optional[Dict] = None) -> Dict:
        """
        Extract connectivity matrix from MRI/DTI data
        TODO: Implement actual connectivity extraction
        """
        mri_scan_id = task_input.get("mri_scan_id")
        parcellation = task_input.get("parcellation", "desikan-killiany-68")

        logger.info(f"Extracting connectivity from MRI scan {mri_scan_id} using {parcellation}")

        # Placeholder implementation
        num_regions = 68 if "68" in parcellation else 90

        connectivity_matrix = self._create_connectivity_matrix(num_regions)

        return {
            "connectivity_id": str(uuid.uuid4()),
            "num_regions": num_regions,
            "parcellation": parcellation,
            "matrix_shape": connectivity_matrix.shape,
            "mean_connectivity": float(np.mean(connectivity_matrix)),
            "status": "success"
        }

    async def compare_with_real_data(self, task_input: Dict, context: Optional[Dict] = None) -> Dict:
        """
        Compare simulation results with real patient data
        TODO: Implement actual comparison
        """
        simulation_id = task_input.get("simulation_id")
        real_data_id = task_input.get("real_data_id")

        logger.info(f"Comparing simulation {simulation_id} with real data {real_data_id}")

        # Placeholder metrics
        return {
            "correlation": 0.75,
            "spectral_similarity": 0.82,
            "spike_pattern_match": 0.68,
            "rmse": 0.15,
            "status": "success"
        }

    async def run_parameter_sweep(self, task_input: Dict, context: Optional[Dict] = None) -> Dict:
        """
        Run parameter exploration study
        TODO: Implement actual parameter sweep
        """
        sweep_config = task_input.get("sweep_config", {})
        parameter_ranges = sweep_config.get("parameter_ranges", {})

        logger.info(f"Running parameter sweep with {len(parameter_ranges)} parameters")

        # Placeholder results
        return {
            "sweep_id": str(uuid.uuid4()),
            "best_parameters": {"A": 3.5, "B": 23.0},
            "best_metric": 0.89,
            "num_simulations": 20,
            "status": "completed"
        }