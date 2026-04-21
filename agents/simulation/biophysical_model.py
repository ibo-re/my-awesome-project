# simulation/biophysical_model.py

import numpy as np
from typing import Dict, Any, List, Tuple, Optional
from abc import ABC, abstractmethod

class BiophysicalModel(ABC):
    """Abstract base class for biophysical models"""
    
    def __init__(self, name: str):
        self.name = name
        self.parameters = {}
        
    @abstractmethod
    def set_parameters(self, parameters: Dict[str, Any]) -> None:
        """Set model parameters"""
        pass
    
    @abstractmethod
    def get_initial_state(self) -> np.ndarray:
        """Get initial state for simulation"""
        pass
    
    @abstractmethod
    def derivatives(self, t: float, y: np.ndarray) -> np.ndarray:
        """Calculate derivatives for ODE solver"""
        pass
    
    @classmethod
    def create(cls, model_type: str) -> 'BiophysicalModel':
        """Factory method to create appropriate model type"""
        if model_type.lower() == "jansen_rit":
            return JansenRitModel()
        elif model_type.lower() == "wilson_cowan":
            return WilsonCowanModel()
        else:
            raise ValueError(f"Unknown model type: {model_type}")


class NeuralMassModel(BiophysicalModel):
    """Base class for neural mass models"""
    pass


class JansenRitModel(NeuralMassModel):
    """
    Implementation of the Jansen-Rit neural mass model for 
    simulating cortical activity and EEG generation.
    """
    
    def __init__(self):
        super().__init__(name="Jansen-Rit")
        # Default parameters from literature
        self.parameters = {
            # Time constants
            "tau_e": 10.0,  # Excitatory time constant (ms)
            "tau_i": 20.0,  # Inhibitory time constant (ms)
            
            # Connectivity constants
            "C1": 135.0,    # Pyramidal to excitatory
            "C2": 108.0,    # Excitatory to pyramidal
            "C3": 33.75,    # Pyramidal to inhibitory
            "C4": 33.75,    # Inhibitory to pyramidal
            
            # Sigmoid function parameters
            "e0": 2.5,      # Maximum firing rate
            "v0": 6.0,      # Sigmoid threshold
            "r": 0.56,      # Sigmoid steepness
            
            # Input parameters
            "p": 120.0,     # Basal input
            "sigma": 0.0    # Input noise standard deviation
        }
    
    def set_parameters(self, parameters: Dict[str, Any]) -> None:
        """Update model parameters"""
        for key, value in parameters.items():
            if key in self.parameters:
                self.parameters[key] = value
            else:
                raise ValueError(f"Unknown parameter: {key}")
    
    def get_initial_state(self) -> np.ndarray:
        """Get initial state (membrane potentials and derivatives)"""
        # y = [y0, y1, y2, y3, y4, y5]
        # y0, y3: output of pyramidal cells
        # y1, y4: output of excitatory interneurons
        # y2, y5: output of inhibitory interneurons
        return np.zeros(6)
    
    def sigmoid(self, v: float) -> float:
        """Sigmoid function for neural activation"""
        e0 = self.parameters["e0"]
        v0 = self.parameters["v0"]
        r = self.parameters["r"]
        return e0 / (1 + np.exp(r * (v0 - v)))
    
    def derivatives(self, t: float, y: np.ndarray) -> np.ndarray:
        """
        Calculate derivatives for the 6 state variables
        
        Args:
            t: Time point
            y: State vector [y0, y1, y2, y3, y4, y5]
            
        Returns:
            Derivatives of the state vector
        """
        # Unpack parameters
        tau_e = self.parameters["tau_e"]
        tau_i = self.parameters["tau_i"]
        C1 = self.parameters["C1"]
        C2 = self.parameters["C2"]
        C3 = self.parameters["C3"]
        C4 = self.parameters["C4"]
        p = self.parameters["p"]
        sigma = self.parameters["sigma"]
        
        # Add noise to input if specified
        input_p = p
        if sigma > 0:
            input_p += np.random.normal(0, sigma)
        
        # Calculate derivatives
        dy = np.zeros(6)
        
        # y0, y1, y2 are potentials
        # y3, y4, y5 are derivatives of potentials
        
        # dy0/dt = y3
        dy[0] = y[3]
        
        # dy1/dt = y4
        dy[1] = y[4]
        
        # dy2/dt = y5
        dy[2] = y[5]
        
        # dy3/dt (second derivative of pyramidal output)
        dy[3] = (self.sigmoid(y[1] - y[2]) - 2*y[3] - y[0]) / (tau_e**2)
        
        # dy4/dt (second derivative of excitatory interneuron output)
        dy[4] = (C2*self.sigmoid(C1*y[0]) + input_p - 2*y[4] - y[1]) / (tau_e**2)
        
        # dy5/dt (second derivative of inhibitory interneuron output)
        dy[5] = (C4*self.sigmoid(C3*y[0]) - 2*y[5] - y[2]) / (tau_i**2)
        
        return dy


class WilsonCowanModel(NeuralMassModel):
    """
    Implementation of the Wilson-Cowan neural mass model for 
    excitatory-inhibitory population dynamics.
    """
    
    def __init__(self):
        super().__init__(name="Wilson-Cowan")
        # Default parameters
        self.parameters = {
            # Time constants
            "tau_e": 10.0,    # Excitatory time constant (ms)
            "tau_i": 10.0,    # Inhibitory time constant (ms)
            
            # Connectivity weights
            "wee": 12.0,      # Excitatory to excitatory
            "wei": 4.0,       # Excitatory to inhibitory
            "wie": 13.0,      # Inhibitory to excitatory
            "wii": 11.0,      # Inhibitory to inhibitory
            
            # Sigmoid parameters
            "theta_e": 2.8,   # Threshold for excitatory population
            "theta_i": 4.0,   # Threshold for inhibitory population
            "k_e": 1.0,       # Steepness for excitatory population
            "k_i": 1.0,       # Steepness for inhibitory population
            
            # External inputs
            "I_e": 0.0,       # External input to excitatory population
            "I_i": 0.0,       # External input to inhibitory population
        }
    
    def set_parameters(self, parameters: Dict[str, Any]) -> None:
        """Update model parameters"""
        for key, value in parameters.items():
            if key in self.parameters:
                self.parameters[key] = value
            else:
                raise ValueError(f"Unknown parameter: {key}")
    
    def get_initial_state(self) -> np.ndarray:
        """Get initial state (E and I activity)"""
        # [E, I] - activity of excitatory and inhibitory populations
        return np.array([0.1, 0.1])
    
    def sigmoid(self, x: float, theta: float, k: float) -> float:
        """Sigmoid activation function"""
        return 1 / (1 + np.exp(-k * (x - theta)))
    
    def derivatives(self, t: float, y: np.ndarray) -> np.ndarray:
        """
        Calculate derivatives for Wilson-Cowan model
        
        Args:
            t: Time point
            y: State vector [E, I] (excitatory and inhibitory activities)
            
        Returns:
            Derivatives [dE/dt, dI/dt]
        """
        # Unpack state variables
        E, I = y
        
        # Unpack parameters
        tau_e = self.parameters["tau_e"]
        tau_i = self.parameters["tau_i"]
        wee = self.parameters["wee"]
        wei = self.parameters["wei"]
        wie = self.parameters["wie"]
        wii = self.parameters["wii"]
        theta_e = self.parameters["theta_e"]
        theta_i = self.parameters["theta_i"]
        k_e = self.parameters["k_e"]
        k_i = self.parameters["k_i"]
        I_e = self.parameters["I_e"]
        I_i = self.parameters["I_i"]
        
        # Calculate inputs to each population
        input_e = wee * E - wie * I + I_e
        input_i = wei * E - wii * I + I_i
        
        # Calculate derivatives
        dE = (-E + self.sigmoid(input_e, theta_e, k_e)) / tau_e
        dI = (-I + self.sigmoid(input_i, theta_i, k_i)) / tau_i
        
        return np.array([dE, dI])