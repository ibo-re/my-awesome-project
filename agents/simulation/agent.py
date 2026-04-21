# simulation/agent.py

import numpy as np
import logging
from typing import Dict, Any, List, Optional

from ..base_agent import BaseAgent
from .biophysical_model import NeuralMassModel
from .ode_solver import ODESolver

class SimulationAgent(BaseAgent):
    """
    Agent responsible for running neural simulations based on patient data
    and diagnostic findings.
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        super().__init__(name="SimulationAgent", config=config or {})
        self.logger = logging.getLogger(__name__)
        self.model = None
        self.solver = ODESolver()
        
    def initialize(self) -> bool:
        """Initialize the simulation agent with required models"""
        try:
            model_type = self.config.get("model_type", "jansen_rit")
            self.model = NeuralMassModel.create(model_type)
            self.logger.info(f"Initialized {model_type} neural mass model")
            return True
        except Exception as e:
            self.logger.error(f"Failed to initialize simulation agent: {str(e)}")
            return False
    
    def run_simulation(self, parameters: Dict[str, Any], duration_ms: int = 1000, 
                      dt: float = 0.1) -> Dict[str, Any]:
        """
        Run a neural simulation with the given parameters
        
        Args:
            parameters: Model-specific parameters
            duration_ms: Simulation duration in milliseconds
            dt: Time step in milliseconds
            
        Returns:
            Dict containing simulation results and metadata
        """
        if self.model is None:
            self.initialize()
            
        # Set model parameters
        self.model.set_parameters(parameters)
        
        # Run simulation
        time_points = np.arange(0, duration_ms, dt)
        results = self.solver.solve(
            model=self.model,
            initial_state=self.model.get_initial_state(),
            time_points=time_points
        )
        
        # Process and return results
        return {
            "time": time_points.tolist(),
            "signals": results.tolist(),
            "parameters": parameters,
            "model_type": self.model.name
        }
    
    def process_request(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Process a simulation request"""
        request_type = request.get("type", "simulation")
        
        if request_type == "simulation":
            parameters = request.get("parameters", {})
            duration = request.get("duration_ms", 1000)
            dt = request.get("dt", 0.1)
            
            return self.run_simulation(parameters, duration, dt)
        
        elif request_type == "parameter_sweep":
            # Implement parameter sweep functionality
            return self._run_parameter_sweep(request)
        
        else:
            return {"error": f"Unknown request type: {request_type}"}
    
    def _run_parameter_sweep(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Run multiple simulations varying a parameter"""
        base_params = request.get("base_parameters", {})
        sweep_param = request.get("sweep_parameter", "")
        sweep_values = request.get("sweep_values", [])
        
        results = []
        for value in sweep_values:
            params = base_params.copy()
            params[sweep_param] = value
            sim_result = self.run_simulation(
                parameters=params,
                duration_ms=request.get("duration_ms", 1000),
                dt=request.get("dt", 0.1)
            )
            results.append({
                "value": value,
                "result": sim_result
            })
            
        return {
            "sweep_parameter": sweep_param,
            "sweep_values": sweep_values,
            "results": results
        }