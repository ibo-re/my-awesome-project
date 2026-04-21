# simulation/ode_solver.py

import numpy as np
import tensorflow as tf
from abc import ABC, abstractmethod
from typing import Callable, Dict, List, Optional, Tuple, Union

class ODESolver(ABC):
    """Abstract base class for ODE solvers."""
    
    @abstractmethod
    def solve(self, 
              model_func: Callable, 
              initial_state: np.ndarray, 
              t_span: Tuple[float, float], 
              t_eval: Optional[np.ndarray] = None,
              **kwargs) -> Dict[str, np.ndarray]:
        """
        Solve the ODE system.
        
        Args:
            model_func: Function defining the ODE system, should take (t, y, *args) and return dy/dt
            initial_state: Initial state of the system
            t_span: Time span for integration (t_start, t_end)
            t_eval: Times at which to evaluate the solution (defaults to 100 points if None)
            **kwargs: Additional arguments to pass to the solver
            
        Returns:
            Dictionary containing solution data with keys 't' and 'y'
        """
        pass


class RungeKuttaSolver(ODESolver):
    """4th order Runge-Kutta ODE solver implemented in NumPy."""
    
    def __init__(self, step_size: float = 0.01):
        """
        Initialize the RK4 solver.
        
        Args:
            step_size: Integration step size
        """
        self.step_size = step_size
    
    def solve(self, 
              model_func: Callable, 
              initial_state: np.ndarray, 
              t_span: Tuple[float, float], 
              t_eval: Optional[np.ndarray] = None,
              **kwargs) -> Dict[str, np.ndarray]:
        """
        Solve the ODE system using 4th order Runge-Kutta method.
        """
        t_start, t_end = t_span
        if t_eval is None:
            t_eval = np.linspace(t_start, t_end, 100)
        
        # Ensure initial_state is a numpy array
        y0 = np.asarray(initial_state)
        
        # Interpolate to get values at t_eval
        t_dense = np.arange(t_start, t_end + self.step_size, self.step_size)
        y_dense = np.zeros((len(t_dense), len(y0)))
        y_dense[0] = y0
        
        # RK4 integration
        for i in range(1, len(t_dense)):
            t = t_dense[i-1]
            y = y_dense[i-1]
            h = self.step_size
            
            k1 = model_func(t, y, **kwargs)
            k2 = model_func(t + 0.5*h, y + 0.5*h*k1, **kwargs)
            k3 = model_func(t + 0.5*h, y + 0.5*h*k2, **kwargs)
            k4 = model_func(t + h, y + h*k3, **kwargs)
            
            y_dense[i] = y + (h/6) * (k1 + 2*k2 + 2*k3 + k4)
        
        # Interpolate to get values at t_eval
        y_eval = np.zeros((len(t_eval), len(y0)))
        for i, t in enumerate(t_eval):
            idx = np.searchsorted(t_dense, t)
            if idx == 0:
                y_eval[i] = y_dense[0]
            elif idx == len(t_dense):
                y_eval[i] = y_dense[-1]
            else:
                # Linear interpolation
                t0, t1 = t_dense[idx-1], t_dense[idx]
                y0, y1 = y_dense[idx-1], y_dense[idx]
                y_eval[i] = y0 + (y1 - y0) * (t - t0) / (t1 - t0)
        
        return {'t': t_eval, 'y': y_eval}


class TensorFlowODESolver(ODESolver):
    """ODE solver using TensorFlow for GPU acceleration and automatic differentiation."""
    
    def __init__(self, method: str = 'dopri5', rtol: float = 1e-3, atol: float = 1e-6):
        """
        Initialize the TensorFlow ODE solver.
        
        Args:
            method: Integration method ('dopri5', 'euler', 'rk4', etc.)
            rtol: Relative tolerance for adaptive step size
            atol: Absolute tolerance for adaptive step size
        """
        self.method = method
        self.rtol = rtol
        self.atol = atol
        
        # Import tfdiffeq only when needed to avoid unnecessary dependencies
        try:
            import tfdiffeq
            self.tfdiffeq = tfdiffeq
        except ImportError:
            raise ImportError("TensorFlow ODE solver requires tfdiffeq. Install with: pip install tfdiffeq")
    
    def _convert_to_tensor(self, func: Callable) -> Callable:
        """Convert a numpy function to a TensorFlow compatible function."""
        def tf_func(t, y):
            t_np = t.numpy() if isinstance(t, tf.Tensor) else t
            y_np = y.numpy() if isinstance(y, tf.Tensor) else y
            dydt_np = func(t_np, y_np)
            return tf.convert_to_tensor(dydt_np, dtype=tf.float32)
        return tf_func
    
    def solve(self, 
              model_func: Callable, 
              initial_state: np.ndarray, 
              t_span: Tuple[float, float], 
              t_eval: Optional[np.ndarray] = None,
              **kwargs) -> Dict[str, np.ndarray]:
        """
        Solve the ODE system using TensorFlow differential equation solvers.
        
        Args:
            model_func: Function defining the ODE system
            initial_state: Initial state of the system
            t_span: Time span for integration (t_start, t_end)
            t_eval: Times at which to evaluate the solution
            **kwargs: Additional arguments passed to the model function
            
        Returns:
            Dictionary containing solution data with keys 't' and 'y'
        """
        t_start, t_end = t_span
        if t_eval is None:
            t_eval = np.linspace(t_start, t_end, 100)
        
        # Convert to TensorFlow tensors
        y0 = tf.convert_to_tensor(initial_state, dtype=tf.float32)
        t = tf.convert_to_tensor(t_eval, dtype=tf.float32)
        
        # Create a wrapper function that includes the additional kwargs
        def wrapped_func(t, y):
            return model_func(t, y, **kwargs)
        
        # Convert the wrapped function to a TensorFlow compatible function
        tf_func = self._convert_to_tensor(wrapped_func)
        
        # Solve the ODE system
        solution = self.tfdiffeq.odeint(
            tf_func,
            y0,
            t,
            method=self.method,
            rtol=self.rtol,
            atol=self.atol
        )
        
        # Convert back to numpy arrays
        return {
            't': t_eval,
            'y': solution.numpy().T  # Transpose to match typical ODE solver output format
        }
    
    def solve_with_adjoint(self, 
                          model_func: Callable, 
                          initial_state: np.ndarray, 
                          t_span: Tuple[float, float], 
                          t_eval: Optional[np.ndarray] = None,
                          **kwargs) -> Dict[str, np.ndarray]:
        """
        Solve the ODE system using the adjoint method for memory-efficient backpropagation.
        Useful for neural ODE training.
        
        Args:
            model_func: Function defining the ODE system
            initial_state: Initial state of the system
            t_span: Time span for integration (t_start, t_end)
            t_eval: Times at which to evaluate the solution
            **kwargs: Additional arguments passed to the model function
            
        Returns:
            Dictionary containing solution data with keys 't' and 'y'
        """
        t_start, t_end = t_span
        if t_eval is None:
            t_eval = np.linspace(t_start, t_end, 100)
        
        # Convert to TensorFlow tensors
        y0 = tf.convert_to_tensor(initial_state, dtype=tf.float32)
        t = tf.convert_to_tensor(t_eval, dtype=tf.float32)
        
        # Create a wrapper function that includes the additional kwargs
        def wrapped_func(t, y):
            return model_func(t, y, **kwargs)
        
        # Convert the wrapped function to a TensorFlow compatible function
        tf_func = self._convert_to_tensor(wrapped_func)
        
        # Solve the ODE system using the adjoint method
        solution = self.tfdiffeq.odeint_adjoint(
            tf_func,
            y0,
            t,
            method=self.method,
            rtol=self.rtol,
            atol=self.atol
        )
        
        # Convert back to numpy arrays
        return {
            't': t_eval,
            'y': solution.numpy().T  # Transpose to match typical ODE solver output format
        }