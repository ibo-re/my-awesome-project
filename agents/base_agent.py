# agents/base_agent.py
from abc import ABC, abstractmethod
import logging
from typing import Dict, Any, Union, List, Optional
import tensorflow as tf
import time
import os
from datetime import datetime
import json
from sqlalchemy.orm import Session

class BaseAgent(ABC):
    """
    Abstract base class for all agents in the neuro-analysis system.
    Defines common functionality and interface that all agents must implement.
    """
    
    def __init__(self, 
                 name: str,
                 config: Dict[str, Any], 
                 model_path: Optional[str] = None,
                 logger: Optional[logging.Logger] = None,
                 db_session: Optional[Session] = None,
                 repositories: Optional[Dict[str, Any]] = None):
        """
        Initialize the base agent with configuration.
        
        Args:
            name: Unique identifier for this agent
            config: Dictionary containing agent configuration
            model_path: Optional path to model files
            logger: Optional logger instance
            db_session: Optional SQLAlchemy database session
            repositories: Optional dictionary of repositories for database access
        """
        self.name = name
        self.config = config
        self.model_path = model_path
        self.logger = logger or self._setup_logger()
        self.model = None
        self.db_session = db_session
        self.repositories = repositories or {}
        
        # Performance tracking
        self.execution_times = []
        self.memory_usage = []
        
        # Load TensorFlow configuration
        self._setup_tf_config()
        
        self.logger.info(f"Initialized {self.name} agent")
    
    def _setup_logger(self) -> logging.Logger:
        """Setup a logger for this agent."""
        logger = logging.getLogger(f"agent.{self.name}")
        logger.setLevel(logging.INFO)
        
        # Create handler if none exists
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            logger.addHandler(handler)
            
        return logger
    
    def _setup_tf_config(self):
        """Configure TensorFlow based on agent config."""
        # Set memory growth for GPUs if available
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            try:
                for gpu in gpus:
                    tf.config.experimental.set_memory_growth(gpu, True)
                
                # Set visible devices if specified in config
                if 'gpu_id' in self.config:
                    gpu_id = self.config['gpu_id']
                    if gpu_id >= 0 and gpu_id < len(gpus):
                        tf.config.set_visible_devices(gpus[gpu_id], 'GPU')
                        self.logger.info(f"Using GPU {gpu_id}")
                    else:
                        tf.config.set_visible_devices([], 'GPU')
                        self.logger.info("Using CPU only (specified GPU not available)")
                        
            except RuntimeError as e:
                self.logger.error(f"GPU configuration error: {str(e)}")
    
    def get_repository(self, repo_name: str) -> Any:
        """
        Get a repository by name.
        
        Args:
            repo_name: Name of the repository to retrieve
            
        Returns:
            Repository instance or None if not found
        """
        if repo_name not in self.repositories:
            self.logger.warning(f"Repository '{repo_name}' not available in {self.name} agent")
            return None
        return self.repositories[repo_name]
    
    def add_repository(self, name: str, repository: Any) -> None:
        """
        Add a repository to this agent.
        
        Args:
            name: Name to identify this repository
            repository: Repository instance
        """
        self.repositories[name] = repository
        self.logger.debug(f"Added repository '{name}' to {self.name} agent")
    
    @abstractmethod
    def load_model(self):
        """Load the model from the specified path."""
        pass
    
    @abstractmethod
    def process(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process input data and return results.
        
        Args:
            data: Input data for processing
            
        Returns:
            Processing results
        """
        pass
    
    def execute(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute the agent with performance tracking.
        
        Args:
            data: Input data for processing
            
        Returns:
            Processing results with metadata
        """
        start_time = time.time()
        
        try:
            # Process the data
            self.logger.info(f"Starting processing in {self.name} agent")
            results = self.process(data)
            
            # Track performance
            end_time = time.time()
            execution_time = end_time - start_time
            self.execution_times.append(execution_time)
            
            # Add execution metadata to results
            results['metadata'] = {
                'agent': self.name,
                'execution_time': execution_time,
                'timestamp': datetime.now().isoformat()
            }
            
            self.logger.info(f"Completed processing in {self.name} agent in {execution_time:.2f}s")
            return results
            
        except Exception as e:
            self.logger.error(f"Error in {self.name} agent: {str(e)}", exc_info=True)
            # Return error information
            return {
                'status': 'error',
                'error': str(e),
                'agent': self.name,
                'metadata': {
                    'agent': self.name,
                    'execution_time': time.time() - start_time,
                    'timestamp': datetime.now().isoformat()
                }
            }
    
    def get_performance_stats(self) -> Dict[str, Any]:
        """Get performance statistics for this agent."""
        if not self.execution_times:
            return {'status': 'No executions recorded'}
            
        return {
            'agent_name': self.name,
            'total_executions': len(self.execution_times),
            'avg_execution_time': sum(self.execution_times) / len(self.execution_times),
            'min_execution_time': min(self.execution_times),
            'max_execution_time': max(self.execution_times)
        }
    
    def save_state(self, path: str):
        """
        Save agent state to disk.
        
        Args:
            path: Directory path to save state
        """
        os.makedirs(path, exist_ok=True)
        
        # Save configuration
        with open(os.path.join(path, f"{self.name}_config.json"), 'w') as f:
            json.dump(self.config, f, indent=2)
            
        # Save performance stats
        with open(os.path.join(path, f"{self.name}_stats.json"), 'w') as f:
            json.dump(self.get_performance_stats(), f, indent=2)
            
        self.logger.info(f"Saved agent state to {path}")