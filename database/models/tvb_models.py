"""
TVB (The Virtual Brain) Integration Models
Handles connectivity matrices, simulations, and results
"""

from sqlalchemy import Column, String, JSON, Float, Integer, DateTime, ForeignKey, Text, Boolean
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import relationship
from ..connection import Base
import uuid
from datetime import datetime


class TvbConnectivity(Base):
    """
    Stores brain connectivity matrices extracted from MRI/DTI data
    Used as input for TVB simulations
    """
    __tablename__ = "tvb_connectivity"

    connectivity_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    mri_scan_id = Column(String(100), ForeignKey("mri_scans.scan_uid"))
    study_id = Column(String(100), ForeignKey("studies.study_uid"))

    # Parcellation scheme
    parcellation_scheme = Column(String(100))  # desikan-killiany-68, aal-90, etc.
    num_regions = Column(Integer)

    # Connectivity data
    connectivity_matrix = Column(JSON)  # Weights between regions
    tract_lengths = Column(JSON)  # Physical distances between regions
    region_labels = Column(JSON)  # List of region names
    region_centers = Column(JSON)  # 3D coordinates of region centers
    hemispheres = Column(JSON)  # Hemisphere assignment for each region

    # Metadata
    extraction_method = Column(String(50))  # deterministic, probabilistic
    quality_score = Column(Float)  # Quality metric 0-1
    notes = Column(Text)

    # Timestamps
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Relationships
    mri_scan = relationship("MriScan")
    study = relationship("Study")
    simulations = relationship("TvbSimulation", back_populates="connectivity")


class TvbSimulation(Base):
    """
    TVB simulation configuration and status
    """
    __tablename__ = "tvb_simulations"

    simulation_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    study_id = Column(String(100), ForeignKey("studies.study_uid"))
    connectivity_id = Column(UUID(as_uuid=True), ForeignKey("tvb_connectivity.connectivity_id"))
    parameter_sweep_id = Column(UUID(as_uuid=True), ForeignKey("tvb_parameter_sweeps.sweep_id"), nullable=True)

    # Model configuration
    model_type = Column(String(50))  # jansen-rit, wilson-cowan, generic-2d, kuramoto
    model_parameters = Column(JSON)  # Model-specific parameters

    # Simulation settings
    simulation_length = Column(Float)  # Total simulation time in milliseconds
    integration_step = Column(Float)  # dt in milliseconds
    sampling_period = Column(Float)  # How often to sample (ms)

    # Coupling configuration
    coupling_type = Column(String(50))  # linear, sigmoid, etc.
    coupling_parameters = Column(JSON)
    global_coupling_strength = Column(Float)

    # Noise configuration
    noise_type = Column(String(50))  # additive, multiplicative
    noise_parameters = Column(JSON)

    # Monitors (what outputs to generate)
    monitors = Column(JSON)  # List of monitor configurations (EEG, fMRI, BOLD, etc.)

    # Initial conditions
    initial_conditions = Column(JSON)  # Initial state of the system

    # Status tracking
    status = Column(String(20), default='pending')  # pending, running, completed, failed
    progress = Column(Float, default=0.0)  # 0-100 percentage
    error_message = Column(Text)

    # Execution metadata
    started_at = Column(DateTime)
    completed_at = Column(DateTime)
    simulation_time = Column(Float)  # Actual execution time in seconds
    compute_node = Column(String(100))  # Which node ran the simulation

    # WebSocket streaming
    enable_streaming = Column(Boolean, default=True)
    stream_rate_fps = Column(Integer, default=20)  # Frames per second for streaming

    # Timestamps
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Relationships
    study = relationship("Study")
    connectivity = relationship("TvbConnectivity", back_populates="simulations")
    results = relationship("TvbSimulationResult", back_populates="simulation")
    parameter_sweep = relationship("TvbParameterSweep", back_populates="simulations")


class TvbSimulationResult(Base):
    """
    Stores simulation output data and analysis results
    """
    __tablename__ = "tvb_simulation_results"

    result_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    simulation_id = Column(UUID(as_uuid=True), ForeignKey("tvb_simulations.simulation_id"))

    # Monitor type and data
    monitor_type = Column(String(20))  # EEG, fMRI, BOLD, MEG, RAW
    time_series_path = Column(String(500))  # S3 path to HDF5/NPZ file

    # Data dimensions
    time_points = Column(Integer)
    num_channels = Column(Integer)  # Number of sensors/regions
    sampling_rate = Column(Float)  # Hz
    data_shape = Column(JSON)  # Full shape of the data array

    # Summary statistics
    summary_statistics = Column(JSON)  # Mean, std, min, max per channel
    spectral_features = Column(JSON)  # Dominant frequencies, power spectrum
    connectivity_metrics = Column(JSON)  # Functional connectivity from simulation

    # Analysis results
    epilepsy_markers = Column(JSON)  # Spike detection, seizure patterns
    synchrony_index = Column(Float)  # Global synchronization measure
    dominant_frequency = Column(Float)  # Main oscillation frequency

    # Comparison with real data
    real_data_correlation = Column(Float)  # If compared with actual patient data
    spectral_similarity = Column(Float)
    spike_pattern_match = Column(Float)

    # Visualization data
    visualization_cache = Column(JSON)  # Pre-computed vis data for frontend

    # Timestamps
    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    simulation = relationship("TvbSimulation", back_populates="results")


class TvbParameterSweep(Base):
    """
    Parameter exploration studies for finding optimal simulation parameters
    """
    __tablename__ = "tvb_parameter_sweeps"

    sweep_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    study_id = Column(String(100), ForeignKey("studies.study_uid"))
    connectivity_id = Column(UUID(as_uuid=True), ForeignKey("tvb_connectivity.connectivity_id"))

    # Sweep configuration
    base_model_type = Column(String(50))  # Model to use for all simulations
    parameter_space = Column(JSON)  # Which parameters to vary and their ranges
    sweep_method = Column(String(20))  # grid, random, bayesian

    # Grid search specific
    grid_points = Column(JSON)  # Specific points for grid search

    # Random/Bayesian specific
    num_samples = Column(Integer)  # Number of random samples
    optimization_metric = Column(String(50))  # What to optimize

    # Progress tracking
    total_simulations = Column(Integer)
    completed_simulations = Column(Integer, default=0)
    failed_simulations = Column(Integer, default=0)
    status = Column(String(20), default='pending')

    # Results
    best_parameters = Column(JSON)  # Parameters with best metric
    best_metric_value = Column(Float)
    sensitivity_analysis = Column(JSON)  # Parameter importance
    results_summary = Column(JSON)  # Summary of all runs

    # Timestamps
    created_at = Column(DateTime, default=datetime.utcnow)
    started_at = Column(DateTime)
    completed_at = Column(DateTime)

    # Relationships
    study = relationship("Study")
    simulations = relationship("TvbSimulation", back_populates="parameter_sweep")


class TvbStreamFrame(Base):
    """
    Temporary storage for streaming simulation frames
    Used for WebSocket real-time updates
    """
    __tablename__ = "tvb_stream_frames"

    frame_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    simulation_id = Column(UUID(as_uuid=True), ForeignKey("tvb_simulations.simulation_id"))

    # Frame data
    time_point = Column(Float)  # Simulation time in ms
    frame_number = Column(Integer)  # Sequential frame number
    region_activations = Column(JSON)  # Activity level per region
    global_metrics = Column(JSON)  # Mean activity, synchrony, etc.

    # WebSocket delivery status
    delivered = Column(Boolean, default=False)
    delivery_timestamp = Column(DateTime)

    # Auto-cleanup
    created_at = Column(DateTime, default=datetime.utcnow)
    expires_at = Column(DateTime)  # Auto-delete after this time