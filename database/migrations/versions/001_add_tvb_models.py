"""Add TVB models for brain simulations

Revision ID: 001_add_tvb_models
Revises:
Create Date: 2024-11-15 22:00:00.000000

"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision = '001_add_tvb_models'
down_revision = None
branch_labels = None
depends_on = None


def upgrade():
    # Create tvb_connectivity table
    op.create_table('tvb_connectivity',
        sa.Column('connectivity_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('mri_scan_id', postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column('study_id', postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column('parcellation_scheme', sa.String(length=100), nullable=True),
        sa.Column('num_regions', sa.Integer(), nullable=True),
        sa.Column('connectivity_matrix', sa.JSON(), nullable=True),
        sa.Column('tract_lengths', sa.JSON(), nullable=True),
        sa.Column('region_labels', sa.JSON(), nullable=True),
        sa.Column('region_centers', sa.JSON(), nullable=True),
        sa.Column('hemispheres', sa.JSON(), nullable=True),
        sa.Column('extraction_method', sa.String(length=50), nullable=True),
        sa.Column('quality_score', sa.Float(), nullable=True),
        sa.Column('notes', sa.Text(), nullable=True),
        sa.Column('created_at', sa.DateTime(), nullable=True),
        sa.Column('updated_at', sa.DateTime(), nullable=True),
        sa.ForeignKeyConstraint(['mri_scan_id'], ['mri_scans.scan_uid'], ),
        sa.ForeignKeyConstraint(['study_id'], ['studies.study_uid'], ),
        sa.PrimaryKeyConstraint('connectivity_id')
    )

    # Create tvb_simulations table
    op.create_table('tvb_simulations',
        sa.Column('simulation_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('study_id', postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column('connectivity_id', postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column('model_type', sa.String(length=50), nullable=True),
        sa.Column('model_parameters', sa.JSON(), nullable=True),
        sa.Column('simulation_length', sa.Float(), nullable=True),
        sa.Column('integration_step', sa.Float(), nullable=True),
        sa.Column('sampling_period', sa.Float(), nullable=True),
        sa.Column('coupling_type', sa.String(length=50), nullable=True),
        sa.Column('coupling_parameters', sa.JSON(), nullable=True),
        sa.Column('global_coupling_strength', sa.Float(), nullable=True),
        sa.Column('noise_type', sa.String(length=50), nullable=True),
        sa.Column('noise_parameters', sa.JSON(), nullable=True),
        sa.Column('monitors', sa.JSON(), nullable=True),
        sa.Column('initial_conditions', sa.JSON(), nullable=True),
        sa.Column('status', sa.String(length=20), nullable=True),
        sa.Column('progress', sa.Float(), nullable=True),
        sa.Column('error_message', sa.Text(), nullable=True),
        sa.Column('started_at', sa.DateTime(), nullable=True),
        sa.Column('completed_at', sa.DateTime(), nullable=True),
        sa.Column('simulation_time', sa.Float(), nullable=True),
        sa.Column('compute_node', sa.String(length=100), nullable=True),
        sa.Column('enable_streaming', sa.Boolean(), nullable=True),
        sa.Column('stream_rate_fps', sa.Integer(), nullable=True),
        sa.Column('created_at', sa.DateTime(), nullable=True),
        sa.Column('updated_at', sa.DateTime(), nullable=True),
        sa.ForeignKeyConstraint(['connectivity_id'], ['tvb_connectivity.connectivity_id'], ),
        sa.ForeignKeyConstraint(['study_id'], ['studies.study_uid'], ),
        sa.PrimaryKeyConstraint('simulation_id')
    )

    # Create tvb_simulation_results table
    op.create_table('tvb_simulation_results',
        sa.Column('result_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('simulation_id', postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column('monitor_type', sa.String(length=20), nullable=True),
        sa.Column('time_series_path', sa.String(length=500), nullable=True),
        sa.Column('time_points', sa.Integer(), nullable=True),
        sa.Column('num_channels', sa.Integer(), nullable=True),
        sa.Column('sampling_rate', sa.Float(), nullable=True),
        sa.Column('data_shape', sa.JSON(), nullable=True),
        sa.Column('summary_statistics', sa.JSON(), nullable=True),
        sa.Column('spectral_features', sa.JSON(), nullable=True),
        sa.Column('connectivity_metrics', sa.JSON(), nullable=True),
        sa.Column('epilepsy_markers', sa.JSON(), nullable=True),
        sa.Column('synchrony_index', sa.Float(), nullable=True),
        sa.Column('dominant_frequency', sa.Float(), nullable=True),
        sa.Column('real_data_correlation', sa.Float(), nullable=True),
        sa.Column('spectral_similarity', sa.Float(), nullable=True),
        sa.Column('spike_pattern_match', sa.Float(), nullable=True),
        sa.Column('visualization_cache', sa.JSON(), nullable=True),
        sa.Column('created_at', sa.DateTime(), nullable=True),
        sa.ForeignKeyConstraint(['simulation_id'], ['tvb_simulations.simulation_id'], ),
        sa.PrimaryKeyConstraint('result_id')
    )

    # Create tvb_parameter_sweeps table
    op.create_table('tvb_parameter_sweeps',
        sa.Column('sweep_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('study_id', postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column('connectivity_id', postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column('base_model_type', sa.String(length=50), nullable=True),
        sa.Column('parameter_space', sa.JSON(), nullable=True),
        sa.Column('sweep_method', sa.String(length=20), nullable=True),
        sa.Column('grid_points', sa.JSON(), nullable=True),
        sa.Column('num_samples', sa.Integer(), nullable=True),
        sa.Column('optimization_metric', sa.String(length=50), nullable=True),
        sa.Column('total_simulations', sa.Integer(), nullable=True),
        sa.Column('completed_simulations', sa.Integer(), nullable=True),
        sa.Column('failed_simulations', sa.Integer(), nullable=True),
        sa.Column('status', sa.String(length=20), nullable=True),
        sa.Column('best_parameters', sa.JSON(), nullable=True),
        sa.Column('best_metric_value', sa.Float(), nullable=True),
        sa.Column('sensitivity_analysis', sa.JSON(), nullable=True),
        sa.Column('results_summary', sa.JSON(), nullable=True),
        sa.Column('created_at', sa.DateTime(), nullable=True),
        sa.Column('started_at', sa.DateTime(), nullable=True),
        sa.Column('completed_at', sa.DateTime(), nullable=True),
        sa.ForeignKeyConstraint(['connectivity_id'], ['tvb_connectivity.connectivity_id'], ),
        sa.ForeignKeyConstraint(['study_id'], ['studies.study_uid'], ),
        sa.PrimaryKeyConstraint('sweep_id')
    )

    # Create tvb_stream_frames table (for WebSocket streaming)
    op.create_table('tvb_stream_frames',
        sa.Column('frame_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('simulation_id', postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column('time_point', sa.Float(), nullable=True),
        sa.Column('frame_number', sa.Integer(), nullable=True),
        sa.Column('region_activations', sa.JSON(), nullable=True),
        sa.Column('global_metrics', sa.JSON(), nullable=True),
        sa.Column('delivered', sa.Boolean(), nullable=True),
        sa.Column('delivery_timestamp', sa.DateTime(), nullable=True),
        sa.Column('created_at', sa.DateTime(), nullable=True),
        sa.Column('expires_at', sa.DateTime(), nullable=True),
        sa.ForeignKeyConstraint(['simulation_id'], ['tvb_simulations.simulation_id'], ),
        sa.PrimaryKeyConstraint('frame_id')
    )

    # Create indexes for performance
    op.create_index('idx_tvb_connectivity_study', 'tvb_connectivity', ['study_id'])
    op.create_index('idx_tvb_connectivity_mri_scan', 'tvb_connectivity', ['mri_scan_id'])
    op.create_index('idx_tvb_simulations_study', 'tvb_simulations', ['study_id'])
    op.create_index('idx_tvb_simulations_connectivity', 'tvb_simulations', ['connectivity_id'])
    op.create_index('idx_tvb_simulations_status', 'tvb_simulations', ['status'])
    op.create_index('idx_tvb_simulation_results_simulation', 'tvb_simulation_results', ['simulation_id'])
    op.create_index('idx_tvb_parameter_sweeps_study', 'tvb_parameter_sweeps', ['study_id'])
    op.create_index('idx_tvb_stream_frames_simulation', 'tvb_stream_frames', ['simulation_id'])
    op.create_index('idx_tvb_stream_frames_delivered', 'tvb_stream_frames', ['delivered'])


def downgrade():
    # Drop indexes
    op.drop_index('idx_tvb_stream_frames_delivered', 'tvb_stream_frames')
    op.drop_index('idx_tvb_stream_frames_simulation', 'tvb_stream_frames')
    op.drop_index('idx_tvb_parameter_sweeps_study', 'tvb_parameter_sweeps')
    op.drop_index('idx_tvb_simulation_results_simulation', 'tvb_simulation_results')
    op.drop_index('idx_tvb_simulations_status', 'tvb_simulations')
    op.drop_index('idx_tvb_simulations_connectivity', 'tvb_simulations')
    op.drop_index('idx_tvb_simulations_study', 'tvb_simulations')
    op.drop_index('idx_tvb_connectivity_mri_scan', 'tvb_connectivity')
    op.drop_index('idx_tvb_connectivity_study', 'tvb_connectivity')

    # Drop tables
    op.drop_table('tvb_stream_frames')
    op.drop_table('tvb_parameter_sweeps')
    op.drop_table('tvb_simulation_results')
    op.drop_table('tvb_simulations')
    op.drop_table('tvb_connectivity')