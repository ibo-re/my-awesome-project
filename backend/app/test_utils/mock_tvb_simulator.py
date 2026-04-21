"""
Mock TVB Simulator for Testing
This is a temporary test utility - remove in production
"""

import asyncio
import numpy as np
from typing import AsyncGenerator, Dict, Any
import uuid
from datetime import datetime


class MockTVBSimulator:
    """Mock simulator that generates test brain activity data"""

    def __init__(self):
        self.default_config = {
            "model": "jansen-rit",
            "duration": 5000,  # 5 seconds
            "samplingRate": 100,  # 100 Hz
            "num_regions": 8
        }

    async def stream_simulation(
        self,
        simulation_id: str,
        config: Dict[str, Any]
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """
        Generate mock simulation frames
        Yields frames at ~20-30 FPS for real-time visualization
        """
        # Merge with default config
        sim_config = {**self.default_config, **config}

        duration = sim_config["duration"]
        num_frames = 50  # Total frames to generate
        dt = duration / num_frames

        # Initialize region states
        num_regions = sim_config["num_regions"]
        region_states = np.random.rand(num_regions) * 0.5

        for i in range(num_frames):
            time_point = i * dt

            # Generate oscillatory activity with different frequencies per region
            activations = {}
            for region_idx in range(num_regions):
                # Simulate neural oscillations
                base_freq = 10 + region_idx * 2  # Different base frequency per region

                # Normal oscillation
                activity = 0.3 + 0.2 * np.sin(2 * np.pi * base_freq * time_point / 1000)

                # Add gamma bursts for region 0 (epileptic focus simulation)
                if region_idx == 0 and np.random.random() > 0.9:
                    activity += 0.5 * np.sin(2 * np.pi * 40 * time_point / 1000)

                # Add noise
                activity += np.random.randn() * 0.05

                # Clamp between 0 and 1
                activity = max(0, min(1, activity))
                activations[f"region_{region_idx}"] = activity

            # Calculate global metrics
            mean_activity = np.mean(list(activations.values()))

            # Create frame data
            frame = {
                "time": time_point,
                "frame_number": i,
                "activations": activations,
                "metrics": {
                    "mean_activity": float(mean_activity),
                    "synchrony": float(0.3 + 0.2 * np.sin(time_point / 500)),
                    "dominant_frequency": float(10 + 2 * np.sin(time_point / 1000))
                }
            }

            yield frame

            # Simulate real-time streaming delay (30 FPS = ~33ms per frame)
            await asyncio.sleep(0.033)


# Global instance for easy access
mock_simulator = MockTVBSimulator()


async def run_mock_simulation(simulation_id: str, config: Dict[str, Any]) -> AsyncGenerator:
    """
    Convenience function to run a mock simulation
    """
    async for frame in mock_simulator.stream_simulation(simulation_id, config):
        yield frame


def get_mock_connectivity_data() -> Dict[str, Any]:
    """
    Get mock connectivity data for visualization
    """
    return {
        "regions": [
            {"id": "region_0", "name": "Left Hippocampus", "position": [-30, -10, -20], "color": "#3498db"},
            {"id": "region_1", "name": "Right Hippocampus", "position": [30, -10, -20], "color": "#3498db"},
            {"id": "region_2", "name": "Left Amygdala", "position": [-25, 0, -15], "color": "#e74c3c"},
            {"id": "region_3", "name": "Right Amygdala", "position": [25, 0, -15], "color": "#e74c3c"},
            {"id": "region_4", "name": "Left Temporal", "position": [-40, -5, 0], "color": "#2ecc71"},
            {"id": "region_5", "name": "Right Temporal", "position": [40, -5, 0], "color": "#2ecc71"},
            {"id": "region_6", "name": "Frontal Lobe", "position": [0, 30, 20], "color": "#f39c12"},
            {"id": "region_7", "name": "Parietal Lobe", "position": [0, -20, 30], "color": "#9b59b6"}
        ],
        "connections": [
            {"source": "region_0", "target": "region_1", "weight": 0.8},
            {"source": "region_0", "target": "region_2", "weight": 0.6},
            {"source": "region_1", "target": "region_3", "weight": 0.6},
            {"source": "region_2", "target": "region_3", "weight": 0.7},
            {"source": "region_4", "target": "region_0", "weight": 0.5},
            {"source": "region_5", "target": "region_1", "weight": 0.5},
            {"source": "region_6", "target": "region_4", "weight": 0.4},
            {"source": "region_6", "target": "region_5", "weight": 0.4},
            {"source": "region_7", "target": "region_6", "weight": 0.3}
        ]
    }