/**
 * TVB Simulation Test Data Generator
 * This is a temporary test utility for development - can be removed in production
 */

// Test brain connectivity data with 8 regions
export const TEST_CONNECTIVITY = {
  regions: [
    { id: "region_0", name: "Left Hippocampus", position: [-30, -10, -20], color: "#3498db" },
    { id: "region_1", name: "Right Hippocampus", position: [30, -10, -20], color: "#3498db" },
    { id: "region_2", name: "Left Amygdala", position: [-25, 0, -15], color: "#e74c3c" },
    { id: "region_3", name: "Right Amygdala", position: [25, 0, -15], color: "#e74c3c" },
    { id: "region_4", name: "Left Temporal", position: [-40, -5, 0], color: "#2ecc71" },
    { id: "region_5", name: "Right Temporal", position: [40, -5, 0], color: "#2ecc71" },
    { id: "region_6", name: "Frontal Lobe", position: [0, 30, 20], color: "#f39c12" },
    { id: "region_7", name: "Parietal Lobe", position: [0, -20, 30], color: "#9b59b6" }
  ],
  connections: [
    { source: "region_0", target: "region_1", weight: 0.8 },
    { source: "region_0", target: "region_2", weight: 0.6 },
    { source: "region_1", target: "region_3", weight: 0.6 },
    { source: "region_2", target: "region_3", weight: 0.7 },
    { source: "region_4", target: "region_0", weight: 0.5 },
    { source: "region_5", target: "region_1", weight: 0.5 },
    { source: "region_6", target: "region_4", weight: 0.4 },
    { source: "region_6", target: "region_5", weight: 0.4 },
    { source: "region_7", target: "region_6", weight: 0.3 }
  ]
};

// Test simulation configuration
export const TEST_SIMULATION_CONFIG = {
  model: "jansen-rit",
  duration: 5000, // 5 seconds simulation
  samplingRate: 100, // 100 Hz
  parameters: {
    coupling_strength: 0.5,
    noise_level: 0.1,
    epilepsy_focus: "region_0" // Simulate epileptic focus in left hippocampus
  }
};

// Generate test simulation frames with realistic neural dynamics
export function generateTestFrames(numFrames: number = 50) {
  const frames = [];
  const dt = TEST_SIMULATION_CONFIG.duration / numFrames;

  for (let i = 0; i < numFrames; i++) {
    const time = i * dt;
    const regionActivations: Record<string, number> = {};

    // Simulate oscillatory neural activity with epileptic patterns
    TEST_CONNECTIVITY.regions.forEach(region => {
      let activation = 0;

      if (region.id === TEST_SIMULATION_CONFIG.parameters.epilepsy_focus) {
        // Epileptic focus - higher amplitude, irregular spikes
        activation =
          0.5 + // baseline
          0.3 * Math.sin(2 * Math.PI * 10 * time / 1000) + // alpha rhythm
          0.2 * Math.sin(2 * Math.PI * 40 * time / 1000) + // gamma rhythm
          (Math.random() > 0.95 ? 0.8 : 0); // random spikes
      } else if (region.id === "region_1" || region.id === "region_2") {
        // Neighboring regions - propagated activity
        activation =
          0.3 + // baseline
          0.2 * Math.sin(2 * Math.PI * 10 * time / 1000 + Math.PI/4) + // delayed alpha
          0.1 * Math.sin(2 * Math.PI * 40 * time / 1000); // gamma
      } else {
        // Normal regions - regular oscillations
        activation =
          0.2 + // baseline
          0.1 * Math.sin(2 * Math.PI * 8 * time / 1000) + // theta rhythm
          0.05 * Math.sin(2 * Math.PI * 13 * time / 1000); // beta rhythm
      }

      // Add noise
      activation += (Math.random() - 0.5) * TEST_SIMULATION_CONFIG.parameters.noise_level;

      // Clamp between 0 and 1
      regionActivations[region.id] = Math.max(0, Math.min(1, activation));
    });

    frames.push({
      timePoint: time,
      frameNumber: i,
      regionActivations,
      globalMetrics: {
        meanActivity: Object.values(regionActivations).reduce((a, b) => a + b, 0) / 8,
        synchrony: Math.random() * 0.3 + 0.4, // Random synchrony between 0.4-0.7
        dominantFrequency: 10 + Math.sin(time / 500) * 2 // Varying around 10Hz
      }
    });
  }

  return frames;
}

// Generate test messages that would be sent via WebSocket
export function getTestSimulationMessages() {
  const simulationId = `test_sim_${Date.now()}`;
  const frames = generateTestFrames();

  return {
    // Initial simulation start message
    start: {
      type: "simulation_start",
      simulationId,
      connectivity: TEST_CONNECTIVITY,
      config: TEST_SIMULATION_CONFIG,
      timestamp: new Date().toISOString()
    },

    // Frame messages
    frames: frames.map(frame => ({
      type: "simulation_frame",
      simulationId,
      ...frame,
      timestamp: new Date().toISOString()
    })),

    // Progress messages
    progress: frames.map((frame, i) => ({
      type: "simulation_progress",
      simulationId,
      progress: ((i + 1) / frames.length) * 100,
      currentTime: frame.timePoint,
      totalTime: TEST_SIMULATION_CONFIG.duration,
      timestamp: new Date().toISOString()
    })),

    // Completion message
    complete: {
      type: "simulation_complete",
      simulationId,
      results: {
        timeSeriesUrl: `/api/v1/simulations/${simulationId}/download`,
        totalFrames: frames.length,
        diagnosticInsights: [
          "Epileptic activity detected in Left Hippocampus",
          "Seizure propagation to neighboring regions observed",
          "Increased gamma oscillations in epileptic focus",
          "Network synchrony: 0.45 (moderate)"
        ]
      },
      timestamp: new Date().toISOString()
    }
  };
}

// Test function to trigger a simulation via WebSocket
export function createTestSimulationTrigger(sendFn: (data: any) => void) {
  return () => {
    // Send a message that would trigger a simulation
    sendFn({
      type: "message",
      message: "Please run a brain simulation to analyze epileptic activity",
      timestamp: new Date().toISOString()
    });
  };
}

// Test function to directly start a simulation
export function createDirectSimulationTrigger(startSimFn: (config: any) => void) {
  return () => {
    startSimFn(TEST_SIMULATION_CONFIG);
  };
}