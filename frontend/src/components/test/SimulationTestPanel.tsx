/**
 * TEMPORARY TEST COMPONENT - Remove in production
 * This component provides test buttons for TVB simulation testing
 */

'use client';

import { Button } from '@/components/ui/button';
import { Card } from '@/components/ui/card';
import { PlayCircle, Activity, Send, Trash2 } from 'lucide-react';
import {
  createTestSimulationTrigger,
  createDirectSimulationTrigger,
  TEST_SIMULATION_CONFIG
} from '@/test-utils/tvb-test-data';

interface SimulationTestPanelProps {
  sendMessage: (message: string) => void;
  startSimulation?: (config: any) => void;
  isConnected: boolean;
}

export function SimulationTestPanel({
  sendMessage,
  startSimulation,
  isConnected
}: SimulationTestPanelProps) {
  // Only show in development mode
  if (process.env.NODE_ENV !== 'development') {
    return null;
  }

  const triggerTestMessage = createTestSimulationTrigger((data) => {
    sendMessage(data.message);
  });

  const triggerDirectSimulation = createDirectSimulationTrigger(
    startSimulation || (() => console.warn('Simulation function not available'))
  );

  return (
    <Card className="absolute top-4 right-4 p-4 bg-yellow-50 border-yellow-300 z-50">
      <div className="space-y-2">
        <div className="text-sm font-semibold text-yellow-800 mb-2">
          🧪 Test Panel (Dev Only)
        </div>

        <div className="space-y-2">
          <Button
            onClick={triggerTestMessage}
            disabled={!isConnected}
            variant="outline"
            size="sm"
            className="w-full justify-start"
          >
            <Send className="w-4 h-4 mr-2" />
            Send Test Message
          </Button>

          {startSimulation && (
            <Button
              onClick={triggerDirectSimulation}
              disabled={!isConnected}
              variant="outline"
              size="sm"
              className="w-full justify-start"
            >
              <PlayCircle className="w-4 h-4 mr-2" />
              Start Test Simulation
            </Button>
          )}

          <Button
            onClick={() => {
              // Send various test messages
              sendMessage("What is epilepsy?");
              setTimeout(() => sendMessage("Show me brain activity"), 1000);
              setTimeout(() => sendMessage("Run simulation for seizure detection"), 2000);
            }}
            disabled={!isConnected}
            variant="outline"
            size="sm"
            className="w-full justify-start"
          >
            <Activity className="w-4 h-4 mr-2" />
            Send Multiple Tests
          </Button>
        </div>

        <div className="text-xs text-yellow-600 mt-2">
          Status: {isConnected ? '🟢 Connected' : '🔴 Disconnected'}
        </div>

        <div className="text-xs text-yellow-600">
          Config: {TEST_SIMULATION_CONFIG.model} / {TEST_SIMULATION_CONFIG.duration}ms
        </div>
      </div>
    </Card>
  );
}