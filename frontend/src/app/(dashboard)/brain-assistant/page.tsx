'use client';

import { useState } from 'react';
import { BrainAssistantLayout, ChatMessage, SimulationState } from './components/BrainAssistantLayout';
import { useBrainAssistantWebSocket } from '@/hooks/useBrainAssistantWebSocket';
import { SimulationTestPanel } from '@/components/test/SimulationTestPanel';

export default function BrainAssistantPage() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [activeSimulation, setActiveSimulation] = useState<SimulationState | null>(null);

  const { sendMessage, startSimulation, isConnected } = useBrainAssistantWebSocket({
    onAiMessage: (msg) => {
      setMessages(prev => {
        // If streaming, update the last assistant message or create a new one
        if (msg.isStreaming) {
          const lastMessage = prev[prev.length - 1];

          // If the last message is from assistant and has content, update it
          if (lastMessage && lastMessage.role === 'assistant') {
            return [
              ...prev.slice(0, -1),
              {
                ...lastMessage,
                content: msg.content,
                timestamp: msg.timestamp
              }
            ];
          } else {
            // Create new assistant message
            return [...prev, {
              role: 'assistant',
              content: msg.content,
              timestamp: msg.timestamp
            }];
          }
        } else {
          // Not streaming, this is the final message
          const lastMessage = prev[prev.length - 1];

          // If last message is from assistant, update it with final content
          if (lastMessage && lastMessage.role === 'assistant') {
            return [
              ...prev.slice(0, -1),
              {
                ...lastMessage,
                content: msg.content,
                timestamp: msg.timestamp
              }
            ];
          } else {
            // Create new assistant message (shouldn't happen, but handle it)
            return [...prev, {
              role: 'assistant',
              content: msg.content,
              timestamp: msg.timestamp
            }];
          }
        }
      });
    },
    onSimulationStart: (sim) => {
      setActiveSimulation({
        id: sim.simulationId,
        status: 'running',
        connectivity: sim.connectivity,
        config: sim.config,
        frames: [],
        progress: 0
      });
    },
    onSimulationFrame: (frame) => {
      setActiveSimulation(prev => prev ? {
        ...prev,
        frames: [...prev.frames, frame],
        currentTime: frame.timePoint
      } : null);
    },
    onSimulationProgress: (progress) => {
      setActiveSimulation(prev => prev ? {
        ...prev,
        progress: progress.progress
      } : null);
    },
    onSimulationComplete: (result) => {
      setActiveSimulation(prev => prev ? {
        ...prev,
        status: 'completed',
        results: result.results
      } : null);
    }
  });

  const handleUserMessage = async (content: string) => {
    setMessages(prev => [...prev, {
      role: 'user',
      content,
      timestamp: new Date().toISOString()
    }]);
    await sendMessage(content);
  };

  return (
    <div className="flex h-[calc(100vh-4rem)] w-full flex-col overflow-hidden relative">
      <BrainAssistantLayout
        messages={messages}
        simulation={activeSimulation}
        onSendMessage={handleUserMessage}
        isConnected={isConnected}
      />

      {/* TEMPORARY: Test panel for development - remove in production */}
      {process.env.NODE_ENV === 'development' && (
        <div className="absolute top-4 right-4 z-50">
          <SimulationTestPanel
            sendMessage={handleUserMessage}
            startSimulation={startSimulation}
            isConnected={isConnected}
          />
        </div>
      )}
    </div>
  );
}