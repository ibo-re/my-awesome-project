'use client';

import React, { useState, useEffect } from 'react';
import { ChatPanel } from './ChatPanel';
import { BrainVisualizationPanel } from './BrainVisualizationPanel';
import { ResizableHandle, ResizablePanel, ResizablePanelGroup } from '@/components/ui/resizable';
import { Alert, AlertDescription } from '@/components/ui/alert';
import { Loader2, WifiOff } from 'lucide-react';

export interface ChatMessage {
  role: 'user' | 'assistant' | 'system';
  content: string;
  timestamp?: string;
  simulationId?: string;
}

export interface SimulationState {
  id: string;
  status: 'pending' | 'running' | 'completed' | 'failed';
  connectivity: any;
  config: any;
  frames: any[];
  progress: number;
  currentTime?: number;
  results?: any;
}

interface BrainAssistantLayoutProps {
  messages: ChatMessage[];
  simulation: SimulationState | null;
  onSendMessage: (content: string) => void;
  isConnected: boolean;
}

export function BrainAssistantLayout({
  messages,
  simulation,
  onSendMessage,
  isConnected
}: BrainAssistantLayoutProps) {
  const [isLoading, setIsLoading] = useState(false);

  return (
    <div className="h-full w-full flex flex-col bg-background">
      {/* Connection Status Bar */}
      {!isConnected && (
        <Alert className="rounded-none border-x-0 border-t-0 bg-yellow-50 dark:bg-yellow-900/20">
          <WifiOff className="h-4 w-4" />
          <AlertDescription>
            Disconnected from server. Attempting to reconnect...
          </AlertDescription>
        </Alert>
      )}

      {/* Main Content - Split View */}
      <ResizablePanelGroup
        direction="horizontal"
        className="flex-1"
      >
        {/* Left Panel: Chat Interface (40%) */}
        <ResizablePanel
          defaultSize={40}
          minSize={30}
          maxSize={60}
          className="flex flex-col"
        >
          <ChatPanel
            messages={messages}
            onSendMessage={onSendMessage}
            isConnected={isConnected}
            hasActiveSimulation={!!simulation && simulation.status === 'running'}
          />
        </ResizablePanel>

        {/* Resizable Handle */}
        <ResizableHandle withHandle />

        {/* Right Panel: 3D Brain Visualization (60%) */}
        <ResizablePanel
          defaultSize={60}
          minSize={40}
          maxSize={70}
          className="flex flex-col"
        >
          <BrainVisualizationPanel
            simulation={simulation}
            isConnected={isConnected}
          />
        </ResizablePanel>
      </ResizablePanelGroup>

      {/* Loading Overlay */}
      {isLoading && (
        <div className="absolute inset-0 bg-background/80 backdrop-blur-sm flex items-center justify-center z-50">
          <div className="flex flex-col items-center gap-3">
            <Loader2 className="h-8 w-8 animate-spin text-primary" />
            <p className="text-sm text-muted-foreground">Processing request...</p>
          </div>
        </div>
      )}
    </div>
  );
}