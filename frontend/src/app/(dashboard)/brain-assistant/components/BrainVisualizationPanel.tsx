'use client';

import React, { useState, useEffect, Suspense } from 'react';
import dynamic from 'next/dynamic';
import { Card } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { Slider } from '@/components/ui/slider';
import { Badge } from '@/components/ui/badge';
import { Progress } from '@/components/ui/progress';
import {
  Brain,
  Activity,
  Zap,
  Play,
  Pause,
  RotateCcw,
  Settings,
  Download,
  Maximize2,
  Eye,
  EyeOff,
  Loader2
} from 'lucide-react';
import { SimulationState } from './BrainAssistantLayout';
import { cn } from '@/lib/utils';

// Dynamically import 3D components to avoid SSR issues
const RealTimeBrainSimulation = dynamic(
  () => import('@/components/tvb/RealTimeBrainSimulation').then(mod => mod.RealTimeBrainSimulation),
  {
    ssr: false,
    loading: () => (
      <div className="h-full flex items-center justify-center">
        <Loader2 className="w-8 h-8 animate-spin text-primary" />
      </div>
    )
  }
);

interface BrainVisualizationPanelProps {
  simulation: SimulationState | null;
  isConnected: boolean;
}

export function BrainVisualizationPanel({
  simulation,
  isConnected
}: BrainVisualizationPanelProps) {
  const [playbackSpeed, setPlaybackSpeed] = useState(1);
  const [isPaused, setIsPaused] = useState(false);
  const [showConnections, setShowConnections] = useState(true);
  const [showRegionLabels, setShowRegionLabels] = useState(true);
  const [autoRotate, setAutoRotate] = useState(false);
  const [currentFrameIndex, setCurrentFrameIndex] = useState(0);

  // Update frame index based on simulation progress
  useEffect(() => {
    if (simulation?.frames && simulation.frames.length > 0) {
      setCurrentFrameIndex(simulation.frames.length - 1);
    }
  }, [simulation?.frames]);

  // Get current frame data
  const currentFrame = simulation?.frames?.[currentFrameIndex];
  const hasFrames = simulation?.frames && simulation.frames.length > 0;

  // Calculate metrics
  const meanActivity = currentFrame?.metrics?.meanActivity ?? 0;
  const synchrony = currentFrame?.metrics?.synchrony ?? 0;
  const dominantFrequency = currentFrame?.metrics?.dominantFrequency ?? 0;

  // Handle playback controls
  const handlePlayPause = () => {
    setIsPaused(!isPaused);
  };

  const handleReset = () => {
    setCurrentFrameIndex(0);
    setIsPaused(true);
  };

  const handleSpeedChange = (value: number[]) => {
    setPlaybackSpeed(value[0]);
  };

  const handleFrameChange = (value: number[]) => {
    setCurrentFrameIndex(value[0]);
    setIsPaused(true);
  };

  // Empty state
  if (!simulation) {
    return (
      <div className="h-full flex items-center justify-center bg-gradient-to-br from-background to-muted">
        <div className="text-center space-y-4 p-8">
          <div className="inline-flex p-4 rounded-full bg-primary/10">
            <Brain className="w-12 h-12 text-primary" />
          </div>
          <h2 className="text-2xl font-semibold">No Active Simulation</h2>
          <p className="text-muted-foreground max-w-md">
            Start a conversation in the chat panel to analyze patient data or run a brain simulation
          </p>
          <div className="flex flex-wrap justify-center gap-2 text-sm">
            <Badge variant="outline">
              <Activity className="w-3 h-3 mr-1" />
              Ready for Simulation
            </Badge>
            <Badge variant="outline">
              <Zap className="w-3 h-3 mr-1" />
              TVB Engine Active
            </Badge>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="h-full flex flex-col bg-gradient-to-br from-background to-muted/50">
      {/* Header with Simulation Info */}
      <div className="px-6 py-4 border-b bg-background/95 backdrop-blur">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="p-2 rounded-lg bg-primary/10">
              <Activity className="w-6 h-6 text-primary" />
            </div>
            <div>
              <h2 className="text-lg font-semibold">TVB Brain Simulation</h2>
              <p className="text-sm text-muted-foreground">
                {simulation.config?.model || 'Neural Model'} • {simulation.config?.duration || 0}ms
              </p>
            </div>
          </div>

          {/* Status Badge */}
          <Badge
            variant={simulation.status === 'running' ? 'default' : 'secondary'}
            className="gap-1"
          >
            {simulation.status === 'running' && (
              <span className="w-2 h-2 bg-green-500 rounded-full animate-pulse" />
            )}
            {simulation.status}
          </Badge>
        </div>

        {/* Progress Bar */}
        {simulation.status === 'running' && (
          <div className="mt-4">
            <div className="flex justify-between text-xs text-muted-foreground mb-1">
              <span>Progress</span>
              <span>{simulation.progress?.toFixed(0) || 0}%</span>
            </div>
            <Progress value={simulation.progress || 0} className="h-2" />
          </div>
        )}
      </div>

      {/* 3D Visualization */}
      <div className="flex-1 relative">
        <Suspense fallback={
          <div className="h-full flex items-center justify-center">
            <Loader2 className="w-8 h-8 animate-spin text-primary" />
          </div>
        }>
          <RealTimeBrainSimulation
            connectivity={simulation.connectivity}
            frames={simulation.frames}
            currentFrameIndex={currentFrameIndex}
            playbackSpeed={playbackSpeed}
            isPaused={isPaused}
            showConnections={showConnections}
            showRegionLabels={showRegionLabels}
            autoRotate={autoRotate}
          />
        </Suspense>

        {/* Overlay: Live Metrics */}
        <Card className="absolute top-4 right-4 p-4 bg-background/80 backdrop-blur border-border/50">
          <h3 className="text-sm font-medium mb-3">Real-Time Metrics</h3>
          <div className="space-y-2 text-sm">
            <div className="flex items-center justify-between gap-8">
              <span className="text-muted-foreground flex items-center gap-1">
                <Zap className="w-4 h-4" />
                Mean Activity
              </span>
              <span className="font-mono font-medium">
                {meanActivity.toFixed(3)}
              </span>
            </div>
            <div className="flex items-center justify-between gap-8">
              <span className="text-muted-foreground flex items-center gap-1">
                <Activity className="w-4 h-4" />
                Synchrony
              </span>
              <span className="font-mono font-medium">
                {synchrony.toFixed(3)}
              </span>
            </div>
            <div className="flex items-center justify-between gap-8">
              <span className="text-muted-foreground flex items-center gap-1">
                <Brain className="w-4 h-4" />
                Dominant Freq
              </span>
              <span className="font-mono font-medium">
                {dominantFrequency.toFixed(1)} Hz
              </span>
            </div>
          </div>

          {/* Time Display */}
          {currentFrame && (
            <div className="mt-3 pt-3 border-t border-border">
              <div className="flex items-center justify-between text-xs">
                <span className="text-muted-foreground">Time</span>
                <span className="font-mono">
                  {currentFrame.time?.toFixed(0) || 0} ms
                </span>
              </div>
            </div>
          )}
        </Card>

        {/* View Controls */}
        <Card className="absolute top-4 left-4 p-2 bg-background/80 backdrop-blur border-border/50">
          <div className="flex flex-col gap-1">
            <Button
              variant={showConnections ? "secondary" : "ghost"}
              size="icon"
              onClick={() => setShowConnections(!showConnections)}
              title="Toggle Connections"
            >
              {showConnections ? <Eye className="w-4 h-4" /> : <EyeOff className="w-4 h-4" />}
            </Button>
            <Button
              variant={showRegionLabels ? "secondary" : "ghost"}
              size="icon"
              onClick={() => setShowRegionLabels(!showRegionLabels)}
              title="Toggle Labels"
            >
              <span className="text-xs font-bold">A</span>
            </Button>
            <Button
              variant={autoRotate ? "secondary" : "ghost"}
              size="icon"
              onClick={() => setAutoRotate(!autoRotate)}
              title="Auto Rotate"
            >
              <RotateCcw className="w-4 h-4" />
            </Button>
            <Button
              variant="ghost"
              size="icon"
              title="Fullscreen"
            >
              <Maximize2 className="w-4 h-4" />
            </Button>
          </div>
        </Card>
      </div>

      {/* Playback Controls */}
      <div className="px-6 py-4 border-t bg-background/95 backdrop-blur">
        <div className="space-y-4">
          {/* Timeline Scrubber */}
          {hasFrames && (
            <div>
              <div className="flex justify-between text-xs text-muted-foreground mb-2">
                <span>Timeline</span>
                <span>
                  Frame {currentFrameIndex + 1} / {simulation.frames.length}
                </span>
              </div>
              <Slider
                value={[currentFrameIndex]}
                onValueChange={handleFrameChange}
                max={simulation.frames.length - 1}
                step={1}
                className="w-full"
              />
            </div>
          )}

          {/* Control Buttons */}
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Button
                size="sm"
                variant="outline"
                onClick={handlePlayPause}
                disabled={!hasFrames}
              >
                {isPaused ? (
                  <>
                    <Play className="w-4 h-4 mr-1" />
                    Play
                  </>
                ) : (
                  <>
                    <Pause className="w-4 h-4 mr-1" />
                    Pause
                  </>
                )}
              </Button>
              <Button
                size="sm"
                variant="outline"
                onClick={handleReset}
                disabled={!hasFrames}
              >
                <RotateCcw className="w-4 h-4 mr-1" />
                Reset
              </Button>

              {/* Speed Control */}
              <div className="flex items-center gap-2 ml-4">
                <span className="text-sm text-muted-foreground">Speed:</span>
                <div className="w-24">
                  <Slider
                    value={[playbackSpeed]}
                    onValueChange={handleSpeedChange}
                    min={0.25}
                    max={4}
                    step={0.25}
                    className="w-full"
                  />
                </div>
                <span className="text-sm font-mono w-8">
                  {playbackSpeed}x
                </span>
              </div>
            </div>

            {/* Export Button */}
            <Button
              size="sm"
              variant="outline"
              disabled={!hasFrames}
            >
              <Download className="w-4 h-4 mr-1" />
              Export
            </Button>
          </div>
        </div>
      </div>
    </div>
  );
}