'use client';

import React from 'react';

interface SimpleBrainVisualizationProps {
  connectivity: {
    regions: Array<{
      id: string;
      name: string;
      color: string;
    }>;
    connections: Array<{
      source: string;
      target: string;
      weight: number;
    }>;
  };
  frames: any[];
  currentFrameIndex: number;
}

export function SimpleBrainVisualization({
  connectivity,
  frames,
  currentFrameIndex
}: SimpleBrainVisualizationProps) {
  const currentFrame = frames[currentFrameIndex];

  if (!connectivity || !connectivity.regions) {
    return (
      <div className="w-full h-full flex items-center justify-center bg-gradient-to-br from-slate-900 to-slate-800">
        <p className="text-white">Loading brain visualization...</p>
      </div>
    );
  }

  return (
    <div className="w-full h-full bg-gradient-to-br from-slate-900 to-slate-800 p-4">
      <div className="h-full flex flex-col">
        {/* Title */}
        <div className="text-white text-lg font-semibold mb-4">
          Brain Activity Visualization (2D Test Mode)
        </div>

        {/* Brain Regions Grid */}
        <div className="flex-1 grid grid-cols-4 gap-4 mb-4">
          {connectivity.regions.map((region) => {
            const activation = currentFrame?.regionActivations?.[region.id] || 0;
            const opacity = 0.3 + activation * 0.7;
            const scale = 1 + activation * 0.3;

            return (
              <div
                key={region.id}
                className="relative flex flex-col items-center justify-center p-4 rounded-lg transition-all duration-200"
                style={{
                  backgroundColor: region.color,
                  opacity: opacity,
                  transform: `scale(${scale})`,
                  boxShadow: activation > 0.5 ? '0 0 20px rgba(255,255,255,0.5)' : 'none'
                }}
              >
                <div className="text-white text-sm font-medium text-center">
                  {region.name}
                </div>
                <div className="text-white text-xs mt-1">
                  {(activation * 100).toFixed(0)}%
                </div>
                {activation > 0.7 && (
                  <div className="absolute top-0 right-0 w-3 h-3 bg-red-500 rounded-full animate-pulse" />
                )}
              </div>
            );
          })}
        </div>

        {/* Global Metrics */}
        {currentFrame && (
          <div className="bg-slate-800/50 rounded-lg p-3">
            <div className="grid grid-cols-3 gap-4 text-white">
              <div>
                <div className="text-xs opacity-70">Time</div>
                <div className="text-sm font-medium">
                  {(currentFrame.timePoint / 1000).toFixed(2)}s
                </div>
              </div>
              <div>
                <div className="text-xs opacity-70">Mean Activity</div>
                <div className="text-sm font-medium">
                  {((currentFrame.globalMetrics?.meanActivity || 0) * 100).toFixed(0)}%
                </div>
              </div>
              <div>
                <div className="text-xs opacity-70">Synchrony</div>
                <div className="text-sm font-medium">
                  {((currentFrame.globalMetrics?.synchrony || 0) * 100).toFixed(0)}%
                </div>
              </div>
            </div>
          </div>
        )}

        {/* Frame Counter */}
        <div className="text-white text-xs mt-2 text-center opacity-70">
          Frame {currentFrameIndex + 1} / {frames.length || 0}
        </div>
      </div>
    </div>
  );
}