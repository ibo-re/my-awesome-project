"use client"

import type React from "react"

import { useRef, useState, useEffect } from "react"
import { Canvas } from "@react-three/fiber"
import { OrbitControls, Environment, Html } from "@react-three/drei"
import { Button } from "@/components/ui/button"
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { GripHorizontal, ZoomIn, ZoomOut, RotateCcw, BrainCircuit, Activity, Scan } from "lucide-react"

interface BrainVisualizationProps {
  visualizationState?: {
    activeRegions: string[]
    excitation: number
    inhibition: number
    mode: "mri" | "eeg" | "neural"
  }
  onResize: (height: number) => void
  currentHeight: number
}

export function BrainVisualization({ visualizationState, onResize, currentHeight }: BrainVisualizationProps) {
  const [isDragging, setIsDragging] = useState(false)
  const [startY, setStartY] = useState(0)
  const [mode, setMode] = useState<"mri" | "eeg" | "neural">(visualizationState?.mode || "neural")
  const resizerRef = useRef<HTMLDivElement>(null)

  // Update mode when visualizationState changes
  useEffect(() => {
    if (visualizationState?.mode) {
      setMode(visualizationState.mode)
    }
  }, [visualizationState])

  const handleMouseDown = (e: React.MouseEvent) => {
    setIsDragging(true)
    setStartY(e.clientY)
  }

  const handleMouseMove = (e: MouseEvent) => {
    if (!isDragging) return
    const deltaY = startY - e.clientY
    const newHeight = currentHeight + deltaY
    if (newHeight >= 200 && newHeight <= window.innerHeight * 0.6) {
      onResize(newHeight)
      setStartY(e.clientY)
    }
  }

  const handleMouseUp = () => {
    setIsDragging(false)
  }

  useEffect(() => {
    if (isDragging) {
      window.addEventListener("mousemove", handleMouseMove)
      window.addEventListener("mouseup", handleMouseUp)
    } else {
      window.removeEventListener("mousemove", handleMouseMove)
      window.removeEventListener("mouseup", handleMouseUp)
    }
    return () => {
      window.removeEventListener("mousemove", handleMouseMove)
      window.removeEventListener("mouseup", handleMouseUp)
    }
  }, [isDragging])

  return (
    <>
      <div className="absolute left-0 top-0 z-10 w-full p-2">
        <div className="flex items-center justify-between">
          <Tabs value={mode} onValueChange={(value) => setMode(value as any)} className="w-auto">
            <TabsList>
              <TabsTrigger value="mri" className="flex items-center gap-1">
                <Scan className="h-3.5 w-3.5" />
                <span className="hidden sm:inline">MRI View</span>
              </TabsTrigger>
              <TabsTrigger value="eeg" className="flex items-center gap-1">
                <Activity className="h-3.5 w-3.5" />
                <span className="hidden sm:inline">EEG Data</span>
              </TabsTrigger>
              <TabsTrigger value="neural" className="flex items-center gap-1">
                <BrainCircuit className="h-3.5 w-3.5" />
                <span className="hidden sm:inline">Neural Network</span>
              </TabsTrigger>
            </TabsList>
          </Tabs>

          <div className="flex items-center gap-1">
            <Button variant="outline" size="icon" className="h-8 w-8">
              <ZoomIn className="h-4 w-4" />
            </Button>
            <Button variant="outline" size="icon" className="h-8 w-8">
              <ZoomOut className="h-4 w-4" />
            </Button>
            <Button variant="outline" size="icon" className="h-8 w-8">
              <RotateCcw className="h-4 w-4" />
            </Button>
          </div>
        </div>
      </div>

      <div className="h-full w-full">
        <Canvas camera={{ position: [0, 0, 5], fov: 45 }}>
          <ambientLight intensity={0.5} />
          <Environment preset="studio" />
          <OrbitControls enableZoom={true} enablePan={true} enableRotate={true} />

          {mode === "mri" && <MriBrainModel activeRegions={visualizationState?.activeRegions || []} />}
          {mode === "eeg" && <EegBrainModel activeRegions={visualizationState?.activeRegions || []} />}
          {mode === "neural" && (
            <NeuralBrainModel
              activeRegions={visualizationState?.activeRegions || []}
              excitation={visualizationState?.excitation || 50}
              inhibition={visualizationState?.inhibition || 50}
            />
          )}
        </Canvas>
      </div>

      <div
        ref={resizerRef}
        className="absolute bottom-0 left-0 flex w-full cursor-row-resize items-center justify-center border-t bg-background py-1"
        onMouseDown={handleMouseDown}
      >
        <GripHorizontal className="h-4 w-4 text-muted-foreground" />
      </div>
    </>
  )
}

function MriBrainModel({ activeRegions }: { activeRegions: string[] }) {
  return (
    <group>
      {/* Simplified brain model for MRI view */}
      <mesh>
        <sphereGeometry args={[2, 32, 32]} />
        <meshStandardMaterial color="#e2e2e2" transparent opacity={0.7} />
      </mesh>

      {/* Highlight active regions */}
      {activeRegions.includes("frontal") && (
        <mesh position={[0, 1, 0]}>
          <sphereGeometry args={[0.8, 16, 16]} />
          <meshStandardMaterial color="#ff6b6b" transparent opacity={0.8} />
        </mesh>
      )}

      {activeRegions.includes("parietal") && (
        <mesh position={[0, 0, 1]}>
          <sphereGeometry args={[0.7, 16, 16]} />
          <meshStandardMaterial color="#339af0" transparent opacity={0.8} />
        </mesh>
      )}

      {activeRegions.includes("temporal") && (
        <mesh position={[-1, 0, 0]}>
          <sphereGeometry args={[0.6, 16, 16]} />
          <meshStandardMaterial color="#51cf66" transparent opacity={0.8} />
        </mesh>
      )}

      {activeRegions.includes("occipital") && (
        <mesh position={[0, -1, 0]}>
          <sphereGeometry args={[0.7, 16, 16]} />
          <meshStandardMaterial color="#fcc419" transparent opacity={0.8} />
        </mesh>
      )}

      <Html position={[3, 2, 0]}>
        <div className="rounded-md border bg-background/80 p-2 text-xs backdrop-blur-sm">
          <div className="font-medium">MRI View</div>
          <div className="mt-1 text-muted-foreground">
            <div>Active regions: {activeRegions.length ? activeRegions.join(", ") : "none"}</div>
          </div>
        </div>
      </Html>
    </group>
  )
}

function EegBrainModel({ activeRegions }: { activeRegions: string[] }) {
  return (
    <group>
      {/* Base brain model */}
      <mesh>
        <sphereGeometry args={[2, 32, 32]} />
        <meshStandardMaterial color="#e2e2e2" transparent opacity={0.4} wireframe />
      </mesh>

      {/* EEG electrodes */}
      {[
        { position: [0, 2, 0], name: "Frontal", active: activeRegions.includes("frontal") },
        { position: [0, 0, 2], name: "Parietal", active: activeRegions.includes("parietal") },
        { position: [-2, 0, 0], name: "Temporal", active: activeRegions.includes("temporal") },
        { position: [0, -2, 0], name: "Occipital", active: activeRegions.includes("occipital") },
        { position: [2, 0, 0], name: "Temporal R", active: activeRegions.includes("temporal") },
        { position: [1, 1, 1], name: "F3", active: activeRegions.includes("frontal") },
        { position: [-1, 1, 1], name: "F4", active: activeRegions.includes("frontal") },
        { position: [1, -1, 1], name: "P3", active: activeRegions.includes("parietal") },
        { position: [-1, -1, 1], name: "P4", active: activeRegions.includes("parietal") },
      ].map((electrode, i) => (
        <group key={i} position={electrode.position as [number, number, number]}>
          <mesh>
            <cylinderGeometry args={[0.1, 0.1, 0.1, 16]} />
            <meshStandardMaterial
              color={electrode.active ? "#ff6b6b" : "#aaaaaa"}
              emissive={electrode.active ? "#ff6b6b" : "#000000"}
              emissiveIntensity={electrode.active ? 0.5 : 0}
            />
          </mesh>
          <Html position={[0, 0.2, 0]}>
            <div className="rounded-md bg-background/80 px-1 py-0.5 text-[10px] backdrop-blur-sm">{electrode.name}</div>
          </Html>
        </group>
      ))}

      <Html position={[3, 2, 0]}>
        <div className="rounded-md border bg-background/80 p-2 text-xs backdrop-blur-sm">
          <div className="font-medium">EEG View</div>
          <div className="mt-1 text-muted-foreground">
            <div>Active regions: {activeRegions.length ? activeRegions.join(", ") : "none"}</div>
          </div>
        </div>
      </Html>
    </group>
  )
}

function NeuralBrainModel({
  activeRegions,
  excitation,
  inhibition,
}: {
  activeRegions: string[]
  excitation: number
  inhibition: number
}) {
  const regions = [
    { name: "Frontal", position: [0, 2, 0] as [number, number, number], color: "#ff6b6b", active: activeRegions.includes("frontal") },
    { name: "Parietal", position: [0, 0, 2] as [number, number, number], color: "#339af0", active: activeRegions.includes("parietal") },
    { name: "Temporal", position: [-2, 0, 0] as [number, number, number], color: "#51cf66", active: activeRegions.includes("temporal") },
    { name: "Occipital", position: [0, -2, 0] as [number, number, number], color: "#fcc419", active: activeRegions.includes("occipital") },
  ]

  // Create connections between regions
  const connections = [
    { start: [0, 2, 0], end: [0, 0, 2] }, // Frontal to Parietal
    { start: [0, 0, 2], end: [-2, 0, 0] }, // Parietal to Temporal
    { start: [-2, 0, 0], end: [0, -2, 0] }, // Temporal to Occipital
    { start: [0, -2, 0], end: [0, 2, 0] }, // Occipital to Frontal
  ]

  return (
    <group>
      {/* Brain regions */}
      {regions.map((region, i) => (
        <group key={i}>
          <mesh position={region.position}>
            <sphereGeometry args={[0.5, 32, 32]} />
            <meshStandardMaterial
              color={region.color}
              emissive={region.color}
              emissiveIntensity={region.active ? 0.5 : 0.1}
              transparent
              opacity={region.active ? 0.9 : 0.6}
            />
          </mesh>
          <Html position={[region.position[0], region.position[1] + 0.7, region.position[2]]}>
            <div className="rounded-md bg-background/80 px-2 py-1 text-xs backdrop-blur-sm">{region.name}</div>
          </Html>
        </group>
      ))}

      {/* Connections between regions */}
      {connections.map((connection, i) => {
        const startRegion = regions.find(
          (r) =>
            r.position[0] === connection.start[0] &&
            r.position[1] === connection.start[1] &&
            r.position[2] === connection.start[2],
        )

        const endRegion = regions.find(
          (r) =>
            r.position[0] === connection.end[0] &&
            r.position[1] === connection.end[1] &&
            r.position[2] === connection.end[2],
        )

        const isActive = startRegion?.active && endRegion?.active

        // Calculate midpoint
        const mid = [
          (connection.start[0] + connection.end[0]) / 2,
          (connection.start[1] + connection.end[1]) / 2,
          (connection.start[2] + connection.end[2]) / 2,
        ]

        // Calculate direction vector
        const dir = [
          connection.end[0] - connection.start[0],
          connection.end[1] - connection.start[1],
          connection.end[2] - connection.start[2],
        ]

        // Calculate length
        const length = Math.sqrt(dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2])

        // Calculate rotation
        const rotationY = Math.atan2(dir[0], dir[2])
        const rotationZ = Math.atan2(dir[1], Math.sqrt(dir[0] * dir[0] + dir[2] * dir[2]))

        return (
          <mesh key={i} position={[mid[0], mid[1], mid[2]]} rotation={[0, rotationY, rotationZ]}>
            <cylinderGeometry args={[0.05, 0.05, length, 8]} />
            <meshStandardMaterial
              color="#ffffff"
              transparent
              opacity={isActive ? 0.7 : 0.2}
              emissive="#ffffff"
              emissiveIntensity={isActive ? 0.3 : 0}
            />
          </mesh>
        )
      })}

      <Html position={[3, 2, 0]}>
        <div className="rounded-md border bg-background/80 p-2 text-xs backdrop-blur-sm">
          <div className="font-medium">Neural Network Model</div>
          <div className="mt-1 text-muted-foreground">
            <div>Excitation: {excitation}%</div>
            <div>Inhibition: {inhibition}%</div>
            <div className="mt-1">Active regions: {activeRegions.length ? activeRegions.join(", ") : "none"}</div>
          </div>
        </div>
      </Html>
    </group>
  )
}
