"use client"

import { useRef, useMemo } from "react"
import { useFrame } from "@react-three/fiber"
import { Html } from "@react-three/drei"
import * as THREE from "three"

interface NeuronProps {
  position: [number, number, number]
  size: number
  color: string
  isActive: boolean
  label?: string
  showLabel?: boolean
}

function Neuron({ position, size, color, isActive, label, showLabel = false }: NeuronProps) {
  const ref = useRef<THREE.Mesh>(null)

  useFrame((state) => {
    if (ref.current) {
      if (isActive) {
        // Pulsating effect for active neurons
        const t = state.clock.getElapsedTime()
        ref.current.scale.setScalar(1 + Math.sin(t * 4) * 0.1)

        // Emit light when active
        if (ref.current.material instanceof THREE.MeshStandardMaterial) {
          ref.current.material.emissive.set(color)
          ref.current.material.emissiveIntensity = 0.5 + Math.sin(t * 4) * 0.2
        }
      } else {
        // Reset to normal state
        ref.current.scale.setScalar(1)
        if (ref.current.material instanceof THREE.MeshStandardMaterial) {
          ref.current.material.emissiveIntensity = 0
        }
      }
    }
  })

  return (
    <group position={position}>
      <mesh ref={ref}>
        <sphereGeometry args={[size, 32, 32]} />
        <meshStandardMaterial color={color} roughness={0.3} metalness={0.2} />
      </mesh>
      {showLabel && label && (
        <Html position={[0, size + 0.2, 0]} center>
          <div className="px-2 py-1 text-xs bg-background/80 backdrop-blur-sm rounded-md shadow-sm whitespace-nowrap">
            {label}
          </div>
        </Html>
      )}
    </group>
  )
}

interface ConnectionProps {
  start: [number, number, number]
  end: [number, number, number]
  thickness?: number
  color?: string
  opacity?: number
  isActive?: boolean
}

function Connection({
  start,
  end,
  thickness = 0.03,
  color = "#ffffff",
  opacity = 0.3,
  isActive = false,
}: ConnectionProps) {
  const ref = useRef<THREE.Mesh>(null)

  // Calculate the midpoint
  const mid = useMemo(() => [(start[0] + end[0]) / 2, (start[1] + end[1]) / 2, (start[2] + end[2]) / 2], [start, end])

  // Calculate direction vector
  const direction = useMemo(() => [end[0] - start[0], end[1] - start[1], end[2] - start[2]], [start, end])

  // Calculate length
  const length = useMemo(
    () => Math.sqrt(direction[0] * direction[0] + direction[1] * direction[1] + direction[2] * direction[2]),
    [direction],
  )

  // Calculate rotation
  const rotationY = useMemo(() => Math.atan2(direction[0], direction[2]), [direction])

  const rotationZ = useMemo(
    () => Math.atan2(direction[1], Math.sqrt(direction[0] * direction[0] + direction[2] * direction[2])),
    [direction],
  )

  useFrame((state) => {
    if (ref.current && isActive) {
      const t = state.clock.getElapsedTime()
      if (ref.current.material instanceof THREE.MeshStandardMaterial) {
        ref.current.material.opacity = opacity * (0.7 + Math.sin(t * 5) * 0.3)
        ref.current.material.emissiveIntensity = 0.5 + Math.sin(t * 5) * 0.5
      }
    }
  })

  return (
    <mesh position={[mid[0], mid[1], mid[2]]} rotation={[0, rotationY, rotationZ]} ref={ref}>
      <cylinderGeometry args={[thickness, thickness, length, 8]} />
      <meshStandardMaterial
        color={color}
        transparent
        opacity={opacity}
        emissive={isActive ? color : "#000000"}
        emissiveIntensity={isActive ? 0.5 : 0}
      />
    </mesh>
  )
}

interface BrainRegionProps {
  position: [number, number, number]
  neurons: number
  radius: number
  color: string
  name: string
  isActive: boolean
}

function BrainRegion({ position, neurons, radius, color, name, isActive }: BrainRegionProps) {
  // Generate positions for neurons within the region
  const neuronPositions = useMemo(() => {
    const positions = []
    for (let i = 0; i < neurons; i++) {
      // Random position within a sphere
      const theta = Math.random() * Math.PI * 2
      const phi = Math.acos(2 * Math.random() - 1)
      const r = radius * Math.cbrt(Math.random()) // Cube root for uniform distribution in sphere

      positions.push([
        position[0] + r * Math.sin(phi) * Math.cos(theta),
        position[1] + r * Math.sin(phi) * Math.sin(theta),
        position[2] + r * Math.cos(phi),
      ])
    }
    return positions
  }, [position, neurons, radius])

  return (
    <group>
      {/* Center neuron with label */}
      <Neuron position={position} size={0.2} color={color} isActive={isActive} label={name} showLabel={true} />

      {/* Surrounding neurons */}
      {neuronPositions.map((pos, i) => (
        <Neuron
          key={i}
          position={pos as [number, number, number]}
          size={0.08}
          color={color}
          isActive={isActive && Math.random() > 0.5} // Randomly activate some neurons
        />
      ))}

      {/* Connections between neurons */}
      {neuronPositions.map(
        (pos, i) =>
          i % 3 === 0 && ( // Only create connections for some neurons to avoid clutter
            <Connection
              key={i}
              start={position as [number, number, number]}
              end={pos as [number, number, number]}
              thickness={0.01}
              color={color}
              opacity={0.2}
              isActive={isActive && Math.random() > 0.3}
            />
          ),
      )}
    </group>
  )
}

interface NeuralMassModelProps {
  excitation: number
  inhibition: number
  isPlaying: boolean
  activeRegions: string[]
}

export function NeuralMassModel({ excitation, inhibition, isPlaying, activeRegions }: NeuralMassModelProps) {
  const regions = [
    { name: "Frontal", position: [0, 2, 0], color: "#ff6b6b", neurons: 10 },
    { name: "Parietal", position: [0, 0, 0], color: "#339af0", neurons: 8 },
    { name: "Temporal", position: [-2, 0, 0], color: "#51cf66", neurons: 6 },
    { name: "Occipital", position: [0, -2, 0], color: "#fcc419", neurons: 7 },
  ]

  // Create connections between regions
  const connections = [
    { start: [0, 2, 0], end: [0, 0, 0] }, // Frontal to Parietal
    { start: [0, 0, 0], end: [-2, 0, 0] }, // Parietal to Temporal
    { start: [-2, 0, 0], end: [0, -2, 0] }, // Temporal to Occipital
    { start: [0, -2, 0], end: [0, 2, 0] }, // Occipital to Frontal
    { start: [0, 2, 0], end: [0, -2, 0] }, // Frontal to Occipital
    { start: [0, 0, 0], end: [0, -2, 0] }, // Parietal to Occipital
  ]

  return (
    <group>
      {/* Brain regions */}
      {regions.map((region) => (
        <BrainRegion
          key={region.name}
          position={region.position as [number, number, number]}
          neurons={region.neurons}
          radius={0.8}
          color={region.color}
          name={region.name}
          isActive={activeRegions.includes(region.name.toLowerCase())}
        />
      ))}

      {/* Connections between regions */}
      {connections.map((connection, i) => (
        <Connection
          key={i}
          start={connection.start as [number, number, number]}
          end={connection.end as [number, number, number]}
          thickness={0.04}
          color="#ffffff"
          opacity={0.15}
          isActive={
            activeRegions.includes(
              regions
                .find(
                  (r) =>
                    r.position[0] === connection.start[0] &&
                    r.position[1] === connection.start[1] &&
                    r.position[2] === connection.start[2],
                )
                ?.name.toLowerCase() || "",
            ) &&
            activeRegions.includes(
              regions
                .find(
                  (r) =>
                    r.position[0] === connection.end[0] &&
                    r.position[1] === connection.end[1] &&
                    r.position[2] === connection.end[2],
                )
                ?.name.toLowerCase() || "",
            )
          }
        />
      ))}

      {/* Information overlay */}
      <Html position={[3, 3, 0]}>
        <div className="bg-background/80 backdrop-blur-sm p-2 rounded-md shadow-md text-sm w-48">
          <div className="font-medium">Neural Mass Model</div>
          <div className="text-xs text-muted-foreground mt-1">
            <div>Excitation: {excitation}%</div>
            <div>Inhibition: {inhibition}%</div>
            <div>Status: {isPlaying ? "Running" : "Paused"}</div>
            <div className="mt-1">
              Active regions:{" "}
              {activeRegions.length > 0
                ? activeRegions.map((r) => r.charAt(0).toUpperCase() + r.slice(1)).join(", ")
                : "None"}
            </div>
          </div>
        </div>
      </Html>
    </group>
  )
}
