"use client"

import { useRef } from "react"
import { Canvas, useFrame } from "@react-three/fiber"
import { OrbitControls, Environment, Html } from "@react-three/drei"
import { Button } from "@/components/ui/button"
import { Slider } from "@/components/ui/slider"
import { Play, RotateCcw, Settings, ZoomIn, ZoomOut } from "lucide-react"

function NeuronNode({ position, color, size = 0.2, isActive = false }) {
  const ref = useRef()

  useFrame(() => {
    if (ref.current) {
      if (isActive) {
        ref.current.scale.x = 1 + Math.sin(Date.now() * 0.005) * 0.2
        ref.current.scale.y = 1 + Math.sin(Date.now() * 0.005) * 0.2
        ref.current.scale.z = 1 + Math.sin(Date.now() * 0.005) * 0.2
      }
    }
  })

  return (
    <mesh position={position} ref={ref}>
      <sphereGeometry args={[size, 32, 32]} />
      <meshStandardMaterial
        color={color}
        emissive={isActive ? color : "#000000"}
        emissiveIntensity={isActive ? 0.5 : 0}
        roughness={0.3}
        metalness={0.8}
      />
    </mesh>
  )
}

function Connection({ start, end, thickness = 0.03, color = "#ffffff", opacity = 0.3 }) {
  // Calculate the midpoint
  const mid = [(start[0] + end[0]) / 2, (start[1] + end[1]) / 2, (start[2] + end[2]) / 2]

  // Calculate direction vector
  const direction = [end[0] - start[0], end[1] - start[1], end[2] - start[2]]

  // Calculate length
  const length = Math.sqrt(direction[0] * direction[0] + direction[1] * direction[1] + direction[2] * direction[2])

  // Calculate rotation
  const rotationY = Math.atan2(direction[0], direction[2])
  const rotationZ = Math.atan2(direction[1], Math.sqrt(direction[0] * direction[0] + direction[2] * direction[2]))

  return (
    <mesh position={[mid[0], mid[1], mid[2]]} rotation={[0, rotationY, rotationZ]}>
      <cylinderGeometry args={[thickness, thickness, length, 8]} />
      <meshStandardMaterial color={color} transparent opacity={opacity} />
    </mesh>
  )
}

function NeuralNetwork() {
  // Create a simple neural network structure
  const layers = [
    { count: 4, z: -3 },
    { count: 6, z: 0 },
    { count: 4, z: 3 },
  ]

  const neurons = []
  const connections = []

  // Create neurons
  layers.forEach((layer, layerIndex) => {
    const z = layer.z
    const count = layer.count

    for (let i = 0; i < count; i++) {
      const y = (i - (count - 1) / 2) * 0.8
      const isActive = Math.random() > 0.7

      neurons.push({
        id: `${layerIndex}-${i}`,
        position: [0, y, z],
        color: layerIndex === 0 ? "#ff6b6b" : layerIndex === layers.length - 1 ? "#339af0" : "#51cf66",
        isActive,
      })

      // Create connections to previous layer
      if (layerIndex > 0) {
        const prevLayer = layers[layerIndex - 1]
        for (let j = 0; j < prevLayer.count; j++) {
          connections.push({
            id: `${layerIndex - 1}-${j}-${layerIndex}-${i}`,
            start: [0, (j - (prevLayer.count - 1) / 2) * 0.8, layers[layerIndex - 1].z],
            end: [0, y, z],
            opacity: Math.random() * 0.5 + 0.1,
          })
        }
      }
    }
  })

  return (
    <>
      {neurons.map((neuron) => (
        <NeuronNode key={neuron.id} position={neuron.position} color={neuron.color} isActive={neuron.isActive} />
      ))}

      {connections.map((connection) => (
        <Connection key={connection.id} start={connection.start} end={connection.end} opacity={connection.opacity} />
      ))}

      <Html position={[0, 3, 0]}>
        <div className="bg-background/80 backdrop-blur-sm p-2 rounded-md shadow-md text-sm">
          <div className="font-medium">Neural Network Simulation</div>
          <div className="text-xs text-muted-foreground">Active neurons: 8</div>
        </div>
      </Html>
    </>
  )
}

export function SimulationViewer() {
  return (
    <div className="relative h-full w-full rounded-md border bg-muted/40">
      <div className="absolute bottom-4 left-1/2 z-10 flex -translate-x-1/2 gap-2 rounded-lg border bg-background p-2 shadow-md">
        <Button variant="outline" size="icon">
          <Play className="h-4 w-4" />
        </Button>
        <Button variant="outline" size="icon">
          <RotateCcw className="h-4 w-4" />
        </Button>
        <div className="mx-2 flex items-center gap-2">
          <ZoomIn className="h-4 w-4" />
          <Slider defaultValue={[50]} max={100} step={1} className="w-32" />
          <ZoomOut className="h-4 w-4" />
        </div>
        <Button variant="outline" size="icon">
          <Settings className="h-4 w-4" />
        </Button>
      </div>

      <Canvas camera={{ position: [6, 2, 0], fov: 45 }}>
        <ambientLight intensity={0.5} />
        <Environment preset="studio" />
        <OrbitControls enableZoom={true} enablePan={true} enableRotate={true} />
        <NeuralNetwork />
      </Canvas>
    </div>
  )
}
