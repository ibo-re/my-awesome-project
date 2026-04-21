'use client';

import React, { useRef, useEffect, useState, useMemo } from 'react';
import { Canvas, useFrame, useThree } from '@react-three/fiber';
import { OrbitControls, PerspectiveCamera, Text, Billboard, Line } from '@react-three/drei';
import * as THREE from 'three';

interface Region {
  id: string;
  name: string;
  position: [number, number, number];
  color: string;
}

interface Connection {
  source: string;
  target: string;
  weight: number;
}

interface RealTimeBrainSimulationProps {
  connectivity: {
    regions: Region[];
    connections: Connection[];
  };
  frames: any[];
  currentFrameIndex: number;
  playbackSpeed: number;
  isPaused: boolean;
  showConnections: boolean;
  showRegionLabels: boolean;
  autoRotate: boolean;
}

export function RealTimeBrainSimulation({
  connectivity,
  frames,
  currentFrameIndex,
  playbackSpeed,
  isPaused,
  showConnections,
  showRegionLabels,
  autoRotate
}: RealTimeBrainSimulationProps) {
  const currentFrame = frames[currentFrameIndex];

  if (!connectivity || !connectivity.regions) {
    return (
      <div className="w-full h-full flex items-center justify-center bg-gradient-to-br from-slate-900 to-slate-800">
        <p className="text-white">Loading brain visualization...</p>
      </div>
    );
  }

  return (
    <Canvas className="w-full h-full bg-gradient-to-br from-slate-900 to-slate-800">
      <PerspectiveCamera makeDefault position={[0, 0, 150]} fov={60} />
      <OrbitControls
        enableDamping
        dampingFactor={0.05}
        autoRotate={autoRotate}
        autoRotateSpeed={0.5}
      />

      {/* Lighting */}
      <ambientLight intensity={0.3} />
      <pointLight position={[100, 100, 100]} intensity={0.8} />
      <pointLight position={[-100, -100, -100]} intensity={0.4} />
      <directionalLight position={[0, 50, 100]} intensity={0.5} />

      {/* Fog for depth */}
      <fog attach="fog" args={['#1a1a2e', 100, 400]} />

      {/* Brain Regions */}
      {connectivity.regions.map((region) => (
        <BrainRegion
          key={region.id}
          region={region}
          activation={currentFrame?.regionActivations?.[region.id] || 0}
          showLabel={showRegionLabels}
        />
      ))}

      {/* Connections */}
      {showConnections && connectivity.connections.map((conn, idx) => {
        const sourceRegion = connectivity.regions.find(r => r.id === conn.source);
        const targetRegion = connectivity.regions.find(r => r.id === conn.target);

        if (!sourceRegion || !targetRegion) return null;

        return (
          <BrainConnection
            key={idx}
            sourcePos={sourceRegion.position}
            targetPos={targetRegion.position}
            weight={conn.weight}
            sourceActivation={currentFrame?.regionActivations?.[conn.source] || 0}
            targetActivation={currentFrame?.regionActivations?.[conn.target] || 0}
          />
        );
      })}

      {/* Grid Helper */}
      <gridHelper args={[200, 20, 0x404040, 0x404040]} position={[0, -50, 0]} />
    </Canvas>
  );
}

// Brain Region Component
function BrainRegion({
  region,
  activation,
  showLabel
}: {
  region: Region;
  activation: number;
  showLabel: boolean;
}) {
  const meshRef = useRef<THREE.Mesh>(null);
  const [hovered, setHovered] = useState(false);

  // Animated pulsing based on activation
  useFrame((state, delta) => {
    if (meshRef.current) {
      // Pulse animation based on activation
      const scale = 1 + activation * 0.5 + Math.sin(state.clock.elapsedTime * 2) * activation * 0.1;
      meshRef.current.scale.setScalar(scale);

      // Update color intensity based on activation
      const material = meshRef.current.material as THREE.MeshStandardMaterial;
      const color = new THREE.Color(region.color);
      const activationColor = new THREE.Color(1, 0.2, 0.2); // Red for high activation
      color.lerp(activationColor, activation);
      material.color = color;
      material.emissive = color;
      material.emissiveIntensity = activation * 0.5;
    }
  });

  return (
    <group position={region.position}>
      {/* Region Sphere */}
      <mesh
        ref={meshRef}
        onPointerOver={() => setHovered(true)}
        onPointerOut={() => setHovered(false)}
      >
        <sphereGeometry args={[4, 32, 32]} />
        <meshStandardMaterial
          color={region.color}
          transparent
          opacity={0.7 + activation * 0.3}
          roughness={0.4}
          metalness={0.6}
        />
      </mesh>

      {/* Glow Effect */}
      {activation > 0.5 && (
        <mesh scale={1 + activation}>
          <sphereGeometry args={[5, 16, 16]} />
          <meshBasicMaterial
            color={new THREE.Color(1, 0.5, 0.5)}
            transparent
            opacity={activation * 0.3}
            side={THREE.BackSide}
          />
        </mesh>
      )}

      {/* Region Label */}
      {(showLabel || hovered) && (
        <Billboard>
          <Text
            position={[0, 8, 0]}
            fontSize={3}
            color="white"
            anchorX="center"
            anchorY="middle"
            outlineWidth={0.2}
            outlineColor="black"
          >
            {region.name}
            {hovered && `\n${(activation * 100).toFixed(0)}%`}
          </Text>
        </Billboard>
      )}
    </group>
  );
}

// Brain Connection Component
function BrainConnection({
  sourcePos,
  targetPos,
  weight,
  sourceActivation,
  targetActivation
}: {
  sourcePos: [number, number, number];
  targetPos: [number, number, number];
  weight: number;
  sourceActivation: number;
  targetActivation: number;
}) {
  const lineRef = useRef<any>(null);
  const avgActivation = (sourceActivation + targetActivation) / 2;

  // Create curved path between regions
  const points = useMemo(() => {
    const start = new THREE.Vector3(...sourcePos);
    const end = new THREE.Vector3(...targetPos);
    const middle = new THREE.Vector3(
      (sourcePos[0] + targetPos[0]) / 2,
      (sourcePos[1] + targetPos[1]) / 2 + 10,
      (sourcePos[2] + targetPos[2]) / 2
    );

    // Create a quadratic bezier curve
    const curve = new THREE.QuadraticBezierCurve3(start, middle, end);
    return curve.getPoints(20);
  }, [sourcePos, targetPos]);

  // Animate connection based on activation
  useFrame((state, delta) => {
    if (lineRef.current) {
      const material = lineRef.current.material as THREE.LineBasicMaterial;

      // Update color based on activation
      const baseColor = new THREE.Color(0x4a9eff);
      const activeColor = new THREE.Color(0xff4444);
      baseColor.lerp(activeColor, avgActivation);
      material.color = baseColor;

      // Update opacity
      material.opacity = 0.2 + weight * 0.3 + avgActivation * 0.5;
    }
  });

  return (
    <Line
      ref={lineRef as any}
      points={points}
      color={0x4a9eff}
      lineWidth={weight * 2}
      transparent
      opacity={0.3 + avgActivation * 0.7}
    />
  );
}

// Particle System for Neural Activity (Optional Enhancement)
function NeuralActivityParticles({
  regions,
  activations
}: {
  regions: Region[];
  activations: Record<string, number>;
}) {
  const particlesRef = useRef<THREE.Points>(null);

  const particles = useMemo(() => {
    const positions: number[] = [];
    const colors: number[] = [];
    const sizes: number[] = [];

    regions.forEach(region => {
      const activation = activations[region.id] || 0;
      const particleCount = Math.floor(activation * 10);

      for (let i = 0; i < particleCount; i++) {
        // Random position around the region
        positions.push(
          region.position[0] + (Math.random() - 0.5) * 10,
          region.position[1] + (Math.random() - 0.5) * 10,
          region.position[2] + (Math.random() - 0.5) * 10
        );

        // Color based on activation
        colors.push(1, activation, activation);

        // Size
        sizes.push(Math.random() * 2 + 1);
      }
    });

    return {
      positions: new Float32Array(positions),
      colors: new Float32Array(colors),
      sizes: new Float32Array(sizes)
    };
  }, [regions, activations]);

  useFrame((state, delta) => {
    if (particlesRef.current) {
      particlesRef.current.rotation.y += delta * 0.1;

      // Update particle positions for flow effect
      const positions = particlesRef.current.geometry.attributes.position.array as Float32Array;
      for (let i = 0; i < positions.length; i += 3) {
        positions[i + 1] += Math.sin(state.clock.elapsedTime + i) * 0.1;
      }
      particlesRef.current.geometry.attributes.position.needsUpdate = true;
    }
  });

  return (
    <points ref={particlesRef}>
      <bufferGeometry>
        <bufferAttribute
          attach="attributes-position"
          args={[particles.positions, 3]}
          count={particles.positions.length / 3}
          array={particles.positions}
          itemSize={3}
        />
        <bufferAttribute
          attach="attributes-color"
          args={[particles.colors, 3]}
          count={particles.colors.length / 3}
          array={particles.colors}
          itemSize={3}
        />
        <bufferAttribute
          attach="attributes-size"
          args={[particles.sizes, 1]}
          count={particles.sizes.length}
          array={particles.sizes}
          itemSize={1}
        />
      </bufferGeometry>
      <pointsMaterial
        size={2}
        vertexColors
        transparent
        opacity={0.6}
        sizeAttenuation
        blending={THREE.AdditiveBlending}
      />
    </points>
  );
}