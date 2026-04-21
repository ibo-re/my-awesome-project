"use client"

import { useState } from "react"
import { Canvas } from "@react-three/fiber"
import { OrbitControls, Environment } from "@react-three/drei"
import { Button } from "@/components/ui/button"
import { Slider } from "@/components/ui/slider"
import { Layers, ZoomIn, ZoomOut, RotateCcw, Eye, EyeOff } from "lucide-react"

export function MriViewer() {
  const [sliceIndex, setSliceIndex] = useState(50)
  const [showControls, setShowControls] = useState(true)

  return (
    <div className="relative h-full w-full rounded-md border bg-muted/40">
      <div className="absolute left-4 top-4 z-10 flex gap-2">
        <Button variant="secondary" size="icon" onClick={() => setShowControls(!showControls)}>
          {showControls ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
        </Button>
      </div>

      {showControls && (
        <div className="absolute bottom-4 left-1/2 z-10 flex -translate-x-1/2 gap-2 rounded-lg border bg-background p-2 shadow-md">
          <Button variant="outline" size="icon">
            <ZoomIn className="h-4 w-4" />
          </Button>
          <Button variant="outline" size="icon">
            <ZoomOut className="h-4 w-4" />
          </Button>
          <Button variant="outline" size="icon">
            <RotateCcw className="h-4 w-4" />
          </Button>
          <div className="mx-2 flex items-center gap-2">
            <Layers className="h-4 w-4" />
            <Slider
              value={[sliceIndex]}
              onValueChange={(value) => setSliceIndex(value[0])}
              max={100}
              step={1}
              className="w-32"
            />
          </div>
        </div>
      )}

      <Canvas camera={{ position: [0, 0, 5], fov: 45 }}>
        <ambientLight intensity={0.5} />
        <Environment preset="studio" />
        <OrbitControls enableZoom={true} enablePan={true} enableRotate={true} />
        <mesh>
          <boxGeometry args={[2, 2, 2]} />
          <meshStandardMaterial color="#ff6b6b" />
        </mesh>
      </Canvas>
    </div>
  )
}
