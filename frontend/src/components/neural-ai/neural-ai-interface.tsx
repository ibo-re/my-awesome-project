"use client"

import { useState, useEffect } from "react"
import { Canvas } from "@react-three/fiber"
import { OrbitControls, Environment } from "@react-three/drei"
import { NeuralMassModel } from "@/components/neural-ai/neural-mass-model"
import { ChatInterface } from "@/components/neural-ai/chat-interface"
import { Button } from "@/components/ui/button"
import { Slider } from "@/components/ui/slider"
import { Play, Pause, RotateCcw, ZoomIn, ZoomOut, BrainCircuit } from "lucide-react"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"

export function NeuralAiInterface() {
  const [isPlaying, setIsPlaying] = useState(false)
  const [excitation, setExcitation] = useState(50)
  const [inhibition, setInhibition] = useState(30)
  const [messages, setMessages] = useState([
    {
      role: "system",
      content:
        "Welcome to the Neural Mass Model AI Assistant. I can help you understand brain dynamics and neural simulations. What would you like to know?",
    },
  ])
  const [activeRegions, setActiveRegions] = useState<string[]>([])

  // Simulate neural activity changes based on parameters
  useEffect(() => {
    if (isPlaying) {
      const interval = setInterval(() => {
        // Randomly activate/deactivate regions based on excitation/inhibition balance
        const regions = ["frontal", "parietal", "temporal", "occipital"]
        const threshold = excitation - inhibition

        setActiveRegions(regions.filter(() => Math.random() * 100 < (threshold + 50) / 2))
      }, 1000)

      return () => clearInterval(interval)
    }
  }, [isPlaying, excitation, inhibition])

  const handleSendMessage = (message: string) => {
    // Add user message
    setMessages((prev) => [...prev, { role: "user", content: message }])

    // Simulate AI response
    setTimeout(() => {
      let response = ""

      if (message.toLowerCase().includes("excitation")) {
        response = `The current excitation level is set to ${excitation}%. Higher excitation leads to more neural firing and activity in the model. You can adjust this parameter using the slider controls.`
      } else if (message.toLowerCase().includes("inhibition")) {
        response = `The inhibition level is currently ${inhibition}%. Inhibition counterbalances excitation and helps regulate neural activity. A proper balance between excitation and inhibition is crucial for healthy brain function.`
      } else if (message.toLowerCase().includes("region") || message.toLowerCase().includes("active")) {
        response = `Currently active regions: ${activeRegions.length > 0 ? activeRegions.join(", ") : "none"}. The activity pattern changes based on the excitation/inhibition balance.`
      } else if (message.toLowerCase().includes("model") || message.toLowerCase().includes("simulation")) {
        response =
          "This is a neural mass model that simulates the collective behavior of neural populations. It represents how groups of neurons interact through excitatory and inhibitory connections, creating oscillatory patterns similar to those observed in EEG recordings."
      } else {
        response =
          "I can help you understand the neural mass model simulation. You can ask about excitation/inhibition balance, active regions, or how to interpret the visualization. You can also adjust parameters using the controls below the 3D model."
      }

      setMessages((prev) => [...prev, { role: "system", content: response }])
    }, 1000)
  }

  return (
    <div className="flex flex-col">
      <div className="h-[500px] w-full relative">
        <Canvas camera={{ position: [0, 0, 10], fov: 45 }}>
          <ambientLight intensity={0.5} />
          <Environment preset="studio" />
          <OrbitControls enableZoom={true} enablePan={true} enableRotate={true} />
          <NeuralMassModel
            excitation={excitation}
            inhibition={inhibition}
            isPlaying={isPlaying}
            activeRegions={activeRegions}
          />
        </Canvas>

        <div className="absolute bottom-4 left-1/2 z-10 flex -translate-x-1/2 gap-2 rounded-lg border bg-background p-2 shadow-md">
          <Button variant="outline" size="icon" onClick={() => setIsPlaying(!isPlaying)}>
            {isPlaying ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4" />}
          </Button>
          <Button variant="outline" size="icon">
            <RotateCcw className="h-4 w-4" />
          </Button>
          <div className="mx-2 flex items-center gap-2">
            <ZoomIn className="h-4 w-4" />
            <Slider defaultValue={[50]} max={100} step={1} className="w-32" />
            <ZoomOut className="h-4 w-4" />
          </div>
        </div>
      </div>

      <div className="border-t">
        <Tabs defaultValue="parameters" className="w-full">
          <TabsList className="grid w-full grid-cols-2">
            <TabsTrigger value="parameters">Parameters</TabsTrigger>
            <TabsTrigger value="chat">AI Assistant</TabsTrigger>
          </TabsList>

          <TabsContent value="parameters" className="p-4 space-y-4">
            <div className="space-y-2">
              <div className="flex justify-between">
                <span className="text-sm font-medium">Excitation</span>
                <span className="text-sm text-muted-foreground">{excitation}%</span>
              </div>
              <Slider value={[excitation]} onValueChange={(value) => setExcitation(value[0])} max={100} step={1} />
              <p className="text-xs text-muted-foreground">
                Controls the level of excitatory neurotransmission in the model
              </p>
            </div>

            <div className="space-y-2">
              <div className="flex justify-between">
                <span className="text-sm font-medium">Inhibition</span>
                <span className="text-sm text-muted-foreground">{inhibition}%</span>
              </div>
              <Slider value={[inhibition]} onValueChange={(value) => setInhibition(value[0])} max={100} step={1} />
              <p className="text-xs text-muted-foreground">
                Controls the level of inhibitory neurotransmission in the model
              </p>
            </div>

            <div className="pt-2">
              <h3 className="text-sm font-medium mb-2">Active Regions</h3>
              <div className="grid grid-cols-2 gap-2">
                {["Frontal", "Parietal", "Temporal", "Occipital"].map((region) => (
                  <div
                    key={region}
                    className={`flex items-center gap-2 p-2 rounded-md border ${
                      activeRegions.includes(region.toLowerCase()) ? "bg-primary/10 border-primary/20" : "bg-muted/40"
                    }`}
                  >
                    <BrainCircuit
                      className={`h-4 w-4 ${
                        activeRegions.includes(region.toLowerCase()) ? "text-primary" : "text-muted-foreground"
                      }`}
                    />
                    <span className="text-sm">{region}</span>
                  </div>
                ))}
              </div>
            </div>
          </TabsContent>

          <TabsContent value="chat" className="p-0">
            <ChatInterface messages={messages} onSendMessage={handleSendMessage} />
          </TabsContent>
        </Tabs>
      </div>
    </div>
  )
}
