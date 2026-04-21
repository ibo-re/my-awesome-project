"use client"

import { useState } from "react"
import { Chart, ChartContainer, ChartGrid, ChartLine, ChartTooltip, ChartTooltipContent } from "@/components/ui/chart"
import { Button } from "@/components/ui/button"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { Play, Pause, SkipBack, Download } from "lucide-react"

// Generate sample EEG data
const generateEEGData = (length: number, channels: number) => {
  const data = []
  for (let i = 0; i < length; i++) {
    const point: Record<string, number> = { x: i }
    for (let j = 1; j <= channels; j++) {
      // Create sine waves with different frequencies and some noise
      point[`channel${j}`] =
        Math.sin(i * (0.05 + j * 0.01)) * 20 + Math.sin(i * (0.1 + j * 0.02)) * 10 + (Math.random() - 0.5) * 5
    }
    data.push(point)
  }
  return data
}

export function EegViewer() {
  const [isPlaying, setIsPlaying] = useState(false)
  const [selectedChannel, setSelectedChannel] = useState("all")
  const [timeScale, setTimeScale] = useState("10s")

  // Sample EEG data
  const eegData = generateEEGData(200, 4)

  return (
    <div className="flex h-full flex-col space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Button variant="outline" size="icon" onClick={() => setIsPlaying(!isPlaying)}>
            {isPlaying ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4" />}
          </Button>
          <Button variant="outline" size="icon">
            <SkipBack className="h-4 w-4" />
          </Button>
          <Select value={timeScale} onValueChange={setTimeScale}>
            <SelectTrigger className="w-24">
              <SelectValue placeholder="Time Scale" />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="5s">5s</SelectItem>
              <SelectItem value="10s">10s</SelectItem>
              <SelectItem value="30s">30s</SelectItem>
              <SelectItem value="1m">1m</SelectItem>
            </SelectContent>
          </Select>
        </div>

        <div className="flex items-center gap-2">
          <Select value={selectedChannel} onValueChange={setSelectedChannel}>
            <SelectTrigger className="w-32">
              <SelectValue placeholder="Channel" />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="all">All Channels</SelectItem>
              <SelectItem value="channel1">Channel 1</SelectItem>
              <SelectItem value="channel2">Channel 2</SelectItem>
              <SelectItem value="channel3">Channel 3</SelectItem>
              <SelectItem value="channel4">Channel 4</SelectItem>
            </SelectContent>
          </Select>
          <Button variant="outline" size="icon">
            <Download className="h-4 w-4" />
          </Button>
        </div>
      </div>

      <Tabs defaultValue="live" className="flex-1">
        <TabsList>
          <TabsTrigger value="live">Live</TabsTrigger>
          <TabsTrigger value="historical">Historical</TabsTrigger>
          <TabsTrigger value="spectral">Spectral Analysis</TabsTrigger>
        </TabsList>

        <TabsContent value="live" className="flex-1">
          <div className="h-[400px] w-full">
            <ChartContainer>
              <Chart
                data={eegData}
                x="x"
                series={
                  selectedChannel === "all" ? ["channel1", "channel2", "channel3", "channel4"] : [selectedChannel]
                }
                colors={["#ff6b6b", "#51cf66", "#339af0", "#845ef7"]}
              >
                <ChartGrid />
                <ChartLine />
                <ChartTooltip>
                  <ChartTooltipContent />
                </ChartTooltip>
              </Chart>
            </ChartContainer>
          </div>
        </TabsContent>

        <TabsContent value="historical">
          <div className="flex h-full items-center justify-center">
            <p className="text-muted-foreground">Historical data view will be implemented here</p>
          </div>
        </TabsContent>

        <TabsContent value="spectral">
          <div className="flex h-full items-center justify-center">
            <p className="text-muted-foreground">Spectral analysis view will be implemented here</p>
          </div>
        </TabsContent>
      </Tabs>
    </div>
  )
}
