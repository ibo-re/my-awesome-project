import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { MriViewer } from "@/components/visualization/mri-viewer"
import { EegViewer } from "@/components/visualization/eeg-viewer"
import { SimulationViewer } from "@/components/visualization/simulation-viewer"

export default function VisualizationsPage() {
  return (
    <div className="flex flex-col gap-4 p-6">
      <div className="flex items-center justify-between">
        <h1 className="text-3xl font-bold tracking-tight">Visualizations</h1>
      </div>

      <Tabs defaultValue="mri" className="space-y-4">
        <TabsList>
          <TabsTrigger value="mri">MRI Viewer</TabsTrigger>
          <TabsTrigger value="eeg">EEG Viewer</TabsTrigger>
          <TabsTrigger value="simulation">Neural Simulation</TabsTrigger>
        </TabsList>

        <TabsContent value="mri">
          <Card>
            <CardHeader>
              <CardTitle>3D MRI Visualization</CardTitle>
              <CardDescription>Interactive 3D visualization of MRI scan data</CardDescription>
            </CardHeader>
            <CardContent>
              <div className="h-[500px] w-full">
                <MriViewer />
              </div>
            </CardContent>
          </Card>
        </TabsContent>

        <TabsContent value="eeg">
          <Card>
            <CardHeader>
              <CardTitle>EEG Data Visualization</CardTitle>
              <CardDescription>Real-time and historical EEG data visualization</CardDescription>
            </CardHeader>
            <CardContent>
              <div className="h-[500px] w-full">
                <EegViewer />
              </div>
            </CardContent>
          </Card>
        </TabsContent>

        <TabsContent value="simulation">
          <Card>
            <CardHeader>
              <CardTitle>Neural Simulation Viewer</CardTitle>
              <CardDescription>Interactive neural network simulation visualization</CardDescription>
            </CardHeader>
            <CardContent>
              <div className="h-[500px] w-full">
                <SimulationViewer />
              </div>
            </CardContent>
          </Card>
        </TabsContent>
      </Tabs>
    </div>
  )
}
