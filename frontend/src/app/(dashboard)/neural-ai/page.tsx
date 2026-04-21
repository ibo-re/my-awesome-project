import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { NeuralAiInterface } from "@/components/neural-ai/neural-ai-interface"

export default function NeuralAiPage() {
  return (
    <div className="flex flex-col gap-4 p-6">
      <div className="flex items-center justify-between">
        <h1 className="text-3xl font-bold tracking-tight">Neural AI Assistant</h1>
      </div>

      <Card>
        <CardHeader>
          <CardTitle>Neural Mass Model</CardTitle>
          <CardDescription>
            Interactive 3D neural network visualization with AI-powered analysis and simulation
          </CardDescription>
        </CardHeader>
        <CardContent className="p-0">
          <NeuralAiInterface />
        </CardContent>
      </Card>
    </div>
  )
}
