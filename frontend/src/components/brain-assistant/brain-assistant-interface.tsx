"use client"

import { useState } from "react"
import { BrainAssistantSidebar } from "@/components/brain-assistant/brain-assistant-sidebar"
import { BrainAssistantChat } from "@/components/brain-assistant/brain-assistant-chat"
import { BrainVisualization } from "@/components/brain-assistant/brain-visualization"
import { useMediaQuery } from "@/hooks/use-media-query"

export type MessageType = {
  id: string
  role: "user" | "assistant" | "system"
  content: string
  timestamp: Date
  attachments?: {
    type: "file" | "image" | "report" | "visualization"
    name: string
    url?: string
    preview?: string
    size?: number
  }[]
  visualizationState?: {
    activeRegions: string[]
    excitation: number
    inhibition: number
    mode: "mri" | "eeg" | "neural"
  }
}

export type ConversationType = {
  id: string
  title: string
  messages: MessageType[]
  createdAt: Date
  updatedAt: Date
}

export function BrainAssistantInterface() {
  const [conversations, setConversations] = useState<ConversationType[]>([
    {
      id: "default",
      title: "New conversation",
      messages: [
        {
          id: "welcome",
          role: "assistant",
          content:
            "Welcome to the Brain Assistant. I can help you analyze brain data, visualize neural activity, and generate reports. How can I assist you today?",
          timestamp: new Date(),
        },
      ],
      createdAt: new Date(),
      updatedAt: new Date(),
    },
  ])

  const [activeConversationId, setActiveConversationId] = useState<string>("default")
  const [showVisualization, setShowVisualization] = useState<boolean>(false)
  const [isMobileSidebarOpen, setIsMobileSidebarOpen] = useState<boolean>(false)
  const [visualizationHeight, setVisualizationHeight] = useState<number>(300)
  const isDesktop = useMediaQuery("(min-width: 768px)")

  const activeConversation = conversations.find((c) => c.id === activeConversationId) || conversations[0]

  const handleSendMessage = (content: string, attachments?: MessageType["attachments"]) => {
    const newMessage: MessageType = {
      id: Date.now().toString(),
      role: "user",
      content,
      timestamp: new Date(),
      attachments,
    }

    // Update the conversation with the new message
    const updatedConversations = conversations.map((conv) => {
      if (conv.id === activeConversationId) {
        return {
          ...conv,
          messages: [...conv.messages, newMessage],
          updatedAt: new Date(),
        }
      }
      return conv
    })

    setConversations(updatedConversations)

    // Check if there's an uploaded MRI file to analyze
    const hasMRIUpload = attachments?.some(a => a.type === "image" || a.name.toLowerCase().endsWith('.dcm'))

    // If MRI is uploaded, trigger multimodal prediction
    if (hasMRIUpload && attachments && attachments[0].url) {
      handleMultimodalPrediction(content, attachments[0].url, updatedConversations, activeConversationId)
      return
    }

    // Simulate AI response for non-MRI messages
    setTimeout(() => {
      let responseContent = ""
      let visualizationState = undefined

      // Determine if we should show the visualization based on the message content
      if (
        content.toLowerCase().includes("brain") ||
        content.toLowerCase().includes("neural") ||
        content.toLowerCase().includes("visualization") ||
        content.toLowerCase().includes("show") ||
        content.toLowerCase().includes("view") ||
        content.toLowerCase().includes("mri") ||
        content.toLowerCase().includes("eeg")
      ) {
        setShowVisualization(true)

        // Set visualization state based on the message
        if (content.toLowerCase().includes("mri")) {
          visualizationState = {
            activeRegions: ["frontal", "parietal"],
            excitation: 60,
            inhibition: 40,
            mode: "mri" as const,
          }
        } else if (content.toLowerCase().includes("eeg")) {
          visualizationState = {
            activeRegions: ["temporal", "occipital"],
            excitation: 70,
            inhibition: 30,
            mode: "eeg" as const,
          }
        } else {
          visualizationState = {
            activeRegions: ["frontal", "parietal", "temporal", "occipital"],
            excitation: 50,
            inhibition: 50,
            mode: "neural" as const,
          }
        }

        responseContent =
          "I've displayed the brain visualization based on your request. You can interact with the 3D model to explore different regions and perspectives."
      } else if (content.toLowerCase().includes("upload")) {
        responseContent =
          "You can upload brain scan data by clicking the attachment button in the input area or by dragging and dropping files directly into this chat. I support MRI scans, EEG data, and other medical imaging formats."
      } else if (content.toLowerCase().includes("report")) {
        responseContent =
          "I can generate detailed reports based on the brain data you've provided. Would you like me to create a new report or would you like to see your existing reports?"

        // Add a sample report attachment
        const assistantMessage: MessageType = {
          id: Date.now().toString(),
          role: "assistant",
          content: responseContent,
          timestamp: new Date(),
          attachments: [
            {
              type: "report",
              name: "Brain_Analysis_Report.pdf",
              preview: "/placeholder.svg?height=200&width=150",
              size: 2.4 * 1024 * 1024, // 2.4 MB
            },
          ],
        }

        const finalConversations = updatedConversations.map((conv) => {
          if (conv.id === activeConversationId) {
            return {
              ...conv,
              messages: [...conv.messages, assistantMessage],
              updatedAt: new Date(),
            }
          }
          return conv
        })

        setConversations(finalConversations)
        return
      } else {
        responseContent =
          "I'm here to help with brain analysis, visualization, and reporting. You can ask me to show brain visualizations, upload scan data, or generate reports based on your data."
      }

      // Create the assistant message
      const assistantMessage: MessageType = {
        id: Date.now().toString(),
        role: "assistant",
        content: responseContent,
        timestamp: new Date(),
        visualizationState,
      }

      // Update the conversation with the assistant's response
      const finalConversations = updatedConversations.map((conv) => {
        if (conv.id === activeConversationId) {
          return {
            ...conv,
            messages: [...conv.messages, assistantMessage],
            updatedAt: new Date(),
          }
        }
        return conv
      })

      setConversations(finalConversations)
    }, 1000)
  }

  const handleNewConversation = () => {
    const newConversation: ConversationType = {
      id: Date.now().toString(),
      title: "New conversation",
      messages: [
        {
          id: "welcome",
          role: "assistant",
          content:
            "Welcome to the Brain Assistant. I can help you analyze brain data, visualize neural activity, and generate reports. How can I assist you today?",
          timestamp: new Date(),
        },
      ],
      createdAt: new Date(),
      updatedAt: new Date(),
    }

    setConversations([...conversations, newConversation])
    setActiveConversationId(newConversation.id)
    setShowVisualization(false)
  }

  const handleDeleteConversation = (id: string) => {
    const updatedConversations = conversations.filter((conv) => conv.id !== id)

    if (updatedConversations.length === 0) {
      // If we deleted the last conversation, create a new one
      handleNewConversation()
    } else if (id === activeConversationId) {
      // If we deleted the active conversation, set the first one as active
      setActiveConversationId(updatedConversations[0].id)
    }

    setConversations(updatedConversations)
  }

  const handleResizeVisualization = (newHeight: number) => {
    setVisualizationHeight(newHeight)
  }

  const handleMultimodalPrediction = async (
    clinicalText: string,
    imagePath: string,
    updatedConversations: ConversationType[],
    conversationId: string
  ) => {
    try {
      // Import API client
      const { apiClient } = await import('@/lib/api')

      // Show "analyzing" message
      const analyzingMessage: MessageType = {
        id: Date.now().toString(),
        role: "assistant",
        content: "🔬 Analyzing MRI scan and clinical data using multimodal AI model...",
        timestamp: new Date(),
      }

      const tempConversations = updatedConversations.map((conv) => {
        if (conv.id === conversationId) {
          return {
            ...conv,
            messages: [...conv.messages, analyzingMessage],
            updatedAt: new Date(),
          }
        }
        return conv
      })
      setConversations(tempConversations)

      // Call multimodal prediction API
      const response = await apiClient.multimodalPredict(
        clinicalText || "Patient MRI scan for analysis.",
        imagePath
      )

      if (response.error || !response.data) {
        // Show error message
        const errorMessage: MessageType = {
          id: Date.now().toString(),
          role: "assistant",
          content: `❌ Analysis failed: ${response.error || 'Unknown error'}. Please ensure the multimodal model is loaded and the MRI file is accessible.`,
          timestamp: new Date(),
        }

        const errorConversations = tempConversations.map((conv) => {
          if (conv.id === conversationId) {
            const updatedMessages = [...conv.messages]
            updatedMessages[updatedMessages.length - 1] = errorMessage
            return {
              ...conv,
              messages: updatedMessages,
              updatedAt: new Date(),
            }
          }
          return conv
        })
        setConversations(errorConversations)
        return
      }

      // Format the prediction result
      const { diagnosis, confidence, probabilities } = response.data
      const responseContent = `## 🧠 Multimodal Alzheimer's Disease Analysis

**Diagnosis: ${diagnosis}**
**Confidence: ${(confidence * 100).toFixed(1)}%**

### Class Probabilities:
- **CN (Cognitively Normal):** ${(probabilities.CN * 100).toFixed(1)}%
- **MCI (Mild Cognitive Impairment):** ${(probabilities.MCI * 100).toFixed(1)}%
- **AD (Alzheimer's Disease):** ${(probabilities.AD * 100).toFixed(1)}%

### Clinical Interpretation:
${getDiagnosisInterpretation(diagnosis, confidence)}

*This analysis used ClinicalBERT for text processing and 3D ResNet for MRI analysis, fused with attention mechanisms.*`

      // Update with prediction results
      const resultMessage: MessageType = {
        id: Date.now().toString(),
        role: "assistant",
        content: responseContent,
        timestamp: new Date(),
      }

      const finalConversations = tempConversations.map((conv) => {
        if (conv.id === conversationId) {
          const updatedMessages = [...conv.messages]
          updatedMessages[updatedMessages.length - 1] = resultMessage
          return {
            ...conv,
            messages: updatedMessages,
            updatedAt: new Date(),
          }
        }
        return conv
      })

      setConversations(finalConversations)
    } catch (error) {
      console.error('Multimodal prediction error:', error)
      alert(`Prediction failed: ${error}`)
    }
  }

  const getDiagnosisInterpretation = (diagnosis: string, confidence: number): string => {
    if (diagnosis === "CN") {
      return "The multimodal analysis indicates **normal cognitive function** based on the MRI imaging patterns and clinical data provided. No significant markers of cognitive impairment were detected."
    } else if (diagnosis === "MCI") {
      return "The analysis suggests **Mild Cognitive Impairment (MCI)**. This indicates some decline in cognitive abilities beyond what is expected for normal aging, but not severe enough to significantly interfere with daily life. Regular monitoring and cognitive assessments are recommended."
    } else { // AD
      return "The model indicates patterns consistent with **Alzheimer's Disease (AD)**. The imaging shows structural brain changes and patterns typically associated with AD. Further clinical evaluation and specialized care planning is strongly recommended."
    }
  }

  return (
    <div className="flex h-full w-full overflow-hidden">
      <BrainAssistantSidebar
        conversations={conversations}
        activeConversationId={activeConversationId}
        onSelectConversation={setActiveConversationId}
        onNewConversation={handleNewConversation}
        onDeleteConversation={handleDeleteConversation}
        isMobileOpen={isMobileSidebarOpen}
        onMobileClose={() => setIsMobileSidebarOpen(false)}
      />

      <div className="flex flex-1 flex-col overflow-hidden">
        {showVisualization && (
          <div
            className="relative border-b"
            style={{ height: `${visualizationHeight}px`, minHeight: "200px", maxHeight: "60vh" }}
          >
            <BrainVisualization
              visualizationState={activeConversation.messages
                .filter((m) => m.visualizationState)
                .map((m) => m.visualizationState)
                .pop()}
              onResize={handleResizeVisualization}
              currentHeight={visualizationHeight}
            />
          </div>
        )}

        <div className="flex-1 overflow-hidden">
          <BrainAssistantChat
            conversation={activeConversation}
            onSendMessage={handleSendMessage}
            onToggleSidebar={() => setIsMobileSidebarOpen(!isMobileSidebarOpen)}
            onToggleVisualization={() => setShowVisualization(!showVisualization)}
            showVisualization={showVisualization}
          />
        </div>
      </div>
    </div>
  )
}
