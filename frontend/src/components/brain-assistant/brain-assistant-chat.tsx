"use client"

import type React from "react"

import { useState, useRef, useEffect } from "react"
import { Send, Paperclip, Download, File, ImageIcon, X, Menu, Maximize2, Minimize2 } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Avatar, AvatarFallback } from "@/components/ui/avatar"
import { ScrollArea } from "@/components/ui/scroll-area"
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from "@/components/ui/tooltip"
import { Progress } from "@/components/ui/progress"
import { cn } from "@/lib/utils"
import type { ConversationType, MessageType } from "./brain-assistant-interface"

interface BrainAssistantChatProps {
  conversation: ConversationType
  onSendMessage: (content: string, attachments?: MessageType["attachments"]) => void
  onToggleSidebar: () => void
  onToggleVisualization: () => void
  showVisualization: boolean
}

export function BrainAssistantChat({
  conversation,
  onSendMessage,
  onToggleSidebar,
  onToggleVisualization,
  showVisualization,
}: BrainAssistantChatProps) {
  const [input, setInput] = useState("")
  const [isUploading, setIsUploading] = useState(false)
  const [uploadProgress, setUploadProgress] = useState(0)
  const [uploadedFiles, setUploadedFiles] = useState<MessageType["attachments"]>([])
  const messagesEndRef = useRef<HTMLDivElement>(null)
  const fileInputRef = useRef<HTMLInputElement>(null)

  // Scroll to bottom when messages change
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" })
  }, [conversation.messages])

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault()
    if (input.trim() || uploadedFiles?.length) {
      onSendMessage(input, uploadedFiles && uploadedFiles.length > 0 ? uploadedFiles : undefined)
      setInput("")
      setUploadedFiles([])
    }
  }

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files.length > 0) {
      setIsUploading(true)
      setUploadProgress(0)

      const file = e.target.files[0] // Take the first file for MRI upload

      try {
        // Import API client
        const { apiClient } = await import('@/lib/api')

        // Upload MRI file to backend
        setUploadProgress(30)
        const response = await apiClient.uploadMRI(file)

        if (response.error || !response.data) {
          console.error('Upload failed:', response.error)
          alert(`Upload failed: ${response.error || 'Unknown error'}`)
          setIsUploading(false)
          return
        }

        setUploadProgress(100)

        // Create file attachment with backend file path
        const uploadedFile: MessageType["attachments"] = [{
          type: file.type.startsWith("image/") || file.name.toLowerCase().endsWith('.dcm') ? "image" : "file",
          name: file.name,
          size: file.size,
          preview: file.type.startsWith("image/") ? URL.createObjectURL(file) : undefined,
          url: response.data.file_path, // Store backend file path
        }]

        setUploadedFiles(uploadedFile)
        setIsUploading(false)
      } catch (error) {
        console.error('Upload error:', error)
        alert(`Upload failed: ${error}`)
        setIsUploading(false)
      }
    }
  }

  const removeUploadedFile = (index: number) => {
    setUploadedFiles((prev) => {
      if (!prev) return prev
      return prev.filter((_, i) => i !== index)
    })
  }

  const formatFileSize = (bytes?: number) => {
    if (!bytes) return "Unknown size"
    const kb = bytes / 1024
    if (kb < 1024) {
      return `${kb.toFixed(1)} KB`
    }
    return `${(kb / 1024).toFixed(1)} MB`
  }

  return (
    <div className="flex h-full flex-col">
      <div className="flex items-center justify-between border-b px-4 py-2">
        <Button variant="ghost" size="icon" onClick={onToggleSidebar} className="md:hidden">
          <Menu className="h-5 w-5" />
        </Button>
        <h2 className="text-lg font-medium">{conversation.title}</h2>
        <Button variant="ghost" size="icon" onClick={onToggleVisualization}>
          {showVisualization ? <Minimize2 className="h-5 w-5" /> : <Maximize2 className="h-5 w-5" />}
        </Button>
      </div>

      <ScrollArea className="flex-1 p-4">
        <div className="mx-auto max-w-3xl space-y-6">
          {conversation.messages.map((message) => (
            <div key={message.id} className={cn("flex", message.role === "user" ? "justify-end" : "justify-start")}>
              <div className={cn("flex max-w-[85%] gap-3", message.role === "user" ? "flex-row-reverse" : "flex-row")}>
                <Avatar className={message.role === "user" ? "bg-primary" : "bg-muted"}>
                  <AvatarFallback>{message.role === "user" ? "U" : "AI"}</AvatarFallback>
                </Avatar>
                <div className="space-y-2">
                  <div
                    className={cn(
                      "rounded-lg px-4 py-3",
                      message.role === "user" ? "bg-primary text-primary-foreground" : "bg-muted text-foreground",
                    )}
                  >
                    {message.content}
                  </div>

                  {message.attachments && message.attachments.length > 0 && (
                    <div className="flex flex-wrap gap-2">
                      {message.attachments.map((attachment, index) => (
                        <div
                          key={index}
                          className={cn(
                            "relative overflow-hidden rounded-lg border",
                            message.role === "user" ? "border-primary/20" : "border-muted-foreground/20",
                          )}
                        >
                          {attachment.type === "image" && attachment.preview ? (
                            <div className="relative h-32 w-32">
                              <img
                                src={attachment.preview || "/placeholder.svg"}
                                alt={attachment.name}
                                className="h-full w-full object-cover"
                              />
                            </div>
                          ) : (
                            <div className="flex h-24 w-48 flex-col items-center justify-center gap-1 p-3">
                              <File className="h-8 w-8 text-muted-foreground" />
                              <div className="w-full truncate text-center text-sm">{attachment.name}</div>
                              <div className="text-xs text-muted-foreground">{formatFileSize(attachment.size)}</div>
                            </div>
                          )}

                          {attachment.type === "report" && (
                            <Button
                              variant="ghost"
                              size="icon"
                              className="absolute right-1 top-1 h-6 w-6 rounded-full bg-background/80"
                            >
                              <Download className="h-3 w-3" />
                            </Button>
                          )}
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            </div>
          ))}
          <div ref={messagesEndRef} />
        </div>
      </ScrollArea>

      {isUploading && (
        <div className="border-t px-4 py-2">
          <div className="flex items-center justify-between text-sm">
            <span>Uploading files...</span>
            <span>{uploadProgress}%</span>
          </div>
          <Progress value={uploadProgress} className="h-1" />
        </div>
      )}

      {uploadedFiles && uploadedFiles.length > 0 && (
        <div className="border-t px-4 py-2">
          <div className="flex flex-wrap gap-2">
            {uploadedFiles.map((file, index) => (
              <div key={index} className="relative rounded-md border bg-muted/40 p-2">
                <div className="flex items-center gap-2">
                  {file.type === "image" ? (
                    <ImageIcon className="h-4 w-4 text-muted-foreground" />
                  ) : (
                    <File className="h-4 w-4 text-muted-foreground" />
                  )}
                  <span className="text-sm">{file.name}</span>
                  <Button
                    variant="ghost"
                    size="icon"
                    className="ml-1 h-5 w-5 rounded-full"
                    onClick={() => removeUploadedFile(index)}
                  >
                    <X className="h-3 w-3" />
                  </Button>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      <div className="border-t p-4">
        <form onSubmit={handleSubmit} className="mx-auto flex max-w-3xl gap-2">
          <TooltipProvider>
            <Tooltip>
              <TooltipTrigger asChild>
                <Button
                  type="button"
                  variant="outline"
                  size="icon"
                  onClick={() => fileInputRef.current?.click()}
                  disabled={isUploading}
                >
                  <Paperclip className="h-4 w-4" />
                  <input
                    type="file"
                    ref={fileInputRef}
                    className="hidden"
                    multiple
                    onChange={handleFileChange}
                    accept="image/*,.pdf,.nii,.dicom,.eeg,.csv"
                  />
                </Button>
              </TooltipTrigger>
              <TooltipContent>Upload files</TooltipContent>
            </Tooltip>
          </TooltipProvider>

          <Input
            placeholder="Ask about brain data, visualizations, or request analysis..."
            value={input}
            onChange={(e) => setInput(e.target.value)}
            className="flex-1"
            disabled={isUploading}
          />

          <TooltipProvider>
            <Tooltip>
              <TooltipTrigger asChild>
                <Button type="submit" disabled={isUploading || (!input.trim() && !uploadedFiles?.length)}>
                  <Send className="h-4 w-4" />
                </Button>
              </TooltipTrigger>
              <TooltipContent>Send message</TooltipContent>
            </Tooltip>
          </TooltipProvider>
        </form>
      </div>
    </div>
  )
}
