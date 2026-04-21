"use client"

import { useState } from "react"
import { PlusCircle, MessageSquare, X, Trash2 } from "lucide-react"
import { Button } from "@/components/ui/button"
import { ScrollArea } from "@/components/ui/scroll-area"
import { cn } from "@/lib/utils"
import type { ConversationType } from "./brain-assistant-interface"

interface BrainAssistantSidebarProps {
  conversations: ConversationType[]
  activeConversationId: string
  onSelectConversation: (id: string) => void
  onNewConversation: () => void
  onDeleteConversation: (id: string) => void
  isMobileOpen: boolean
  onMobileClose: () => void
}

export function BrainAssistantSidebar({
  conversations,
  activeConversationId,
  onSelectConversation,
  onNewConversation,
  onDeleteConversation,
  isMobileOpen,
  onMobileClose,
}: BrainAssistantSidebarProps) {
  const [hoveredConversationId, setHoveredConversationId] = useState<string | null>(null)

  // Format the date to a readable string
  const formatDate = (date: Date) => {
    const now = new Date()
    const diff = now.getTime() - date.getTime()
    const diffDays = Math.floor(diff / (1000 * 60 * 60 * 24))

    if (diffDays === 0) {
      return "Today"
    } else if (diffDays === 1) {
      return "Yesterday"
    } else if (diffDays < 7) {
      return `${diffDays} days ago`
    } else {
      return date.toLocaleDateString()
    }
  }

  // Group conversations by date
  const groupedConversations = conversations.reduce(
    (groups, conversation) => {
      const dateKey = formatDate(conversation.updatedAt)
      if (!groups[dateKey]) {
        groups[dateKey] = []
      }
      groups[dateKey].push(conversation)
      return groups
    },
    {} as Record<string, ConversationType[]>,
  )

  return (
    <>
      {/* Mobile overlay */}
      {isMobileOpen && (
        <div className="fixed inset-0 z-40 bg-background/80 backdrop-blur-sm md:hidden" onClick={onMobileClose} />
      )}

      {/* Sidebar */}
      <div
        className={cn(
          "fixed inset-y-0 left-0 z-50 w-80 border-r bg-background transition-transform duration-300 ease-in-out md:relative md:translate-x-0",
          isMobileOpen ? "translate-x-0" : "-translate-x-full",
        )}
      >
        <div className="flex h-full flex-col">
          <div className="flex items-center justify-between border-b px-4 py-3">
            <h2 className="text-lg font-semibold">Brain Assistant</h2>
            <Button variant="ghost" size="icon" onClick={onMobileClose} className="md:hidden">
              <X className="h-5 w-5" />
            </Button>
          </div>

          <div className="p-4">
            <Button onClick={onNewConversation} className="w-full justify-start gap-2">
              <PlusCircle className="h-4 w-4" />
              New conversation
            </Button>
          </div>

          <ScrollArea className="flex-1 px-2">
            {Object.entries(groupedConversations).map(([dateGroup, convs]) => (
              <div key={dateGroup} className="mb-4">
                <h3 className="mb-1 px-2 text-xs font-medium text-muted-foreground">{dateGroup}</h3>
                <div className="space-y-1">
                  {convs.map((conversation) => (
                    <div
                      key={conversation.id}
                      className="relative"
                      onMouseEnter={() => setHoveredConversationId(conversation.id)}
                      onMouseLeave={() => setHoveredConversationId(null)}
                    >
                      <Button
                        variant={activeConversationId === conversation.id ? "secondary" : "ghost"}
                        className="w-full justify-start truncate pr-8 text-left"
                        onClick={() => onSelectConversation(conversation.id)}
                      >
                        <MessageSquare className="mr-2 h-4 w-4 shrink-0" />
                        <span className="truncate">{conversation.title}</span>
                      </Button>
                      {(hoveredConversationId === conversation.id || activeConversationId === conversation.id) && (
                        <Button
                          variant="ghost"
                          size="icon"
                          className="absolute right-1 top-1/2 h-6 w-6 -translate-y-1/2"
                          onClick={(e) => {
                            e.stopPropagation()
                            onDeleteConversation(conversation.id)
                          }}
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </Button>
                      )}
                    </div>
                  ))}
                </div>
              </div>
            ))}
          </ScrollArea>

          <div className="border-t p-4">
            <div className="text-xs text-muted-foreground">
              <p>Brain Assistant v1.0</p>
              <p>© 2023 MedViz</p>
            </div>
          </div>
        </div>
      </div>
    </>
  )
}
