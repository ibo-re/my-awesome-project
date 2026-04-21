'use client';

import React, { useState, useRef, useEffect } from 'react';
import { Button } from '@/components/ui/button';
import { Textarea } from '@/components/ui/textarea';
import { Avatar, AvatarFallback } from '@/components/ui/avatar';
import { ScrollArea } from '@/components/ui/scroll-area';
import { Card } from '@/components/ui/card';
import { Badge } from '@/components/ui/badge';
import {
  Brain,
  User,
  Send,
  Activity,
  Sparkles,
  Zap,
  MessageCircle,
  Paperclip,
  X,
  ImageIcon,
  File
} from 'lucide-react';
import { ChatMessage } from './BrainAssistantLayout';
import ReactMarkdown from 'react-markdown';
import { cn } from '@/lib/utils';

interface ChatPanelProps {
  messages: ChatMessage[];
  onSendMessage: (content: string) => void;
  isConnected: boolean;
  hasActiveSimulation: boolean;
}

export function ChatPanel({
  messages,
  onSendMessage,
  isConnected,
  hasActiveSimulation
}: ChatPanelProps) {
  const [input, setInput] = useState('');
  const [isTyping, setIsTyping] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [uploadedFile, setUploadedFile] = useState<{name: string, path: string, type: string} | null>(null);
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  // Auto-scroll to bottom when new messages arrive
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  const handleSubmit = async () => {
    if ((input.trim() || uploadedFile) && isConnected) {
      // If there's an uploaded MRI file, trigger multimodal prediction
      if (uploadedFile) {
        const clinicalText = input.trim() || "Patient MRI scan for analysis.";

        // Send analysis message
        onSendMessage(`🔬 Analyzing MRI: ${uploadedFile.name}\n\nClinical Notes: ${clinicalText}`);

        // Call multimodal prediction API
        try {
          const { apiClient } = await import('@/lib/api');
          const response = await apiClient.multimodalPredict(clinicalText, uploadedFile.path);

          if (response.data) {
            const { diagnosis, confidence, probabilities } = response.data;
            const resultMessage = `## 🧠 Multimodal Alzheimer's Disease Analysis\n\n**Diagnosis: ${diagnosis}**\n**Confidence: ${(confidence * 100).toFixed(1)}%**\n\n### Class Probabilities:\n- **CN (Cognitively Normal):** ${(probabilities.CN * 100).toFixed(1)}%\n- **MCI (Mild Cognitive Impairment):** ${(probabilities.MCI * 100).toFixed(1)}%\n- **AD (Alzheimer's Disease):** ${(probabilities.AD * 100).toFixed(1)}%\n\n*Analysis performed using ClinicalBERT + 3D ResNet multimodal fusion*`;
            onSendMessage(resultMessage);
          } else {
            onSendMessage(`❌ Analysis failed: ${response.error || 'Unknown error'}`);
          }
        } catch (error) {
          onSendMessage(`❌ Analysis error: ${error}`);
        }

        // Clear upload
        setUploadedFile(null);
      } else {
        onSendMessage(input.trim());
      }

      setInput('');
      // Reset textarea height
      if (textareaRef.current) {
        textareaRef.current.style.height = 'auto';
      }
    }
  };

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    setIsUploading(true);
    setUploadProgress(0);

    try {
      const { apiClient } = await import('@/lib/api');
      setUploadProgress(30);
      const response = await apiClient.uploadMRI(file);

      if (response.error || !response.data) {
        alert(`Upload failed: ${response.error || 'Unknown error'}`);
        setIsUploading(false);
        return;
      }

      setUploadProgress(100);
      setUploadedFile({
        name: file.name,
        path: response.data.file_path,
        type: file.type
      });
      setIsUploading(false);
    } catch (error) {
      alert(`Upload error: ${error}`);
      setIsUploading(false);
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSubmit();
    }
  };

  // Auto-resize textarea
  const handleTextareaChange = (e: React.ChangeEvent<HTMLTextAreaElement>) => {
    setInput(e.target.value);
    const textarea = e.target;
    textarea.style.height = 'auto';
    textarea.style.height = `${Math.min(textarea.scrollHeight, 200)}px`;
  };

  // Quick action buttons
  const quickActions = [
    { label: 'Analyze Epilepsy Risk', icon: Zap, prompt: 'Analyze this patient\'s epilepsy risk' },
    { label: 'Run Simulation', icon: Activity, prompt: 'Run brain connectivity simulation' },
    { label: 'Compare EEG', icon: Brain, prompt: 'Compare simulated vs real EEG data' }
  ];

  return (
    <div className="flex flex-col h-full bg-background">
      {/* Header */}
      <div className="px-6 py-4 border-b bg-gradient-to-r from-primary/10 to-primary/5">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="p-2 rounded-lg bg-primary/10">
              <Brain className="w-6 h-6 text-primary" />
            </div>
            <div>
              <h1 className="text-lg font-semibold">Brain Assistant</h1>
              <div className="flex items-center gap-2">
                <div className={cn(
                  "w-2 h-2 rounded-full",
                  isConnected ? "bg-green-500" : "bg-red-500"
                )} />
                <p className="text-xs text-muted-foreground">
                  {isConnected ? 'Connected' : 'Disconnected'}
                </p>
                {hasActiveSimulation && (
                  <Badge variant="secondary" className="text-xs">
                    <Activity className="w-3 h-3 mr-1" />
                    Simulation Running
                  </Badge>
                )}
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Messages Area */}
      <ScrollArea className="flex-1 px-6 py-4">
        <div className="space-y-4">
          {messages.length === 0 ? (
            <div className="flex flex-col items-center justify-center py-12 text-center">
              <div className="p-4 rounded-full bg-primary/10 mb-4">
                <MessageCircle className="w-8 h-8 text-primary" />
              </div>
              <h3 className="text-lg font-medium mb-2">Start a Conversation</h3>
              <p className="text-sm text-muted-foreground max-w-sm">
                Ask about patient diagnostics, request brain simulations, or analyze neurological conditions.
              </p>
            </div>
          ) : (
            messages.map((msg, idx) => (
              <div
                key={idx}
                className={cn(
                  "flex gap-3",
                  msg.role === 'user' ? 'justify-end' : 'justify-start'
                )}
              >
                {msg.role === 'assistant' && (
                  <Avatar className="w-8 h-8">
                    <AvatarFallback className="bg-primary/10">
                      <Brain className="w-5 h-5 text-primary" />
                    </AvatarFallback>
                  </Avatar>
                )}

                <Card
                  className={cn(
                    "max-w-[75%] px-4 py-3",
                    msg.role === 'user'
                      ? 'bg-primary text-primary-foreground'
                      : 'bg-muted'
                  )}
                >
                  {msg.role === 'assistant' ? (
                    <div className="prose prose-sm dark:prose-invert max-w-none">
                      <ReactMarkdown>{msg.content}</ReactMarkdown>
                    </div>
                  ) : (
                    <p className="text-sm">{msg.content}</p>
                  )}

                  {/* Simulation indicator */}
                  {msg.simulationId && (
                    <div className="mt-3 pt-3 border-t border-border/50">
                      <div className="flex items-center gap-2 text-xs">
                        <Activity className="w-4 h-4 animate-pulse" />
                        <span>TVB Simulation Active</span>
                      </div>
                    </div>
                  )}

                  {/* Timestamp */}
                  {msg.timestamp && (
                    <p className="text-xs opacity-50 mt-2">
                      {new Date(msg.timestamp).toLocaleTimeString()}
                    </p>
                  )}
                </Card>

                {msg.role === 'user' && (
                  <Avatar className="w-8 h-8">
                    <AvatarFallback className="bg-secondary">
                      <User className="w-5 h-5" />
                    </AvatarFallback>
                  </Avatar>
                )}
              </div>
            ))
          )}

          {/* Typing indicator */}
          {isTyping && (
            <div className="flex gap-3 justify-start">
              <Avatar className="w-8 h-8">
                <AvatarFallback className="bg-primary/10">
                  <Brain className="w-5 h-5 text-primary" />
                </AvatarFallback>
              </Avatar>
              <Card className="px-4 py-3 bg-muted">
                <div className="flex gap-1">
                  <span className="w-2 h-2 bg-primary/50 rounded-full animate-bounce" style={{ animationDelay: '0ms' }} />
                  <span className="w-2 h-2 bg-primary/50 rounded-full animate-bounce" style={{ animationDelay: '150ms' }} />
                  <span className="w-2 h-2 bg-primary/50 rounded-full animate-bounce" style={{ animationDelay: '300ms' }} />
                </div>
              </Card>
            </div>
          )}

          <div ref={messagesEndRef} />
        </div>
      </ScrollArea>

      {/* Input Area */}
      <div className="px-6 py-4 border-t bg-background/95 backdrop-blur">
        {/* Quick Actions */}
        <div className="flex flex-wrap gap-2 mb-3">
          {quickActions.map((action, idx) => (
            <Button
              key={idx}
              variant="outline"
              size="sm"
              onClick={() => setInput(action.prompt)}
              disabled={!isConnected}
              className="text-xs"
            >
              <action.icon className="w-3 h-3 mr-1" />
              {action.label}
            </Button>
          ))}
        </div>

        {/* Uploaded File Display */}
        {uploadedFile && (
          <div className="mb-3 p-3 border rounded-lg bg-muted/50 flex items-center justify-between">
            <div className="flex items-center gap-2">
              <ImageIcon className="w-4 h-4 text-primary" />
              <span className="text-sm font-medium">{uploadedFile.name}</span>
              <Badge variant="secondary" className="text-xs">Ready for analysis</Badge>
            </div>
            <Button
              variant="ghost"
              size="sm"
              onClick={() => setUploadedFile(null)}
            >
              <X className="w-4 h-4" />
            </Button>
          </div>
        )}

        {/* Upload Progress */}
        {isUploading && (
          <div className="mb-3 p-3 border rounded-lg bg-muted/50">
            <div className="flex items-center justify-between text-sm mb-2">
              <span>Uploading MRI file...</span>
              <span>{uploadProgress}%</span>
            </div>
            <div className="w-full bg-secondary h-2 rounded-full overflow-hidden">
              <div
                className="h-full bg-primary transition-all duration-300"
                style={{ width: `${uploadProgress}%` }}
              />
            </div>
          </div>
        )}

        {/* Message Input */}
        <div className="flex gap-2">
          <Button
            variant="outline"
            size="icon"
            onClick={() => fileInputRef.current?.click()}
            disabled={!isConnected || isUploading}
            className="h-[60px] w-[60px] flex-shrink-0"
            title="Upload MRI scan"
          >
            <Paperclip className="w-5 h-5" />
            <input
              ref={fileInputRef}
              type="file"
              className="hidden"
              accept=".dcm,.nii,.nii.gz,image/*"
              onChange={handleFileUpload}
            />
          </Button>
          <Textarea
            ref={textareaRef}
            value={input}
            onChange={handleTextareaChange}
            onKeyDown={handleKeyDown}
            placeholder="Add clinical notes or ask about diagnostics..."
            className="min-h-[60px] max-h-[200px] resize-none"
            rows={2}
            disabled={!isConnected}
          />
          <Button
            onClick={handleSubmit}
            disabled={!isConnected || (!input.trim() && !uploadedFile)}
            size="icon"
            className="h-[60px] w-[60px] flex-shrink-0"
          >
            <Send className="w-5 h-5" />
          </Button>
        </div>

        {/* Helper Text */}
        <p className="text-xs text-muted-foreground mt-2">
          Press Enter to send, Shift+Enter for new line
        </p>
      </div>
    </div>
  );
}