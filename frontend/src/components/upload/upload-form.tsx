"use client"

import type React from "react"

import { useState } from "react"
import { FileUp, X, AlertCircle } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import { Progress } from "@/components/ui/progress"
import { useToast } from "@/hooks/use-toast"
import { apiClient } from "@/lib/api"

export function UploadForm() {
  const { toast } = useToast()
  const [files, setFiles] = useState<File[]>([])
  const [uploading, setUploading] = useState(false)
  const [progress, setProgress] = useState(0)
  const [patientId, setPatientId] = useState("")
  const [dataType, setDataType] = useState("")
  const [error, setError] = useState<string | null>(null)

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files) {
      const newFiles = Array.from(e.target.files)
      setFiles([...files, ...newFiles])
      setError(null)
    }
  }

  const removeFile = (index: number) => {
    const newFiles = [...files]
    newFiles.splice(index, 1)
    setFiles(newFiles)
  }

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()

    if (files.length === 0) {
      setError("Please select at least one file to upload")
      return
    }

    if (!patientId) {
      setError("Please enter a patient ID")
      return
    }

    if (!dataType) {
      setError("Please select a data type")
      return
    }

    setUploading(true)
    setProgress(0)
    setError(null)

    try {
      // Upload files one by one (or implement batch upload if backend supports it)
      for (let i = 0; i < files.length; i++) {
        const file = files[i]
        setProgress(Math.round((i / files.length) * 80)) // Reserve 20% for final processing
        
        const response = await apiClient.uploadFile(file, {
          patientId,
          dataType,
          description: `${dataType} data for patient ${patientId}`
        })

        if (response.error) {
          throw new Error(response.error)
        }
      }

      setProgress(100)
      toast({
        title: "Upload Complete",
        description: `Successfully uploaded ${files.length} files for patient ${patientId}`,
      })

      // Reset form
      setFiles([])
      setPatientId("")
      setDataType("")
      setProgress(0)

    } catch (error) {
      console.error('Upload error:', error)
      setError(error instanceof Error ? error.message : 'Upload failed')
      toast({
        title: "Upload Failed",
        description: "There was an error uploading your files. Please try again.",
        variant: "destructive"
      })
    } finally {
      setUploading(false)
    }
  }

  return (
    <form onSubmit={handleSubmit} className="space-y-6">
      {error && (
        <Alert variant="destructive">
          <AlertCircle className="h-4 w-4" />
          <AlertTitle>Error</AlertTitle>
          <AlertDescription>{error}</AlertDescription>
        </Alert>
      )}

      <div className="space-y-2">
        <Label htmlFor="patient-id">Patient ID</Label>
        <Input
          id="patient-id"
          placeholder="Enter patient ID"
          value={patientId}
          onChange={(e) => setPatientId(e.target.value)}
          disabled={uploading}
        />
      </div>

      <div className="space-y-2">
        <Label htmlFor="data-type">Data Type</Label>
        <Select value={dataType} onValueChange={setDataType} disabled={uploading}>
          <SelectTrigger id="data-type">
            <SelectValue placeholder="Select data type" />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value="mri">MRI Scan</SelectItem>
            <SelectItem value="eeg">EEG Data</SelectItem>
            <SelectItem value="neural">Neural Recording</SelectItem>
            <SelectItem value="other">Other</SelectItem>
          </SelectContent>
        </Select>
      </div>

      <div className="space-y-2">
        <Label htmlFor="file-upload">Upload Files</Label>
        <div className="flex items-center gap-2">
          <Input
            id="file-upload"
            type="file"
            multiple
            onChange={handleFileChange}
            className="hidden"
            disabled={uploading}
          />
          <Button
            type="button"
            variant="outline"
            onClick={() => document.getElementById("file-upload")?.click()}
            disabled={uploading}
            className="w-full"
          >
            <FileUp className="mr-2 h-4 w-4" />
            Select Files
          </Button>
        </div>
      </div>

      {files.length > 0 && (
        <div className="rounded-md border p-4">
          <h3 className="mb-2 text-sm font-medium">Selected Files ({files.length})</h3>
          <div className="space-y-2 max-h-40 overflow-auto">
            {files.map((file, index) => (
              <div key={index} className="flex items-center justify-between text-sm">
                <div className="truncate flex-1">{file.name}</div>
                <div className="text-muted-foreground ml-2">{(file.size / 1024).toFixed(1)} KB</div>
                <Button
                  type="button"
                  variant="ghost"
                  size="icon"
                  onClick={() => removeFile(index)}
                  disabled={uploading}
                  className="ml-2 h-6 w-6"
                >
                  <X className="h-4 w-4" />
                </Button>
              </div>
            ))}
          </div>
        </div>
      )}

      {uploading && (
        <div className="space-y-2">
          <div className="flex justify-between text-sm">
            <span>Uploading...</span>
            <span>{progress}%</span>
          </div>
          <Progress value={progress} className="h-2" />
        </div>
      )}

      <div className="flex justify-end">
        <Button type="submit" disabled={uploading}>
          {uploading ? (
            <>Processing...</>
          ) : (
            <>
              <FileUp className="mr-2 h-4 w-4" />
              Upload Files
            </>
          )}
        </Button>
      </div>
    </form>
  )
}
