import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { UploadForm } from "@/components/upload/upload-form"

export default function UploadPage() {
  return (
    <div className="flex flex-col gap-4 p-6">
      <div className="flex items-center justify-between">
        <h1 className="text-3xl font-bold tracking-tight">Data Upload</h1>
      </div>

      <Card>
        <CardHeader>
          <CardTitle>Upload Medical Data</CardTitle>
          <CardDescription>Upload MRI scans, EEG data, or other medical files for processing</CardDescription>
        </CardHeader>
        <CardContent>
          <UploadForm />
        </CardContent>
      </Card>
    </div>
  )
}
