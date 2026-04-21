'use client'

import { FileText, Download } from "lucide-react"
import { Button } from "@/components/ui/button"
import { useReports } from "@/hooks/use-api"
import { format } from "date-fns"

export function RecentReports() {
  const { data: reports, loading, error } = useReports()

  if (loading) {
    return <div className="text-sm text-muted-foreground">Loading reports...</div>
  }

  if (error) {
    return <div className="text-sm text-red-500">Error loading reports: {error}</div>
  }

  if (!reports || reports.length === 0) {
    return <div className="text-sm text-muted-foreground">No reports available</div>
  }

  // Show only the most recent 5 reports
  const recentReports = reports.slice(0, 5)

  return (
    <div className="space-y-4">
      {recentReports.map((report: any) => (
        <div key={report.id} className="flex items-center gap-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg border bg-muted">
            <FileText className="h-4 w-4" />
          </div>
          <div className="flex-1 space-y-1">
            <p className="text-sm font-medium">{report.title || 'Report'}</p>
            <div className="flex items-center text-xs text-muted-foreground">
              <span>{report.patient_name || 'Unknown Patient'}</span>
              <span className="mx-2">•</span>
              <span>{report.created_at ? format(new Date(report.created_at), 'MMM d, yyyy') : 'Unknown Date'}</span>
            </div>
          </div>
          <Button variant="ghost" size="icon" onClick={() => {
            // Handle download action
            console.log('Download report:', report.id)
          }}>
            <Download className="h-4 w-4" />
          </Button>
        </div>
      ))}
    </div>
  )
}
