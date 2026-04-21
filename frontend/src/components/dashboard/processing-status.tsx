'use client'

import { Progress } from "@/components/ui/progress"
import { useProcessingJobs } from "@/hooks/use-api"
import { format } from "date-fns"

export function ProcessingStatus() {
  const { data: jobs, loading, error } = useProcessingJobs()

  if (loading) {
    return <div className="text-sm text-muted-foreground">Loading processing jobs...</div>
  }

  if (error) {
    return <div className="text-sm text-red-500">Error loading processing jobs: {error}</div>
  }

  if (!jobs || jobs.length === 0) {
    return <div className="text-sm text-muted-foreground">No processing jobs currently running</div>
  }

  return (
    <div className="space-y-4">
      {jobs.map((job: any) => (
        <div key={job.id} className="space-y-2">
          <div className="flex justify-between text-sm">
            <span>{job.title || 'Processing Job'}</span>
            <span className="text-muted-foreground">{job.progress || 0}%</span>
          </div>
          <Progress value={job.progress || 0} className="h-2" />
          <div className="flex justify-between text-xs text-muted-foreground">
            <span>{job.patientId || 'Unknown Patient'}</span>
            <span>
              {job.estimatedCompletion 
                ? `Est: ${format(new Date(job.estimatedCompletion), 'HH:mm')}`
                : 'Calculating...'
              }
            </span>
          </div>
        </div>
      ))}
    </div>
  )
}
