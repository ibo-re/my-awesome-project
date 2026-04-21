'use client'

import { useState, useEffect } from 'react'
import { apiClient, ApiResponse } from '@/lib/api'

export function useApi<T>(
  fetchFunction: () => Promise<ApiResponse<T>>,
  dependencies: any[] = []
) {
  const [data, setData] = useState<T | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    const fetchData = async () => {
      try {
        setLoading(true)
        setError(null)
        const response = await fetchFunction()
        
        if (response.data) {
          setData(response.data)
        } else {
          setError(response.error || 'Failed to fetch data')
        }
      } catch (err) {
        setError('Network error')
      } finally {
        setLoading(false)
      }
    }

    fetchData()
  }, dependencies)

  const refetch = async () => {
    try {
      setLoading(true)
      setError(null)
      const response = await fetchFunction()
      
      if (response.data) {
        setData(response.data)
      } else {
        setError(response.error || 'Failed to fetch data')
      }
    } catch (err) {
      setError('Network error')
    } finally {
      setLoading(false)
    }
  }

  return { data, loading, error, refetch }
}

// Specific hooks for common API calls
export function useProcessingJobs() {
  return useApi(() => apiClient.getProcessingJobs())
}

export function useReports() {
  return useApi(() => apiClient.getReports())
}

export function useUploads() {
  return useApi(() => apiClient.getUploads())
}

export function useUsers() {
  return useApi(() => apiClient.getUsers())
}