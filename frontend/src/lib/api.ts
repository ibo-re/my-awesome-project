import { getToken, removeToken } from './auth'

const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000/api/v1'

export interface ApiResponse<T> {
  data?: T
  error?: string
  message?: string
}

class ApiClient {
  private baseURL: string

  // Map frontend endpoints to backend endpoints
  private endpointMap: Record<string, string> = {
    '/signup': '/users/signup',
    '/login/access-token': '/users/login/access-token',
  }

  constructor(baseURL: string) {
    this.baseURL = baseURL
  }

  private mapEndpoint(endpoint: string): string {
    // Check if there's a mapping for this endpoint
    return this.endpointMap[endpoint] || endpoint
  }

  private async request<T>(
    endpoint: string,
    options: RequestInit = {}
  ): Promise<ApiResponse<T>> {
    // Map the endpoint to the backend URL structure
    const mappedEndpoint = this.mapEndpoint(endpoint)
    const url = `${this.baseURL}${mappedEndpoint}`
    const token = getToken()

    const config: RequestInit = {
      headers: {
        'Content-Type': 'application/json',
        ...options.headers,
      },
      ...options,
    }

    // Add authorization header if token exists
    if (token) {
      config.headers = {
        ...config.headers,
        Authorization: `Bearer ${token}`,
      }
    }

    try {
      const response = await fetch(url, config)

      // Handle 401 unauthorized - remove invalid token
      if (response.status === 401) {
        removeToken()
        // Redirect to login page
        if (typeof window !== 'undefined') {
          window.location.href = '/login'
        }
        return { error: 'Unauthorized' }
      }

      // Handle 204 No Content (successful delete with no response body)
      if (response.status === 204) {
        return { data: null as T }
      }

      const data = await response.json()

      if (!response.ok) {
        // Handle validation errors (422) - extract error messages from detail array
        if (response.status === 422 && Array.isArray(data.detail)) {
          const errorMessages = data.detail.map((err: any) => err.msg).join(', ')
          return { error: errorMessages }
        }
        // Handle string detail or general errors
        return { error: data.detail || data.message || 'Request failed' }
      }

      return { data }
    } catch (error) {
      console.error('API request failed:', error)
      return { error: 'Network error or server unavailable' }
    }
  }

  // Authentication endpoints
  async signup(userData: {
    email: string
    password: string
    username: string
    first_name?: string
    last_name?: string
  }): Promise<ApiResponse<any>> {
    return this.request('/signup', {
      method: 'POST',
      body: JSON.stringify(userData),
    })
  }

  async login(email: string, password: string): Promise<ApiResponse<{ access_token: string; token_type: string }>> {
    const formData = new FormData()
    formData.append('username', email)
    formData.append('password', password)

    return this.request('/login/access-token', {
      method: 'POST',
      headers: {}, // Remove Content-Type to let browser set it for FormData
      body: formData,
    })
  }

  async getCurrentUser(): Promise<ApiResponse<any>> {
    return this.request('/users/me')
  }

  async updateCurrentUser(userData: any): Promise<ApiResponse<any>> {
    return this.request('/users/me', {
      method: 'PUT',
      body: JSON.stringify(userData),
    })
  }

  async requestPasswordReset(email: string): Promise<ApiResponse<{ msg: string }>> {
    return this.request('/users/reset-password', {
      method: 'POST',
      body: JSON.stringify({ email }),
    })
  }

  async resetPasswordWithToken(token: string, newPassword: string): Promise<ApiResponse<{ msg: string }>> {
    return this.request(`/users/reset-password/${token}`, {
      method: 'POST',
      body: JSON.stringify({ new_password: newPassword }),
    })
  }

  // Users endpoints
  async getUsers(skip: number = 0, limit: number = 100): Promise<ApiResponse<any[]>> {
    return this.request(`/users?skip=${skip}&limit=${limit}`)
  }

  async createUser(userData: any): Promise<ApiResponse<any>> {
    return this.request('/users', {
      method: 'POST',
      body: JSON.stringify(userData),
    })
  }

  async getUser(userId: string): Promise<ApiResponse<any>> {
    return this.request(`/users/${userId}`)
  }

  async updateUser(userId: string, userData: any): Promise<ApiResponse<any>> {
    return this.request(`/users/${userId}`, {
      method: 'PUT',
      body: JSON.stringify(userData),
    })
  }

  async deleteUser(userId: string): Promise<ApiResponse<void>> {
    return this.request(`/users/${userId}`, {
      method: 'DELETE',
    })
  }

  // Patients endpoints
  async getPatients(params?: {
    skip?: number
    limit?: number
    search?: string
    gender?: string
  }): Promise<ApiResponse<any[]>> {
    const queryParams = new URLSearchParams()
    if (params?.skip !== undefined) queryParams.append('skip', params.skip.toString())
    if (params?.limit !== undefined) queryParams.append('limit', params.limit.toString())
    if (params?.search) queryParams.append('search', params.search)
    if (params?.gender) queryParams.append('gender', params.gender)

    const queryString = queryParams.toString()
    return this.request(`/patients${queryString ? `?${queryString}` : ''}`)
  }

  async createPatient(patientData: any): Promise<ApiResponse<any>> {
    return this.request('/patients', {
      method: 'POST',
      body: JSON.stringify(patientData),
    })
  }

  async getPatient(patientId: string | number): Promise<ApiResponse<any>> {
    return this.request(`/patients/${patientId}`)
  }

  async updatePatient(patientId: string | number, patientData: any): Promise<ApiResponse<any>> {
    return this.request(`/patients/${patientId}`, {
      method: 'PUT',
      body: JSON.stringify(patientData),
    })
  }

  async deletePatient(patientId: string | number): Promise<ApiResponse<void>> {
    return this.request(`/patients/${patientId}`, {
      method: 'DELETE',
    })
  }

  async getPatientStatistics(): Promise<ApiResponse<any>> {
    return this.request('/patients/statistics/summary')
  }

  // Upload endpoints
  async uploadFile(file: File, additionalData?: any): Promise<ApiResponse<any>> {
    const formData = new FormData()
    formData.append('file', file)
    
    if (additionalData) {
      Object.keys(additionalData).forEach(key => {
        formData.append(key, additionalData[key])
      })
    }

    return this.request('/upload', {
      method: 'POST',
      headers: {}, // Remove Content-Type to let browser set it for FormData
      body: formData,
    })
  }

  async getUploads(skip: number = 0, limit: number = 100): Promise<ApiResponse<any[]>> {
    return this.request(`/upload?skip=${skip}&limit=${limit}`)
  }

  async getUpload(uploadId: string): Promise<ApiResponse<any>> {
    return this.request(`/upload/${uploadId}`)
  }

  async deleteUpload(uploadId: string): Promise<ApiResponse<void>> {
    return this.request(`/upload/${uploadId}`, {
      method: 'DELETE',
    })
  }

  // Processing endpoints
  async getProcessingJobs(skip: number = 0, limit: number = 100): Promise<ApiResponse<any[]>> {
    return this.request(`/processing?skip=${skip}&limit=${limit}`)
  }

  async startProcessingJob(data: {
    uploadId: string
    processingType: string
    parameters?: any
  }): Promise<ApiResponse<any>> {
    return this.request('/processing', {
      method: 'POST',
      body: JSON.stringify(data),
    })
  }

  async getProcessingJob(jobId: string): Promise<ApiResponse<any>> {
    return this.request(`/processing/${jobId}`)
  }

  async cancelProcessingJob(jobId: string): Promise<ApiResponse<void>> {
    return this.request(`/processing/${jobId}`, {
      method: 'DELETE',
    })
  }

  // Reports endpoints
  async getReports(skip: number = 0, limit: number = 100): Promise<ApiResponse<any[]>> {
    return this.request(`/reports?skip=${skip}&limit=${limit}`)
  }

  async createReport(reportData: any): Promise<ApiResponse<any>> {
    return this.request('/reports', {
      method: 'POST',
      body: JSON.stringify(reportData),
    })
  }

  async getReport(reportId: string): Promise<ApiResponse<any>> {
    return this.request(`/reports/${reportId}`)
  }

  async updateReport(reportId: string, reportData: any): Promise<ApiResponse<any>> {
    return this.request(`/reports/${reportId}`, {
      method: 'PUT',
      body: JSON.stringify(reportData),
    })
  }

  async deleteReport(reportId: string): Promise<ApiResponse<void>> {
    return this.request(`/reports/${reportId}`, {
      method: 'DELETE',
    })
  }

  // Health check
  async healthCheck(): Promise<ApiResponse<any>> {
    return this.request('/health')
  }

  // Multimodal MRI Upload and Prediction endpoints
  async uploadMRI(file: File, patientId?: string): Promise<ApiResponse<{
    id: string
    filename: string
    patient_id?: string
    file_path: string
  }>> {
    const formData = new FormData()
    formData.append('file', file)
    if (patientId) {
      formData.append('patient_id', patientId)
    }

    return this.request('/upload/mri', {
      method: 'POST',
      headers: {}, // Remove Content-Type to let browser set it for FormData
      body: formData,
    })
  }

  async multimodalHealthCheck(): Promise<ApiResponse<{
    status: string
    model_loaded: boolean
    service: string
  }>> {
    return this.request('/multimodal/health')
  }

  async multimodalPredict(text: string, imagePath: string, returnEmbeddings?: boolean): Promise<ApiResponse<{
    prediction: number
    diagnosis: string
    probabilities: { CN: number; MCI: number; AD: number }
    confidence: number
    label_map: { CN: number; MCI: number; AD: number }
    embeddings?: any
  }>> {
    return this.request('/multimodal/predict', {
      method: 'POST',
      body: JSON.stringify({
        text,
        image_path: imagePath,
        return_embeddings: returnEmbeddings || false
      }),
    })
  }

  async getMultimodalModelInfo(): Promise<ApiResponse<{
    loaded: boolean
    device: string
    embedding_dim: number
    fusion_strategy: string
    image_size: number[]
    max_text_length: number
    label_names: string[]
    num_classes: number
  }>> {
    return this.request('/multimodal/model/info')
  }

  // Roles endpoints
  async getAllRoles(): Promise<ApiResponse<any[]>> {
    return this.request('/roles')
  }

  async getUserRoles(userId: string): Promise<ApiResponse<any[]>> {
    return this.request(`/roles/users/${userId}`)
  }

  async assignRoleToUser(userId: string, roleName: string): Promise<ApiResponse<any>> {
    return this.request(`/roles/users/${userId}`, {
      method: 'POST',
      body: JSON.stringify({ role_name: roleName }),
    })
  }

  async removeRoleFromUser(userId: string, roleId: number): Promise<ApiResponse<any>> {
    return this.request(`/roles/users/${userId}/${roleId}`, {
      method: 'DELETE',
    })
  }

  async getAllUsersWithRoles(skip: number = 0, limit: number = 100): Promise<ApiResponse<any[]>> {
    return this.request(`/roles/users-with-roles?skip=${skip}&limit=${limit}`)
  }
}

// Create and export a singleton instance
export const apiClient = new ApiClient(API_BASE_URL)

// Export the class for testing or custom instances
export { ApiClient }