'use client'

import { useState } from 'react'
import { apiClient } from '@/lib/api'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Alert, AlertDescription } from '@/components/ui/alert'
import { Lock, CheckCircle2, AlertCircle } from 'lucide-react'

export function PasswordForm() {
  const [formData, setFormData] = useState({
    new_password: '',
    confirm_password: '',
  })
  const [error, setError] = useState('')
  const [success, setSuccess] = useState(false)
  const [isLoading, setIsLoading] = useState(false)
  const [validationErrors, setValidationErrors] = useState<string[]>([])

  const validatePassword = (password: string): string[] => {
    const errors: string[] = []

    if (password.length < 8) {
      errors.push('At least 8 characters')
    }
    if (!/[a-z]/.test(password)) {
      errors.push('One lowercase letter')
    }
    if (!/[A-Z]/.test(password)) {
      errors.push('One uppercase letter')
    }
    if (!/\d/.test(password)) {
      errors.push('One digit')
    }
    if (!/[!@#$%^&*()\-_=+\[\]{}|;:,.<>?]/.test(password)) {
      errors.push('One special character (!@#$%^&*()-_=+[]{}|;:,.<>?)')
    }

    return errors
  }

  const handleChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const { name, value } = e.target
    setFormData(prev => ({ ...prev, [name]: value }))
    setError('')
    setSuccess(false)

    // Validate new password as user types
    if (name === 'new_password') {
      const errors = validatePassword(value)
      setValidationErrors(errors)
    }
  }

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    setError('')
    setSuccess(false)
    setIsLoading(true)

    try {
      // Client-side validation
      if (!formData.new_password) {
        setError('New password is required')
        setIsLoading(false)
        return
      }

      if (formData.new_password !== formData.confirm_password) {
        setError('Passwords do not match')
        setIsLoading(false)
        return
      }

      // Validate new password strength
      const errors = validatePassword(formData.new_password)
      if (errors.length > 0) {
        setError('Password does not meet requirements')
        setIsLoading(false)
        return
      }

      // Update password via API
      const result = await apiClient.updateCurrentUser({
        password: formData.new_password,
      })

      if (result.error) {
        setError(result.error)
      } else if (result.data) {
        setSuccess(true)
        // Clear form
        setFormData({
          new_password: '',
          confirm_password: '',
        })
        setValidationErrors([])

        // Clear success message after 3 seconds
        setTimeout(() => setSuccess(false), 3000)
      }
    } catch (err: any) {
      setError(err.message || 'Failed to update password')
    } finally {
      setIsLoading(false)
    }
  }

  return (
    <form onSubmit={handleSubmit} className="space-y-4">
      {error && (
        <Alert variant="destructive">
          <AlertCircle className="h-4 w-4" />
          <AlertDescription>{error}</AlertDescription>
        </Alert>
      )}

      {success && (
        <Alert className="border-green-500 bg-green-50 text-green-900 dark:bg-green-950 dark:text-green-100">
          <CheckCircle2 className="h-4 w-4 text-green-600 dark:text-green-400" />
          <AlertDescription>Password updated successfully!</AlertDescription>
        </Alert>
      )}

      <div className="space-y-2">
        <Label htmlFor="new_password">New Password</Label>
        <div className="relative">
          <Lock className="absolute left-3 top-1/2 -translate-y-1/2 h-4 w-4 text-gray-400" />
          <Input
            id="new_password"
            name="new_password"
            type="password"
            value={formData.new_password}
            onChange={handleChange}
            disabled={isLoading}
            placeholder="Enter new password"
            className="pl-10"
            required
          />
        </div>
        {formData.new_password && validationErrors.length > 0 && (
          <div className="text-sm text-muted-foreground space-y-1">
            <p className="font-medium">Password must contain:</p>
            <ul className="space-y-1 ml-4">
              {validationErrors.map((error, index) => (
                <li key={index} className="text-red-600 dark:text-red-400 flex items-center gap-2">
                  <span className="h-1 w-1 bg-red-600 dark:bg-red-400 rounded-full"></span>
                  {error}
                </li>
              ))}
            </ul>
          </div>
        )}
      </div>

      <div className="space-y-2">
        <Label htmlFor="confirm_password">Confirm New Password</Label>
        <div className="relative">
          <Lock className="absolute left-3 top-1/2 -translate-y-1/2 h-4 w-4 text-gray-400" />
          <Input
            id="confirm_password"
            name="confirm_password"
            type="password"
            value={formData.confirm_password}
            onChange={handleChange}
            disabled={isLoading}
            placeholder="Confirm new password"
            className="pl-10"
            required
          />
        </div>
      </div>

      <div className="bg-blue-50 dark:bg-blue-950 border border-blue-200 dark:border-blue-800 rounded-lg p-4">
        <h4 className="text-sm font-medium text-blue-900 dark:text-blue-100 mb-2">
          Password Requirements
        </h4>
        <ul className="text-sm text-blue-700 dark:text-blue-300 space-y-1">
          <li className="flex items-center gap-2">
            <span className="h-1 w-1 bg-blue-600 dark:bg-blue-400 rounded-full"></span>
            Minimum 8 characters long
          </li>
          <li className="flex items-center gap-2">
            <span className="h-1 w-1 bg-blue-600 dark:bg-blue-400 rounded-full"></span>
            Contains uppercase and lowercase letters
          </li>
          <li className="flex items-center gap-2">
            <span className="h-1 w-1 bg-blue-600 dark:bg-blue-400 rounded-full"></span>
            Contains at least one number
          </li>
          <li className="flex items-center gap-2">
            <span className="h-1 w-1 bg-blue-600 dark:bg-blue-400 rounded-full"></span>
            Contains at least one special character
          </li>
        </ul>
      </div>

      <div className="flex justify-end pt-4">
        <Button
          type="submit"
          disabled={isLoading || validationErrors.length > 0}
          className="w-full md:w-auto"
        >
          {isLoading ? (
            <span className="flex items-center gap-2">
              <div className="h-4 w-4 border-2 border-white/30 border-t-white rounded-full animate-spin"></div>
              Updating...
            </span>
          ) : (
            'Update Password'
          )}
        </Button>
      </div>
    </form>
  )
}
