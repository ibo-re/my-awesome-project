'use client'

import React, { createContext, useContext, useEffect, useState, ReactNode } from 'react'
import { apiClient } from '@/lib/api'
import { setToken, getToken, removeToken, isAuthenticated, isTokenExpired, TokenData } from '@/lib/auth'

export interface User {
  id: string
  email: string
  username: string
  first_name?: string
  last_name?: string
  is_active: boolean
  is_verified: boolean
  roles?: string[]
  created_at: string
  updated_at: string
}

export interface SignupData {
  email: string
  password: string
  username: string
  first_name?: string
  last_name?: string
}

interface AuthContextType {
  user: User | null
  isLoading: boolean
  isAuthenticated: boolean
  login: (email: string, password: string) => Promise<{ success: boolean; error?: string }>
  signup: (userData: SignupData) => Promise<{ success: boolean; error?: string }>
  logout: () => void
  refreshUser: () => Promise<void>
}

const AuthContext = createContext<AuthContextType | undefined>(undefined)

interface AuthProviderProps {
  children: ReactNode
}

export function AuthProvider({ children }: AuthProviderProps) {
  const [user, setUser] = useState<User | null>(null)
  const [isLoading, setIsLoading] = useState(true)

  // Check if user is authenticated and load user data
  useEffect(() => {
    const initializeAuth = async () => {
      try {
        if (isAuthenticated() && !isTokenExpired()) {
          await loadUser()
        } else {
          // Token is expired or doesn't exist
          removeToken()
        }
      } catch (error) {
        console.error('Error initializing auth:', error)
        removeToken()
      } finally {
        setIsLoading(false)
      }
    }

    initializeAuth()
  }, [])

  const loadUser = async () => {
    try {
      const response = await apiClient.getCurrentUser()
      if (response.data) {
        setUser(response.data)
      } else {
        throw new Error(response.error || 'Failed to load user')
      }
    } catch (error) {
      console.error('Error loading user:', error)
      removeToken()
      setUser(null)
    }
  }

  const signup = async (userData: SignupData): Promise<{ success: boolean; error?: string }> => {
    try {
      setIsLoading(true)
      const response = await apiClient.signup(userData)

      if (response.data) {
        // After successful signup, automatically log the user in
        const loginResponse = await apiClient.login(userData.email, userData.password)

        if (loginResponse.data) {
          const tokenData: TokenData = {
            access_token: loginResponse.data.access_token,
            token_type: loginResponse.data.token_type
          }
          setToken(tokenData)
          await loadUser()
          return { success: true }
        } else {
          return { success: false, error: 'Signup successful but login failed. Please try logging in.' }
        }
      } else {
        return { success: false, error: response.error || 'Signup failed' }
      }
    } catch (error) {
      console.error('Signup error:', error)
      return { success: false, error: 'Network error or server unavailable' }
    } finally {
      setIsLoading(false)
    }
  }

  const login = async (email: string, password: string): Promise<{ success: boolean; error?: string }> => {
    try {
      setIsLoading(true)
      const response = await apiClient.login(email, password)

      if (response.data) {
        const tokenData: TokenData = {
          access_token: response.data.access_token,
          token_type: response.data.token_type
        }
        setToken(tokenData)
        await loadUser()
        return { success: true }
      } else {
        return { success: false, error: response.error || 'Login failed' }
      }
    } catch (error) {
      console.error('Login error:', error)
      return { success: false, error: 'Network error or server unavailable' }
    } finally {
      setIsLoading(false)
    }
  }

  const logout = () => {
    removeToken()
    setUser(null)
    // Redirect to login page
    if (typeof window !== 'undefined') {
      window.location.href = '/login'
    }
  }

  const refreshUser = async () => {
    if (isAuthenticated() && !isTokenExpired()) {
      await loadUser()
    }
  }

  const value: AuthContextType = {
    user,
    isLoading,
    isAuthenticated: !!user && isAuthenticated(),
    login,
    signup,
    logout,
    refreshUser,
  }

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>
}

export function useAuth() {
  const context = useContext(AuthContext)
  if (context === undefined) {
    throw new Error('useAuth must be used within an AuthProvider')
  }
  return context
}

// HOC for protecting routes
export function withAuth<P extends object>(Component: React.ComponentType<P>) {
  return function AuthenticatedComponent(props: P) {
    const { isAuthenticated, isLoading } = useAuth()

    if (isLoading) {
      return (
        <div className="flex items-center justify-center min-h-screen">
          <div className="animate-spin rounded-full h-32 w-32 border-b-2 border-gray-900"></div>
        </div>
      )
    }

    if (!isAuthenticated) {
      if (typeof window !== 'undefined') {
        window.location.href = '/login'
      }
      return null
    }

    return <Component {...props} />
  }
}