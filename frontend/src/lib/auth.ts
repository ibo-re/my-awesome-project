const TOKEN_KEY = 'access_token'
const TOKEN_TYPE_KEY = 'token_type'

export interface TokenData {
  access_token: string
  token_type: string
}

/**
 * Store authentication token in localStorage and cookies
 */
export function setToken(tokenData: TokenData): void {
  if (typeof window !== 'undefined') {
    // Store in localStorage for client-side access
    localStorage.setItem(TOKEN_KEY, tokenData.access_token)
    localStorage.setItem(TOKEN_TYPE_KEY, tokenData.token_type)

    // Also store in cookies for server-side middleware access
    // Set cookie to expire in 8 days (matching backend token expiration)
    const expiryDate = new Date()
    expiryDate.setDate(expiryDate.getDate() + 8)
    document.cookie = `${TOKEN_KEY}=${tokenData.access_token}; path=/; expires=${expiryDate.toUTCString()}; SameSite=Lax`
    document.cookie = `${TOKEN_TYPE_KEY}=${tokenData.token_type}; path=/; expires=${expiryDate.toUTCString()}; SameSite=Lax`
  }
}

/**
 * Get authentication token from localStorage
 */
export function getToken(): string | null {
  if (typeof window !== 'undefined') {
    return localStorage.getItem(TOKEN_KEY)
  }
  return null
}

/**
 * Get token type from localStorage
 */
export function getTokenType(): string | null {
  if (typeof window !== 'undefined') {
    return localStorage.getItem(TOKEN_TYPE_KEY)
  }
  return null
}

/**
 * Remove authentication token from localStorage and cookies
 */
export function removeToken(): void {
  if (typeof window !== 'undefined') {
    // Remove from localStorage
    localStorage.removeItem(TOKEN_KEY)
    localStorage.removeItem(TOKEN_TYPE_KEY)

    // Remove from cookies by setting expiry to past date
    document.cookie = `${TOKEN_KEY}=; path=/; expires=Thu, 01 Jan 1970 00:00:00 GMT`
    document.cookie = `${TOKEN_TYPE_KEY}=; path=/; expires=Thu, 01 Jan 1970 00:00:00 GMT`
  }
}

/**
 * Check if user is authenticated
 */
export function isAuthenticated(): boolean {
  return getToken() !== null
}

/**
 * Decode JWT token payload (without verification)
 * Note: This is for client-side display purposes only
 */
export function decodeToken(token: string): any {
  try {
    const base64Url = token.split('.')[1]
    const base64 = base64Url.replace(/-/g, '+').replace(/_/g, '/')
    const jsonPayload = decodeURIComponent(
      atob(base64)
        .split('')
        .map(c => '%' + ('00' + c.charCodeAt(0).toString(16)).slice(-2))
        .join('')
    )
    return JSON.parse(jsonPayload)
  } catch (error) {
    console.error('Error decoding token:', error)
    return null
  }
}

/**
 * Check if token is expired
 */
export function isTokenExpired(): boolean {
  const token = getToken()
  if (!token) return true

  const decoded = decodeToken(token)
  if (!decoded || !decoded.exp) return true

  const currentTime = Date.now() / 1000
  return decoded.exp < currentTime
}

/**
 * Get user information from token
 */
export function getUserFromToken(): any {
  const token = getToken()
  if (!token) return null

  const decoded = decodeToken(token)
  return decoded
}