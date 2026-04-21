'use client'

import { useState, useEffect } from 'react'
import { apiClient } from '@/lib/api'
import { useAuth } from '@/contexts/auth-context'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Alert, AlertDescription } from '@/components/ui/alert'
import { Badge } from '@/components/ui/badge'
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table"
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select"
import { Shield, X, Plus, AlertCircle, CheckCircle2, User, Mail } from 'lucide-react'

interface Role {
  id: number
  name: string
  description: string | null
}

interface UserWithRoles {
  user_id: number
  email: string
  username: string
  roles: Role[]
}

const ROLE_COLORS: Record<string, string> = {
  admin: 'bg-red-500 hover:bg-red-600 text-white border-red-600',
  doctor: 'bg-blue-500 hover:bg-blue-600 text-white border-blue-600',
  researcher: 'bg-purple-500 hover:bg-purple-600 text-white border-purple-600',
  technician: 'bg-green-500 hover:bg-green-600 text-white border-green-600',
  patient: 'bg-slate-500 hover:bg-slate-600 text-white border-slate-600',
}

const ROLE_ICONS: Record<string, string> = {
  admin: '👑',
  doctor: '🩺',
  researcher: '🔬',
  technician: '⚙️',
  patient: '👤',
}

const ROLE_DESCRIPTIONS: Record<string, string> = {
  admin: 'Full system access and user management',
  doctor: 'Access to patient data and medical reports',
  researcher: 'Access to anonymized data for research',
  technician: 'Access to upload and process medical scans',
  patient: 'View own medical records and reports',
}

export default function RolesManagementPage() {
  const { user } = useAuth()
  const [users, setUsers] = useState<UserWithRoles[]>([])
  const [availableRoles, setAvailableRoles] = useState<Role[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [success, setSuccess] = useState('')
  const [editingUser, setEditingUser] = useState<number | null>(null)
  const [selectedRole, setSelectedRole] = useState<string>('')

  useEffect(() => {
    loadData()
  }, [])

  useEffect(() => {
    if (success) {
      const timer = setTimeout(() => setSuccess(''), 3000)
      return () => clearTimeout(timer)
    }
  }, [success])

  const loadData = async () => {
    setLoading(true)
    setError('')

    try {
      const [usersResponse, rolesResponse] = await Promise.all([
        apiClient.getAllUsersWithRoles(),
        apiClient.getAllRoles()
      ])

      if (usersResponse.data) {
        setUsers(usersResponse.data)
      } else {
        setError(usersResponse.error || 'Failed to load users')
      }

      if (rolesResponse.data) {
        setAvailableRoles(rolesResponse.data)
      } else {
        setError(rolesResponse.error || 'Failed to load roles')
      }
    } catch (err) {
      setError('Failed to load data')
    } finally {
      setLoading(false)
    }
  }

  const handleAssignRole = async (userId: number, roleName: string) => {
    setError('')

    try {
      const response = await apiClient.assignRoleToUser(userId.toString(), roleName)

      if (response.data) {
        setSuccess(`Role "${roleName}" assigned successfully`)
        await loadData()
        setEditingUser(null)
        setSelectedRole('')
      } else {
        setError(response.error || 'Failed to assign role')
      }
    } catch (err) {
      setError('Failed to assign role')
    }
  }

  const handleRemoveRole = async (userId: number, roleId: number, roleName: string) => {
    setError('')

    try {
      const response = await apiClient.removeRoleFromUser(userId.toString(), roleId)

      if (response.data) {
        setSuccess(`Role "${roleName}" removed successfully`)
        await loadData()
      } else {
        setError(response.error || 'Failed to remove role')
      }
    } catch (err) {
      setError('Failed to remove role')
    }
  }

  const getRoleBadgeClass = (roleName: string) => {
    return ROLE_COLORS[roleName.toLowerCase()] || 'bg-gray-500 hover:bg-gray-600 text-white border-gray-600'
  }

  const getRoleIcon = (roleName: string) => {
    return ROLE_ICONS[roleName.toLowerCase()] || '📝'
  }

  const getAvailableRolesForUser = (userRoles: Role[]) => {
    const userRoleNames = userRoles.map(r => r.name.toLowerCase())
    return availableRoles.filter(role => !userRoleNames.includes(role.name.toLowerCase()))
  }

  const getUserInitials = (username: string) => {
    return username.slice(0, 2).toUpperCase()
  }

  if (loading) {
    return (
      <div className="container mx-auto p-6">
        <div className="flex items-center justify-center min-h-[400px]">
          <div className="flex flex-col items-center gap-4">
            <div className="h-12 w-12 border-4 border-blue-600 border-t-transparent rounded-full animate-spin"></div>
            <p className="text-gray-600 dark:text-gray-400">Loading roles management...</p>
          </div>
        </div>
      </div>
    )
  }

  return (
    <div className="container mx-auto p-6 space-y-6 max-w-7xl">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-3">
          <div className="p-3 bg-gradient-to-br from-blue-500 to-purple-600 rounded-xl shadow-lg">
            <Shield className="h-6 w-6 text-white" />
          </div>
          <div>
            <h1 className="text-3xl font-bold bg-gradient-to-r from-blue-600 to-purple-600 bg-clip-text text-transparent">
              Roles & Permissions
            </h1>
            <p className="text-gray-600 dark:text-gray-400">Manage user access and permissions</p>
          </div>
        </div>
        <div className="text-sm text-gray-500 dark:text-gray-400">
          {users.length} {users.length === 1 ? 'user' : 'users'}
        </div>
      </div>

      {/* Alerts */}
      {error && (
        <Alert variant="destructive" className="animate-in slide-in-from-top">
          <AlertCircle className="h-4 w-4" />
          <AlertDescription>{error}</AlertDescription>
        </Alert>
      )}

      {success && (
        <Alert className="border-green-500 bg-green-50 dark:bg-green-950 animate-in slide-in-from-top">
          <CheckCircle2 className="h-4 w-4 text-green-600" />
          <AlertDescription className="text-green-800 dark:text-green-200">{success}</AlertDescription>
        </Alert>
      )}

      {/* Available Roles Legend */}
      <Card className="border-2 shadow-sm">
        <CardHeader>
          <CardTitle className="text-lg">Available Roles</CardTitle>
          <CardDescription>System roles and their permissions</CardDescription>
        </CardHeader>
        <CardContent>
          <div className="flex flex-wrap gap-3">
            {availableRoles.map((role) => (
              <div
                key={role.id}
                className="flex items-center gap-2 px-4 py-2 rounded-lg border-2 bg-gradient-to-r from-gray-50 to-gray-100 dark:from-gray-800 dark:to-gray-900"
              >
                <span className="text-2xl">{getRoleIcon(role.name)}</span>
                <div>
                  <div className="font-semibold text-sm capitalize">{role.name}</div>
                  <div className="text-xs text-gray-600 dark:text-gray-400">
                    {role.description || ROLE_DESCRIPTIONS[role.name.toLowerCase()]}
                  </div>
                </div>
              </div>
            ))}
          </div>
        </CardContent>
      </Card>

      {/* Users Table */}
      <Card className="border-2 shadow-sm">
        <CardHeader>
          <CardTitle className="text-lg">User Role Management</CardTitle>
          <CardDescription>Click on a user to edit their roles</CardDescription>
        </CardHeader>
        <CardContent className="p-0">
          <div className="overflow-x-auto">
            <Table>
              <TableHeader>
                <TableRow className="bg-gray-50 dark:bg-gray-900">
                  <TableHead className="w-[50px]"></TableHead>
                  <TableHead className="font-semibold">User</TableHead>
                  <TableHead className="font-semibold">Email</TableHead>
                  <TableHead className="font-semibold">Assigned Roles</TableHead>
                  <TableHead className="w-[200px] font-semibold">Actions</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {users.map((userItem) => {
                  const isEditing = editingUser === userItem.user_id
                  const availableRolesForUser = getAvailableRolesForUser(userItem.roles)

                  return (
                    <TableRow
                      key={userItem.user_id}
                      className="hover:bg-gray-50 dark:hover:bg-gray-900 transition-colors"
                    >
                      {/* Avatar */}
                      <TableCell>
                        <div className="h-10 w-10 rounded-full bg-gradient-to-br from-blue-400 to-purple-600 flex items-center justify-center text-white font-bold text-sm shadow-md">
                          {getUserInitials(userItem.username)}
                        </div>
                      </TableCell>

                      {/* Username */}
                      <TableCell>
                        <div className="flex items-center gap-2">
                          <div>
                            <div className="font-semibold text-gray-900 dark:text-gray-100">
                              {userItem.username}
                            </div>
                            {user?.id === userItem.user_id.toString() && (
                              <Badge variant="outline" className="text-xs mt-1">You</Badge>
                            )}
                          </div>
                        </div>
                      </TableCell>

                      {/* Email */}
                      <TableCell>
                        <div className="flex items-center gap-2 text-gray-600 dark:text-gray-400">
                          <Mail className="h-4 w-4" />
                          <span className="text-sm">{userItem.email}</span>
                        </div>
                      </TableCell>

                      {/* Roles */}
                      <TableCell>
                        <div className="flex flex-wrap gap-2">
                          {userItem.roles.length > 0 ? (
                            userItem.roles.map((role) => (
                              <Badge
                                key={role.id}
                                className={`${getRoleBadgeClass(role.name)} cursor-pointer transition-all hover:scale-105 shadow-sm flex items-center gap-1.5 px-3 py-1`}
                              >
                                <span>{getRoleIcon(role.name)}</span>
                                <span className="capitalize font-medium">{role.name}</span>
                                {user?.id !== userItem.user_id.toString() && (
                                  <button
                                    onClick={() => handleRemoveRole(userItem.user_id, role.id, role.name)}
                                    className="ml-1 hover:bg-white/20 rounded-full p-0.5 transition-colors"
                                    title="Remove role"
                                  >
                                    <X className="h-3 w-3" />
                                  </button>
                                )}
                              </Badge>
                            ))
                          ) : (
                            <span className="text-sm text-gray-400 dark:text-gray-500 italic">
                              No roles assigned
                            </span>
                          )}
                        </div>
                      </TableCell>

                      {/* Actions */}
                      <TableCell>
                        {isEditing ? (
                          <div className="flex items-center gap-2">
                            <Select
                              value={selectedRole}
                              onValueChange={setSelectedRole}
                            >
                              <SelectTrigger className="h-9 text-sm">
                                <SelectValue placeholder="Select role..." />
                              </SelectTrigger>
                              <SelectContent>
                                {availableRolesForUser.map((role) => (
                                  <SelectItem key={role.id} value={role.name}>
                                    <div className="flex items-center gap-2">
                                      <span>{getRoleIcon(role.name)}</span>
                                      <span className="capitalize">{role.name}</span>
                                    </div>
                                  </SelectItem>
                                ))}
                              </SelectContent>
                            </Select>
                            <Button
                              size="sm"
                              onClick={() => {
                                if (selectedRole) {
                                  handleAssignRole(userItem.user_id, selectedRole)
                                }
                              }}
                              disabled={!selectedRole}
                              className="h-9"
                            >
                              <Plus className="h-4 w-4" />
                            </Button>
                            <Button
                              size="sm"
                              variant="outline"
                              onClick={() => {
                                setEditingUser(null)
                                setSelectedRole('')
                              }}
                              className="h-9"
                            >
                              <X className="h-4 w-4" />
                            </Button>
                          </div>
                        ) : (
                          <Button
                            size="sm"
                            variant="outline"
                            onClick={() => setEditingUser(userItem.user_id)}
                            disabled={availableRolesForUser.length === 0}
                            className="h-9"
                          >
                            <Plus className="h-4 w-4 mr-1" />
                            Add Role
                          </Button>
                        )}
                      </TableCell>
                    </TableRow>
                  )
                })}
              </TableBody>
            </Table>

            {users.length === 0 && (
              <div className="text-center py-12 text-gray-500">
                <User className="h-12 w-12 mx-auto mb-3 opacity-50" />
                <p>No users found</p>
              </div>
            )}
          </div>
        </CardContent>
      </Card>
    </div>
  )
}
