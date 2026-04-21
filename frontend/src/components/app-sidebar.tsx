"use client"

import Link from "next/link"
import { usePathname } from "next/navigation"
import { BarChart, Home, Users, Settings, BrainCircuit, Bot, Shield } from "lucide-react"
import { useAuth } from "@/contexts/auth-context"

import {
  Sidebar,
  SidebarContent,
  SidebarFooter,
  SidebarHeader,
  SidebarMenu,
  SidebarMenuButton,
  SidebarMenuItem,
  SidebarTrigger,
  useSidebar,
} from "@/components/ui/sidebar"
import { ModeToggle } from "@/components/mode-toggle"

export function AppSidebar() {
  const pathname = usePathname()
  const { user } = useAuth()
  const { expanded } = useSidebar()

  // Check user roles
  const userRoles = user?.roles?.map((role: string) => role.toLowerCase()) || []

  // Define all available menu items with role restrictions
  const allMenuItems = [
    {
      title: "Dashboard",
      icon: Home,
      href: "/",
      roles: ['admin', 'doctor', 'researcher', 'technician'], // Available to all professional roles
    },
    {
      title: "Patients",
      icon: Users,
      href: "/patients",
      roles: ['admin', 'doctor'], // Only admin and doctor can access
    },
    {
      title: "Brain Assistant",
      icon: Bot,
      href: "/brain-assistant",
      roles: ['admin', 'doctor'], // Only admin and doctor can access
    },
    {
      title: "Analytics",
      icon: BarChart,
      href: "/analytics",
      roles: ['admin', 'researcher', 'technician'], // Admin, researcher, and technician
    },
    {
      title: "Roles & Permissions",
      icon: Shield,
      href: "/roles",
      roles: ['admin'], // Admin only
    },
  ]

  // Filter menu items based on user roles
  const menuItems = allMenuItems.filter(item => {
    // If no roles defined, show to everyone
    if (!item.roles || item.roles.length === 0) return true

    // Check if user has any of the required roles
    return item.roles.some(requiredRole => userRoles.includes(requiredRole))
  })

  return (
    <Sidebar className="flex flex-col h-full">
      <SidebarHeader className="flex items-center justify-between p-4">
        <div className="flex items-center gap-2">
          <BrainCircuit className="h-6 w-6 flex-shrink-0" />
          {expanded && <span className="font-semibold">MedViz</span>}
        </div>
        <SidebarTrigger />
      </SidebarHeader>
      <SidebarContent className="flex-1 min-h-0">
        <SidebarMenu>
          {menuItems.map((item) => (
            <SidebarMenuItem key={item.title}>
              <SidebarMenuButton asChild isActive={pathname === item.href} tooltip={!expanded ? item.title : undefined}>
                <Link href={item.href}>
                  <item.icon className="h-5 w-5 flex-shrink-0" />
                  {expanded && <span>{item.title}</span>}
                </Link>
              </SidebarMenuButton>
            </SidebarMenuItem>
          ))}
        </SidebarMenu>
      </SidebarContent>
      <SidebarFooter className="p-4 mt-auto">
        {expanded ? (
          <div className="flex items-center justify-between">
            <Link
              href="/settings"
              className="flex items-center gap-2 text-sm text-muted-foreground hover:text-foreground"
            >
              <Settings className="h-4 w-4" />
              <span>Settings</span>
            </Link>
            <ModeToggle />
          </div>
        ) : (
          <div className="flex flex-col items-center gap-3">
            <Link
              href="/settings"
              className="p-2 rounded-md text-muted-foreground hover:text-foreground hover:bg-accent"
              title="Settings"
            >
              <Settings className="h-4 w-4" />
            </Link>
            <ModeToggle />
          </div>
        )}
      </SidebarFooter>
    </Sidebar>
  )
}
