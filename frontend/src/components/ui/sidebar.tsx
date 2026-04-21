"use client"

import * as React from "react"
import { cn } from "@/lib/utils"

export const SidebarContext = React.createContext<{
  expanded: boolean
  setExpanded: React.Dispatch<React.SetStateAction<boolean>>
}>({
  expanded: true,
  setExpanded: () => {},
})

export const useSidebar = () => {
  const context = React.useContext(SidebarContext)
  return context
}

export function SidebarProvider({
  children,
  defaultExpanded = true,
}: {
  children: React.ReactNode
  defaultExpanded?: boolean
}) {
  const [expanded, setExpanded] = React.useState(defaultExpanded)

  return <SidebarContext.Provider value={{ expanded, setExpanded }}>{children}</SidebarContext.Provider>
}

export function Sidebar({ children, className }: { children: React.ReactNode; className?: string }) {
  const { expanded } = React.useContext(SidebarContext)

  return (
    <aside
      className={cn(
        "h-screen border-r bg-background transition-all duration-300 ease-in-out",
        expanded ? "w-64" : "w-16",
        className,
      )}
    >
      {children}
    </aside>
  )
}

export function SidebarHeader({ children, className }: { children: React.ReactNode; className?: string }) {
  return <div className={cn("border-b", className)}>{children}</div>
}

export function SidebarContent({ children, className }: { children: React.ReactNode; className?: string }) {
  return <div className={cn("flex-1 overflow-y-auto overflow-x-hidden", className)}>{children}</div>
}

export function SidebarFooter({ children, className }: { children: React.ReactNode; className?: string }) {
  return <div className={cn("border-t", className)}>{children}</div>
}

export function SidebarTrigger() {
  const { expanded, setExpanded } = React.useContext(SidebarContext)

  return (
    <button
      onClick={() => setExpanded(!expanded)}
      className="inline-flex h-8 w-8 items-center justify-center rounded-md hover:bg-accent hover:text-accent-foreground"
    >
      <svg
        xmlns="http://www.w3.org/2000/svg"
        width="24"
        height="24"
        viewBox="0 0 24 24"
        fill="none"
        stroke="currentColor"
        strokeWidth="2"
        strokeLinecap="round"
        strokeLinejoin="round"
        className={cn("h-4 w-4 transition-transform", expanded ? "rotate-0" : "rotate-180")}
      >
        <path d="m15 18-6-6 6-6" />
      </svg>
      <span className="sr-only">Toggle sidebar</span>
    </button>
  )
}

export function SidebarMenu({ children, className }: { children: React.ReactNode; className?: string }) {
  return <ul className={cn("space-y-1 p-2", className)}>{children}</ul>
}

export function SidebarMenuItem({ children, className }: { children: React.ReactNode; className?: string }) {
  return <li className={className}>{children}</li>
}

export function SidebarMenuButton({
  children,
  isActive,
  tooltip,
  className,
  asChild,
  ...props
}: {
  children: React.ReactNode
  isActive?: boolean
  tooltip?: string
  className?: string
  asChild?: boolean
} & React.ButtonHTMLAttributes<HTMLButtonElement>) {
  const { expanded } = React.useContext(SidebarContext)

  if (asChild) {
    return (
      <div className="relative">
        {React.cloneElement(children as React.ReactElement<any>, {
          className: cn(
            "flex w-full items-center gap-2 rounded-md px-3 py-2 text-sm transition-colors",
            isActive ? "bg-accent text-accent-foreground" : "hover:bg-accent hover:text-accent-foreground",
            !expanded && "justify-center px-0",
            className,
            (children as React.ReactElement<any>).props.className,
          ),
          ...props,
        })}
        {tooltip && !expanded && (
          <div className="absolute left-full top-1/2 z-50 ml-2 -translate-y-1/2 rounded-md bg-accent px-2 py-1 text-xs opacity-0 transition-opacity group-hover:opacity-100">
            {tooltip}
          </div>
        )}
      </div>
    )
  }

  return (
    <div className="relative">
      <button
        className={cn(
          "flex w-full items-center gap-2 rounded-md px-3 py-2 text-sm transition-colors",
          isActive ? "bg-accent text-accent-foreground" : "hover:bg-accent hover:text-accent-foreground",
          !expanded && "justify-center px-0",
          className,
        )}
        {...props}
      >
        {children}
      </button>
      {tooltip && !expanded && (
        <div className="absolute left-full top-1/2 z-50 ml-2 -translate-y-1/2 rounded-md bg-accent px-2 py-1 text-xs opacity-0 transition-opacity group-hover:opacity-100">
          {tooltip}
        </div>
      )}
    </div>
  )
}
