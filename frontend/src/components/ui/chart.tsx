"use client"

import type * as React from "react"
import { XAxis, YAxis, Tooltip, ResponsiveContainer, LineChart, Line, CartesianGrid } from "recharts"

interface ChartProps {
  data: any[]
  x: string
  series: string[]
  colors: string[]
}

export function ChartContainer({ children }: { children: React.ReactNode }) {
  return (
    <ResponsiveContainer width="100%" height={300}>
      {children}
    </ResponsiveContainer>
  )
}

export function Chart({ data, x, series, colors }: ChartProps) {
  return (
    <LineChart data={data}>
      <CartesianGrid strokeDasharray="3 3" />
      <XAxis dataKey={x} />
      <YAxis />
      <Tooltip content={<ChartTooltipContent />} />
      {series.map((s, i) => (
        <Line type="monotone" dataKey={s} stroke={colors[i % colors.length]} key={s} />
      ))}
    </LineChart>
  )
}

export function ChartGrid() {
  return null
}

export function ChartLine() {
  return null
}

// Add the missing ChartTooltip component
export function ChartTooltip({ children }: { children: React.ReactNode }) {
  return children
}

export function ChartTooltipContent({ payload, label }: any) {
  if (!payload || payload.length === 0) {
    return null
  }

  return (
    <div className="rounded-md border bg-background p-2 shadow-sm">
      <div className="font-bold">{label}</div>
      {payload.map((item: any) => (
        <div key={item.dataKey} className="text-sm text-muted-foreground">
          <span style={{ color: item.stroke }} className="mr-2">
            ●
          </span>
          {item.dataKey}: {item.value}
        </div>
      ))}
    </div>
  )
}
