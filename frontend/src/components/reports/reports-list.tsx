"use client"

import { useState } from "react"
import { FileText, Download, Search, Filter } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Badge } from "@/components/ui/badge"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"

const reports = [
  {
    id: "R-2001",
    title: "MRI Analysis Report",
    patient: "John Smith",
    patientId: "P-1001",
    date: "Apr 10, 2023",
    type: "MRI",
    status: "Complete",
  },
  {
    id: "R-2002",
    title: "EEG Evaluation",
    patient: "Sarah Johnson",
    patientId: "P-1002",
    date: "Apr 9, 2023",
    type: "EEG",
    status: "Complete",
  },
  {
    id: "R-2003",
    title: "Neural Activity Assessment",
    patient: "Michael Brown",
    patientId: "P-1003",
    date: "Apr 8, 2023",
    type: "Neural",
    status: "Processing",
  },
  {
    id: "R-2004",
    title: "Cognitive Function Report",
    patient: "Emily Davis",
    patientId: "P-1004",
    date: "Apr 7, 2023",
    type: "Cognitive",
    status: "Complete",
  },
  {
    id: "R-2005",
    title: "Brain Scan Analysis",
    patient: "Robert Wilson",
    patientId: "P-1005",
    date: "Apr 6, 2023",
    type: "MRI",
    status: "Complete",
  },
  {
    id: "R-2006",
    title: "Neural Network Evaluation",
    patient: "Jennifer Lee",
    patientId: "P-1006",
    date: "Apr 5, 2023",
    type: "Neural",
    status: "Draft",
  },
]

export function ReportsList() {
  const [searchQuery, setSearchQuery] = useState("")

  const filteredReports = reports.filter(
    (report) =>
      report.title.toLowerCase().includes(searchQuery.toLowerCase()) ||
      report.patient.toLowerCase().includes(searchQuery.toLowerCase()) ||
      report.patientId.toLowerCase().includes(searchQuery.toLowerCase()) ||
      report.type.toLowerCase().includes(searchQuery.toLowerCase()),
  )

  return (
    <div className="space-y-4">
      <div className="flex items-center gap-2">
        <div className="relative flex-1">
          <Search className="absolute left-2.5 top-2.5 h-4 w-4 text-muted-foreground" />
          <Input
            placeholder="Search reports..."
            className="pl-8"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
          />
        </div>
        <Button variant="outline" size="icon">
          <Filter className="h-4 w-4" />
        </Button>
      </div>

      <div className="rounded-md border">
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>Report</TableHead>
              <TableHead>Patient</TableHead>
              <TableHead>Type</TableHead>
              <TableHead>Date</TableHead>
              <TableHead>Status</TableHead>
              <TableHead className="text-right">Actions</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {filteredReports.map((report) => (
              <TableRow key={report.id}>
                <TableCell>
                  <div className="flex items-center gap-2">
                    <div className="flex h-8 w-8 items-center justify-center rounded-md border bg-muted">
                      <FileText className="h-4 w-4" />
                    </div>
                    <div>
                      <div className="font-medium">{report.title}</div>
                      <div className="text-xs text-muted-foreground">{report.id}</div>
                    </div>
                  </div>
                </TableCell>
                <TableCell>
                  <div>
                    <div>{report.patient}</div>
                    <div className="text-xs text-muted-foreground">{report.patientId}</div>
                  </div>
                </TableCell>
                <TableCell>{report.type}</TableCell>
                <TableCell>{report.date}</TableCell>
                <TableCell>
                  <Badge
                    variant={
                      report.status === "Complete"
                        ? "outline"
                        : report.status === "Processing"
                          ? "default"
                          : "secondary"
                    }
                  >
                    {report.status}
                  </Badge>
                </TableCell>
                <TableCell className="text-right">
                  <Button variant="ghost" size="icon" disabled={report.status !== "Complete"}>
                    <Download className="h-4 w-4" />
                  </Button>
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </div>
    </div>
  )
}
