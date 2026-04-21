import { Avatar, AvatarFallback } from "@/components/ui/avatar"
import { Badge } from "@/components/ui/badge"

export function RecentPatients() {
  const patients = [
    {
      id: "P-1001",
      name: "John Smith",
      age: 45,
      status: "Active",
      lastUpdate: "2h ago",
      initials: "JS",
    },
    {
      id: "P-1002",
      name: "Sarah Johnson",
      age: 32,
      status: "New",
      lastUpdate: "4h ago",
      initials: "SJ",
    },
    {
      id: "P-1003",
      name: "Michael Brown",
      age: 58,
      status: "Active",
      lastUpdate: "1d ago",
      initials: "MB",
    },
    {
      id: "P-1004",
      name: "Emily Davis",
      age: 27,
      status: "Inactive",
      lastUpdate: "2d ago",
      initials: "ED",
    },
  ]

  return (
    <div className="space-y-4">
      {patients.map((patient) => (
        <div key={patient.id} className="flex items-center gap-4">
          <Avatar>
            <AvatarFallback>{patient.initials}</AvatarFallback>
          </Avatar>
          <div className="flex-1 space-y-1">
            <div className="flex items-center justify-between">
              <p className="text-sm font-medium">{patient.name}</p>
              <Badge
                variant={patient.status === "New" ? "default" : patient.status === "Active" ? "outline" : "secondary"}
              >
                {patient.status}
              </Badge>
            </div>
            <div className="flex items-center text-xs text-muted-foreground">
              <span>ID: {patient.id}</span>
              <span className="mx-2">•</span>
              <span>Age: {patient.age}</span>
              <span className="mx-2">•</span>
              <span>Updated: {patient.lastUpdate}</span>
            </div>
          </div>
        </div>
      ))}
    </div>
  )
}
