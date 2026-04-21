import type React from "react"

export const metadata = {
  title: "MedicalAI - Login",
  description: "Advanced neuroimaging analysis platform",
}

export default function AuthLayout({
  children,
}: Readonly<{
  children: React.ReactNode
}>) {
  return <>{children}</>
}
