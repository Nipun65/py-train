import type { ReactNode } from "react";

export const metadata = { title: "Feedback Triage" };

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body style={{ fontFamily: "system-ui, sans-serif", maxWidth: 900, margin: "0 auto", padding: 16 }}>
        {children}
      </body>
    </html>
  );
}
