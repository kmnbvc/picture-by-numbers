import "./globals.css";
import type { Metadata } from "next";

export const metadata: Metadata = {
  title: "Picture by Numbers",
  description: "Scan a paint-by-numbers canvas, review digits, map colors, finalize a template.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
