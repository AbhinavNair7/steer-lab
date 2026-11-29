import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "steer-lab — text workbench",
  description:
    "Compare short text with experimental local activation steering.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
