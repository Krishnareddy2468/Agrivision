import "./globals.css";
import NavBar from "@/components/NavBar";

export const metadata = {
  title: "AgriVision",
  description: "AI for crop health, fruit counting, weather and farmer support",
};

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body>
        <div className="bg-layer" />
        <NavBar />
        <main className="container page-enter">{children}</main>
      </body>
    </html>
  );
}
