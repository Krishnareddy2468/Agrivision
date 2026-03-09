"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const links = [
  { href: "/", label: "Home" },
  { href: "/upload", label: "AI Lab" },
  { href: "/dashboard", label: "Analytics" },
  { href: "/weather", label: "Weather" },
];

export default function NavBar() {
  const pathname = usePathname();

  return (
    <header className="nav-wrap">
      <nav className="nav-bar container">
        <Link className="brand" href="/">
          <span className="brand-mark" />
          <span>AgriVision</span>
        </Link>

        <div className="nav-links" role="navigation" aria-label="Primary">
          {links.map((link) => {
            const active = pathname === link.href;
            return (
              <Link key={link.href} href={link.href} className={active ? "active" : ""}>
                {link.label}
              </Link>
            );
          })}
        </div>
      </nav>
    </header>
  );
}
