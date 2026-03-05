import Link from "next/link";

const links = [
  { href: "/", label: "Home" },
  { href: "/upload", label: "Upload + Chat" },
  { href: "/dashboard", label: "Dashboard" },
  { href: "/weather", label: "Weather" },
];

export default function NavBar() {
  return (
    <header className="nav-wrap">
      <nav className="nav-bar container">
        <Link className="brand" href="/">
          AgriVision
        </Link>
        <div className="nav-links">
          {links.map((link) => (
            <Link key={link.href} href={link.href}>
              {link.label}
            </Link>
          ))}
        </div>
      </nav>
    </header>
  );
}
