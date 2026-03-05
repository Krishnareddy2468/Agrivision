import Link from "next/link";

export default function HomePage() {
  return (
    <section className="stack">
      <h1>AgriVision</h1>
      <p className="muted">AI-powered plant disease detection, fruit counting, and farmer assistant chat.</p>

      <div className="card-grid">
        <article className="card">
          <h2>1. Upload Crop Data</h2>
          <p>Upload leaf images for disease prediction or media files for coconut counting.</p>
        </article>
        <article className="card">
          <h2>2. Get AI Insights</h2>
          <p>Receive prediction, confidence, and a practical farming suggestion.</p>
        </article>
        <article className="card">
          <h2>3. Ask the Bot</h2>
          <p>Chat with an agriculture-focused assistant for faster field decisions.</p>
        </article>
      </div>

      <Link className="btn" href="/upload">
        Get Started
      </Link>
    </section>
  );
}
