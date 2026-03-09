"use client";

import Link from "next/link";
import { useEffect, useMemo, useState } from "react";

import { apiFetch } from "@/lib/api";

function statusClass(state) {
  if (state === "online") return "pill ok";
  if (state === "offline") return "pill bad";
  return "pill warn";
}

export default function HomePage() {
  const [apiState, setApiState] = useState("checking");
  const [summary, setSummary] = useState(null);

  useEffect(() => {
    let mounted = true;

    async function load() {
      try {
        await apiFetch("/health");
        if (mounted) setApiState("online");
      } catch {
        if (mounted) setApiState("offline");
      }

      try {
        const data = await apiFetch("/analytics/summary");
        if (mounted) setSummary(data);
      } catch {
        if (mounted) setSummary(null);
      }
    }

    load();
    return () => {
      mounted = false;
    };
  }, []);

  const quickStats = useMemo(() => {
    const total = summary?.total_predictions ?? 0;
    const avgConfidence = summary?.avg_confidence ?? "-";
    const topPrediction = summary?.top_prediction ?? "No predictions yet";
    return { total, avgConfidence, topPrediction };
  }, [summary]);

  return (
    <section className="home-grid">
      <article className="card hero stack">
        <p className="eyebrow">AI crop operations</p>
        <h1>Modern farm intelligence for daily decisions.</h1>
        <p className="muted">
          Diagnose plant disease, run coconut counting from media, check weather conditions, and ask your farming
          assistant in one connected workflow.
        </p>

        <div className="quick-kpis">
          <div className="kpi-card">
            <p className="metric-title">API status</p>
            <p className={statusClass(apiState)}>{apiState === "checking" ? "Checking" : apiState}</p>
          </div>
          <div className="kpi-card">
            <p className="metric-title">Predictions logged</p>
            <p className="metric-value">{quickStats.total}</p>
          </div>
          <div className="kpi-card">
            <p className="metric-title">Avg confidence</p>
            <p className="metric-value">{quickStats.avgConfidence === "-" ? "-" : `${quickStats.avgConfidence}%`}</p>
          </div>
        </div>

        <div className="btn-row">
          <Link className="btn" href="/upload">
            Open AI Lab
          </Link>
          <Link className="btn ghost" href="/dashboard">
            View Analytics
          </Link>
          <Link className="btn ghost" href="/weather">
            Weather View
          </Link>
        </div>
      </article>

      <aside className="card stack insight-panel">
        <h2>Operation Snapshot</h2>
        <div className="metric-row">
          <p className="metric">Most frequent result</p>
          <p className="metric-note">{quickStats.topPrediction}</p>
        </div>
        <div className="metric-row">
          <p className="metric">Coconut + disease workflow</p>
          <p className="metric-note">Use one AI Lab for both image and media-based analysis.</p>
        </div>
        <div className="metric-row">
          <p className="metric">Deploy-ready stack</p>
          <p className="metric-note">Flask + Next.js packaged for Google Cloud Run.</p>
        </div>
      </aside>

      <section className="card-grid">
        <article className="card lift stack">
          <h3>1. Validate System</h3>
          <p className="muted">Check model availability and API health before field operations start.</p>
        </article>
        <article className="card lift stack">
          <h3>2. Run Analysis</h3>
          <p className="muted">Upload crop images or coconut media and capture model insights instantly.</p>
        </article>
        <article className="card lift stack">
          <h3>3. Plan Actions</h3>
          <p className="muted">Combine AI predictions, weather context, and assistant advice for intervention planning.</p>
        </article>
      </section>
    </section>
  );
}
