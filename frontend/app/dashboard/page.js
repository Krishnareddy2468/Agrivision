"use client";

import { useEffect, useMemo, useState } from "react";

import TrendChart from "@/components/TrendChart";
import { apiFetch } from "@/lib/api";

export default function DashboardPage() {
  const [summary, setSummary] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    let mounted = true;

    async function load() {
      setLoading(true);
      setError("");
      try {
        const data = await apiFetch("/analytics/summary");
        if (mounted) setSummary(data);
      } catch (err) {
        if (mounted) {
          setSummary(null);
          setError(err.message);
        }
      } finally {
        if (mounted) setLoading(false);
      }
    }

    load();
    return () => {
      mounted = false;
    };
  }, []);

  const chartData = useMemo(() => {
    if (!summary?.monthly_trend) {
      return {
        labels: ["Jan", "Feb", "Mar", "Apr", "May", "Jun"],
        counts: [0, 0, 0, 0, 0, 0],
      };
    }
    return summary.monthly_trend;
  }, [summary]);

  return (
    <section className="stack">
      <div className="dashboard-metrics">
        <article className="card">
          <p className="metric-title">Avg. confidence</p>
          <p className="metric-value">{summary?.avg_confidence != null ? `${summary.avg_confidence}%` : "-"}</p>
        </article>
        <article className="card">
          <p className="metric-title">Top prediction</p>
          <p className="metric-value stretch-value">{summary?.top_prediction || "No data"}</p>
        </article>
        <article className="card">
          <p className="metric-title">Total predictions</p>
          <p className="metric-value">{summary?.total_predictions ?? 0}</p>
        </article>
      </div>

      <article className="card chart-wrap">
        <h1>Analytics Dashboard</h1>
        <p className="muted">Track prediction volume and model confidence trends over time.</p>
        {loading ? <p className="muted">Loading analytics...</p> : null}
        {error ? <p className="error">{error}</p> : null}
        <TrendChart labels={chartData.labels} counts={chartData.counts} />
      </article>

      <section className="dashboard-metrics">
        <article className="card">
          <p className="metric-title">Image predictions</p>
          <p className="metric-value">{summary?.source_breakdown?.image ?? 0}</p>
        </article>
        <article className="card">
          <p className="metric-title">Media predictions</p>
          <p className="metric-value">{summary?.source_breakdown?.media ?? 0}</p>
        </article>
        <article className="card">
          <p className="metric-title">Snapshot time</p>
          <p className="metric-value stretch-value">{summary?.generated_at ? new Date(summary.generated_at).toLocaleString() : "-"}</p>
        </article>
      </section>
    </section>
  );
}
