"use client";

import { useEffect, useMemo, useState } from "react";

import { apiFetch } from "@/lib/api";

function getAdvisory(weather) {
  const condition = (weather?.weather?.[0]?.main || "").toLowerCase();
  const temp = weather?.main?.temp;
  const humidity = weather?.main?.humidity;

  if (condition.includes("rain") || condition.includes("storm")) {
    return "Rain/storm likely: postpone spraying and review drainage before field movement.";
  }

  if (typeof temp === "number" && temp >= 35) {
    return "High heat expected: irrigate early morning/evening and avoid midday transplanting.";
  }

  if (typeof humidity === "number" && humidity >= 85) {
    return "High humidity: monitor fungal risk and increase canopy airflow where possible.";
  }

  return "Conditions are moderate: continue regular irrigation and routine crop scouting.";
}

export default function WeatherPage() {
  const [city, setCity] = useState("Vijayawada");
  const [weather, setWeather] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  const loadWeather = async (cityName) => {
    setLoading(true);
    try {
      const data = await apiFetch(`/weather?city=${encodeURIComponent(cityName)}`);
      setWeather(data);
      setError("");
    } catch (err) {
      setWeather(null);
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadWeather("Vijayawada");
  }, []);

  const advisory = useMemo(() => (weather ? getAdvisory(weather) : "No advisory yet."), [weather]);

  return (
    <section className="stack">
      <article className="card stack weather-hero">
        <h1>Weather Operations</h1>
        <p className="muted">Use city-level weather context before scheduling irrigation, spraying, or field visits.</p>

        <div className="row">
          <input value={city} onChange={(e) => setCity(e.target.value)} placeholder="Enter city" />
          <button className="btn" type="button" onClick={() => loadWeather(city)} disabled={loading}>
            {loading ? "Loading..." : "Refresh"}
          </button>
        </div>
      </article>

      {error ? (
        <article className="card error-card">
          <p className="error">{error}</p>
          <p className="muted small">Check `OPENWEATHER_API_KEY` in `backend/.env` and restart Flask.</p>
        </article>
      ) : null}

      {weather ? (
        <>
          <section className="weather-grid">
            <article className="weather-card">
              <p className="metric-title">Location</p>
              <p className="metric-value">{weather.name || city}</p>
            </article>
            <article className="weather-card">
              <p className="metric-title">Temperature</p>
              <p className="metric-value">{weather?.main?.temp ?? "-"}°C</p>
            </article>
            <article className="weather-card">
              <p className="metric-title">Condition</p>
              <p className="metric-value weather-text">{weather?.weather?.[0]?.description || "-"}</p>
            </article>
            <article className="weather-card">
              <p className="metric-title">Humidity</p>
              <p className="metric-value">{weather?.main?.humidity ?? "-"}%</p>
            </article>
            <article className="weather-card">
              <p className="metric-title">Wind</p>
              <p className="metric-value">{weather?.wind?.speed ?? "-"} m/s</p>
            </article>
            <article className="weather-card">
              <p className="metric-title">Pressure</p>
              <p className="metric-value">{weather?.main?.pressure ?? "-"} hPa</p>
            </article>
          </section>

          <article className="card stack">
            <h2>Field Advisory</h2>
            <p className="muted">AI-free quick rule-based recommendation from current conditions.</p>
            <p>{advisory}</p>
          </article>
        </>
      ) : (
        <article className="card">
          <p className="muted">No weather data yet.</p>
        </article>
      )}
    </section>
  );
}
