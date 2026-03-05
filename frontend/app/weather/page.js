"use client";

import { useEffect, useState } from "react";

import { apiFetch } from "@/lib/api";

export default function WeatherPage() {
  const [city, setCity] = useState("Vijayawada");
  const [weather, setWeather] = useState(null);
  const [error, setError] = useState("");

  const loadWeather = async (cityName) => {
    try {
      const data = await apiFetch(`/weather?city=${encodeURIComponent(cityName)}`);
      setWeather(data);
      setError("");
    } catch (err) {
      setWeather(null);
      setError(err.message);
    }
  };

  useEffect(() => {
    loadWeather(city);
  }, []);

  return (
    <section className="card stack">
      <h1>Weather</h1>

      <div className="row">
        <input value={city} onChange={(e) => setCity(e.target.value)} placeholder="City" />
        <button className="btn" type="button" onClick={() => loadWeather(city)}>
          Refresh
        </button>
      </div>

      {error ? <p>{error}</p> : null}
      {weather ? (
        <div>
          <h3>Weather in {weather.name}</h3>
          <p>Temperature: {weather?.main?.temp}°C</p>
          <p>Condition: {weather?.weather?.[0]?.description}</p>
        </div>
      ) : (
        <p>Loading weather...</p>
      )}
    </section>
  );
}
