"use client";

import { useEffect, useMemo, useState } from "react";

import { API_BASE_URL, apiFetch } from "@/lib/api";

function statusTone(ok) {
  if (ok === true) return "pill ok";
  if (ok === false) return "pill bad";
  return "pill warn";
}

export default function UploadPage() {
  const [fileType, setFileType] = useState("image");
  const [prediction, setPrediction] = useState("");
  const [suggestion, setSuggestion] = useState("");
  const [topPredictions, setTopPredictions] = useState([]);
  const [predictionNote, setPredictionNote] = useState("");
  const [loadingPrediction, setLoadingPrediction] = useState(false);

  const [chatInput, setChatInput] = useState("");
  const [chatResponse, setChatResponse] = useState("");
  const [loadingChat, setLoadingChat] = useState(false);

  const [modelStatus, setModelStatus] = useState(null);
  const [statusError, setStatusError] = useState("");
  const [statusLoading, setStatusLoading] = useState(true);

  const fileAccept = useMemo(() => {
    return fileType === "image" ? "image/png,image/jpeg,image/jpg" : ".mp4,.avi,.mov,.mkv,image/png,image/jpeg,image/jpg";
  }, [fileType]);

  const fetchModelStatus = async (tryLoad = false) => {
    setStatusLoading(true);
    setStatusError("");

    try {
      const response = await fetch(`${API_BASE_URL}/model-status?load=${tryLoad ? "true" : "false"}`);
      const data = await response.json().catch(() => ({}));
      if (!response.ok) {
        setStatusError(data.error || data.overall || "Unable to validate model status");
      }
      setModelStatus(data);
    } catch (error) {
      setStatusError(error.message);
      setModelStatus(null);
    } finally {
      setStatusLoading(false);
    }
  };

  useEffect(() => {
    fetchModelStatus(false);
  }, []);

  const handleFileUpload = async (event) => {
    const file = event.target.files?.[0];
    if (!file) return;

    const formData = new FormData();
    const path = fileType === "image" ? "/predict" : "/predict-media";

    if (fileType === "image") {
      formData.append("image", file);
    } else {
      formData.append("file", file);
    }

    setLoadingPrediction(true);
    setPrediction("");
    setSuggestion("");
    setTopPredictions([]);
    setPredictionNote("");
    try {
      const data = await apiFetch(path, {
        method: "POST",
        body: formData,
      });

      const confStr = data.confidence ? ` (Confidence: ${data.confidence}%)` : "";
      if (data.uncertain) {
        const bestMatch = data.best_match ? ` | Best match: ${data.best_match}` : "";
        setPrediction(`Prediction: Uncertain${confStr}${bestMatch}`);
      } else {
        setPrediction(`Prediction: ${data.prediction || "No prediction"}${confStr}`);
      }
      setSuggestion(data.suggestion || "");
      setPredictionNote(data.note || "");
      setTopPredictions(Array.isArray(data.top_predictions) ? data.top_predictions : []);
    } catch (error) {
      setPrediction(`Error: ${error.message}`);
    } finally {
      setLoadingPrediction(false);
      event.target.value = "";
    }
  };

  const handleChatSubmit = async () => {
    if (!chatInput.trim()) return;

    setLoadingChat(true);
    setChatResponse("");
    try {
      const data = await apiFetch("/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: chatInput }),
      });
      setChatResponse(data.response || "No response from chatbot.");
    } catch (error) {
      setChatResponse(`Error: ${error.message}`);
    } finally {
      setLoadingChat(false);
    }
  };

  const plant = modelStatus?.plant_model;
  const media = modelStatus?.media_model;

  return (
    <section className="page-columns">
      <article className="card stack lab-card">
        <div className="row row-spread">
          <h2>AI Lab</h2>
          <div className="row">
            <button className="btn ghost" type="button" onClick={() => fetchModelStatus(false)}>
              Quick Check
            </button>
            <button className="btn ghost" type="button" onClick={() => fetchModelStatus(true)}>
              Load Test
            </button>
          </div>
        </div>

        <p className="muted">Verify model status, choose input type, upload once, and get actionable output.</p>

        <div className="status-grid">
          <div className="status-card">
            <p className="status-title">Plant Model</p>
            <p className={statusTone(plant?.exists)}>{plant?.exists ? "File found" : "Missing file"}</p>
            <p className={statusTone(plant?.loaded)}>{plant?.loaded ? "Loaded in memory" : "Not loaded"}</p>
            <p className="status-path">{plant?.path || "-"}</p>
          </div>

          <div className="status-card">
            <p className="status-title">Media Model</p>
            <p className={statusTone(media?.exists)}>{media?.exists ? "File found" : "Missing file"}</p>
            <p className={statusTone(media?.loaded)}>{media?.loaded ? "Loaded in memory" : "Not loaded"}</p>
            <p className="status-path">{media?.path || "-"}</p>
          </div>
        </div>

        {statusLoading ? <p className="muted">Checking model status...</p> : null}
        {statusError ? <p className="error">Status error: {statusError}</p> : null}

        <div className="choice-row">
          <label className={`choice-chip ${fileType === "image" ? "active" : ""}`}>
            <input
              type="radio"
              name="fileType"
              value="image"
              checked={fileType === "image"}
              onChange={() => setFileType("image")}
            />
            Plant disease image
          </label>
          <label className={`choice-chip ${fileType === "video" ? "active" : ""}`}>
            <input
              type="radio"
              name="fileType"
              value="video"
              checked={fileType === "video"}
              onChange={() => setFileType("video")}
            />
            Coconut media
          </label>
        </div>

        <input type="file" accept={fileAccept} onChange={handleFileUpload} />

        <div className="result-box">
          <p>{loadingPrediction ? "Running prediction..." : prediction || "Prediction will appear here."}</p>
          {predictionNote ? <p className="error">{predictionNote}</p> : null}
          {topPredictions.length > 0 ? (
            <div className="stack">
              <p className="muted small">Top matches:</p>
              {topPredictions.map((item) => (
                <p key={item.label} className="small">
                  {item.label} - {item.confidence}%
                </p>
              ))}
            </div>
          ) : null}
          {suggestion ? <p className="result-note">Suggestion: {suggestion}</p> : null}
        </div>
      </article>

      <article className="card stack">
        <h2>Farmer Assistant</h2>
        <p className="muted">Ask practical agriculture questions for quick support.</p>
        <textarea
          value={chatInput}
          onChange={(event) => setChatInput(event.target.value)}
          placeholder="Example: My tomato leaves have yellow spots. What should I do first?"
          rows={6}
        />
        <button className="btn" type="button" onClick={handleChatSubmit} disabled={loadingChat}>
          {loadingChat ? "Sending..." : "Ask"}
        </button>
        <p className="chat-box">{chatResponse || "Chat response will appear here."}</p>
      </article>
    </section>
  );
}
