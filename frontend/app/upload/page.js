"use client";

import { useState } from "react";

import { apiFetch } from "@/lib/api";

export default function UploadPage() {
  const [fileType, setFileType] = useState("image");
  const [prediction, setPrediction] = useState("");
  const [loadingPrediction, setLoadingPrediction] = useState(false);

  const [chatInput, setChatInput] = useState("");
  const [chatResponse, setChatResponse] = useState("");
  const [loadingChat, setLoadingChat] = useState(false);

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
    try {
      const data = await apiFetch(path, {
        method: "POST",
        body: formData,
      });

      const confStr = data.confidence ? ` (Confidence: ${data.confidence}%)` : "";
      setPrediction(`Prediction: ${data.prediction || "No prediction"}${confStr}`);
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

  return (
    <section className="split">
      <article className="card stack">
        <h2>Get Predictive Analysis</h2>
        <p className="muted">Upload a plant leaf image or a media file for coconut counting.</p>

        <div className="radio-row">
          <label>
            <input
              type="radio"
              name="fileType"
              value="image"
              checked={fileType === "image"}
              onChange={() => setFileType("image")}
            />
            Image
          </label>
          <label>
            <input
              type="radio"
              name="fileType"
              value="video"
              checked={fileType === "video"}
              onChange={() => setFileType("video")}
            />
            Video
          </label>
        </div>

        <input type="file" onChange={handleFileUpload} />
        <p>{loadingPrediction ? "Running prediction..." : prediction}</p>
      </article>

      <article className="card stack">
        <h2>Ask Chatbot</h2>
        <input
          type="text"
          value={chatInput}
          onChange={(event) => setChatInput(event.target.value)}
          placeholder="Ask about plant health..."
        />
        <button className="btn" type="button" onClick={handleChatSubmit} disabled={loadingChat}>
          {loadingChat ? "Sending..." : "Send"}
        </button>
        <p>{chatResponse}</p>
      </article>
    </section>
  );
}
