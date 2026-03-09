"use client";

import {
  CategoryScale,
  Chart as ChartJS,
  Filler,
  Legend,
  LineElement,
  LinearScale,
  PointElement,
  Title,
  Tooltip,
} from "chart.js";
import { Line } from "react-chartjs-2";

ChartJS.register(CategoryScale, LinearScale, PointElement, LineElement, Filler, Title, Tooltip, Legend);

export default function TrendChart({ labels, counts }) {
  const data = {
    labels,
    datasets: [
      {
        label: "Predictions",
        data: counts,
        borderColor: "#0b604b",
        backgroundColor: "rgba(15, 126, 98, 0.18)",
        fill: true,
        pointBackgroundColor: "#d3a445",
        pointBorderColor: "#0b604b",
        pointRadius: 4,
        tension: 0.35,
      },
    ],
  };

  const options = {
    responsive: true,
    maintainAspectRatio: false,
    plugins: {
      legend: { position: "top" },
      title: { display: true, text: "Prediction Volume (Last 6 Months)" },
    },
    scales: {
      y: {
        beginAtZero: true,
        ticks: { precision: 0 },
      },
    },
  };

  return (
    <div className="chart-height">
      <Line data={data} options={options} />
    </div>
  );
}
