"use client";

import {
  Chart as ChartJS,
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  Title,
  Tooltip,
  Legend,
} from "chart.js";
import { Line } from "react-chartjs-2";

ChartJS.register(CategoryScale, LinearScale, PointElement, LineElement, Title, Tooltip, Legend);

export default function DashboardPage() {
  const data = {
    labels: ["January", "February", "March", "April", "May", "June"],
    datasets: [
      {
        label: "Crop Health Index",
        data: [65, 59, 80, 81, 56, 55],
        borderColor: "#0b8f60",
        backgroundColor: "#7ad9b2",
      },
    ],
  };

  const options = {
    responsive: true,
    plugins: {
      legend: { position: "top" },
      title: { display: true, text: "Crop Health Over Time" },
    },
  };

  return (
    <section className="card stack">
      <h1>Dashboard</h1>
      <Line data={data} options={options} />
    </section>
  );
}
