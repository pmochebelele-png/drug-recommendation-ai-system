import { useState } from "react";
import "./App.css";

import Sidebar from "./components/Sidebar";
import PredictPage from "./pages/PredictPage";
import DrugAnalysisPage from "./pages/DrugAnalysisPage";
import ConditionAnalysisPage from "./pages/ConditionAnalysisPage";
import RatingPage from "./pages/RatingPage";

function App() {
  const [activePage, setActivePage] = useState("predict");

  const pageConfig = {
    predict: {
      eyebrow: "Prediction",
      title: "Describe symptoms and get a likely condition with drug suggestions.",
      subtitle:
        "Type in a few symptoms and the system will show a likely condition and matching drug options.",
      metrics: [
        { label: "You Enter", value: "Symptoms" },
        { label: "You Get", value: "Condition" },
        { label: "Also Shown", value: "Drug options" },
      ],
    },
    drug: {
      eyebrow: "Drug Analysis",
      title: "Look at drug results in a simple and clear way.",
      subtitle:
        "Search for a drug or choose a condition to view useful details and results.",
      metrics: [
        { label: "Search By", value: "Drug name" },
        { label: "Filter By", value: "Condition" },
        { label: "View", value: "Drug results" },
      ],
    },
    condition: {
      eyebrow: "Condition View",
      title: "Compare drugs for a selected condition.",
      subtitle:
        "Choose a condition and see how different drugs compare.",
      metrics: [
        { label: "Select", value: "Condition" },
        { label: "Compare", value: "Drugs" },
        { label: "View", value: "Ratings" },
      ],
    },
    rating: {
      eyebrow: "Feedback",
      title: "Rate a drug and leave a short review.",
      subtitle:
        "Choose a drug, give it a rating, and share a short experience.",
      metrics: [
        { label: "Input", value: "Rating" },
        { label: "Extra", value: "Short review" },
        { label: "Scale", value: "1 to 10" },
      ],
    },
  };

  const config = pageConfig[activePage];

  return (
    <div className="app-shell">
      <Sidebar activePage={activePage} setActivePage={setActivePage} />

      <main className="content">
        <div className="page-frame">
          <header className="page-header">
            <div className="page-header-top">{config.eyebrow}</div>
            <h1>{config.title}</h1>
            <p className="page-subtitle">{config.subtitle}</p>

            <div className="page-meta">
              {config.metrics.map((metric) => (
                <div className="meta-card" key={metric.label}>
                  <span className="meta-label">{metric.label}</span>
                  <span className="meta-value">{metric.value}</span>
                </div>
              ))}
            </div>
          </header>

          {activePage === "predict" && <PredictPage />}
          {activePage === "drug" && <DrugAnalysisPage />}
          {activePage === "condition" && <ConditionAnalysisPage />}
          {activePage === "rating" && <RatingPage />}
        </div>
      </main>
    </div>
  );
}

export default App;
