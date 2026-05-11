import { useState } from "react";

function ConditionAnalysisPage() {
  const [condition, setCondition] = useState("Depression");
  const [results, setResults] = useState([]);
  const [loading, setLoading] = useState(false);
  const [message, setMessage] = useState("");

  const conditionInfo = {
    Depression: {
      summary: "See how drugs compare for depression.",
    },
    "Diabetes, Type 2": {
      summary: "See how drugs compare for Type 2 diabetes.",
    },
    "High Blood Pressure": {
      summary: "See how drugs compare for high blood pressure.",
    },
  };

  const handleAnalyze = async () => {
    setLoading(true);
    setResults([]);
    setMessage("");

    try {
      const response = await fetch(
        `http://127.0.0.1:5000/condition-analysis?condition=${encodeURIComponent(condition)}`
      );
      const data = await response.json();

      if (data.status !== "success") {
        setMessage(data.message || "No results found for the selected condition.");
        return;
      }

      if (!data.results?.length) {
        setMessage("No drug records are available for the selected condition.");
        return;
      }

      setResults(data.results);
    } catch (error) {
      console.error(error);
      setMessage("Could not connect to the backend. Start the Flask server and try again.");
    } finally {
      setLoading(false);
    }
  };

  const maxReviews = results.length ? Math.max(...results.map((r) => r.reviewCount || 0)) : 0;
  const maxUseful = results.length
    ? Math.max(...results.map((r) => r.totalUsefulCount || 0))
    : 0;

  return (
    <section className="stack">
      <div className="hero-card">
        <h2>{condition}</h2>
        <p>{conditionInfo[condition].summary}</p>
      </div>

      <div className="toolbar toolbar-condensed">
        <div className="field">
          <label>Select Condition</label>
          <select value={condition} onChange={(e) => setCondition(e.target.value)}>
            <option value="Depression">Depression</option>
            <option value="Diabetes, Type 2">Diabetes, Type 2</option>
            <option value="High Blood Pressure">High Blood Pressure</option>
          </select>
        </div>

        <button onClick={handleAnalyze} disabled={loading}>
          {loading ? "Analyzing..." : "Compare Drugs"}
        </button>
      </div>

      {message && <div className="message-banner">{message}</div>}

      {results.length > 0 && (
        <>
          <div className="results-header">
            <div>
              <h3 className="panel-title">Condition Comparison Dashboard</h3>
              <p className="panel-subtitle">
                Here are the drugs for the condition you selected.
              </p>
            </div>
            <div className="results-badge">{results.length} drug(s)</div>
          </div>

          <div className="condition-card-grid">
            {results.slice(0, 10).map((item, index) => {
              const ratingPercent = ((item.avgRating || 0) / 10) * 100;
              const reviewPercent = maxReviews ? (item.reviewCount / maxReviews) * 100 : 0;
              const usefulPercent = maxUseful
                ? (item.totalUsefulCount / maxUseful) * 100
                : 0;

              return (
                <article className="condition-visual-card" key={`${item.drugName}-${index}`}>
                  <div className="visual-card-header">
                    <div>
                      <h3>
                        #{index + 1} {item.drugName}
                      </h3>
                      <p className="panel-subtitle">Ranked inside {condition}</p>
                    </div>
                    <span className={`effect-pill ${item.effectiveness.toLowerCase()}`}>
                      {item.effectiveness}
                    </span>
                  </div>

                  <div className="visual-metric">
                    <div className="metric-header">
                      <span>Average Rating</span>
                      <strong>{item.avgRating.toFixed(1)}/10</strong>
                    </div>
                    <div className="progress-track">
                      <div className="progress-fill rating-fill" style={{ width: `${ratingPercent}%` }} />
                    </div>
                  </div>

                  <div className="visual-metric">
                    <div className="metric-header">
                      <span>Review Strength</span>
                      <strong>{item.reviewCount} reviews</strong>
                    </div>
                    <div className="progress-track">
                      <div className="progress-fill review-fill" style={{ width: `${reviewPercent}%` }} />
                    </div>
                  </div>

                  <div className="visual-metric">
                    <div className="metric-header">
                      <span>Helpfulness Signal</span>
                      <strong>{item.totalUsefulCount} useful votes</strong>
                    </div>
                    <div className="progress-track">
                      <div className="progress-fill useful-fill" style={{ width: `${usefulPercent}%` }} />
                    </div>
                  </div>
                </article>
              );
            })}
          </div>
        </>
      )}

      {!loading && results.length === 0 && !message && (
        <div className="empty-state">
          <div>
            <strong>No comparison generated yet.</strong>
            <p>Choose a condition to see the results.</p>
          </div>
        </div>
      )}
    </section>
  );
}

export default ConditionAnalysisPage;
