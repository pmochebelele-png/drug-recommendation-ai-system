import { useState } from "react";

function DrugAnalysisPage() {
  const [drugName, setDrugName] = useState("");
  const [condition, setCondition] = useState("");
  const [results, setResults] = useState([]);
  const [message, setMessage] = useState("");
  const [loading, setLoading] = useState(false);
  const [expandedReviews, setExpandedReviews] = useState({});
  const [expandedReviewText, setExpandedReviewText] = useState({});

  const popularDrugs = [
    { name: "Metformin", condition: "Diabetes, Type 2" },
    { name: "Zoloft", condition: "Depression" },
    { name: "Lisinopril", condition: "High Blood Pressure" },
    { name: "Lexapro", condition: "Depression" },
    { name: "Amlodipine", condition: "High Blood Pressure" }
  ];

  const toggleReviews = (drugKey) => {
    setExpandedReviews(prev => ({
      ...prev,
      [drugKey]: !prev[drugKey]
    }));
  };

  const toggleReviewText = (reviewKey) => {
    setExpandedReviewText(prev => ({
      ...prev,
      [reviewKey]: !prev[reviewKey]
    }));
  };

  const handleAnalyze = async () => {
    if (!drugName.trim() && !condition) {
      setMessage("Please enter a drug name or select a condition to analyze.");
      return;
    }

    setLoading(true);
    setMessage("");
    setResults([]);

    try {
      const params = new URLSearchParams();

      if (drugName.trim()) params.append("drugName", drugName);
      if (condition.trim()) params.append("condition", condition);

      const response = await fetch(
        `http://127.0.0.1:5000/drug-analysis?${params.toString()}`
      );

      const data = await response.json();

      if (data.status !== "success") {
        setMessage(data.message || "No results found. Try a different drug name.");
        return;
      }

      setResults(data.results);
      
      if (data.results.length === 0) {
        setMessage("No drugs found matching your criteria.");
      }
    } catch (error) {
      console.error(error);
      setMessage("Could not connect to Flask backend. Make sure the server is running.");
    } finally {
      setLoading(false);
    }
  };

  const getEffectivenessPercent = (score) => {
    return Math.min((score / 10) * 100, 100);
  };

  const getUsefulPercent = (usefulCount) => {
    if (results.length === 0) return 0;
    const maxUseful = Math.max(...results.map((item) => item.totalUsefulCount));
    return maxUseful === 0 ? 0 : (usefulCount / maxUseful) * 100;
  };

  const getReviewPercent = (reviewCount) => {
    if (results.length === 0) return 0;
    const maxReviews = Math.max(...results.map((item) => item.reviewCount));
    return maxReviews === 0 ? 0 : (reviewCount / maxReviews) * 100;
  };

  const getEffectivenessColor = (score) => {
    if (score >= 8) return { bg: "#22c55e20", text: "#16a34a", border: "#22c55e" };
    if (score >= 6) return { bg: "#f59e0b20", text: "#d97706", border: "#f59e0b" };
    return { bg: "#ef444420", text: "#dc2626", border: "#ef4444" };
  };

  const getConditionLabel = (condition) => {
    switch(condition) {
      case "Depression": return "Depression";
      case "Diabetes, Type 2": return "Diabetes Type 2";
      case "High Blood Pressure": return "High Blood Pressure";
      default: return condition;
    }
  };

  const truncateText = (text, maxLength = 150) => {
    if (text.length <= maxLength) return text;
    return text.substring(0, maxLength) + "...";
  };

  const clearFilters = () => {
    setDrugName("");
    setCondition("");
    setResults([]);
    setMessage("");
  };

  return (
    <section>
      {/* Search Panel */}
      <div style={{ 
        background: "white", 
        padding: "1.5rem", 
        borderRadius: "16px",
        marginBottom: "1.5rem",
        boxShadow: "0 2px 8px rgba(0,0,0,0.05)"
      }}>
        <div style={{ marginBottom: "1rem" }}>
          <h3 style={{ margin: 0, fontSize: "1.1rem" }}>Search and Filter Drugs</h3>
          <p style={{ margin: "0.25rem 0 0", fontSize: "0.85rem", color: "#6b7280" }}>
            Search by drug name or filter by medical condition
          </p>
        </div>

        <div style={{ display: "flex", gap: "1rem", flexWrap: "wrap", alignItems: "flex-end" }}>
          <div style={{ flex: 2, minWidth: "200px" }}>
            <label style={{ display: "block", marginBottom: "0.5rem", fontWeight: "500", fontSize: "0.9rem" }}>
              Drug Name
            </label>
            <input
              placeholder="e.g., Metformin, Zoloft, Lisinopril"
              value={drugName}
              onChange={(e) => setDrugName(e.target.value)}
              style={{ 
                width: "100%",
                padding: "10px 12px",
                border: "1px solid #e5e7eb",
                borderRadius: "8px",
                fontSize: "0.9rem",
                backgroundColor: "white",
                color: "#1f2937"
              }}
            />
          </div>

          <div style={{ flex: 1, minWidth: "180px" }}>
            <label style={{ display: "block", marginBottom: "0.5rem", fontWeight: "500", fontSize: "0.9rem" }}>
              Medical Condition
            </label>
            <select 
              value={condition} 
              onChange={(e) => setCondition(e.target.value)}
              style={{ 
                width: "100%",
                padding: "10px 12px",
                border: "1px solid #e5e7eb",
                borderRadius: "8px",
                fontSize: "0.9rem",
                backgroundColor: "white",
                color: "#1f2937",
                cursor: "pointer"
              }}
            >
              <option value="" style={{ color: "#6b7280" }}>All Conditions</option>
              <option value="Depression" style={{ color: "#1f2937" }}>Depression</option>
              <option value="Diabetes, Type 2" style={{ color: "#1f2937" }}>Diabetes, Type 2</option>
              <option value="High Blood Pressure" style={{ color: "#1f2937" }}>High Blood Pressure</option>
            </select>
          </div>

          <div style={{ display: "flex", gap: "0.5rem" }}>
            <button onClick={handleAnalyze} disabled={loading} style={{ 
              padding: "10px 20px",
              background: "linear-gradient(135deg, #667eea 0%, #764ba2 100%)",
              color: "white",
              border: "none",
              borderRadius: "8px",
              cursor: loading ? "not-allowed" : "pointer",
              fontWeight: "600"
            }}>
              {loading ? "Analyzing..." : "Analyze Drug"}
            </button>
            
            {(drugName || condition) && (
              <button onClick={clearFilters} style={{ 
                background: "#6b7280",
                color: "white",
                padding: "10px 20px",
                border: "none",
                borderRadius: "8px",
                cursor: "pointer",
                fontWeight: "600"
              }}>
                Clear
              </button>
            )}
          </div>
        </div>

        {/* Popular Drugs Section */}
        <div style={{ 
          marginTop: "1.5rem", 
          paddingTop: "1rem", 
          borderTop: "1px solid #e5e7eb"
        }}>
          <p style={{ fontSize: "0.8rem", color: "#6b7280", margin: "0 0 0.5rem 0", fontWeight: "500" }}>
            Quick Search - Popular Drugs:
          </p>
          <div style={{ display: "flex", flexWrap: "wrap", gap: "0.5rem" }}>
            {popularDrugs.map((drug, idx) => (
              <button
                key={idx}
                onClick={() => {
                  setDrugName(drug.name);
                  setCondition(drug.condition);
                }}
                style={{
                  background: "#f3f4f6",
                  color: "#374151",
                  padding: "6px 12px",
                  fontSize: "0.75rem",
                  margin: 0,
                  border: "1px solid #e5e7eb",
                  borderRadius: "6px",
                  boxShadow: "none",
                  cursor: "pointer",
                  transition: "all 0.2s ease"
                }}
                onMouseEnter={(e) => {
                  e.currentTarget.style.background = "#e5e7eb";
                }}
                onMouseLeave={(e) => {
                  e.currentTarget.style.background = "#f3f4f6";
                }}
              >
                {drug.name}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Message Display */}
      {message && (
        <div style={{ 
          background: message.includes("⚠️") ? "#fef3c7" : "#fee2e2",
          borderLeft: `4px solid ${message.includes("⚠️") ? "#f59e0b" : "#ef4444"}`,
          padding: "1rem",
          borderRadius: "8px",
          marginBottom: "1rem"
        }}>
          {message}
        </div>
      )}

      {/* Results Section */}
      {results.length > 0 && (
        <div>
          <div style={{ 
            display: "flex", 
            justifyContent: "space-between", 
            alignItems: "center", 
            marginBottom: "1.5rem",
            flexWrap: "wrap",
            gap: "1rem"
          }}>
            <div>
              <h2 style={{ margin: 0 }}>Drug Analysis Results</h2>
              <p style={{ margin: "0.25rem 0 0", fontSize: "0.85rem", color: "#6b7280" }}>
                Showing detailed analysis of {results.length} drug{results.length !== 1 ? "s" : ""}
              </p>
            </div>
            <div style={{ 
              background: "linear-gradient(135deg, #667eea 0%, #764ba2 100%)",
              padding: "6px 16px", 
              borderRadius: "20px", 
              fontSize: "0.85rem",
              color: "white",
              fontWeight: "500"
            }}>
              {results.length} Result{results.length !== 1 ? "s" : ""}
            </div>
          </div>

          <div style={{
            display: "grid",
            gridTemplateColumns: "repeat(auto-fill, minmax(400px, 1fr))",
            gap: "1.5rem"
          }}>
            {results.slice(0, 10).map((item, index) => {
              const effectivenessPercent = getEffectivenessPercent(
                item.effectivenessScore || item.avgRating
              );
              const usefulPercent = getUsefulPercent(item.totalUsefulCount);
              const reviewPercent = getReviewPercent(item.reviewCount);
              const effectivenessScore = (item.effectivenessScore || item.avgRating).toFixed(1);
              const effectColor = getEffectivenessColor(parseFloat(effectivenessScore));
              const drugKey = `${item.drugName}-${item.condition}`;
              const isExpanded = expandedReviews[drugKey];

              return (
                <div
                  key={drugKey}
                  style={{
                    background: "#f9fafb",
                    border: "1px solid #e5e7eb",
                    borderRadius: "16px",
                    padding: "1.5rem",
                    transition: "all 0.3s ease"
                  }}
                  onMouseEnter={(e) => {
                    e.currentTarget.style.transform = "translateY(-4px)";
                    e.currentTarget.style.boxShadow = "0 8px 20px rgba(0,0,0,0.1)";
                  }}
                  onMouseLeave={(e) => {
                    e.currentTarget.style.transform = "translateY(0)";
                    e.currentTarget.style.boxShadow = "none";
                  }}
                >
                  {/* Header */}
                  <div style={{
                    display: "flex",
                    justifyContent: "space-between",
                    alignItems: "center",
                    marginBottom: "1rem"
                  }}>
                    <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
                      <h3 style={{ margin: 0 }}>{item.drugName}</h3>
                    </div>
                    <span style={{
                      background: effectColor.bg,
                      color: effectColor.text,
                      padding: "4px 12px",
                      borderRadius: "20px",
                      fontSize: "0.75rem",
                      fontWeight: "600",
                      border: `1px solid ${effectColor.border}`
                    }}>
                      {getConditionLabel(item.condition)}
                    </span>
                  </div>

                  {/* Score Circle */}
                  <div style={{ 
                    display: "flex", 
                    justifyContent: "center", 
                    margin: "1rem 0" 
                  }}>
                    <div style={{
                      width: "80px",
                      height: "80px",
                      borderRadius: "50%",
                      background: `linear-gradient(135deg, ${effectColor.border} 0%, ${effectColor.text} 100%)`,
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "center"
                    }}>
                      <div style={{ textAlign: "center", color: "white" }}>
                        <strong style={{ fontSize: "1.8rem", display: "block", lineHeight: "1" }}>{effectivenessScore}</strong>
                        <span style={{ fontSize: "0.8rem" }}>/10</span>
                      </div>
                    </div>
                  </div>

                  <p style={{ 
                    textAlign: "center", 
                    marginTop: "0.5rem",
                    fontWeight: "600",
                    color: effectColor.text
                  }}>
                    {item.effectiveness} Effectiveness
                  </p>

                  {/* Metrics */}
                  <div style={{ margin: "1rem 0" }}>
                    <div style={{ display: "flex", justifyContent: "space-between", marginBottom: "0.5rem", fontSize: "0.85rem" }}>
                      <span>Effectiveness Score</span>
                      <strong style={{ color: effectColor.text }}>{effectivenessScore}/10</strong>
                    </div>
                    <div style={{ background: "#e5e7eb", borderRadius: "10px", height: "8px", overflow: "hidden" }}>
                      <div
                        style={{ 
                          width: `${effectivenessPercent}%`,
                          height: "100%",
                          borderRadius: "10px",
                          background: `linear-gradient(90deg, ${effectColor.border}, ${effectColor.text})`,
                          transition: "width 0.3s ease"
                        }}
                      />
                    </div>
                  </div>

                  <div style={{ margin: "1rem 0" }}>
                    <div style={{ display: "flex", justifyContent: "space-between", marginBottom: "0.5rem", fontSize: "0.85rem" }}>
                      <span>Usefulness</span>
                      <strong>{item.totalUsefulCount.toLocaleString()} found helpful</strong>
                    </div>
                    <div style={{ background: "#e5e7eb", borderRadius: "10px", height: "8px", overflow: "hidden" }}>
                      <div
                        style={{ 
                          width: `${usefulPercent}%`,
                          height: "100%",
                          borderRadius: "10px",
                          background: "linear-gradient(90deg, #3b82f6, #2563eb)",
                          transition: "width 0.3s ease"
                        }}
                      />
                    </div>
                  </div>

                  <div style={{ margin: "1rem 0" }}>
                    <div style={{ display: "flex", justifyContent: "space-between", marginBottom: "0.5rem", fontSize: "0.85rem" }}>
                      <span>Review Volume</span>
                      <strong>{item.reviewCount.toLocaleString()} reviews</strong>
                    </div>
                    <div style={{ background: "#e5e7eb", borderRadius: "10px", height: "8px", overflow: "hidden" }}>
                      <div
                        style={{ 
                          width: `${reviewPercent}%`,
                          height: "100%",
                          borderRadius: "10px",
                          background: "linear-gradient(90deg, #f59e0b, #d97706)",
                          transition: "width 0.3s ease"
                        }}
                      />
                    </div>
                  </div>

                  {/* Review Panel */}
                  <div style={{ marginTop: "1rem", paddingTop: "1rem", borderTop: "1px solid #e5e7eb" }}>
                    <div style={{ 
                      display: "flex", 
                      justifyContent: "space-between", 
                      alignItems: "center",
                      marginBottom: "0.75rem"
                    }}>
                      <h4 style={{ margin: 0, fontSize: "0.9rem" }}>Patient Reviews</h4>
                      {item.reviews && item.reviews.length > 3 && (
                        <button
                          onClick={() => toggleReviews(drugKey)}
                          style={{
                            background: "none",
                            color: "#667eea",
                            fontSize: "0.7rem",
                            padding: "4px 8px",
                            margin: 0,
                            cursor: "pointer",
                            border: "none"
                          }}
                        >
                          {isExpanded ? "Show Less" : `Show All (${item.reviews.length})`}
                        </button>
                      )}
                    </div>

                    {item.reviews && item.reviews.length > 0 ? (
                      <div style={{ maxHeight: isExpanded ? "none" : "400px", overflowY: "auto" }}>
                        {(isExpanded ? item.reviews : item.reviews.slice(0, 3)).map((review, i) => {
                          const reviewKey = `${drugKey}-review-${i}`;
                          const isTextExpanded = expandedReviewText[reviewKey];
                          const shouldTruncate = review.review.length > 200;
                          
                          return (
                            <div key={i} style={{
                              background: "white",
                              padding: "0.75rem",
                              margin: "0.5rem 0",
                              borderRadius: "8px",
                              border: "1px solid #e5e7eb"
                            }}>
                              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "0.5rem" }}>
                                <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
                                  <div>
                                    <span style={{ fontWeight: "bold", color: "#f59e0b" }}>
                                      Rating: {review.rating}/10
                                    </span>
                                    <span style={{ marginLeft: "8px", fontSize: "0.75rem", color: "#6b7280" }}>
                                      {review.usefulCount} found helpful
                                    </span>
                                  </div>
                                </div>
                              </div>

                              <p style={{ 
                                fontSize: "0.8rem",
                                margin: "0.5rem 0 0",
                                lineHeight: "1.5",
                                color: "#374151",
                                whiteSpace: "pre-wrap",
                                wordBreak: "break-word"
                              }}>
                                {isTextExpanded || !shouldTruncate 
                                  ? review.review 
                                  : truncateText(review.review, 200)}
                              </p>
                              
                              {shouldTruncate && (
                                <button
                                  onClick={() => toggleReviewText(reviewKey)}
                                  style={{
                                    background: "none",
                                    border: "none",
                                    color: "#667eea",
                                    fontSize: "0.7rem",
                                    marginTop: "0.5rem",
                                    cursor: "pointer",
                                    padding: "4px 8px",
                                    display: "inline-block"
                                  }}
                                >
                                  {isTextExpanded ? "Show less" : "Read more"}
                                </button>
                              )}
                            </div>
                          );
                        })}
                      </div>
                    ) : (
                      <p style={{ textAlign: "center", color: "#6b7280", fontSize: "0.8rem" }}>
                        No reviews available for this drug yet.
                      </p>
                    )}
                  </div>

                  {/* Quick Stats Footer */}
                  <div style={{
                    marginTop: "1rem",
                    paddingTop: "0.75rem",
                    borderTop: "1px solid #e5e7eb",
                    display: "flex",
                    justifyContent: "space-between",
                    fontSize: "0.7rem",
                    color: "#6b7280"
                  }}>
                    <span>Rating: {effectivenessScore}/10</span>
                    <span>Helpful: {item.totalUsefulCount} votes</span>
                    <span>Reviews: {item.reviewCount}</span>
                  </div>
                </div>
              );
            })}
          </div>

          {results.length > 10 && (
            <div style={{ 
              textAlign: "center", 
              marginTop: "2rem", 
              padding: "1rem",
              background: "#f3f4f6",
              borderRadius: "8px",
              color: "#6b7280"
            }}>
              Showing top 10 of {results.length} drugs. Refine your search for more specific results.
            </div>
          )}
        </div>
      )}

      {/* Empty State */}
      {!loading && results.length === 0 && !message && (
        <div style={{ 
          textAlign: "center", 
          padding: "3rem",
          background: "white",
          borderRadius: "16px",
          marginTop: "1rem"
        }}>
          <span style={{ fontSize: "4rem" }}>🔍</span>
          <h3 style={{ margin: "1rem 0 0.5rem" }}>No Analysis Yet</h3>
          <p style={{ color: "#6b7280", maxWidth: "400px", margin: "0 auto" }}>
            Enter a drug name or select a condition above to see detailed effectiveness analysis, patient reviews, and satisfaction scores.
          </p>
          <div style={{ marginTop: "1rem", fontSize: "0.8rem", color: "#6b7280" }}>
            Try searching for: Metformin, Zoloft, or Lisinopril
          </div>
        </div>
      )}
    </section>
  );
}

export default DrugAnalysisPage;