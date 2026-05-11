import { useEffect, useState } from "react";
import SatisfactionSummary from "../components/SatisfactionSummary";
import StarRating from "../components/StarRating";
import RatingDistribution from "../components/RatingDistribution";

function RatingPage() {
  const [selectedCondition, setSelectedCondition] = useState("Depression");
  const [selectedDrug, setSelectedDrug] = useState("");
  const [patientReview, setPatientReview] = useState("");
  const [currentRating, setCurrentRating] = useState(0);
  const [drugs, setDrugs] = useState([]);
  const [loadingDrugs, setLoadingDrugs] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [showSuccess, setShowSuccess] = useState(false);
  const [error, setError] = useState("");

  const fetchDrugs = async (condition) => {
    setLoadingDrugs(true);
    setError("");

    try {
      const response = await fetch(
        `http://127.0.0.1:5000/drugs-by-condition?condition=${encodeURIComponent(condition)}`
      );
      
      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`);
      }
      
      const data = await response.json();
      
      if (data.status === "success") {
        setDrugs(data.drugs || []);
      } else {
        setError(data.message || "Failed to load drugs");
        setDrugs([]);
      }
    } catch (error) {
      console.error("Fetch error:", error);
      setError("Cannot connect to backend. Make sure server is running on http://127.0.0.1:5000");
      setDrugs([]);
    } finally {
      setLoadingDrugs(false);
    }
  };

  useEffect(() => {
    fetchDrugs(selectedCondition);
    setSelectedDrug("");
    setPatientReview("");
    setCurrentRating(0);
    setShowSuccess(false);
    setError("");
  }, [selectedCondition]);

  const handleRating = (ratingValue) => {
    setCurrentRating(ratingValue);
  };

  const handleDrugChange = (drugId) => {
    setSelectedDrug(drugId);
    setCurrentRating(0); // Reset rating when drug changes
    setError("");
  };

  const handleSubmitFeedback = async () => {
    // Validate form
    if (!selectedDrug) {
      setError("Please select a drug");
      return;
    }
    
    if (!currentRating || currentRating === 0) {
      setError("Please provide a rating for the drug (1-10)");
      return;
    }
    
    if (!patientReview.trim()) {
      setError("Please write a review");
      return;
    }

    setSubmitting(true);
    setError("");

    const selectedDrugName = drugs.find((drug) => drug.id === selectedDrug)?.name || "";

    try {
      const response = await fetch("http://127.0.0.1:5000/save-feedback", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          condition: selectedCondition,
          drugId: selectedDrug,
          drugName: selectedDrugName,
          review: patientReview,
          rating: currentRating,  // Send direct rating value
        }),
      });

      const data = await response.json();

      if (data.status === "success") {
        setShowSuccess(true);
        setPatientReview("");
        setCurrentRating(0);
        setSelectedDrug("");
        
        // Refresh drug list to show updated ratings
        fetchDrugs(selectedCondition);
        
        // Hide success message after 3 seconds
        setTimeout(() => setShowSuccess(false), 3000);
      } else {
        setError(data.message || "Failed to save feedback");
      }
    } catch (error) {
      console.error("Submit error:", error);
      setError("Could not connect to backend. Make sure the Flask server is running.");
    } finally {
      setSubmitting(false);
    }
  };

  const selectedDrugData = drugs.find((drug) => drug.id === selectedDrug);

  return (
    <section className="stack">
      {showSuccess && (
        <div className="message-banner success">
          ✓ Feedback saved successfully. Thank you!
        </div>
      )}

      {error && (
        <div className="message-banner error">
          ⚠️ {error}
        </div>
      )}

      <div className="feedback-panel">
        <div>
          <h3 className="panel-title">Feedback Form</h3>
          <p className="panel-subtitle">
            Choose a condition, pick a drug, add a rating, and write a short review.
          </p>
        </div>

        <div className="rating-grid">
          <div className="stack">
            <div className="field">
              <label>Condition</label>
              <select
                value={selectedCondition}
                onChange={(e) => setSelectedCondition(e.target.value)}
              >
                <option value="Depression">Depression</option>
                <option value="Diabetes, Type 2">Diabetes, Type 2</option>
                <option value="High Blood Pressure">High Blood Pressure</option>
              </select>
            </div>

            <div className="field">
              <label>Drug</label>
              <select 
                value={selectedDrug} 
                onChange={(e) => handleDrugChange(e.target.value)}
                disabled={loadingDrugs}
              >
                <option value="">Select a drug</option>
                {loadingDrugs ? (
                  <option disabled>Loading drugs...</option>
                ) : (
                  drugs.map((drug) => (
                    <option key={drug.id} value={drug.id}>
                      {drug.name} {drug.avgRating ? `(⭐ ${drug.avgRating.toFixed(1)}/10)` : ""}
                    </option>
                  ))
                )}
              </select>
              {drugs.length === 0 && !loadingDrugs && (
                <p style={{ fontSize: "0.75rem", color: "#ef4444", marginTop: "0.25rem" }}>
                  No drugs available for {selectedCondition}
                </p>
              )}
            </div>

            <div className="field">
              <label>Review</label>
              <textarea
                placeholder="Describe your experience with the selected drug. Minimum 10 characters with meaningful description."
                value={patientReview}
                onChange={(e) => setPatientReview(e.target.value)}
                rows={4}
              />
              {patientReview && patientReview.length < 10 && (
                <p style={{ fontSize: "0.7rem", color: "#f59e0b", marginTop: "0.25rem" }}>
                  Please provide more detail (minimum 10 characters)
                </p>
              )}
            </div>
          </div>

          <div className="distribution-card">
            <h3 className="panel-title">Your Rating</h3>
            <p className="panel-subtitle">
              Select a drug, then rate it from 1 to 10.
            </p>

            {selectedDrugData ? (
              <div className="stack">
                <div className="stat-card">
                  <span className="meta-label">Selected Drug</span>
                  <strong>{selectedDrugData.name}</strong>
                  <p className="panel-subtitle">
                    Current average rating: {selectedDrugData.avgRating?.toFixed?.(1) || "No ratings yet"}/10
                  </p>
                </div>

                <StarRating
                  rating={currentRating}
                  maxStars={10}
                  interactive={true}
                  onRate={handleRating}
                  size="large"
                />
                
                {currentRating > 0 && (
                  <p style={{ textAlign: "center", fontSize: "0.8rem", color: "#6b7280" }}>
                    You rated this {currentRating}/10
                  </p>
                )}
              </div>
            ) : (
              <div className="empty-state">
                <div>
                  <strong>Select a drug first.</strong>
                  <p>Your rating options will appear here.</p>
                </div>
              </div>
            )}
          </div>
        </div>

        <button
          onClick={handleSubmitFeedback}
          disabled={submitting || !selectedDrug || !currentRating || !patientReview.trim() || patientReview.length < 10}
        >
          {submitting ? "Submitting..." : "Save Feedback"}
        </button>
      </div>

      <SatisfactionSummary ratings={{ [selectedDrug]: currentRating }} totalDrugs={selectedDrug ? 1 : 0} />
      <RatingDistribution ratings={{ [selectedDrug]: currentRating }} />
    </section>
  );
}

export default RatingPage;