function SatisfactionSummary({ ratings, totalDrugs }) {
  const ratedDrugs = Object.keys(ratings).filter((id) => ratings[id] > 0);
  if (!ratedDrugs.length) return null;

  const totalRating = ratedDrugs.reduce((sum, id) => sum + ratings[id], 0);
  const avgUserRating = totalRating / ratedDrugs.length;
  const totalPossible = totalDrugs * 10;
  const currentTotal = Object.values(ratings).reduce((sum, score) => sum + score, 0);
  const completionPercent = totalPossible > 0 ? (currentTotal / totalPossible) * 100 : 0;

  return (
    <div className="summary-grid">
      <div className="stat-card">
        <span className="meta-label">Average Rating</span>
        <strong>{avgUserRating.toFixed(1)}/10</strong>
        <p className="panel-subtitle">The average score from the ratings you entered.</p>
      </div>

      <div className="stat-card">
        <span className="meta-label">Rated Drugs</span>
        <strong>{ratedDrugs.length}</strong>
        <p className="panel-subtitle">How many drugs you have rated so far.</p>
      </div>

      <div className="stat-card">
        <span className="meta-label">Completion</span>
        <strong>{Math.round(completionPercent)}%</strong>
        <p className="panel-subtitle">How much of the current form is complete.</p>
      </div>
    </div>
  );
}

export default SatisfactionSummary;
