function RatingDistribution({ ratings }) {
  const values = Object.values(ratings).filter((rating) => rating > 0);
  if (!values.length) return null;

  const buckets = [
    { label: "9 to 10", color: "#1f8f63", count: values.filter((v) => v >= 9).length },
    { label: "7 to 8", color: "#dca34d", count: values.filter((v) => v >= 7 && v < 9).length },
    { label: "5 to 6", color: "#c47a2c", count: values.filter((v) => v >= 5 && v < 7).length },
    { label: "1 to 4", color: "#b8483f", count: values.filter((v) => v < 5).length },
  ];

  return (
    <div className="distribution-card">
      <h3 className="panel-title">Rating Overview</h3>
      <p className="panel-subtitle">
        A simple view of the ratings you have entered.
      </p>

      <div className="stack" style={{ marginTop: "8px" }}>
        {buckets.map((bucket) => {
          const percentage = (bucket.count / values.length) * 100;
          return (
            <div key={bucket.label}>
              <div className="metric-header">
                <span>{bucket.label}</span>
                <strong>{bucket.count}</strong>
              </div>
              <div className="progress-track">
                <div
                  className="progress-fill"
                  style={{ width: `${percentage}%`, background: bucket.color }}
                />
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

export default RatingDistribution;
