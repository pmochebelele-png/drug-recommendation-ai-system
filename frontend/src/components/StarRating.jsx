import { useState } from "react";

function StarRating({ rating, maxStars = 10, interactive = false, onRate, size = "medium" }) {
  const [hoverRating, setHoverRating] = useState(0);

  const getStarSize = () => {
    if (size === "large") return "1.9rem";
    if (size === "small") return "1rem";
    return "1.35rem";
  };

  const displayRating = hoverRating > 0 && interactive ? hoverRating : rating;

  return (
    <div style={{ display: "flex", alignItems: "center", gap: "10px", flexWrap: "wrap" }}>
      <div style={{ display: "flex", gap: "4px", flexWrap: "wrap" }}>
        {Array.from({ length: maxStars }, (_, index) => {
          const value = index + 1;
          const active = value <= displayRating;

          return (
            <span
              key={value}
              onClick={() => interactive && onRate?.(value)}
              onMouseEnter={() => interactive && setHoverRating(value)}
              onMouseLeave={() => interactive && setHoverRating(0)}
              style={{
                cursor: interactive ? "pointer" : "default",
                fontSize: getStarSize(),
                color: active ? "#dca34d" : "#d8d0c2",
                transition: "transform 0.14s ease, color 0.14s ease",
                transform: active ? "translateY(-1px)" : "none",
              }}
            >
              ★
            </span>
          );
        })}
      </div>

      <span className="muted" style={{ fontSize: "0.9rem", fontWeight: 700 }}>
        {displayRating > 0 ? `${displayRating}/${maxStars}` : "No rating yet"}
      </span>
    </div>
  );
}

export default StarRating;
