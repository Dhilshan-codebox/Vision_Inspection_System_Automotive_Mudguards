import React from 'react';

/**
 * Crisp SVG defect bounding-box overlay in 640x640 image coordinates.
 */
export function BoundingBoxCanvas({ bbox, label, confidence, showBoxes, decision }) {
  if (!showBoxes || !bbox || bbox.length !== 4 || label === 'good') {
    return null;
  }

  const [x1, y1, x2, y2] = bbox;
  const width = Math.max(4, x2 - x1);
  const height = Math.max(4, y2 - y1);
  const isReview = decision === 'REVIEW' || confidence < 0.65;
  const strokeColor = isReview ? '#F59E0B' : '#E11D48';

  const labelY = y1 > 28 ? y1 - 24 : y2 + 4;

  return (
    <svg
      viewBox="0 0 640 640"
      className="absolute inset-0 w-full h-full pointer-events-none"
      preserveAspectRatio="none"
    >
      {/* Bounding Box */}
      <rect
        x={x1}
        y={y1}
        width={width}
        height={height}
        fill={strokeColor}
        fillOpacity="0.10"
        stroke={strokeColor}
        strokeWidth="3"
        rx="2"
      />

      {/* Corner Ticks */}
      <path
        d={`M ${x1} ${y1 + 12} L ${x1} ${y1} L ${x1 + 12} ${y1}`}
        fill="none"
        stroke={strokeColor}
        strokeWidth="4"
      />
      <path
        d={`M ${x2 - 12} ${y2} L ${x2} ${y2} L ${x2} ${y2 - 12}`}
        fill="none"
        stroke={strokeColor}
        strokeWidth="4"
      />

      {/* Label Tag */}
      <g transform={`translate(${x1}, ${labelY})`}>
        <rect
          x="0"
          y="0"
          width={Math.max(130, label.length * 8 + 64)}
          height="22"
          rx="2"
          fill={strokeColor}
        />
        <text
          x="7"
          y="15"
          fill="#FFFFFF"
          fontSize="12"
          fontFamily='"JetBrains Mono", monospace'
          fontWeight="600"
        >
          {label} {(confidence * 100).toFixed(1)}%
        </text>
      </g>
    </svg>
  );
}
