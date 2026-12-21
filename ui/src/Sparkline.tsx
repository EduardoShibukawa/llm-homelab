export interface SparklineProps {
  data: number[];
  width?: number;
  height?: number;
}

/** Minimal inline-SVG sparkline for a number series. */
export function Sparkline({ data, width = 240, height = 40 }: SparklineProps) {
  const pad = 2;
  const values = data.filter((v) => Number.isFinite(v));
  if (values.length === 0) {
    return (
      <svg
        className="sparkline"
        width={width}
        height={height}
        role="img"
        aria-label="no data"
      />
    );
  }
  const min = Math.min(...values);
  const max = Math.max(...values);
  const range = max - min || 1;
  const step = values.length === 1 ? 0 : (width - pad * 2) / (values.length - 1);
  const points = values
    .map((v, i) => {
      const x = pad + i * step;
      const y = pad + (height - pad * 2) * (1 - (v - min) / range);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
  return (
    <svg
      className="sparkline"
      width={width}
      height={height}
      role="img"
      aria-label="sparkline"
    >
      <polyline
        points={points}
        fill="none"
        stroke="currentColor"
        strokeWidth="1.5"
        strokeLinejoin="round"
        strokeLinecap="round"
      />
    </svg>
  );
}
