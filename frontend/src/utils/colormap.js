const THERMAL_STOPS = [
  [0.0, 0.14, 0.29, 0.49],
  [0.32, 0.16, 0.56, 0.62],
  [0.643, 0.85, 0.47, 0.21],
  [0.85, 0.91, 0.29, 0.18],
  [1.0, 0.98, 0.89, 0.62],
];

export function sampleThermalRGB(value, minVal, maxVal) {
  const span = Math.max(maxVal - minVal, 1e-6);
  const t = Math.min(1, Math.max(0, (value - minVal) / span));

  for (let i = 0; i < THERMAL_STOPS.length - 1; i += 1) {
    const [t0, r0, g0, b0] = THERMAL_STOPS[i];
    const [t1, r1, g1, b1] = THERMAL_STOPS[i + 1];
    if (t >= t0 && t <= t1) {
      const f = (t - t0) / Math.max(t1 - t0, 1e-6);
      return [
        r0 + (r1 - r0) * f,
        g0 + (g1 - g0) * f,
        b0 + (b1 - b0) * f,
      ];
    }
  }
  const last = THERMAL_STOPS[THERMAL_STOPS.length - 1];
  return [last[1], last[2], last[3]];
}

export function buildVertexColors(values, minVal, maxVal) {
  const colors = new Float32Array(values.length * 3);
  for (let i = 0; i < values.length; i += 1) {
    const [r, g, b] = sampleThermalRGB(values[i], minVal, maxVal);
    colors[i * 3] = r;
    colors[i * 3 + 1] = g;
    colors[i * 3 + 2] = b;
  }
  return colors;
}