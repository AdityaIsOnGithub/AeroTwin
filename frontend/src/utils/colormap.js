const RAMPS = {
  temperature: [
    [0.0, 0.14, 0.29, 0.49],
    [0.32, 0.16, 0.56, 0.62],
    [0.643, 0.85, 0.47, 0.21],
    [0.85, 0.91, 0.29, 0.18],
    [1.0, 0.98, 0.89, 0.62],
  ],
  gradient: [
    [0.0, 0.11, 0.16, 0.24],
    [0.35, 0.22, 0.39, 0.52],
    [0.7, 0.85, 0.47, 0.21],
    [1.0, 0.98, 0.91, 0.72],
  ],
  residual: [
    [0.0, 0.13, 0.36, 0.31],
    [0.4, 0.29, 0.62, 0.47],
    [0.75, 0.85, 0.55, 0.22],
    [1.0, 0.86, 0.24, 0.22],
  ],
};

export const INSPECT_MODES = [
  {
    id: "temperature",
    label: "Temperature",
    title: "Surface temperature (K)",
    description: "Normalized PINN prediction scaled to Inconel 718 Kelvin range.",
    cssGradient:
      "linear-gradient(90deg, #244a7d 0%, #298f9e 32%, #d97736 64.3%, #e84a2e 85%, #fae39e 100%)",
  },
  {
    id: "gradient",
    label: "Thermal gradient",
    title: "Spatial thermal gradient (K/m)",
    description: "Autograd ||grad T|| proxy indicating localized thermal stress.",
    cssGradient:
      "linear-gradient(90deg, #1c293d 0%, #386385 35%, #d97736 70%, #fae8b8 100%)",
  },
  {
    id: "residual",
    label: "PDE residual",
    title: "Point-wise PDE residual |R|",
    description: "Heat-equation trust overlay; lower values obey physics more tightly.",
    cssGradient:
      "linear-gradient(90deg, #215c4f 0%, #4a9e78 40%, #d98c38 75%, #db3d38 100%)",
  },
];

function sampleRamp(stops, value, minVal, maxVal) {
  const span = Math.max(maxVal - minVal, 1e-6);
  const t = Math.min(1, Math.max(0, (value - minVal) / span));

  for (let i = 0; i < stops.length - 1; i += 1) {
    const [t0, r0, g0, b0] = stops[i];
    const [t1, r1, g1, b1] = stops[i + 1];
    if (t >= t0 && t <= t1) {
      const f = (t - t0) / Math.max(t1 - t0, 1e-6);
      return [
        r0 + (r1 - r0) * f,
        g0 + (g1 - g0) * f,
        b0 + (b1 - b0) * f,
      ];
    }
  }
  const last = stops[stops.length - 1];
  return [last[1], last[2], last[3]];
}

export function getTemperatureRgb(tempK, minK, maxK) {
  return sampleRamp(RAMPS.temperature, tempK, minK, maxK);
}

export function getModeBounds(mode, meshData, globalRanges) {
  if (mode === "temperature") {
    return [meshData.physics.t_cool_k, meshData.physics.t_gas_k];
  }
  if (mode === "gradient") {
    const maxGrad = Math.max(globalRanges?.grad_k_per_m?.[1] || 1, 1);
    return [0, maxGrad];
  }
  const maxRes = Math.max(
    globalRanges?.abs_residual_p95 || globalRanges?.abs_residual?.[1] || 0.25,
    0.05
  );
  return [0, maxRes];
}

export function buildFieldVertexColors(
  mode,
  frameData,
  meshData,
  globalRanges,
  highlightOverheat,
  target = null
) {
  const stops = RAMPS[mode] || RAMPS.temperature;
  const [minVal, maxVal] = getModeBounds(mode, meshData, globalRanges);
  const threshold = meshData.physics.overheat_threshold_k;
  const applyOverheat = Boolean(highlightOverheat && mode === "temperature");

  const values =
    mode === "gradient"
      ? frameData.grad_k_per_m
      : mode === "residual"
        ? frameData.abs_residual
        : frameData.temp_k;

  const neededLen = values.length * 3;
  const colors =
    target && target.length === neededLen
      ? target
      : new Float32Array(neededLen);

  for (let i = 0; i < values.length; i += 1) {
    const isOverheat = applyOverheat && frameData.temp_k[i] > threshold;

    if (isOverheat) {
      colors[i * 3] = 0.96;
      colors[i * 3 + 1] = 0.28;
      colors[i * 3 + 2] = 0.18;
    } else {
      const [r, g, b] = sampleRamp(stops, values[i], minVal, maxVal);
      const dim = applyOverheat ? 0.52 : 1.0;
      colors[i * 3] = r * dim;
      colors[i * 3 + 1] = g * dim;
      colors[i * 3 + 2] = b * dim;
    }
  }
  return colors;
}

export function computePercentile(frames, fieldKey, percentile = 0.95) {
  const pooled = [];
  for (let f = 0; f < frames.length; f += 1) {
    const arr = frames[f][fieldKey];
    for (let i = 0; i < arr.length; i += 2) {
      pooled.push(arr[i]);
    }
  }
  if (pooled.length === 0) return 1;
  pooled.sort((a, b) => a - b);
  const idx = Math.min(pooled.length - 1, Math.floor(pooled.length * percentile));
  return Math.max(pooled[idx], 1e-4);
}