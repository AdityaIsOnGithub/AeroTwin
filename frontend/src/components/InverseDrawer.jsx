import { useMemo, useState } from "react";
import { getSensorReadout } from "../utils/sensors";

function findClosestPoint(history, targetStep) {
  if (!Array.isArray(history) || history.length === 0) return null;
  let best = history[0];
  let bestDist = Math.abs(history[0].step - targetStep);
  for (let i = 1; i < history.length; i += 1) {
    const d = Math.abs(history[i].step - targetStep);
    if (d < bestDist) {
      best = history[i];
      bestDist = d;
    }
  }
  return best;
}

function findClosestFrame(frames, targetTime) {
  if (!Array.isArray(frames) || frames.length === 0) return null;
  let best = frames[0];
  let bestDist = Math.abs(frames[0].time_sec - targetTime);
  for (let i = 1; i < frames.length; i += 1) {
    const d = Math.abs(frames[i].time_sec - targetTime);
    if (d < bestDist) {
      best = frames[i];
      bestDist = d;
    }
  }
  return best;
}

function ConvergenceChart({ lowLog, highLog }) {
  const [hoverStep, setHoverStep] = useState(null);

  const chart = useMemo(() => {
    const width = 392;
    const height = 216;
    const pad = { top: 22, right: 14, bottom: 30, left: 42 };
    const innerW = width - pad.left - pad.right;
    const innerH = height - pad.top - pad.bottom;

    const lowHist = lowLog?.history || [];
    const highHist = highLog?.history || [];
    const trueK = lowLog?.summary?.true_conductivity_w_mk || 11.4;

    const maxStep = Math.max(
      lowHist[lowHist.length - 1]?.step || 2200,
      highHist[highHist.length - 1]?.step || 2200,
      2200
    );
    const yMin = 6.0;
    const yMax = 17.0;

    const sx = (step) => pad.left + (step / maxStep) * innerW;
    const sy = (kVal) => pad.top + ((yMax - kVal) / (yMax - yMin)) * innerH;

    const toPath = (hist) =>
      hist
        .map(
          (pt, idx) =>
            `${idx === 0 ? "M" : "L"}${sx(pt.step).toFixed(1)},${sy(pt.conductivity_w_mk).toFixed(1)}`
        )
        .join(" ");

    return {
      width,
      height,
      pad,
      innerW,
      innerH,
      maxStep,
      trueK,
      sx,
      sy,
      lowPath: toPath(lowHist),
      highPath: toPath(highHist),
      lowHist,
      highHist,
      yTicks: [6, 9, 11.4, 14, 17],
      xTicks: [0, 600, 1200, 1800, 2200],
    };
  }, [lowLog, highLog]);

  const hoverLow = hoverStep !== null ? findClosestPoint(chart.lowHist, hoverStep) : null;
  const hoverHigh = hoverStep !== null ? findClosestPoint(chart.highHist, hoverStep) : null;

  const handlePointerMove = (e) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const relX = ((e.clientX - rect.left) / rect.width) * chart.width;
    const ratio = Math.min(1, Math.max(0, (relX - chart.pad.left) / chart.innerW));
    setHoverStep(ratio * chart.maxStep);
  };

  return (
    <div className="chart-block">
      <div className="chart-head">
        <h3>Conductivity convergence</h3>
        <span className="chart-unit">W / (m·K)</span>
      </div>
      <svg
        viewBox={`0 0 ${chart.width} ${chart.height}`}
        className="svg-chart"
        role="img"
        aria-label="Bidirectional conductivity convergence from minus 40 percent and plus 40 percent initialization"
      >
        <rect
          x={chart.pad.left}
          y={chart.sy(chart.trueK * 1.05)}
          width={chart.innerW}
          height={chart.sy(chart.trueK * 0.95) - chart.sy(chart.trueK * 1.05)}
          fill="rgba(74, 158, 120, 0.14)"
        />

        {chart.yTicks.map((tick) => (
          <g key={`y-${tick}`}>
            <line
              x1={chart.pad.left}
              y1={chart.sy(tick)}
              x2={chart.pad.left + chart.innerW}
              y2={chart.sy(tick)}
              stroke={tick === 11.4 ? "rgba(232, 237, 242, 0.45)" : "rgba(255, 255, 255, 0.06)"}
              strokeDasharray={tick === 11.4 ? "4 3" : undefined}
            />
            <text
              x={chart.pad.left - 6}
              y={chart.sy(tick) + 3.5}
              textAnchor="end"
              className="svg-tick"
            >
              {tick === 11.4 ? "11.4" : tick}
            </text>
          </g>
        ))}

        {chart.xTicks.map((tick) => (
          <text
            key={`x-${tick}`}
            x={chart.sx(tick)}
            y={chart.height - 8}
            textAnchor="middle"
            className="svg-tick"
          >
            {tick}
          </text>
        ))}

        <line
          x1={chart.sx(600)}
          y1={chart.pad.top}
          x2={chart.sx(600)}
          y2={chart.pad.top + chart.innerH}
          stroke="rgba(255, 255, 255, 0.14)"
          strokeDasharray="2 3"
        />
        <line
          x1={chart.sx(1800)}
          y1={chart.pad.top}
          x2={chart.sx(1800)}
          y2={chart.pad.top + chart.innerH}
          stroke="rgba(255, 255, 255, 0.14)"
          strokeDasharray="2 3"
        />

        <text x={chart.sx(300)} y={12} textAnchor="middle" className="svg-phase">
          Warmup
        </text>
        <text x={chart.sx(1200)} y={12} textAnchor="middle" className="svg-phase">
          Joint Adam
        </text>
        <text x={chart.sx(2000)} y={12} textAnchor="middle" className="svg-phase">
          L-BFGS
        </text>

        <path
          d={chart.lowPath}
          fill="none"
          stroke="#4a9e78"
          strokeWidth="2.1"
          strokeLinejoin="round"
        />
        <path
          d={chart.highPath}
          fill="none"
          stroke="#d97736"
          strokeWidth="2.1"
          strokeLinejoin="round"
        />

        {hoverLow && hoverHigh && (
          <g>
            <line
              x1={chart.sx(hoverLow.step)}
              y1={chart.pad.top}
              x2={chart.sx(hoverLow.step)}
              y2={chart.pad.top + chart.innerH}
              stroke="rgba(232, 237, 242, 0.35)"
              strokeWidth="1"
            />
            <circle
              cx={chart.sx(hoverLow.step)}
              cy={chart.sy(hoverLow.conductivity_w_mk)}
              r="3.5"
              fill="#4a9e78"
            />
            <circle
              cx={chart.sx(hoverHigh.step)}
              cy={chart.sy(hoverHigh.conductivity_w_mk)}
              r="3.5"
              fill="#d97736"
            />
          </g>
        )}

        <rect
          x={chart.pad.left}
          y={chart.pad.top}
          width={chart.innerW}
          height={chart.innerH}
          fill="transparent"
          onMouseMove={handlePointerMove}
          onMouseLeave={() => setHoverStep(null)}
        />
      </svg>

      <div className="chart-legend">
        <span className="legend-item">
          <i className="swatch swatch-sage" />
          -40% init ({lowLog?.summary?.recovered_conductivity_w_mk?.toFixed(2)})
        </span>
        <span className="legend-item">
          <i className="swatch swatch-copper" />
          +40% init ({highLog?.summary?.recovered_conductivity_w_mk?.toFixed(2)})
        </span>
        <span className="legend-item">
          <i className="swatch swatch-band" />
          ±5% band
        </span>
      </div>

      <div className="hover-strip">
        {hoverLow && hoverHigh ? (
          <span>
            Step {hoverLow.step}: -40% {hoverLow.conductivity_w_mk.toFixed(2)} (
            {hoverLow.rel_error_pct.toFixed(2)}%) · +40%{" "}
            {hoverHigh.conductivity_w_mk.toFixed(2)} ({hoverHigh.rel_error_pct.toFixed(2)}%)
          </span>
        ) : (
          <span>Hover chart to inspect step-by-step conductivity and error.</span>
        )}
      </div>
    </div>
  );
}

function NoiseSweepChart({ sweepData }) {
  const rows = sweepData?.noise_robustness_sweep || [];
  if (rows.length === 0) return null;

  const width = 392;
  const height = 160;
  const pad = { top: 22, right: 14, bottom: 26, left: 36 };
  const innerW = width - pad.left - pad.right;
  const innerH = height - pad.top - pad.bottom;
  const maxErr = Math.max(...rows.map((r) => r.relative_error_pct), 6.0) * 1.25;
  const sy = (err) => pad.top + ((maxErr - err) / maxErr) * innerH;
  const slotW = innerW / rows.length;
  const barW = Math.min(54, slotW * 0.48);

  return (
    <div className="chart-block">
      <div className="chart-head">
        <h3>Noise robustness sweep</h3>
        <span className="chart-unit">Relative error %</span>
      </div>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="svg-chart"
        role="img"
        aria-label="Conductivity recovery error across 0 K, 5 K, and 10 K thermocouple noise"
      >
        {[0, 2.5, 5.0].map((tick) => (
          <g key={`nt-${tick}`}>
            <line
              x1={pad.left}
              y1={sy(tick)}
              x2={pad.left + innerW}
              y2={sy(tick)}
              stroke={tick === 5.0 ? "#d97736" : "rgba(255, 255, 255, 0.06)"}
              strokeDasharray={tick === 5.0 ? "4 3" : undefined}
              strokeOpacity={tick === 5.0 ? 0.85 : 1}
            />
            <text x={pad.left - 6} y={sy(tick) + 3.5} textAnchor="end" className="svg-tick">
              {tick.toFixed(1)}
            </text>
          </g>
        ))}

        {rows.map((row, idx) => {
          const cx = pad.left + slotW * (idx + 0.5);
          const x = cx - barW / 2;
          const y = sy(row.relative_error_pct);
          const h = pad.top + innerH - y;
          const label = row.noise_std_k === 0 ? "0 K" : `±${row.noise_std_k.toFixed(0)} K`;
          return (
            <g key={`bar-${label}`}>
              <rect
                x={x}
                y={y}
                width={barW}
                height={Math.max(h, 2)}
                rx="4"
                fill={row.relative_error_pct <= 5.0 ? "#4a9e78" : "#d97736"}
                fillOpacity="0.88"
              />
              <text x={cx} y={y - 6} textAnchor="middle" className="svg-bar-val">
                {row.relative_error_pct.toFixed(2)}%
              </text>
              <text x={cx} y={height - 8} textAnchor="middle" className="svg-tick">
                {label}
              </text>
            </g>
          );
        })}
      </svg>

      <table className="audit-table">
        <thead>
          <tr>
            <th>Noise</th>
            <th>k (W/m·K)</th>
            <th>Sensor RMSE</th>
            <th>BC RMSE</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={`row-${row.noise_std_k}`}>
              <td>{row.noise_std_k === 0 ? "0 K clean" : `±${row.noise_std_k.toFixed(0)} K`}</td>
              <td>{row.recovered_conductivity_w_mk.toFixed(2)}</td>
              <td>{row.final_sensor_rmse_k.toFixed(2)} K</td>
              <td>{row.final_bc_rmse_k.toFixed(2)} K</td>
            </tr>
          ))}
        </tbody>
      </table>

      <p className="chart-note">
        Recovery clusters between 10.85 and 11.01 W/(m·K) across all noise levels; the small
        offset comes from residual thin-wall curvature rather than sensor-noise overfitting.
      </p>
    </div>
  );
}

function SensorTraceChart({ sensor, timeStepsSec, activeTimeSec }) {
  if (!sensor || !timeStepsSec?.length) return null;

  const width = 392;
  const height = 148;
  const pad = { top: 14, right: 12, bottom: 26, left: 42 };
  const innerW = width - pad.left - pad.right;
  const innerH = height - pad.top - pad.bottom;

  const allVals = [...sensor.temp_clean_k, ...sensor.temp_noisy_k];
  const minRaw = Math.min(...allVals);
  const maxRaw = Math.max(...allVals);
  const yMin = Math.floor((minRaw - 12) / 10) * 10;
  const yMax = Math.ceil((maxRaw + 12) / 10) * 10;
  const tMax = Math.max(timeStepsSec[timeStepsSec.length - 1], 1);

  const sx = (tVal) => pad.left + (tVal / tMax) * innerW;
  const sy = (temp) => pad.top + ((yMax - temp) / Math.max(yMax - yMin, 1)) * innerH;

  const cleanPath = sensor.temp_clean_k
    .map(
      (val, idx) =>
        `${idx === 0 ? "M" : "L"}${sx(timeStepsSec[idx]).toFixed(1)},${sy(val).toFixed(1)}`
    )
    .join(" ");

  const readout = getSensorReadout(sensor, timeStepsSec, activeTimeSec);

  return (
    <div className="chart-block">
      <div className="chart-head">
        <h3>Thermocouple trace · {sensor.id}</h3>
        <span className="chart-unit">t = {activeTimeSec.toFixed(1)} s</span>
      </div>
      {readout && (
        <div className="trace-readout">
          <span>Clean {readout.cleanK.toFixed(1)} K</span>
          <span>Noisy {readout.noisyK.toFixed(1)} K</span>
          <span>
            Offset {readout.deltaK >= 0 ? "+" : ""}
            {readout.deltaK.toFixed(1)} K
          </span>
        </div>
      )}
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="svg-chart"
        role="img"
        aria-label={`Clean versus noisy transient readings for thermocouple ${sensor.id}`}
      >
        {[yMin, (yMin + yMax) / 2, yMax].map((tick) => (
          <g key={`sy-${tick}`}>
            <line
              x1={pad.left}
              y1={sy(tick)}
              x2={pad.left + innerW}
              y2={sy(tick)}
              stroke="rgba(255, 255, 255, 0.06)"
            />
            <text x={pad.left - 6} y={sy(tick) + 3.5} textAnchor="end" className="svg-tick">
              {Math.round(tick)}
            </text>
          </g>
        ))}

        {[0, 2.5, 5, 7.5, 10].map((tick) => (
          <text key={`st-${tick}`} x={sx(tick)} y={height - 8} textAnchor="middle" className="svg-tick">
            {tick}s
          </text>
        ))}

        <line
          x1={sx(activeTimeSec)}
          y1={pad.top}
          x2={sx(activeTimeSec)}
          y2={pad.top + innerH}
          stroke="rgba(232, 237, 242, 0.35)"
          strokeWidth="1"
        />

        <path
          d={cleanPath}
          fill="none"
          stroke="#96a2b0"
          strokeWidth="1.6"
          strokeDasharray="4 3"
        />

        {sensor.temp_noisy_k.map((val, idx) => (
          <circle
            key={`pt-${idx}`}
            cx={sx(timeStepsSec[idx])}
            cy={sy(val)}
            r="2.4"
            fill="#d97736"
          />
        ))}
      </svg>
    </div>
  );
}

function SpeedupBenchmarkChart({ fdmAuditV4 }) {
  const perf = fdmAuditV4?.performance_benchmark;
  if (!perf) return null;

  const width = 392;
  const height = 168;
  const pad = { top: 12, right: 64, bottom: 26, left: 108 };
  const innerW = width - pad.left - pad.right;
  const innerH = height - pad.top - pad.bottom;

  const rows = [
    {
      label: "PINN 1f (GPU)",
      ms: perf.pinn_single_frame_ms,
      valueText: `${perf.pinn_single_frame_ms.toFixed(2)} ms`,
      fill: "#4a9e78",
    },
    {
      label: "PINN 21f (GPU)",
      ms: perf.pinn_full_21_frames_ms,
      valueText: `${perf.pinn_full_21_frames_ms.toFixed(1)} ms`,
      fill: "#4a9e78",
    },
    {
      label: "3D FDM (GPU)",
      ms: perf.fdm_gpu_solve_sec * 1000,
      valueText: `${perf.fdm_gpu_solve_sec.toFixed(2)} s`,
      fill: "#d97736",
    },
    {
      label: "3D FDM (CPU)",
      ms: perf.fdm_cpu_est_solve_sec * 1000,
      valueText: `${perf.fdm_cpu_est_solve_sec.toFixed(2)} s`,
      fill: "#7c8a99",
    },
  ];

  const logMin = 0;
  const logMax = Math.log10(25000);
  const sx = (ms) => pad.left + ((Math.log10(Math.max(ms, 1)) - logMin) / (logMax - logMin)) * innerW;
  const rowH = innerH / rows.length;
  const barH = 18;
  const ticks = [
    { ms: 10, label: "10ms" },
    { ms: 100, label: "100ms" },
    { ms: 1000, label: "1s" },
    { ms: 10000, label: "10s" },
  ];

  return (
    <div className="chart-block">
      <div className="chart-head">
        <h3>Inference runtime vs. 3D FDM</h3>
        <span className="chart-unit">Log scale (ms)</span>
      </div>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="svg-chart"
        role="img"
        aria-label="Log-scale runtime comparison between PINN GPU inference and 3D Finite-Difference solver on GPU and CPU"
      >
        {ticks.map((tick) => (
          <g key={`log-${tick.ms}`}>
            <line
              x1={sx(tick.ms)}
              y1={pad.top}
              x2={sx(tick.ms)}
              y2={pad.top + innerH}
              stroke="rgba(255, 255, 255, 0.06)"
            />
            <text x={sx(tick.ms)} y={height - 8} textAnchor="middle" className="svg-tick">
              {tick.label}
            </text>
          </g>
        ))}

        {rows.map((row, idx) => {
          const yCenter = pad.top + rowH * (idx + 0.5);
          const barW = Math.max(sx(row.ms) - pad.left, 4);
          return (
            <g key={row.label}>
              <text x={pad.left - 8} y={yCenter + 3.5} textAnchor="end" className="svg-tick">
                {row.label}
              </text>
              <rect
                x={pad.left}
                y={yCenter - barH / 2}
                width={barW}
                height={barH}
                rx="4"
                fill={row.fill}
                fillOpacity="0.9"
              />
              <text x={pad.left + barW + 6} y={yCenter + 3.5} className="svg-bar-val">
                {row.valueText}
              </text>
            </g>
          );
        })}
      </svg>

      <p className="chart-note">
        Benchmarked across {fdmAuditV4.solid_voxels.toLocaleString()} solid voxels (
        {fdmAuditV4.fdm_grid_shape.join("×")} immersed grid,{" "}
        {fdmAuditV4.fdm_steps.toLocaleString()} CFL steps):{" "}
        {perf.speedup_full_21f_vs_fdm_gpu.toFixed(1)}× faster than GPU FDM and{" "}
        {perf.speedup_full_21f_vs_fdm_cpu.toFixed(1)}× faster than CPU FDM.
      </p>
    </div>
  );
}

function TransientAccuracyChart({ fdmAuditV4, fdmAuditV31, activeTimeSec }) {
  const [hoverTime, setHoverTime] = useState(null);
  const v4Frames = fdmAuditV4?.per_frame || [];
  const v31Frames = fdmAuditV31?.per_frame || [];
  if (v4Frames.length === 0) return null;

  const width = 392;
  const height = 176;
  const pad = { top: 14, right: 12, bottom: 26, left: 42 };
  const innerW = width - pad.left - pad.right;
  const innerH = height - pad.top - pad.bottom;

  const yMin = 620;
  const yMax = 1140;
  const tMax = Math.max(v4Frames[v4Frames.length - 1]?.time_sec || 10, 1);

  const sx = (tVal) => pad.left + (tVal / tMax) * innerW;
  const sy = (temp) => pad.top + ((yMax - temp) / (yMax - yMin)) * innerH;

  const toPath = (frames, key) =>
    frames
      .map(
        (f, idx) =>
          `${idx === 0 ? "M" : "L"}${sx(f.time_sec).toFixed(1)},${sy(f[key]).toFixed(1)}`
      )
      .join(" ");

  const inspectTime = hoverTime !== null ? hoverTime : activeTimeSec;
  const activeV4 = findClosestFrame(v4Frames, inspectTime);
  const activeV31 = findClosestFrame(v31Frames, inspectTime);

  const handlePointerMove = (e) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const relX = ((e.clientX - rect.left) / rect.width) * width;
    const ratio = Math.min(1, Math.max(0, (relX - pad.left) / innerW));
    setHoverTime(ratio * tMax);
  };

  return (
    <div className="chart-block">
      <div className="chart-head">
        <h3>3D volume mean temp vs. FDM</h3>
        <span className="chart-unit">
          t = {(activeV4?.time_sec ?? activeTimeSec).toFixed(1)} s
        </span>
      </div>
      {activeV4 && (
        <div className="trace-readout">
          <span>FDM {activeV4.fdm_mean_k.toFixed(1)} K</span>
          <span>v4 {activeV4.pinn_mean_k.toFixed(1)} K</span>
          <span>RMSE {activeV4.rmse_k.toFixed(1)} K</span>
        </div>
      )}
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="svg-chart"
        role="img"
        aria-label="Volume mean temperature trajectory comparing 3D FDM ground truth against v4 and v3.1 PINN predictions"
      >
        {[650, 800, 950, 1100].map((tick) => (
          <g key={`fy-${tick}`}>
            <line
              x1={pad.left}
              y1={sy(tick)}
              x2={pad.left + innerW}
              y2={sy(tick)}
              stroke="rgba(255, 255, 255, 0.06)"
            />
            <text x={pad.left - 6} y={sy(tick) + 3.5} textAnchor="end" className="svg-tick">
              {tick}
            </text>
          </g>
        ))}

        {[0, 2.5, 5, 7.5, 10].map((tick) => (
          <text key={`fx-${tick}`} x={sx(tick)} y={height - 8} textAnchor="middle" className="svg-tick">
            {tick}s
          </text>
        ))}

        {v31Frames.length > 0 && (
          <path
            d={toPath(v31Frames, "pinn_mean_k")}
            fill="none"
            stroke="#d97736"
            strokeWidth="1.7"
            strokeOpacity="0.85"
            strokeLinejoin="round"
          />
        )}

        <path
          d={toPath(v4Frames, "pinn_mean_k")}
          fill="none"
          stroke="#4a9e78"
          strokeWidth="2.1"
          strokeLinejoin="round"
        />

        <path
          d={toPath(v4Frames, "fdm_mean_k")}
          fill="none"
          stroke="#e8edf2"
          strokeWidth="1.6"
          strokeDasharray="4 3"
          strokeLinejoin="round"
        />

        {activeV4 && (
          <g>
            <line
              x1={sx(activeV4.time_sec)}
              y1={pad.top}
              x2={sx(activeV4.time_sec)}
              y2={pad.top + innerH}
              stroke="rgba(232, 237, 242, 0.35)"
              strokeWidth="1"
            />
            <circle cx={sx(activeV4.time_sec)} cy={sy(activeV4.pinn_mean_k)} r="3.2" fill="#4a9e78" />
            {activeV31 && (
              <circle
                cx={sx(activeV31.time_sec)}
                cy={sy(activeV31.pinn_mean_k)}
                r="2.8"
                fill="#d97736"
              />
            )}
          </g>
        )}

        <rect
          x={pad.left}
          y={pad.top}
          width={innerW}
          height={innerH}
          fill="transparent"
          onMouseMove={handlePointerMove}
          onMouseLeave={() => setHoverTime(null)}
        />
      </svg>

      <div className="chart-legend">
        <span className="legend-item">
          <i className="swatch swatch-ref" />
          3D FDM truth
        </span>
        <span className="legend-item">
          <i className="swatch swatch-sage" />
          v4 PINN (25.7 K RMSE)
        </span>
        {v31Frames.length > 0 && (
          <span className="legend-item">
            <i className="swatch swatch-copper" />
            v3.1 PINN (141.3 K)
          </span>
        )}
      </div>
    </div>
  );
}

function AblationTable({ fdmAuditV4, fdmAuditV31 }) {
  const v4 = fdmAuditV4?.accuracy_summary;
  const v31 = fdmAuditV31?.accuracy_summary;
  if (!v4) return null;

  return (
    <div className="chart-block">
      <div className="chart-head">
        <h3>Volumetric accuracy vs. 3D FDM</h3>
        <span className="chart-unit">
          {(fdmAuditV4.total_spatiotemporal_points / 1000).toFixed(0)}k pts
        </span>
      </div>
      <table className="audit-table">
        <thead>
          <tr>
            <th>Metric</th>
            {v31 && <th>v3.1</th>}
            <th>v4 active</th>
            <th>FDM truth</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>Overall RMSE</td>
            {v31 && <td>{v31.overall_rmse_k.toFixed(1)} K</td>}
            <td className="good-value">{v4.overall_rmse_k.toFixed(2)} K</td>
            <td>0.00 K</td>
          </tr>
          <tr>
            <td>Relative L2</td>
            {v31 && <td>{v31.overall_rel_l2_pct.toFixed(2)}%</td>}
            <td className="good-value">{v4.overall_rel_l2_pct.toFixed(2)}%</td>
            <td>—</td>
          </tr>
          <tr>
            <td>Steady mean</td>
            {v31 && <td>{v31.pinn_steady_mean_k.toFixed(1)} K</td>}
            <td className="good-value">{v4.pinn_steady_mean_k.toFixed(1)} K</td>
            <td>{v4.fdm_steady_mean_k.toFixed(1)} K</td>
          </tr>
          <tr>
            <td>Steady peak</td>
            {v31 && <td>{v31.pinn_steady_peak_k.toFixed(1)} K</td>}
            <td>{v4.pinn_steady_peak_k.toFixed(1)} K</td>
            <td>{v4.fdm_steady_peak_k.toFixed(1)} K</td>
          </tr>
          <tr>
            <td>Overheat delta</td>
            {v31 && <td>{v31.overheat_delta_pct.toFixed(2)}%</td>}
            <td className="good-value">{v4.overheat_delta_pct.toFixed(2)}%</td>
            <td>66.6% area</td>
          </tr>
        </tbody>
      </table>
      <p className="chart-note">
        Hard IC enforcement, bounded outputs, and thin-wall y-scaling cut 3D volumetric RMSE by
        81.8% from v3.1 to v4 while matching steady-state mean temperature within 1.2 K.
      </p>
    </div>
  );
}

export default function InverseDrawer({
  isOpen,
  onClose,
  activeTab,
  onTabChange,
  lowLog,
  highLog,
  sweepData,
  sensorData,
  selectedSensor,
  activeTimeSec,
  fdmAuditV4,
  fdmAuditV31,
}) {
  if (!isOpen) return null;

  const hasInverseLogs = Boolean(lowLog && highLog);
  const hasFdmAudit = Boolean(fdmAuditV4);
  const spreadPct = sweepData?.bidirectional_identifiability?.bidirectional_spread_pct;
  const trueK = lowLog?.summary?.true_conductivity_w_mk;
  const perf = fdmAuditV4?.performance_benchmark;
  const acc = fdmAuditV4?.accuracy_summary;

  return (
    <aside className="inverse-drawer" aria-label="Physics analytics and benchmarks">
      <header className="drawer-header">
        <div>
          <h2>
            {activeTab === "benchmarks" ? "PINN vs. 3D FDM audit" : "Inverse discovery audit"}
          </h2>
          <p>
            {activeTab === "benchmarks"
              ? "Volumetric accuracy and GPU inference speedup against an independent 3D FDM baseline."
              : "Thermal conductivity recovered from 64 embedded thermocouples and the 3D Heat Equation."}
          </p>
        </div>
        <button
          type="button"
          className="drawer-close"
          onClick={onClose}
          aria-label="Close analytics drawer"
        >
          Close
        </button>
      </header>

      <div className="drawer-tabs" role="tablist" aria-label="Analytics section">
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === "benchmarks"}
          className={`mode-btn ${activeTab === "benchmarks" ? "is-active" : ""}`}
          onClick={() => onTabChange("benchmarks")}
        >
          FDM benchmarks
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === "inverse"}
          className={`mode-btn ${activeTab === "inverse" ? "is-active" : ""}`}
          onClick={() => onTabChange("inverse")}
        >
          Inverse discovery
        </button>
      </div>

      {activeTab === "benchmarks" ? (
        !hasFdmAudit ? (
          <div className="notice-card">
            <p className="notice-title">FDM benchmark data not loaded</p>
            <p className="notice-body">
              Copy pinn_vs_fdm_audit.json and pinn_vs_fdm_audit_v3_1.json into
              frontend/public/data/.
            </p>
          </div>
        ) : (
          <>
            <div className="drawer-metrics">
              <div className="drawer-metric-cell">
                <span className="drawer-metric-label">GPU speedup</span>
                <span className="drawer-metric-val">
                  {perf.speedup_full_21f_vs_fdm_gpu.toFixed(1)}×
                </span>
                <span className="drawer-metric-sub">
                  {Math.round(perf.speedup_single_frame_vs_fdm_gpu).toLocaleString()}× 1-frame
                </span>
              </div>
              <div className="drawer-metric-cell">
                <span className="drawer-metric-label">3D volume RMSE</span>
                <span className="drawer-metric-val">{acc.overall_rmse_k.toFixed(2)} K</span>
                <span className="drawer-metric-sub">
                  {acc.overall_rel_l2_pct.toFixed(2)}% Rel L2
                </span>
              </div>
              <div className="drawer-metric-cell">
                <span className="drawer-metric-label">Throughput</span>
                <span className="drawer-metric-val">
                  {(perf.pinn_throughput_pts_per_sec / 1e6).toFixed(2)}M/s
                </span>
                <span className="drawer-metric-sub">
                  {perf.pinn_single_frame_ms.toFixed(2)} ms / frame
                </span>
              </div>
            </div>

            <SpeedupBenchmarkChart fdmAuditV4={fdmAuditV4} />
            <TransientAccuracyChart
              fdmAuditV4={fdmAuditV4}
              fdmAuditV31={fdmAuditV31}
              activeTimeSec={activeTimeSec}
            />
            <AblationTable fdmAuditV4={fdmAuditV4} fdmAuditV31={fdmAuditV31} />
          </>
        )
      ) : !hasInverseLogs ? (
        <div className="notice-card">
          <p className="notice-title">Inverse artifacts not loaded</p>
          <p className="notice-body">
            Copy inverse_discovery.json, inverse_discovery_high_init.json, and
            inverse_noise_sweep.json into frontend/public/data/.
          </p>
        </div>
      ) : (
        <>
          <div className="drawer-metrics">
            <div className="drawer-metric-cell">
              <span className="drawer-metric-label">True Inconel 718</span>
              <span className="drawer-metric-val">{trueK.toFixed(2)}</span>
              <span className="drawer-metric-sub">W/(m·K)</span>
            </div>
            <div className="drawer-metric-cell">
              <span className="drawer-metric-label">Recovered (±5 K)</span>
              <span className="drawer-metric-val">
                {lowLog.summary.recovered_conductivity_w_mk.toFixed(2)} /{" "}
                {highLog.summary.recovered_conductivity_w_mk.toFixed(2)}
              </span>
              <span className="drawer-metric-sub">-40% / +40% init</span>
            </div>
            <div className="drawer-metric-cell">
              <span className="drawer-metric-label">Init spread</span>
              <span className="drawer-metric-val">
                {typeof spreadPct === "number" ? `${spreadPct.toFixed(2)}%` : "—"}
              </span>
              <span className="drawer-metric-sub">Converged gap</span>
            </div>
          </div>

          <ConvergenceChart lowLog={lowLog} highLog={highLog} />
          <NoiseSweepChart sweepData={sweepData} />
          <SensorTraceChart
            sensor={selectedSensor}
            timeStepsSec={sensorData?.time_steps_sec}
            activeTimeSec={activeTimeSec}
          />
        </>
      )}
    </aside>
  );
}