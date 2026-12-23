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
        .map((pt, idx) => `${idx === 0 ? "M" : "L"}${sx(pt.step).toFixed(1)},${sy(pt.conductivity_w_mk).toFixed(1)}`)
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
            Step {hoverLow.step}: -40% {hoverLow.conductivity_w_mk.toFixed(2)} ({hoverLow.rel_error_pct.toFixed(2)}%) · +40% {hoverHigh.conductivity_w_mk.toFixed(2)} ({hoverHigh.rel_error_pct.toFixed(2)}%)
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
        Recovery clusters between 10.85 and 11.01 W/(m·K) across all noise levels; the small offset comes from residual thin-wall curvature rather than sensor-noise overfitting.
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
    .map((val, idx) => `${idx === 0 ? "M" : "L"}${sx(timeStepsSec[idx]).toFixed(1)},${sy(val).toFixed(1)}`)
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

export default function InverseDrawer({
  isOpen,
  onClose,
  lowLog,
  highLog,
  sweepData,
  sensorData,
  selectedSensor,
  activeTimeSec,
}) {
  if (!isOpen) return null;

  const hasLogs = Boolean(lowLog && highLog);
  const spreadPct = sweepData?.bidirectional_identifiability?.bidirectional_spread_pct;
  const trueK = lowLog?.summary?.true_conductivity_w_mk;

  return (
    <aside className="inverse-drawer" aria-label="Inverse discovery analytics">
      <header className="drawer-header">
        <div>
          <h2>Inverse discovery audit</h2>
          <p>Thermal conductivity recovered from 64 embedded thermocouples and the 3D Heat Equation.</p>
        </div>
        <button
          type="button"
          className="drawer-close"
          onClick={onClose}
          aria-label="Close inverse analytics"
        >
          Close
        </button>
      </header>

      {!hasLogs ? (
        <div className="notice-card">
          <p className="notice-title">Inverse artifacts not loaded</p>
          <p className="notice-body">
            Copy inverse_discovery.json, inverse_discovery_high_init.json, and inverse_noise_sweep.json into frontend/public/data/.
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
                {lowLog.summary.recovered_conductivity_w_mk.toFixed(2)} / {highLog.summary.recovered_conductivity_w_mk.toFixed(2)}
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