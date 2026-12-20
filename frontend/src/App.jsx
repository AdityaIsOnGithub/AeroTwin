import { useEffect, useState } from "react";
import BladeViewport from "./components/BladeViewport";
import { INSPECT_MODES, getModeBounds } from "./utils/colormap";

const SPEED_OPTIONS = [0.5, 1, 2];

function formatScaleTicks(mode, meshData, globalRanges) {
  const [minVal, maxVal] = getModeBounds(mode, meshData, globalRanges);
  if (mode === "temperature") {
    return [
      `${Math.round(minVal)} K`,
      `${meshData.physics.overheat_threshold_k.toLocaleString()} K limit`,
      `${Math.round(maxVal)} K`,
    ];
  }
  if (mode === "gradient") {
    return [
      "0 K/m",
      `${Math.round(maxVal / 2000).toLocaleString()}k`,
      `${Math.round(maxVal / 1000).toLocaleString()}k K/m`,
    ];
  }
  return ["0.00", (maxVal / 2).toFixed(2), maxVal.toFixed(2)];
}

export default function App() {
  const [meshData, setMeshData] = useState(null);
  const [framesData, setFramesData] = useState(null);
  const [error, setError] = useState("");
  const [inspectMode, setInspectMode] = useState("temperature");
  const [highlightOverheat, setHighlightOverheat] = useState(false);
  const [wireframe, setWireframe] = useState(false);
  const [resetSignal, setResetSignal] = useState(0);
  const [frameIndex, setFrameIndex] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);

  useEffect(() => {
    let active = true;
    Promise.all([
      fetch("/data/blade_mesh.json").then((r) => {
        if (!r.ok) throw new Error("Missing /data/blade_mesh.json");
        return r.json();
      }),
      fetch("/data/thermal_frames.json").then((r) => {
        if (!r.ok) throw new Error("Missing /data/thermal_frames.json");
        return r.json();
      }),
    ])
      .then(([mesh, frames]) => {
        if (!active) return;
        setMeshData(mesh);
        setFramesData(frames);
        setFrameIndex(Math.max(frames.frames.length - 1, 0));
      })
      .catch((err) => {
        if (active) setError(err.message);
      });

    return () => {
      active = false;
    };
  }, []);

  const totalFrames = framesData?.frames?.length || 0;

  useEffect(() => {
    if (!isPlaying || totalFrames < 2) return undefined;
    const intervalMs = Math.round(320 / speed);
    const timer = window.setInterval(() => {
      setFrameIndex((prev) => (prev + 1) % totalFrames);
    }, intervalMs);
    return () => window.clearInterval(timer);
  }, [isPlaying, speed, totalFrames]);

  const currentFrame = framesData ? framesData.frames[frameIndex] : null;
  const activeModeMeta =
    INSPECT_MODES.find((m) => m.id === inspectMode) || INSPECT_MODES[0];

  const handlePlayToggle = () => {
    if (!isPlaying && frameIndex === totalFrames - 1) {
      setFrameIndex(0);
    }
    setIsPlaying((p) => !p);
  };

  const overheatActive = Boolean(
    currentFrame && currentFrame.stats.overheat_pct > 0
  );

  return (
    <div className="workbench">
      <aside className="sidebar">
        <header className="brand-block">
          <div className="brand-row">
            <h1>AeroTwin</h1>
            {meshData && <span className="mono-tag">{meshData.material}</span>}
          </div>
          <p>
            3D transient Heat Equation PINN on a hollow twisted NACA 2418
            turbine blade.
          </p>
        </header>

        {error && (
          <div className="notice-card">
            <p className="notice-title">Export data not loaded</p>
            <p className="notice-body">
              {error}. Copy JSON exports from artifacts/exports/ into
              frontend/public/data/.
            </p>
          </div>
        )}

        <section className="panel">
          <div className="panel-head">
            <h2>Engineering inspector</h2>
          </div>
          <div className="mode-group" role="tablist" aria-label="Inspection mode">
            {INSPECT_MODES.map((mode) => (
              <button
                key={mode.id}
                type="button"
                role="tab"
                aria-selected={inspectMode === mode.id}
                className={`mode-btn ${inspectMode === mode.id ? "is-active" : ""}`}
                onClick={() => setInspectMode(mode.id)}
              >
                {mode.label}
              </button>
            ))}
          </div>
          <p className="mode-desc">{activeModeMeta.description}</p>
          <label className="check-row">
            <input
              type="checkbox"
              checked={highlightOverheat}
              onChange={(e) => setHighlightOverheat(e.target.checked)}
            />
            <span>Highlight overheat zone (&gt; 1,100 K)</span>
          </label>
        </section>

        {currentFrame && (
          <section className="panel">
            <div className="panel-head">
              <h2>Frame telemetry</h2>
              <span className="mono-tag">t = {currentFrame.time_sec.toFixed(1)} s</span>
            </div>
            <dl className="metric-list">
              <div className="metric-row">
                <dt>Mean surface temp</dt>
                <dd>{currentFrame.stats.temp_mean_k.toFixed(1)} K</dd>
              </div>
              <div className="metric-row">
                <dt>Peak surface temp</dt>
                <dd className={overheatActive ? "accent-value" : ""}>
                  {currentFrame.stats.temp_max_k.toFixed(1)} K
                </dd>
              </div>
              <div className="metric-row">
                <dt>Min surface temp</dt>
                <dd>{currentFrame.stats.temp_min_k.toFixed(1)} K</dd>
              </div>
              <div className="metric-row">
                <dt>Overheat area (&gt; 1,100 K)</dt>
                <dd className={overheatActive ? "accent-value" : ""}>
                  {currentFrame.stats.overheat_pct.toFixed(1)}%
                </dd>
              </div>
              <div className="metric-row">
                <dt>Max thermal gradient</dt>
                <dd>
                  {Math.round(currentFrame.stats.grad_max_k_per_m).toLocaleString()} K/m
                </dd>
              </div>
              <div className="metric-row">
                <dt>Mean PDE residual</dt>
                <dd>{currentFrame.stats.mean_abs_residual.toFixed(4)}</dd>
              </div>
            </dl>
          </section>
        )}

        {meshData && (
          <section className="panel panel-compact">
            <dl className="metric-list">
              <div className="metric-row">
                <dt>Mesh topology</dt>
                <dd>
                  {meshData.vertex_count.toLocaleString()} v /{" "}
                  {meshData.face_count.toLocaleString()} f
                </dd>
              </div>
              <div className="metric-row">
                <dt>Boundary window</dt>
                <dd>
                  {meshData.physics.t_cool_k}–{meshData.physics.t_gas_k} K
                </dd>
              </div>
              <div className="metric-row">
                <dt>Diffusivity (α)</dt>
                <dd>{meshData.physics.alpha_physical_m2_s.toExponential(2)} m²/s</dd>
              </div>
            </dl>
          </section>
        )}

        <div className="action-bar">
          <button
            type="button"
            className="btn-secondary"
            onClick={() => setResetSignal((n) => n + 1)}
          >
            Reset camera
          </button>
          <button
            type="button"
            className={`btn-secondary ${wireframe ? "is-active" : ""}`}
            onClick={() => setWireframe((w) => !w)}
          >
            Wireframe: {wireframe ? "On" : "Off"}
          </button>
        </div>
      </aside>

      <main className="viewport-stage">
        {!meshData && !error ? (
          <div className="stage-placeholder">Loading 3D blade mesh...</div>
        ) : (
          <BladeViewport
            meshData={meshData}
            frameData={currentFrame}
            globalRanges={framesData?.global_ranges}
            inspectMode={inspectMode}
            highlightOverheat={highlightOverheat}
            wireframe={wireframe}
            resetSignal={resetSignal}
          />
        )}

        <div className="viewport-hint">
          Drag to orbit · Scroll to zoom · Right-drag to pan
        </div>

        {overheatActive && meshData && (
          <div className="overheat-banner">
            Overheat alert: {currentFrame.stats.overheat_pct.toFixed(1)}% of blade
            skin exceeds {meshData.physics.overheat_threshold_k.toLocaleString()} K
          </div>
        )}

        <div className="stage-bottom-bar">
          {meshData && framesData && (
            <div className="colorbar-card">
              <div className="colorbar-title">{activeModeMeta.title}</div>
              <div
                className="colorbar-ramp"
                style={{ background: activeModeMeta.cssGradient }}
              />
              <div className="colorbar-ticks">
                {formatScaleTicks(
                  inspectMode,
                  meshData,
                  framesData.global_ranges
                ).map((tick, idx) => (
                  <span key={`${inspectMode}-${idx}`}>{tick}</span>
                ))}
              </div>
            </div>
          )}

          {currentFrame && totalFrames > 0 && (
            <div className="timeline-card">
              <button
                type="button"
                className="btn-primary play-btn"
                onClick={handlePlayToggle}
              >
                {isPlaying ? "Pause" : "Play"}
              </button>

              <div className="slider-wrap">
                <div className="slider-meta">
                  <span>Transient thermal playback</span>
                  <span className="mono-inline">
                    {currentFrame.time_sec.toFixed(1)} s /{" "}
                    {framesData.t_max_sec.toFixed(1)} s
                  </span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={totalFrames - 1}
                  step={1}
                  value={frameIndex}
                  onChange={(e) => {
                    setIsPlaying(false);
                    setFrameIndex(Number(e.target.value));
                  }}
                  aria-label="Simulation time step"
                />
              </div>

              <div className="speed-group" aria-label="Playback speed">
                {SPEED_OPTIONS.map((opt) => (
                  <button
                    key={opt}
                    type="button"
                    className={`speed-btn ${speed === opt ? "is-active" : ""}`}
                    onClick={() => setSpeed(opt)}
                  >
                    {opt}x
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>
      </main>
    </div>
  );
}