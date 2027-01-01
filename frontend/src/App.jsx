import { useEffect, useMemo, useState } from "react";
import BladeViewport from "./components/BladeViewport";
import InverseDrawer from "./components/InverseDrawer";
import { INSPECT_MODES, getModeBounds } from "./utils/colormap";
import { getSensorReadout } from "./utils/sensors";

const SPEED_OPTIONS = [0.5, 1, 2];

function formatScaleTicks(mode, meshData, globalRanges) {
  const [minVal, maxVal] = getModeBounds(mode, meshData, globalRanges);
  if (mode === "temperature") {
    return [
      `${Math.round(minVal).toLocaleString()} K`,
      `${meshData.physics.overheat_threshold_k.toLocaleString()} K limit`,
      `${Math.round(maxVal).toLocaleString()} K`,
    ];
  }
  if (mode === "gradient") {
    return [
      "0 K/m",
      `${Math.round(maxVal / 2000).toLocaleString()}k`,
      `${Math.round(maxVal / 1000).toLocaleString()}k K/m`,
    ];
  }
  const isClipped =
    globalRanges?.abs_residual_p95 &&
    globalRanges?.abs_residual?.[1] > globalRanges.abs_residual_p95;
  return [
    "0.00",
    (maxVal / 2).toFixed(2),
    `${maxVal.toFixed(2)}${isClipped ? "+" : ""}`,
  ];
}

async function fetchOptionalJson(url) {
  const res = await fetch(url);
  if (!res.ok) return null;
  return res.json();
}

export default function App() {
  const [meshData, setMeshData] = useState(null);
  const [framesData, setFramesData] = useState(null);
  const [sensorData, setSensorData] = useState(null);
  const [inverseLowLog, setInverseLowLog] = useState(null);
  const [inverseHighLog, setInverseHighLog] = useState(null);
  const [noiseSweep, setNoiseSweep] = useState(null);
  const [fdmAuditV4, setFdmAuditV4] = useState(null);
  const [fdmAuditV31, setFdmAuditV31] = useState(null);
  const [error, setError] = useState("");
  const [inspectMode, setInspectMode] = useState("temperature");
  const [highlightOverheat, setHighlightOverheat] = useState(false);
  const [wireframe, setWireframe] = useState(false);
  const [showSensors, setShowSensors] = useState(false);
  const [shellTranslucent, setShellTranslucent] = useState(true);
  const [selectedSensorId, setSelectedSensorId] = useState(null);
  const [hoveredSensorId, setHoveredSensorId] = useState(null);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [drawerTab, setDrawerTab] = useState("benchmarks");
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

    Promise.allSettled([
      fetchOptionalJson("/data/inverse_sensors.json"),
      fetchOptionalJson("/data/inverse_discovery.json"),
      fetchOptionalJson("/data/inverse_discovery_high_init.json"),
      fetchOptionalJson("/data/inverse_noise_sweep.json"),
      fetchOptionalJson("/data/pinn_vs_fdm_audit.json"),
      fetchOptionalJson("/data/pinn_vs_fdm_audit_v3_1.json"),
    ]).then(([sensorsRes, lowRes, highRes, sweepRes, fdmV4Res, fdmV31Res]) => {
      if (!active) return;
      if (sensorsRes.status === "fulfilled" && sensorsRes.value) {
        setSensorData(sensorsRes.value);
        if (sensorsRes.value.sensors?.length > 0) {
          setSelectedSensorId(sensorsRes.value.sensors[0].id);
        }
      }
      if (lowRes.status === "fulfilled" && lowRes.value) {
        setInverseLowLog(lowRes.value);
      }
      if (highRes.status === "fulfilled" && highRes.value) {
        setInverseHighLog(highRes.value);
      }
      if (sweepRes.status === "fulfilled" && sweepRes.value) {
        setNoiseSweep(sweepRes.value);
      }
      if (fdmV4Res.status === "fulfilled" && fdmV4Res.value) {
        setFdmAuditV4(fdmV4Res.value);
      }
      if (fdmV31Res.status === "fulfilled" && fdmV31Res.value) {
        setFdmAuditV31(fdmV31Res.value);
      }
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
  const activeTimeSec = currentFrame ? currentFrame.time_sec : 0;
  const activeModeMeta =
    INSPECT_MODES.find((m) => m.id === inspectMode) || INSPECT_MODES[0];

  const selectedSensor = useMemo(() => {
    if (!sensorData?.sensors?.length || !selectedSensorId) return null;
    return sensorData.sensors.find((s) => s.id === selectedSensorId) || null;
  }, [sensorData, selectedSensorId]);

  const hoveredSensor = useMemo(() => {
    if (!sensorData?.sensors?.length || !hoveredSensorId) return null;
    return sensorData.sensors.find((s) => s.id === hoveredSensorId) || null;
  }, [sensorData, hoveredSensorId]);

  const selectedReadout = useMemo(
    () =>
      getSensorReadout(selectedSensor, sensorData?.time_steps_sec, activeTimeSec),
    [selectedSensor, sensorData, activeTimeSec]
  );

  const hoveredReadout = useMemo(
    () =>
      getSensorReadout(hoveredSensor, sensorData?.time_steps_sec, activeTimeSec),
    [hoveredSensor, sensorData, activeTimeSec]
  );

  const handlePlayToggle = () => {
    if (!isPlaying && frameIndex === totalFrames - 1) {
      setFrameIndex(0);
    }
    setIsPlaying((p) => !p);
  };

  const handleSelectSensor = (sensorId) => {
    setSelectedSensorId(sensorId);
    setDrawerTab("inverse");
    setDrawerOpen(true);
  };

  const overheatActive = Boolean(
    currentFrame && currentFrame.stats.overheat_pct > 0
  );

  const inverseAvailable = Boolean(sensorData || inverseLowLog || fdmAuditV4);

  return (
    <div className={`workbench ${drawerOpen ? "has-drawer" : ""}`}>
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
          <label
            className={`check-row ${inspectMode !== "temperature" ? "is-disabled" : ""}`}
          >
            <input
              type="checkbox"
              checked={highlightOverheat && inspectMode === "temperature"}
              disabled={inspectMode !== "temperature"}
              onChange={(e) => setHighlightOverheat(e.target.checked)}
            />
            <span>Highlight overheat zone (&gt; 1,100 K)</span>
          </label>
        </section>

        {sensorData && (
          <section className="panel">
            <div className="panel-head">
              <h2>Virtual thermocouples</h2>
              <span className="mono-tag">
                {sensorData.metadata.n_sensors} pins
              </span>
            </div>
            <p className="mode-desc">
              Analytical 3D PDE inverse benchmark (independent IC).
            </p>
            <label className="check-row check-row-top">
              <input
                type="checkbox"
                checked={showSensors}
                onChange={(e) => setShowSensors(e.target.checked)}
              />
              <span>
                Show embedded sensors (±{sensorData.metadata.noise_std_k} K)
              </span>
            </label>
            <label
              className={`check-row ${!showSensors ? "is-disabled" : ""}`}
            >
              <input
                type="checkbox"
                checked={shellTranslucent}
                disabled={!showSensors}
                onChange={(e) => setShellTranslucent(e.target.checked)}
              />
              <span>Translucent blade shell</span>
            </label>
            {showSensors && selectedSensor && selectedReadout && (
              <dl className="metric-list sensor-mini-list">
                <div className="metric-row">
                  <dt>Selected probe</dt>
                  <dd className="accent-value">{selectedSensor.id}</dd>
                </div>
                <div className="metric-row">
                  <dt>Noisy / clean</dt>
                  <dd>
                    {selectedReadout.noisyK.toFixed(1)} /{" "}
                    {selectedReadout.cleanK.toFixed(1)} K
                  </dd>
                </div>
                <div className="metric-row">
                  <dt>Chord / span</dt>
                  <dd>
                    {(selectedSensor.u_chord * 100).toFixed(0)}% /{" "}
                    {(selectedSensor.z * 100).toFixed(0)}%
                  </dd>
                </div>
              </dl>
            )}
          </section>
        )}

        {currentFrame && (
          <section className="panel">
            <div className="panel-head">
              <h2>Frame telemetry</h2>
              <span className="mono-tag">
                t = {currentFrame.time_sec.toFixed(1)} s
              </span>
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
                  {Math.round(
                    currentFrame.stats.grad_max_k_per_m
                  ).toLocaleString()}{" "}
                  K/m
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
                  {meshData.physics.t_cool_k.toLocaleString()}–
                  {meshData.physics.t_gas_k.toLocaleString()} K
                </dd>
              </div>
              <div className="metric-row">
                <dt>Diffusivity (α)</dt>
                <dd>
                  {meshData.physics.alpha_physical_m2_s.toExponential(2)} m²/s
                </dd>
              </div>
            </dl>
          </section>
        )}

        <div className="action-stack">
          {inverseAvailable && (
            <button
              type="button"
              className={`btn-secondary btn-full ${drawerOpen ? "is-active" : ""}`}
              onClick={() => setDrawerOpen((o) => !o)}
            >
              {drawerOpen ? "Hide analytics" : "Analytics & benchmarks"}
            </button>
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
            sensorData={sensorData}
            showSensors={showSensors}
            shellTranslucent={shellTranslucent}
            selectedSensorId={selectedSensorId}
            hoveredSensorId={hoveredSensorId}
            onSelectSensor={handleSelectSensor}
            onHoverSensor={setHoveredSensorId}
          />
        )}

        <div className="viewport-hud-top">
          <div className="viewport-hud-left">
            <div className="viewport-hint">
              Drag to orbit · Scroll to zoom · Right-drag to pan
              {showSensors ? " · Click probe to inspect" : ""}
            </div>

            {showSensors && hoveredSensor && hoveredReadout && (
              <div className="sensor-hover-chip">
                <span className="mono-inline">{hoveredSensor.id}</span>
                <span>{hoveredReadout.noisyK.toFixed(1)} K</span>
              </div>
            )}
          </div>

          {overheatActive && meshData && (
            <div className="overheat-banner">
              Overheat alert: {currentFrame.stats.overheat_pct.toFixed(1)}% of
              blade skin exceeds{" "}
              {meshData.physics.overheat_threshold_k.toLocaleString()} K
            </div>
          )}
        </div>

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

      <InverseDrawer
        isOpen={drawerOpen}
        onClose={() => setDrawerOpen(false)}
        activeTab={drawerTab}
        onTabChange={setDrawerTab}
        lowLog={inverseLowLog}
        highLog={inverseHighLog}
        sweepData={noiseSweep}
        sensorData={sensorData}
        selectedSensor={selectedSensor}
        activeTimeSec={activeTimeSec}
        fdmAuditV4={fdmAuditV4}
        fdmAuditV31={fdmAuditV31}
      />
    </div>
  );
}