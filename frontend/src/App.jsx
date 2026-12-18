import { useEffect, useState } from "react";
import BladeViewport from "./components/BladeViewport";

export default function App() {
  const [meshData, setMeshData] = useState(null);
  const [framesData, setFramesData] = useState(null);
  const [error, setError] = useState("");
  const [wireframe, setWireframe] = useState(false);
  const [resetSignal, setResetSignal] = useState(0);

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
      })
      .catch((err) => {
        if (active) setError(err.message);
      });

    return () => {
      active = false;
    };
  }, []);

  const currentFrame = framesData
    ? framesData.frames[framesData.frames.length - 1]
    : null;

  return (
    <div className="workbench">
      <aside className="sidebar">
        <header className="brand-block">
          <h1>AeroTwin</h1>
          <p>
            3D transient thermal surrogate for a hollow twisted NACA 2418
            Inconel 718 turbine blade.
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

        {currentFrame && (
          <section className="panel">
            <div className="panel-head">
              <h2>Thermal snapshot</h2>
              <span className="mono-tag">t = {currentFrame.time_sec.toFixed(1)} s</span>
            </div>
            <dl className="metric-list">
              <div className="metric-row">
                <dt>Mean surface temp</dt>
                <dd>{currentFrame.stats.temp_mean_k.toFixed(1)} K</dd>
              </div>
              <div className="metric-row">
                <dt>Peak surface temp</dt>
                <dd className="accent-value">
                  {currentFrame.stats.temp_max_k.toFixed(1)} K
                </dd>
              </div>
              <div className="metric-row">
                <dt>Min surface temp</dt>
                <dd>{currentFrame.stats.temp_min_k.toFixed(1)} K</dd>
              </div>
              <div className="metric-row">
                <dt>Overheat area (&gt; 1,100 K)</dt>
                <dd>{currentFrame.stats.overheat_pct.toFixed(1)}%</dd>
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
          <section className="panel">
            <div className="panel-head">
              <h2>Blade specification</h2>
            </div>
            <dl className="metric-list">
              <div className="metric-row">
                <dt>Superalloy</dt>
                <dd>{meshData.material}</dd>
              </div>
              <div className="metric-row">
                <dt>Mesh topology</dt>
                <dd>
                  {meshData.vertex_count.toLocaleString()} verts /{" "}
                  {meshData.face_count.toLocaleString()} faces
                </dd>
              </div>
              <div className="metric-row">
                <dt>Cooling passage</dt>
                <dd>{meshData.physics.t_cool_k} K</dd>
              </div>
              <div className="metric-row">
                <dt>Hot gas peak</dt>
                <dd>{meshData.physics.t_gas_k} K</dd>
              </div>
              <div className="metric-row">
                <dt>Thermal diffusivity</dt>
                <dd>{meshData.physics.alpha_physical_m2_s.toExponential(2)} m²/s</dd>
              </div>
            </dl>
          </section>
        )}

        <div className="action-bar">
          <button
            type="button"
            className="btn-primary"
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
            wireframe={wireframe}
            resetSignal={resetSignal}
          />
        )}

        <div className="viewport-hint">
          Drag to orbit · Scroll to zoom · Right-drag to pan
        </div>

        {meshData && (
          <div className="colorbar-card">
            <div className="colorbar-title">Surface temperature (K)</div>
            <div className="colorbar-ramp" />
            <div className="colorbar-ticks">
              <span>{meshData.physics.t_cool_k} K</span>
              <span>{meshData.physics.overheat_threshold_k} K limit</span>
              <span>{meshData.physics.t_gas_k} K</span>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}