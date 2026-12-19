import { useEffect, useRef } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { buildFieldVertexColors } from "../utils/colormap";

const DEFAULT_CAMERA_POS = [1.45, 0.55, 1.45];

export default function BladeViewport({
  meshData,
  frameData,
  globalRanges,
  inspectMode,
  highlightOverheat,
  wireframe,
  resetSignal,
}) {
  const containerRef = useRef(null);
  const materialRef = useRef(null);
  const geometryRef = useRef(null);
  const cameraRef = useRef(null);
  const controlsRef = useRef(null);

  useEffect(() => {
    const container = containerRef.current;
    if (!container || !meshData) return undefined;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x0e1217);

    const width = container.clientWidth || 800;
    const height = container.clientHeight || 600;
    const camera = new THREE.PerspectiveCamera(40, width / height, 0.05, 50);
    camera.position.set(...DEFAULT_CAMERA_POS);
    cameraRef.current = camera;

    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      powerPreference: "high-performance",
    });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(width, height);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.05;
    container.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.06;
    controls.minDistance = 0.7;
    controls.maxDistance = 4.5;
    controls.target.set(0, 0, 0);
    controls.update();
    controlsRef.current = controls;

    scene.add(new THREE.HemisphereLight(0xdbe4f0, 0x161b22, 0.9));
    const keyLight = new THREE.DirectionalLight(0xffffff, 1.1);
    keyLight.position.set(2.5, 3.0, 2.5);
    scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0x9bb8d3, 0.6);
    rimLight.position.set(-2.5, 1.0, -2.0);
    scene.add(rimLight);

    const geometry = new THREE.BufferGeometry();
    const positions = new Float32Array(meshData.vertices.length * 3);
    for (let i = 0; i < meshData.vertices.length; i += 1) {
      const [x, y, z] = meshData.vertices[i];
      positions[i * 3] = x;
      positions[i * 3 + 1] = y;
      positions[i * 3 + 2] = z;
    }

    const indices = new Uint32Array(meshData.faces.length * 3);
    for (let i = 0; i < meshData.faces.length; i += 1) {
      const [a, b, c] = meshData.faces[i];
      indices[i * 3] = a;
      indices[i * 3 + 1] = b;
      indices[i * 3 + 2] = c;
    }

    geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    geometry.setIndex(new THREE.BufferAttribute(indices, 1));
    geometry.center();
    geometry.computeVertexNormals();
    geometryRef.current = geometry;

    const material = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.42,
      metalness: 0.25,
      side: THREE.DoubleSide,
      wireframe,
    });
    materialRef.current = material;

    const bladeMesh = new THREE.Mesh(geometry, material);
    bladeMesh.rotation.x = -Math.PI / 2;
    scene.add(bladeMesh);

    const grid = new THREE.GridHelper(2.4, 16, 0x26303d, 0x19202a);
    grid.position.y = -0.54;
    scene.add(grid);

    const handleResize = () => {
      if (!container) return;
      const w = container.clientWidth;
      const h = container.clientHeight;
      if (w === 0 || h === 0) return;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };

    const observer = new ResizeObserver(handleResize);
    observer.observe(container);

    let rafId = 0;
    const animate = () => {
      rafId = requestAnimationFrame(animate);
      controls.update();
      renderer.render(scene, camera);
    };
    animate();

    return () => {
      cancelAnimationFrame(rafId);
      observer.disconnect();
      controls.dispose();
      geometry.dispose();
      material.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, [meshData]);

  useEffect(() => {
    const geometry = geometryRef.current;
    if (!geometry || !meshData || !frameData) return;

    const colors = buildFieldVertexColors(
      inspectMode,
      frameData,
      meshData,
      globalRanges,
      highlightOverheat
    );
    geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    geometry.attributes.color.needsUpdate = true;
  }, [meshData, frameData, globalRanges, inspectMode, highlightOverheat]);

  useEffect(() => {
    if (materialRef.current) {
      materialRef.current.wireframe = wireframe;
    }
  }, [wireframe]);

  useEffect(() => {
    if (resetSignal === 0 || !cameraRef.current || !controlsRef.current) return;
    cameraRef.current.position.set(...DEFAULT_CAMERA_POS);
    controlsRef.current.target.set(0, 0, 0);
    controlsRef.current.update();
  }, [resetSignal]);

  return <div ref={containerRef} className="viewport-canvas" />;
}