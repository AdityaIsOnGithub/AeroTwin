import { useEffect, useRef } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { buildFieldVertexColors, getTemperatureRgb } from "../utils/colormap";
import { interpolateSensorSeries } from "../utils/sensors";

const DEFAULT_CAMERA_POS = [1.45, 0.55, 1.45];

export default function BladeViewport({
  meshData,
  frameData,
  globalRanges,
  inspectMode,
  highlightOverheat,
  wireframe,
  resetSignal,
  sensorData,
  showSensors,
  shellTranslucent,
  selectedSensorId,
  hoveredSensorId,
  onSelectSensor,
  onHoverSensor,
}) {
  const containerRef = useRef(null);
  const materialRef = useRef(null);
  const geometryRef = useRef(null);
  const cameraRef = useRef(null);
  const controlsRef = useRef(null);
  const bboxCenterRef = useRef(null);
  const sensorGroupRef = useRef(null);
  const sensorMeshesRef = useRef([]);
  const selectionRingRef = useRef(null);
  const showSensorsRef = useRef(showSensors);
  const onSelectSensorRef = useRef(onSelectSensor);
  const onHoverSensorRef = useRef(onHoverSensor);
  const lastHoverIdRef = useRef(null);

  useEffect(() => {
    showSensorsRef.current = showSensors;
    onSelectSensorRef.current = onSelectSensor;
    onHoverSensorRef.current = onHoverSensor;
  }, [showSensors, onSelectSensor, onHoverSensor]);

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
    geometry.computeBoundingBox();
    const bboxCenter = new THREE.Vector3();
    geometry.boundingBox.getCenter(bboxCenter);
    geometry.translate(-bboxCenter.x, -bboxCenter.y, -bboxCenter.z);
    geometry.computeVertexNormals();
    geometryRef.current = geometry;
    bboxCenterRef.current = bboxCenter;

    const material = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.42,
      metalness: 0.25,
      side: THREE.DoubleSide,
    });
    materialRef.current = material;

    const bladeGroup = new THREE.Group();
    bladeGroup.rotation.x = -Math.PI / 2;
    scene.add(bladeGroup);

    const bladeMesh = new THREE.Mesh(geometry, material);
    bladeMesh.renderOrder = 1;
    bladeGroup.add(bladeMesh);

    const sensorGroup = new THREE.Group();
    sensorGroup.visible = false;
    bladeGroup.add(sensorGroup);
    sensorGroupRef.current = sensorGroup;

    const ringGeo = new THREE.TorusGeometry(0.022, 0.0024, 8, 28);
    const ringMat = new THREE.MeshBasicMaterial({
      color: 0xd97736,
      depthTest: false,
      transparent: true,
      opacity: 0.95,
    });
    const selectionRing = new THREE.Mesh(ringGeo, ringMat);
    selectionRing.visible = false;
    selectionRing.renderOrder = 4;
    bladeGroup.add(selectionRing);
    selectionRingRef.current = selectionRing;

    const grid = new THREE.GridHelper(2.4, 16, 0x26303d, 0x19202a);
    grid.position.y = -0.54;
    scene.add(grid);

    const raycaster = new THREE.Raycaster();
    const pointerNdc = new THREE.Vector2();
    let pointerDownPos = null;

    const getSensorHit = (event) => {
      if (!showSensorsRef.current || sensorMeshesRef.current.length === 0) {
        return null;
      }
      const rect = renderer.domElement.getBoundingClientRect();
      pointerNdc.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
      pointerNdc.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointerNdc, camera);
      const hits = raycaster.intersectObjects(sensorMeshesRef.current, false);
      return hits.length > 0 ? hits[0].object.userData.sensorId : null;
    };

    const handlePointerDown = (event) => {
      pointerDownPos = { x: event.clientX, y: event.clientY };
    };

    const handlePointerMove = (event) => {
      const hitId = getSensorHit(event);
      renderer.domElement.style.cursor = hitId ? "pointer" : "grab";
      if (hitId !== lastHoverIdRef.current) {
        lastHoverIdRef.current = hitId;
        if (onHoverSensorRef.current) {
          onHoverSensorRef.current(hitId);
        }
      }
    };

    const handlePointerLeave = () => {
      renderer.domElement.style.cursor = "grab";
      if (lastHoverIdRef.current !== null) {
        lastHoverIdRef.current = null;
        if (onHoverSensorRef.current) {
          onHoverSensorRef.current(null);
        }
      }
    };

    const handlePointerUp = (event) => {
      if (!pointerDownPos) return;
      const dx = event.clientX - pointerDownPos.x;
      const dy = event.clientY - pointerDownPos.y;
      pointerDownPos = null;
      if (Math.hypot(dx, dy) > 5) return;
      const hitId = getSensorHit(event);
      if (hitId && onSelectSensorRef.current) {
        onSelectSensorRef.current(hitId);
      }
    };

    renderer.domElement.style.cursor = "grab";
    renderer.domElement.addEventListener("pointerdown", handlePointerDown);
    renderer.domElement.addEventListener("pointermove", handlePointerMove);
    renderer.domElement.addEventListener("pointerleave", handlePointerLeave);
    renderer.domElement.addEventListener("pointerup", handlePointerUp);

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
      if (selectionRingRef.current && selectionRingRef.current.visible) {
        selectionRingRef.current.lookAt(camera.position);
      }
      renderer.render(scene, camera);
    };
    animate();

    return () => {
      cancelAnimationFrame(rafId);
      observer.disconnect();
      renderer.domElement.removeEventListener("pointerdown", handlePointerDown);
      renderer.domElement.removeEventListener("pointermove", handlePointerMove);
      renderer.domElement.removeEventListener("pointerleave", handlePointerLeave);
      renderer.domElement.removeEventListener("pointerup", handlePointerUp);
      controls.dispose();
      geometry.dispose();
      material.dispose();
      ringGeo.dispose();
      ringMat.dispose();
      grid.geometry.dispose();
      grid.material.dispose();
      renderer.dispose();
      sensorGroupRef.current = null;
      selectionRingRef.current = null;
      sensorMeshesRef.current = [];
      bboxCenterRef.current = null;
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, [meshData]);

  useEffect(() => {
    const sensorGroup = sensorGroupRef.current;
    const bboxCenter = bboxCenterRef.current;
    if (!sensorGroup || !bboxCenter || !sensorData?.sensors?.length) return undefined;

    const sphereGeo = new THREE.SphereGeometry(0.0115, 14, 14);
    const meshes = [];
    const materials = [];

    for (let i = 0; i < sensorData.sensors.length; i += 1) {
      const s = sensorData.sensors[i];
      const mat = new THREE.MeshStandardMaterial({
        color: 0xe8edf2,
        roughness: 0.35,
        metalness: 0.15,
      });
      const pin = new THREE.Mesh(sphereGeo, mat);
      pin.position.set(
        s.x - bboxCenter.x,
        s.y - bboxCenter.y,
        s.z - bboxCenter.z
      );
      pin.renderOrder = 3;
      pin.userData.sensorId = s.id;
      pin.userData.sensorIndex = i;
      sensorGroup.add(pin);
      meshes.push(pin);
      materials.push(mat);
    }

    sensorMeshesRef.current = meshes;

    return () => {
      for (let i = 0; i < meshes.length; i += 1) {
        sensorGroup.remove(meshes[i]);
        materials[i].dispose();
      }
      sphereGeo.dispose();
      sensorMeshesRef.current = [];
    };
  }, [meshData, sensorData]);

useEffect(() => {
    const geometry = geometryRef.current;
    if (!geometry || !meshData || !frameData) return;

    const existingAttr = geometry.getAttribute("color");
    if (
      existingAttr &&
      existingAttr.array.length === frameData.temp_k.length * 3
    ) {
      buildFieldVertexColors(
        inspectMode,
        frameData,
        meshData,
        globalRanges,
        highlightOverheat,
        existingAttr.array
      );
      existingAttr.needsUpdate = true;
    } else {
      const colors = buildFieldVertexColors(
        inspectMode,
        frameData,
        meshData,
        globalRanges,
        highlightOverheat
      );
      geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    }
  }, [meshData, frameData, globalRanges, inspectMode, highlightOverheat]);
  useEffect(() => {
    const mat = materialRef.current;
    if (!mat) return;
    const makeTranslucent = Boolean(showSensors && shellTranslucent);
    const prevTransparent = mat.transparent;
    mat.wireframe = wireframe;
    mat.transparent = makeTranslucent;
    mat.opacity = makeTranslucent ? 0.28 : 1.0;
    mat.depthWrite = !makeTranslucent;
    if (prevTransparent !== makeTranslucent) {
      mat.needsUpdate = true;
    }
  }, [wireframe, showSensors, shellTranslucent]);

  useEffect(() => {
    const sensorGroup = sensorGroupRef.current;
    const ring = selectionRingRef.current;
    if (!sensorGroup) return;

    const active = Boolean(showSensors && sensorData?.sensors?.length);
    sensorGroup.visible = active;

    if (!active || !meshData) {
      if (ring) ring.visible = false;
      return;
    }

    const minK = meshData.physics.t_cool_k;
    const maxK = meshData.physics.t_gas_k;
    const tSec = frameData ? frameData.time_sec : 0;
    const meshes = sensorMeshesRef.current;
    let selectedMesh = null;

    for (let i = 0; i < meshes.length; i += 1) {
      const pin = meshes[i];
      const s = sensorData.sensors[pin.userData.sensorIndex];
      const tempK = interpolateSensorSeries(
        s.temp_noisy_k,
        sensorData.time_steps_sec,
        tSec
      );
      const [r, g, b] = getTemperatureRgb(tempK, minK, maxK);
      pin.material.color.setRGB(r, g, b);

      const isSelected = s.id === selectedSensorId;
      const isHovered = s.id === hoveredSensorId;
      const scale = isSelected ? 1.65 : isHovered ? 1.35 : 1.0;
      pin.scale.setScalar(scale);

      if (isSelected) {
        selectedMesh = pin;
      }
    }

    if (ring) {
      if (selectedMesh) {
        ring.position.copy(selectedMesh.position);
        ring.visible = true;
      } else {
        ring.visible = false;
      }
    }
  }, [
    showSensors,
    sensorData,
    meshData,
    frameData,
    selectedSensorId,
    hoveredSensorId,
  ]);

  useEffect(() => {
    if (resetSignal === 0 || !cameraRef.current || !controlsRef.current) return;
    cameraRef.current.position.set(...DEFAULT_CAMERA_POS);
    controlsRef.current.target.set(0, 0, 0);
    controlsRef.current.update();
  }, [resetSignal]);

  return <div ref={containerRef} className="viewport-canvas" />;
}