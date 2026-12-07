import { Renderer } from './renderer';
import { CFDVOFSim, dragCoefficient, type CFDDragLaw, type HydraulicBoundaryCondition, type GeometryHydraulicBoundary } from './cfd';
import { ResolvedLBM2DSim } from './resolved-cfd';
import {
  DEMSim,
  Params,
  type ContactNetworkEdge,
} from './sim';
import { RemoteSimController } from './remote-sim';
import { mountUI, type PostVariable, type PythonPreset, type UIDeviceGravityStatus, type UIState } from './ui';
import { VALIDATION_CASES, summarizeValidation, type ValidationCaseId } from './validation';
import { ParallelSimController } from './parallel-sim';
import { isKanParticleShape, kanShapeParameter, KAN_G1_RADII, KAN_G3_RADII, KAN_G5_RADII } from './kan-shapes';

type Tool = 'gen' | 'drag-particle' | 'drag-wall' | 'pen-line' | 'pen-rect' | 'pen-circle' | 'pen-tri' | 'del-wall' | 'del-particle';
type WallMotionMode = 'idle' | 'running' | 'paused';
type GeometryKind = 'line' | 'polygon' | 'circle';
type SelectionMode = 'none' | 'dynamic-wall' | 'factory' | 'sink';
type DeviceGravityPermission = UIDeviceGravityStatus['permission'];

const DEM_DT_MIN = 0.000001;
const DEM_DT_MAX = 0.1;
const DEM_GRAVITY_MAX = 10000;

interface WallMotionConfig {
  vx: number;
  vy: number;
  mode: WallMotionMode;
}

interface WallRotationConfig {
  omega: number;
  mode: WallMotionMode;
  pivotX?: number;
  pivotY?: number;
}

interface GeometryGroup {
  kind: GeometryKind;
  cx: number;
  cy: number;
  angle: number;
  localPoints: Array<{ x: number; y: number }>;
  radius: number;
}

interface ParticleFactoryConfig {
  rate: number;
  vx: number;
  vy: number;
  carry: number;
  mode: WallMotionMode;
}

interface ParticleSinkConfig {
  mode: WallMotionMode;
}

type HydraulicBoundaryConfig = HydraulicBoundaryCondition;
type RectLike = Pick<DOMRect, 'left' | 'right' | 'top' | 'width' | 'height'>;
type PresetScenario =
  | {
      kind: 'shear';
      startTime: number;
      stage: 'grow' | 'compact' | 'settle' | 'shear';
      box: { left: number; right: number; top: number; bottom: number };
      topGroup: number;
      leftGroup: number;
      rightGroup: number;
      gravity: number;
      growTime: number;
      compactSpeed: number;
      compactTime: number;
      settleTime: number;
      shearSpeed: number;
      targetNormalLoad: number;
      targetNormalStress: number;
      measuredNormalLoad: number;
      normalLoad: number;
      normalStress: number;
      shearLoad: number;
      shearStress: number;
      shearDisplacement: number;
      shearStrain: number;
      shearStartCenterX: number;
      shearStartHeight: number;
      shearStarted: boolean;
      maxNormalVelocity: number;
      normalLoadGain: number;
      topMinY: number;
      topMaxY: number;
      initialA: Float32Array;
      initialB: Float32Array;
      targetA: Float32Array;
      targetB: Float32Array;
    }
  | {
      kind: 'hopper';
      startTime: number;
      opened: boolean;
      outletGroup: number;
      fillRegion: Array<{ x: number; y: number }>;
      openTime: number;
      particleClearance: number;
    }
  | {
      kind: 'settling';
      startTime: number;
      particleIndex: number;
      radius: number;
      area: number;
      diameter: number;
      fluidDensity: number;
      viscosity: number;
      dragLaw: CFDDragLaw;
      couplingStrength: number;
      terminalSpeed: number;
      referenceDrag: number;
      currentDrag: number;
      currentReynolds: number;
      currentCd: number;
    };

interface ShearPresetOptions {
  particles: number;
  radius: number;
  initialRadius: number;
  gravity: number;
  dt: number;
  growTime: number;
  compactSpeed: number;
  compactTime: number;
  settleTime: number;
  shearSpeed: number;
  targetNormalLoad: number;
  targetNormalStress: number;
  maxTopVelocity: number;
  normalLoadGain: number;
  chamberLeft: number;
  chamberRight: number;
  chamberTop: number;
  chamberBottom: number;
  marginScale: number;
}

interface SettlingPresetOptions {
  radius: number;
  particleDensity: number;
  fluidDensity: number;
  viscosity: number;
  gravity: number;
  dt: number;
  startY: number;
  dragLaw: CFDDragLaw;
  couplingStrength: number;
}

interface HopperPresetOptions {
  particles: number;
  radius: number;
  gravity: number;
  dt: number;
  settleTime: number;
  outletWidth: number;
  wallMargin: number;
  topY: number;
  outletY: number;
  slopeHeight: number;
  marginScale: number;
}

interface SimRunner {
  activeWorkerCount: number;
  accelerationLabel?: string;
  dispose?(): void;
  step(): Promise<void>;
}

const canvas = document.getElementById('gl') as HTMLCanvasElement;
const overlay = document.getElementById('overlay') as HTMLCanvasElement;
const hint = document.getElementById('hint') as HTMLSpanElement;
const deviceGravityBtn = document.getElementById('btn-device-gravity') as HTMLButtonElement;
const dragSummaryBtn = document.getElementById('btn-drag-summary') as HTMLElement;
const drawSummaryBtn = document.getElementById('btn-draw-summary') as HTMLElement;
const delSummaryBtn = document.getElementById('btn-del-summary') as HTMLElement;
const genSummaryBtn = document.getElementById('btn-gen-summary') as HTMLElement;
const contactNetworkBtn = document.getElementById('btn-contact-network') as HTMLButtonElement;
const playBtn = document.getElementById('btn-play') as HTMLButtonElement;
const stepBtn = document.getElementById('btn-step') as HTMLButtonElement;
const spawnBtn = document.getElementById('btn-spawn') as HTMLButtonElement;
const fullscreenBtn = document.getElementById('btn-fullscreen') as HTMLButtonElement;
const resetParticlesBtn = document.getElementById('btn-reset-particles') as HTMLButtonElement;
const resetWallsBtn = document.getElementById('btn-reset-walls') as HTMLButtonElement;
const resetCfdBtn = document.getElementById('btn-reset-cfd') as HTMLButtonElement;
const resetAllBtn = document.getElementById('btn-reset-all') as HTMLButtonElement;
const topToggleBtn = document.getElementById('top-toggle') as HTMLButtonElement;
const topControls = document.getElementById('top-controls') as HTMLDivElement;
const panelToggleBtn = document.getElementById('panel-toggle') as HTMLButtonElement;
const uiRoot = document.getElementById('controls') as HTMLDivElement;
const octx = overlay.getContext('2d')!;

const ICON_PLAY = `
  <span class="btn-icon" aria-hidden="true">
    <svg viewBox="0 0 24 24">
      <path d="M8 5v14l11-7-11-7z" fill="currentColor"></path>
    </svg>
  </span>`;
const ICON_PAUSE = `
  <span class="btn-icon" aria-hidden="true">
    <svg viewBox="0 0 24 24">
      <rect x="7" y="5" width="3.8" height="14" rx="1" fill="currentColor"></rect>
      <rect x="13.2" y="5" width="3.8" height="14" rx="1" fill="currentColor"></rect>
    </svg>
  </span>`;
const ICON_STEP = `
  <span class="btn-icon" aria-hidden="true">
    <svg viewBox="0 0 24 24">
      <path d="M6.5 5.5v13l9.5-6.5-9.5-6.5z" fill="currentColor"></path>
      <path d="M18 5v14" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"></path>
    </svg>
  </span>`;
const ICON_FULLSCREEN_ENTER = `
  <span class="btn-icon" aria-hidden="true">
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
      <path d="M8 3H3v5"></path>
      <path d="M16 3h5v5"></path>
      <path d="M8 21H3v-5"></path>
      <path d="M16 21h5v-5"></path>
    </svg>
  </span>`;
const ICON_FULLSCREEN_EXIT = `
  <span class="btn-icon" aria-hidden="true">
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
      <path d="M9 4v5H4"></path>
      <path d="M15 4v5h5"></path>
      <path d="M9 20v-5H4"></path>
      <path d="M15 20v-5h5"></path>
    </svg>
  </span>`;
const ICON_TILT_PHONE = `
  <span class="btn-icon" aria-hidden="true">
    <svg viewBox="0 0 48 48" fill="none" stroke="currentColor" stroke-width="3.4" stroke-linecap="round" stroke-linejoin="round">
      <rect x="16" y="6" width="17" height="34" rx="4.2" transform="rotate(-15 24 24)"></rect>
      <path d="M20.6 11.4l9.2-2.5"></path>
      <path d="M22.2 36.7l5.8-1.6"></path>
      <path d="M9 32.5c-2.8-5.5-2.3-12.5 1.5-17.4"></path>
      <path d="M38.4 14.4c3.5 4.9 4 11.6 1.2 17"></path>
    </svg>
  </span>`;

const params: Params = {
  particleShape: 'ellipse',
  contactModel: 'hertz-mindlin',
  contactAlgorithm: 'symbolic-gradient',
  particleDensity: 2.5,
  superellipsePower: 4.0,
  polygonEdges: 6,
  kn: 1e7,
  kt: 8e6,
  jkrSurfaceEnergy: 0,
  e: 0.7,
  knw: 2e7,
  ktw: 8e6,
  ew: 0.7,
  mu: 0.3,
  muw: 0.35,
  g: 1500,
  gx: 0,
  gy: 1500,
  damp: 0.45,
  dt: 1 / 240,
  substeps: 4,
  cell: 36,
  rollingDrag: 0.12,
  maxSpeed: 2200,
  wallRadius: 2,
  useOrientationCache: true,
};

const sim = new DEMSim(
  10000,
  Math.floor(innerWidth * (devicePixelRatio || 1)),
  Math.floor(innerHeight * (devicePixelRatio || 1)),
  params,
);

const uiState: UIState = {
  particleShape: params.particleShape,
  spawnParticleShape: 'ellipse',
  symbolicParticleShape: 'kan-g1',
  contactModel: params.contactModel,
  contactAlgorithm: params.contactAlgorithm,
  particleDensity: params.particleDensity,
  superellipsePower: params.superellipsePower,
  polygonEdges: params.polygonEdges,
  useOrientationCache: params.useOrientationCache,
  localCpuThreads: recommendedWorkerCount(),
  useWebGpuSimulation: false,
  remoteComputeUrl: '',
  cfdEnabled: false,
  cfdVofEnabled: true,
  cfdView: 'vof',
  cfdOpacity: 0.55,
  cfdGridSize: 28,
  cfdDensity: 1.0,
  cfdBuoyancy: true,
  cfdViscosity: 12,
  cfdDrag: 0.55,
  cfdWaterLevel: 0.45,
  cfdSurfaceTension: 25,
  cfdInterfaceSharpness: 0.65,
  cfdTimeStepRatio: 10,
  cfdSolverMode: 'vof-projection',
  cfdDragLaw: 'di-felice',
  cfdPressureIterations: 36,
  cfdCouplingStrength: 1,
  cfdHydraulicType: 'no-slip',
  cfdHydraulicValue: 120,
  cfdHydraulicDirX: 1,
  cfdHydraulicDirY: 0,
  cfdHydraulicAlpha: 1,
  cfdLeftType: 'velocity-inlet',
  cfdLeftValue: 120,
  cfdLeftDirX: 1,
  cfdLeftDirY: 0,
  cfdLeftAlpha: 1,
  cfdRightType: 'velocity-outlet',
  cfdRightValue: 120,
  cfdRightDirX: 1,
  cfdRightDirY: 0,
  cfdRightAlpha: 1,
  cfdTopType: 'no-slip',
  cfdTopValue: 0,
  cfdTopDirX: 0,
  cfdTopDirY: 0,
  cfdTopAlpha: 0,
  cfdBottomType: 'no-slip',
  cfdBottomValue: 0,
  cfdBottomDirX: 0,
  cfdBottomDirY: 0,
  cfdBottomAlpha: 1,
  gravityControlMode: 'manual',
  wallMotionSpeed: 40,
  wallMotionDirX: 1,
  wallMotionDirY: 0,
  wallRotationSpeed: 30,
  wallRotationDir: 'ccw',
  wallRotationPivotX: 0,
  wallRotationPivotY: 0,
  factoryRate: 20,
  factorySpeed: 0,
  factoryDirX: 0,
  factoryDirY: 1,
  kn: params.kn,
  kt: params.kt,
  jkrSurfaceEnergy: params.jkrSurfaceEnergy,
  knw: params.knw,
  ktw: params.ktw,
  mu: params.mu,
  muw: params.muw,
  e: params.e,
  ew: params.ew,
  g: params.g,
  gravityDirX: 0,
  gravityDirY: 1,
  damp: params.damp,
  rollingDrag: params.rollingDrag,
  dt: params.dt,
  substeps: params.substeps,
  cell: params.cell,
  maxSpeed: params.maxSpeed,
  wallRadius: params.wallRadius,
  spawnCount: 50,
  radius: 20,
  radiusJitter: 0.1,
  filled: true,
  fill: '#173f14',
  stroke: '#7cff5b',
  strokeW: 1.1,
  postVariable: 'particle-speed',
  postPlot: 'timeseries',
  postWindow: 20,
  postExpandedView: false,
  forceChainsEnabled: true,
  forceChainWallContacts: true,
  forceChainHideParticles: false,
  forceChainScale: 2,
  forceChainMinForce: 0,
  forceChainMaxForce: 1e9,
  forceChainMaxWidth: 5,
  forceChainOpacity: 1,
  forceChainValue: 'normal',
  forceChainColorMap: 'plasma',
  forceChainCustomColor: '#ffd166',
  pythonScript: "set_shape('ellipse')\nspawn(25)\nplot('particle-speed')",
  pythonPreset: 'custom',
};
let lastSymbolicParticleShape = uiState.symbolicParticleShape;

const ui = mountUI(uiRoot, uiState, handleUIChange, {
  onWallMotionToggle: toggleSelectedWallMotion,
  onWallRotationToggle: toggleSelectedWallRotation,
  onFactoryToggle: toggleSelectedFactory,
  onSinkToggle: toggleSelectedSink,
  onSelectDynamicWall: () => toggleSelectionMode('dynamic-wall'),
  onSelectFactory: () => toggleSelectionMode('factory'),
  onSelectSink: () => toggleSelectionMode('sink'),
  onDeviceGravityToggle: () => {
    void toggleDeviceGravity();
  },
  onRemoteComputeToggle: () => {
    void toggleRemoteCompute();
  },
  onApplyHydraulicBoundary: applyHydraulicBoundaryToSelected,
  onClearHydraulicBoundary: clearHydraulicBoundaryFromSelected,
  onPostRefresh: () => updatePostProcessing(true),
  onPostClear: clearPostHistory,
  onPythonRun: runPythonControlScript,
  onPythonClear: () => {
    uiState.pythonScript = '';
    ui.sync();
  },
  onExportSnapshot: exportAnalysisSnapshot,
  onPythonPreset: loadPythonPreset,
});
const renderer = new Renderer(canvas);
const contactNetworkProbe = new DEMSim(
  sim.maxN,
  sim.width,
  sim.height,
  { ...params },
);
const forceChainParticleMask = new Uint8Array(sim.maxN);
const cfd = new CFDVOFSim();
const resolvedCfd = new ResolvedLBM2DSim();
let localRunnerCpuThreads = 0;
let localRunnerUseWebGPU = false;
let localSimRunner: SimRunner = createSimRunner();
const remoteSimRunner = new RemoteSimController(sim);
let steppingSimulation = false;
let wallDrag: { group: number; dx: number; dy: number; released: boolean } | null = null;

const pointer = { active: false, x: 0, y: 0 };
let dragging = false;
let lastx = 0;
let lasty = 0;
let idx = -1;
let wallGroupIdx = -1;
let selectedWallGroupId = -1;
const selectedWallGroupIds = new Set<number>();
let penStart: [number, number] | null = null;
let currentTool: Tool = 'gen';
let lastDrawTool: Tool = 'pen-line';
let lastDragTool: Tool = 'drag-particle';
let lastDeleteTool: Tool = 'del-wall';
let accumulator = 0;
let simTime = 0;
let fps = 60;
let lastFrameTime = performance.now();
let paused = false;
let panelHidden = false;
let topControlsHidden = false;
let panelHideEdge: Edge = 'left';
let topHideEdge: Edge = 'left';
let selectionMode: SelectionMode = 'none';
let nextWallGroupId = 1;
const wallMotions = new Map<number, WallMotionConfig>();
const wallRotations = new Map<number, WallRotationConfig>();
const geometryGroups = new Map<number, GeometryGroup>();
const particleFactories = new Map<number, ParticleFactoryConfig>();
const particleSinks = new Map<number, ParticleSinkConfig>();
const hydraulicBoundaries = new Map<number, HydraulicBoundaryConfig>();
const deviceGravity = createDeviceGravityController();
const postHistory: Array<{ time: number; variables: Record<PostVariable, number[]> }> = [];
let presetScenario: PresetScenario | null = null;
let cfdStepCounter = 0;
const forceChainDisplayEdges = new Map<string, { edge: ContactNetworkEdge; lastSeen: number }>();
let forceChainDisplayWallRevision = -1;
let forceChainDisplayStateRevision = -1;
let forceChainDiagnosticEdges: ContactNetworkEdge[] = [];
let forceChainDiagnosticsDirty = true;
let forceChainDiagnosticValid = false;
let lastForceChainSettingsKey = currentForceChainSettingsKey();
type Edge = 'left' | 'right';

applyUIToParams();
resize();
syncDeviceGravityUI();
seedInitialEllipses();
setTool('gen');
syncPanelToggle();
syncTopControlsToggle();
makeFloatingPanel(uiRoot, panelToggleBtn, 'controls');
makeFloatingPanel(topControls, topToggleBtn, 'top');

playBtn.onclick = () => {
  paused = !paused;
  syncPlaybackButtons();
};

stepBtn.onclick = () => {
  void stepSimulation();
};

spawnBtn.onclick = () => {
  seedParticles(uiState.spawnCount);
};

fullscreenBtn.onclick = () => {
  void toggleFullscreen();
};

resetParticlesBtn.onclick = () => {
  sim.clearParticles();
  presetScenario = null;
  markForceChainDiagnosticsDirty();
  closeMenu('menu-reset');
};

resetWallsBtn.onclick = () => {
  sim.clearWalls();
  wallMotions.clear();
  wallRotations.clear();
  geometryGroups.clear();
  particleFactories.clear();
  particleSinks.clear();
  hydraulicBoundaries.clear();
  selectedWallGroupId = -1;
  selectedWallGroupIds.clear();
  selectionMode = 'none';
  presetScenario = null;
  markForceChainDiagnosticsDirty();
  closeMenu('menu-reset');
};

resetCfdBtn.onclick = () => {
  resetCfdState();
  closeMenu('menu-reset');
};

resetAllBtn.onclick = () => {
  sim.clearAll();
  simTime = 0;
  wallMotions.clear();
  wallRotations.clear();
  geometryGroups.clear();
  particleFactories.clear();
  particleSinks.clear();
  hydraulicBoundaries.clear();
  selectedWallGroupId = -1;
  selectedWallGroupIds.clear();
  selectionMode = 'none';
  presetScenario = null;
  resetCfdState();
  markForceChainDiagnosticsDirty();
  closeMenu('menu-reset');
};

panelToggleBtn.onclick = () => {
  panelHidden = !panelHidden;
  syncPanelToggle();
};

topToggleBtn.onclick = () => {
  topControlsHidden = !topControlsHidden;
  syncTopControlsToggle();
};

document.addEventListener('fullscreenchange', syncFullscreenButton);

deviceGravityBtn.onclick = () => {
  void toggleDeviceGravity();
};

contactNetworkBtn.onclick = () => {
  uiState.forceChainsEnabled = !uiState.forceChainsEnabled;
  if (uiState.forceChainsEnabled) uiState.forceChainColorMap = 'plasma';
  markForceChainDiagnosticsDirty();
  ui.sync();
  syncContactNetworkButton();
};

document.addEventListener('click', (event) => {
  const target = event.target;
  if (!(target instanceof Element)) return;
  for (const menu of Array.from(document.querySelectorAll('.menu-group')) as HTMLDetailsElement[]) {
    if (!menu.open) continue;
    if (!menu.contains(target)) menu.open = false;
  }
});

for (const button of Array.from(document.querySelectorAll('[data-tool]')) as HTMLButtonElement[]) {
  button.onclick = () => {
    setTool((button.dataset.tool as Tool) || 'gen');
    const menu = button.closest('details');
    if (menu instanceof HTMLDetailsElement) menu.open = false;
  };
}

for (const button of Array.from(document.querySelectorAll('[data-gen-shape]')) as HTMLButtonElement[]) {
  button.onclick = () => {
    const shape = button.dataset.genShape as UIState['particleShape'];
    uiState.particleShape = shape;
    uiState.spawnParticleShape = shape;
    if (isKanParticleShape(shape)) {
      uiState.symbolicParticleShape = shape;
      lastSymbolicParticleShape = shape;
    }
    setTool('gen');
    applyUIToParams();
    ui.sync();
    const menu = button.closest('details');
    if (menu instanceof HTMLDetailsElement) menu.open = false;
  };
}

addEventListener('resize', resize);

canvas.addEventListener('pointerdown', (e) => {
  canvas.setPointerCapture(e.pointerId);
  wallDrag = null;
  const [px, py] = eventToPixels(e);
  pointer.active = true;
  pointer.x = px;
  pointer.y = py;
  dragging = true;
  lastx = px;
  lasty = py;

  if (selectionMode !== 'none') {
    handleSelectionClick(px, py);
    dragging = false;
    return;
  }

  if (currentTool === 'gen') {
    idx = addParticle(px, py);
    markForceChainDiagnosticsDirty();
    return;
  }

  if (currentTool === 'drag-particle') {
    idx = pickParticle(px, py);
    wallGroupIdx = -1;
    return;
  }

  if (currentTool === 'drag-wall') {
    idx = -1;
    const wallIndex = pickWall(px, py);
    if (wallIndex >= 0) {
      wallGroupIdx = sim.getWallGroup(wallIndex);
      wallDrag = { group: wallGroupIdx, dx: 0, dy: 0, released: false };
      selectedWallGroupId = wallGroupIdx;
      selectedWallGroupIds.clear();
      if (wallGroupIdx >= 0) selectedWallGroupIds.add(wallGroupIdx);
    } else {
      wallGroupIdx = -1;
      selectedWallGroupId = -1;
      selectedWallGroupIds.clear();
    }
    return;
  }

  if (currentTool.startsWith('pen')) {
    penStart = [px, py];
    return;
  }

  if (currentTool === 'del-wall') {
    const wallIndex = pickWall(px, py);
    if (wallIndex >= 0) {
      const group = sim.getWallGroup(wallIndex);
      sim.removeWallAt(wallIndex);
      if (group >= 0 && !wallGroupExists(group)) {
        wallMotions.delete(group);
        wallRotations.delete(group);
        geometryGroups.delete(group);
        particleFactories.delete(group);
        particleSinks.delete(group);
        syncGhostWallGroups();
        if (selectedWallGroupId === group) selectedWallGroupId = -1;
        selectedWallGroupIds.delete(group);
      }
    }
    markForceChainDiagnosticsDirty();
    dragging = false;
    return;
  }

  if (currentTool === 'del-particle') {
    const particleIndex = pickParticle(px, py);
    if (particleIndex >= 0) {
      sim.removeParticleAt(particleIndex);
      markForceChainDiagnosticsDirty();
    }
    dragging = false;
  }
});

canvas.addEventListener('pointermove', (e) => {
  const [px, py] = eventToPixels(e);
  pointer.x = px;
  pointer.y = py;
  if (!dragging) return;

  if (currentTool === 'gen' && idx >= 0) {
    sim.vx[idx] += (px - lastx) * 5;
    sim.vy[idx] += (py - lasty) * 5;
    markForceChainDiagnosticsDirty();
  } else if (currentTool === 'drag-particle' && idx >= 0) {
    sim.x[idx] = px;
    sim.y[idx] = py;
    sim.vx[idx] = (px - lastx) * 10;
    sim.vy[idx] = (py - lasty) * 10;
    markForceChainDiagnosticsDirty();
  } else if (currentTool === 'drag-wall' && wallGroupIdx >= 0) {
    dragWall(wallGroupIdx, px - lastx, py - lasty);
  }

  lastx = px;
  lasty = py;
});

canvas.addEventListener('pointerup', (e) => {
  const [px, py] = eventToPixels(e);
  if (dragging && currentTool === 'drag-wall' && wallGroupIdx >= 0) {
    dragWall(wallGroupIdx, px - lastx, py - lasty);
  }
  if (wallDrag) {
    wallDrag.released = true;
    if (!steppingSimulation) advanceWallDrag();
  }
  finishPointer(px, py);
});

canvas.addEventListener('pointercancel', () => {
  wallDrag = null;
  finishPointer(pointer.x, pointer.y);
});

addEventListener('keydown', (e) => {
  if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;

  if (e.code === 'Space') {
    e.preventDefault();
    paused = !paused;
    syncPlaybackButtons();
    return;
  }

  if (e.key === '.') {
    e.preventDefault();
    void stepSimulation();
    return;
  }

  const toolKeyMap: Record<string, Tool> = {
    g: 'gen',
    h: 'drag-particle',
    w: 'drag-wall',
    l: 'pen-line',
    r: 'pen-rect',
    c: 'pen-circle',
    t: 'pen-tri',
    x: 'del-wall',
    z: 'del-particle',
  };

  const nextTool = toolKeyMap[e.key.toLowerCase()];
  if (nextTool) {
    setTool(nextTool);
  }
});

requestAnimationFrame((now) => {
  void draw(now);
});

function applyUIToParams() {
  if (params.particleShape !== uiState.particleShape) {
    params.particleShape = uiState.particleShape;
  }
  if (params.contactModel !== uiState.contactModel) {
    params.contactModel = uiState.contactModel;
    sim.invalidateContactHistory();
  }
  if (params.contactAlgorithm !== uiState.contactAlgorithm) {
    params.contactAlgorithm = uiState.contactAlgorithm;
    sim.invalidateContactHistory();
  }
  const nextSuperellipsePower = clamp(uiState.superellipsePower, 1.1, 8);
  if (Math.abs(params.superellipsePower - nextSuperellipsePower) > 1e-9) {
    params.superellipsePower = nextSuperellipsePower;
    uiState.superellipsePower = nextSuperellipsePower;
  }
  const nextPolygonEdges = Math.round(clamp(uiState.polygonEdges, 3, 64));
  if (params.polygonEdges !== nextPolygonEdges) {
    params.polygonEdges = nextPolygonEdges;
    uiState.polygonEdges = nextPolygonEdges;
  }
  const nextParticleDensity = Math.max(0.01, uiState.particleDensity);
  if (Math.abs(params.particleDensity - nextParticleDensity) > 1e-9) {
    sim.setParticleDensity(nextParticleDensity);
    uiState.particleDensity = nextParticleDensity;
  }
  params.kn = uiState.kn;
  params.kt = uiState.kt;
  params.jkrSurfaceEnergy = uiState.jkrSurfaceEnergy;
  params.knw = uiState.knw;
  params.ktw = uiState.ktw;
  params.mu = uiState.mu;
  params.muw = uiState.muw;
  params.e = uiState.e;
  params.ew = uiState.ew;
  params.g = uiState.g;
  params.damp = uiState.damp;
  params.dt = clamp(uiState.dt, DEM_DT_MIN, DEM_DT_MAX);
  uiState.dt = params.dt;
  params.substeps = Math.max(1, Math.round(uiState.substeps));
  params.rollingDrag = uiState.rollingDrag;
  params.maxSpeed = uiState.maxSpeed;
  params.wallRadius = uiState.wallRadius;
  params.useOrientationCache = uiState.useOrientationCache;
  sim.setCellSize(uiState.cell);

  const gravityLength = Math.hypot(uiState.gravityDirX, uiState.gravityDirY);
  if (gravityLength <= 1e-9 || uiState.g <= 0) {
    params.gx = 0;
    params.gy = 0;
  } else {
    params.gx = (uiState.gravityDirX / gravityLength) * uiState.g;
    params.gy = (uiState.gravityDirY / gravityLength) * uiState.g;
  }
}

function handleUIChange() {
  const forceChainSettingsKey = currentForceChainSettingsKey();
  if (forceChainSettingsKey !== lastForceChainSettingsKey) {
    markForceChainDiagnosticsDirty();
    lastForceChainSettingsKey = forceChainSettingsKey;
  }
  if (uiState.symbolicParticleShape !== lastSymbolicParticleShape) {
    uiState.particleShape = uiState.symbolicParticleShape;
    uiState.spawnParticleShape = uiState.symbolicParticleShape;
    lastSymbolicParticleShape = uiState.symbolicParticleShape;
  } else if (isKanParticleShape(uiState.particleShape)) {
    uiState.symbolicParticleShape = uiState.particleShape;
    lastSymbolicParticleShape = uiState.particleShape;
  }
  const requestedThreads = clampWorkerCount(uiState.localCpuThreads);
  if (requestedThreads !== uiState.localCpuThreads) uiState.localCpuThreads = requestedThreads;
  if (requestedThreads !== localRunnerCpuThreads || uiState.useWebGpuSimulation !== localRunnerUseWebGPU) {
    localSimRunner.dispose?.();
    localSimRunner = createSimRunner();
  }
  if (uiState.gravityControlMode === 'manual') {
    deviceGravity.stop();
  } else {
    void ensureDeviceGravityActive();
  }
  applyUIToParams();
  syncDeviceGravityUI();
  syncToolSummaries();
}

function currentForceChainSettingsKey() {
  return [
    uiState.forceChainsEnabled ? 1 : 0,
    uiState.forceChainHideParticles ? 1 : 0,
    uiState.forceChainWallContacts ? 1 : 0,
  ].join(':');
}

function createSimRunner(): SimRunner {
  try {
    localRunnerCpuThreads = clampWorkerCount(uiState.localCpuThreads);
    localRunnerUseWebGPU = uiState.useWebGpuSimulation;
    const parallel = new ParallelSimController(sim, {
      workerCount: localRunnerCpuThreads,
      useWebGPU: localRunnerUseWebGPU,
    });
    return {
      get activeWorkerCount() {
        return parallel.activeWorkerCount;
      },
      get accelerationLabel() {
        return parallel.accelerationLabel;
      },
      dispose() {
        parallel.dispose();
      },
      async step() {
        await parallel.step();
      },
    };
  } catch (error) {
    console.warn('[ParallelSim] Falling back to single-thread mode:', error);
    return {
      activeWorkerCount: 0,
      accelerationLabel: 'Single CPU',
      async step() {
        sim.step();
      },
    };
  }
}

function recommendedWorkerCount(): number {
  const cores = typeof navigator !== 'undefined' ? navigator.hardwareConcurrency || 1 : 1;
  return clampWorkerCount(Math.max(1, cores - 1));
}

function clampWorkerCount(value: number): number {
  const cores = typeof navigator !== 'undefined' ? navigator.hardwareConcurrency || 1 : 1;
  const maxThreads = Math.max(1, Math.min(128, cores));
  if (!Number.isFinite(value)) return 1;
  return Math.max(1, Math.min(maxThreads, Math.round(value)));
}

function webGpuStatusLabel() {
  if (!uiState.useWebGpuSimulation) return 'WebGPU off';
  if (typeof navigator === 'undefined' || !(navigator as any).gpu) return 'WebGPU unavailable';
  return 'WebGPU requested';
}

function createDeviceGravityController() {
  const DeviceOrientationCtor = window.DeviceOrientationEvent as
    | (typeof DeviceOrientationEvent & {
        requestPermission?: () => Promise<'granted' | 'denied'>;
      })
    | undefined;
  const DeviceMotionCtor = window.DeviceMotionEvent as
    | (typeof DeviceMotionEvent & {
        requestPermission?: () => Promise<'granted' | 'denied'>;
      })
    | undefined;

  const state = {
    supported:
      typeof window !== 'undefined' &&
      (typeof DeviceOrientationCtor !== 'undefined' || typeof DeviceMotionCtor !== 'undefined'),
    permission: (typeof window !== 'undefined' &&
    (typeof DeviceOrientationCtor !== 'undefined' || typeof DeviceMotionCtor !== 'undefined')
      ? 'unknown'
      : 'unavailable') as DeviceGravityPermission,
    listeningOrientation: false,
    listeningMotion: false,
    receiving: false,
    source: 'none' as 'none' | 'orientation' | 'motion',
  };

  const onOrientation = (event: DeviceOrientationEvent) => {
    if (uiState.gravityControlMode !== 'device') return;
    if (typeof event.beta !== 'number' || typeof event.gamma !== 'number') return;

    state.receiving = true;
    state.source = 'orientation';
    state.permission = 'granted';
    const vector = tiltToScreenVector(event.beta, event.gamma);
    uiState.gravityDirX = vector.x;
    uiState.gravityDirY = vector.y;
    applyUIToParams();
    ui.sync();
    syncDeviceGravityUI();
  };

  const onMotion = (event: DeviceMotionEvent) => {
    if (uiState.gravityControlMode !== 'device') return;
    if (state.source === 'orientation') return;
    const ax = event.accelerationIncludingGravity?.x;
    const ay = event.accelerationIncludingGravity?.y;
    if (typeof ax !== 'number' || typeof ay !== 'number') return;

    state.receiving = true;
    state.source = 'motion';
    state.permission = 'granted';
    const vector = motionToScreenVector(ax, ay);
    uiState.gravityDirX = vector.x;
    uiState.gravityDirY = vector.y;
    applyUIToParams();
    ui.sync();
    syncDeviceGravityUI();
  };

  return {
    async ensurePermission() {
      if (!state.supported) {
        state.permission = 'unavailable';
        return false;
      }
      const requests: Array<Promise<'granted' | 'denied'>> = [];
      if (typeof DeviceOrientationCtor?.requestPermission === 'function') {
        requests.push(DeviceOrientationCtor.requestPermission());
      }
      if (typeof DeviceMotionCtor?.requestPermission === 'function') {
        requests.push(DeviceMotionCtor.requestPermission());
      }

      if (requests.length > 0) {
        try {
          const results = await Promise.all(requests);
          const granted = results.includes('granted');
          state.permission = granted ? 'granted' : 'denied';
          return granted;
        } catch (error) {
          console.warn('[DeviceGravity] Permission request failed:', error);
          state.permission = 'denied';
          return false;
        }
      }

      state.permission = 'granted';
      return true;
    },

    start() {
      if (!state.supported) return;
      if (!state.listeningOrientation && typeof DeviceOrientationCtor !== 'undefined') {
        window.addEventListener('deviceorientation', onOrientation);
        state.listeningOrientation = true;
      }
      if (!state.listeningMotion && typeof DeviceMotionCtor !== 'undefined') {
        window.addEventListener('devicemotion', onMotion);
        state.listeningMotion = true;
      }
      state.receiving = false;
      state.source = 'none';
    },

    stop() {
      if (state.listeningOrientation) {
        window.removeEventListener('deviceorientation', onOrientation);
      }
      if (state.listeningMotion) {
        window.removeEventListener('devicemotion', onMotion);
      }
      state.listeningOrientation = false;
      state.listeningMotion = false;
      state.receiving = false;
      state.source = 'none';
    },

    status(): UIDeviceGravityStatus {
      if (!state.supported) {
        return {
          supported: false,
          active: false,
          permission: 'unavailable',
          message: 'Gravity sensor input is unavailable in this browser.',
        };
      }

      if (uiState.gravityControlMode === 'manual') {
        return {
          supported: true,
          active: false,
          permission: state.permission,
          message: 'Manual gravity is active. Switch to Gravity sensor and enable sensors to control gravity from phone or tablet motion.',
        };
      }

      if (state.permission === 'denied') {
        return {
          supported: true,
          active: false,
          permission: 'denied',
          message: 'Gravity sensor access was denied. Turn it off, then try again from a user tap. On iPhone, Safari requires a user gesture before sensors can start.',
        };
      }

      if ((state.listeningOrientation || state.listeningMotion) && state.receiving) {
        const sourceLabel = state.source === 'motion' ? 'motion sensors' : 'device orientation';
        return {
          supported: true,
          active: true,
          permission: state.permission,
          message: `Gravity sensor is driving gravity using ${sourceLabel}. Move or rotate the device to change the gravity arrow and particle flow.`,
        };
      }

      if (state.permission === 'granted' && (state.listeningOrientation || state.listeningMotion)) {
        return {
          supported: true,
          active: false,
          permission: state.permission,
          message: 'Gravity sensor access is granted, but no sensor data has arrived yet. Move the device a little, or tap the sensor button again to turn it off.',
        };
      }

      return {
        supported: true,
        active: false,
        permission: state.permission,
        message: 'Gravity sensor is selected. Tap the sensor button to start reading phone or tablet sensors.',
      };
    },
  };
}

function tiltToScreenVector(beta: number, gamma: number) {
  const sx = clamp(gamma / 45, -1, 1);
  const sy = clamp(beta / 45, -1, 1);
  const angle = getScreenAngle();

  if (angle === 90) return { x: -sy, y: sx };
  if (angle === 180) return { x: -sx, y: -sy };
  if (angle === 270) return { x: sy, y: -sx };
  return { x: sx, y: sy };
}

function motionToScreenVector(ax: number, ay: number) {
  const sx = clamp(ax / 9.81, -1, 1);
  const sy = clamp(-ay / 9.81, -1, 1);
  const angle = getScreenAngle();

  if (angle === 90) return { x: -sy, y: sx };
  if (angle === 180) return { x: -sx, y: -sy };
  if (angle === 270) return { x: sy, y: -sx };
  return { x: sx, y: sy };
}

function getScreenAngle() {
  const legacyOrientation = (window as Window & { orientation?: number }).orientation;
  const orientationValue =
    typeof screen !== 'undefined' && typeof screen.orientation?.angle === 'number'
      ? screen.orientation.angle
      : typeof legacyOrientation === 'number'
        ? Number(legacyOrientation)
        : 0;

  const normalized = ((orientationValue % 360) + 360) % 360;
  if (normalized >= 315 || normalized < 45) return 0;
  if (normalized < 135) return 90;
  if (normalized < 225) return 180;
  return 270;
}

async function toggleDeviceGravity() {
  if (uiState.gravityControlMode === 'device') {
    uiState.gravityControlMode = 'manual';
    deviceGravity.stop();
    applyUIToParams();
    ui.sync();
    syncDeviceGravityUI();
    return;
  }

  uiState.gravityControlMode = 'device';
  ui.sync();
  syncDeviceGravityUI();
  await ensureDeviceGravityActive();
}

function syncDeviceGravityUI() {
  const status = deviceGravity.status();
  ui.setDeviceGravityStatus(status);

  if (!status.supported) {
    setIconButton(deviceGravityBtn, 'Gravity sensor unavailable', ICON_TILT_PHONE);
    deviceGravityBtn.disabled = true;
    deviceGravityBtn.className = 'btn secondary icon-btn tilt-btn error';
    return;
  }

  deviceGravityBtn.disabled = false;
  if (status.active) {
    setIconButton(deviceGravityBtn, 'Gravity sensor on', ICON_TILT_PHONE);
    deviceGravityBtn.className = 'btn secondary icon-btn tilt-btn active';
  } else if (uiState.gravityControlMode === 'device') {
    const blocked = status.permission === 'denied';
    setIconButton(deviceGravityBtn, blocked ? 'Gravity sensor blocked' : 'Gravity sensor waiting', ICON_TILT_PHONE);
    deviceGravityBtn.className = `btn secondary icon-btn tilt-btn ${blocked ? 'error' : 'pending'}`;
  } else {
    setIconButton(deviceGravityBtn, 'Gravity sensor off', ICON_TILT_PHONE);
    deviceGravityBtn.className = 'btn secondary icon-btn tilt-btn';
  }
  updateTopControlsHideOffset();
}

async function ensureDeviceGravityActive() {
  const granted = await deviceGravity.ensurePermission();
  if (!granted) {
    syncDeviceGravityUI();
    return false;
  }
  deviceGravity.start();
  syncDeviceGravityUI();
  return true;
}

function clamp(value: number, min: number, max: number) {
  return Math.min(max, Math.max(min, value));
}

function workerCountLabel() {
  return localSimRunner.accelerationLabel ?? (localSimRunner.activeWorkerCount > 0 ? String(localSimRunner.activeWorkerCount) : 'Single CPU');
}

function computeLabel() {
  const local = `${workerCountLabel()} + ${renderer.backendLabel} + ${webGpuStatusLabel()}`;
  return remoteSimRunner.status.enabled ? `${remoteSimRunner.status.label} / ${local}` : local;
}

function workerDisplayLabel() {
  const remoteStatus = remoteSimRunner.status;
  if (remoteStatus.connected) {
    const n = remoteStatus.remoteWorkerCount ?? 'unknown';
    return `Remote CPUs: ${n}`;
  }
  return localSimRunner.activeWorkerCount > 0 ? String(localSimRunner.activeWorkerCount) : 'Single';
}

function seedParticles(count: number) {
  for (let i = 0; i < count; i++) {
    const x = Math.random() * canvas.width;
    const y = Math.random() * canvas.height * 0.35;
    addParticle(x, y, uiState.spawnParticleShape);
  }
}

function seedInitialEllipses() {
  const target = Math.max(16, Math.min(42, Math.round((canvas.width * canvas.height) / 44000)));
  const radius = Math.max(4, uiState.radius);
  const left = radius * 2;
  const right = Math.max(left, canvas.width - radius * 2);
  const top = Math.max(radius * 2, canvas.height * 0.08);
  const bottom = Math.max(top + radius * 6, canvas.height * 0.38);
  const minDistance = radius * 2.15;
  const accepted: Array<{ x: number; y: number }> = [];
  let added = 0;
  let attempts = 0;
  while (added < target && attempts < target * 80) {
    attempts++;
    const x = left + Math.random() * Math.max(1, right - left);
    const y = top + Math.random() * Math.max(1, bottom - top);
    if (accepted.some((point) => Math.hypot(point.x - x, point.y - y) < minDistance)) continue;
    const p = addParticle(x, y, 'ellipse');
    if (p < 0) continue;
    sim.setParticleOrientation(p, (Math.random() - 0.5) * Math.PI);
    accepted.push({ x, y });
    added++;
  }
  while (added < target) {
    const x = left + Math.random() * Math.max(1, right - left);
    const y = top + Math.random() * Math.max(1, bottom - top);
    const p = addParticle(x, y, 'ellipse');
    if (p >= 0) sim.setParticleOrientation(p, (Math.random() - 0.5) * Math.PI);
    added++;
  }
}

function seedScenarioParticles(count: number) {
  if (presetScenario?.kind === 'shear') {
    const box = presetScenario.box;
    fillParticlesInBox(box.left, box.top, box.right, box.bottom, count, 'sphere', 1.28);
    return;
  }
  if (presetScenario?.kind === 'hopper') {
    fillParticlesInPolygon(presetScenario.fillRegion, count, 'sphere', 1.8);
    removeParticlesOutsidePolygon(presetScenario.fillRegion, presetScenario.particleClearance);
    return;
  }
  seedParticles(count);
}

function fillParticlesInBox(
  left: number,
  top: number,
  right: number,
  bottom: number,
  target: number,
  shape: UIState['particleShape'],
  marginScale = 1.25,
): number {
  const radius = Math.max(4, uiState.radius);
  const margin = radius * marginScale;
  const spacing = particleSeedSpacing(shape, radius);
  let added = 0;
  for (let y = bottom - margin; y >= top + margin && added < target; y -= spacing) {
    const rowOffset = Math.floor((bottom - y) / spacing) % 2 === 0 ? 0 : spacing * 0.48;
    for (let x = left + margin + rowOffset; x <= right - margin && added < target; x += spacing) {
      const p = addParticle(x, y, shape);
      if (p >= 0) {
        if (shape === 'ellipse') sim.setParticleOrientation(p, ((added % 5) - 2) * 0.16);
        else if (shape === 'sphere') sim.setParticleOrientation(p, 0);
        added++;
      }
    }
  }
  return added;
}

function fillParticlesInPolygon(
  points: Array<{ x: number; y: number }>,
  target: number,
  shape: UIState['particleShape'],
  marginScale = 1.25,
  maxFillY = Number.POSITIVE_INFINITY,
) {
  let minx = Number.POSITIVE_INFINITY;
  let miny = Number.POSITIVE_INFINITY;
  let maxx = Number.NEGATIVE_INFINITY;
  let maxy = Number.NEGATIVE_INFINITY;
  for (const point of points) {
    minx = Math.min(minx, point.x);
    miny = Math.min(miny, point.y);
    maxx = Math.max(maxx, point.x);
    maxy = Math.max(maxy, point.y);
  }
  const radius = Math.max(4, uiState.radius);
  const margin = radius * marginScale;
  const spacing = particleSeedSpacing(shape, radius);
  let added = 0;
  for (let y = Math.min(maxy - margin, maxFillY); y >= miny + margin && added < target; y -= spacing) {
    const rowOffset = Math.floor((maxy - y) / spacing) % 2 === 0 ? 0 : spacing * 0.48;
    for (let x = minx + margin + rowOffset; x <= maxx - margin && added < target; x += spacing) {
      if (!pointInPolygonWithMargin(x, y, points, margin)) continue;
      if (addParticle(x, y, shape) >= 0) added++;
    }
  }
}

function particleSeedSpacing(shape: UIState['particleShape'], radius: number) {
  return shape === 'ellipse' ? radius * 2.12 : radius * 2.18;
}

function relaxedSpawnPosition(px: number, py: number, radius: number, shape: UIState['particleShape']) {
  const clearanceScale = shape === 'polygon' || shape === 'hexagon' || isKanParticleShape(shape) ? 1.08 : 1.02;
  const fits = (x: number, y: number) => {
    if (x < radius || x > canvas.width - radius || y < radius || y > canvas.height - radius) return false;
    for (let i = 0; i < sim.n; i++) {
      const otherRadius = Math.sqrt(Math.max(1e-6, sim.a[i] * sim.b[i]));
      const minDistance = (radius + otherRadius) * clearanceScale;
      const dx = x - sim.x[i];
      const dy = y - sim.y[i];
      if (dx * dx + dy * dy < minDistance * minDistance) return false;
    }
    return true;
  };

  const cx = clamp(px, radius, canvas.width - radius);
  const cy = clamp(py, radius, canvas.height - radius);
  if (fits(cx, cy)) return { x: cx, y: cy };

  const step = Math.max(4, radius * 0.55);
  for (let ring = 1; ring <= 10; ring++) {
    const distance = ring * step;
    const samples = Math.max(12, ring * 10);
    for (let k = 0; k < samples; k++) {
      const angle = (2 * Math.PI * k) / samples + ring * 0.37;
      const x = clamp(px + Math.cos(angle) * distance, radius, canvas.width - radius);
      const y = clamp(py + Math.sin(angle) * distance, radius, canvas.height - radius);
      if (fits(x, y)) return { x, y };
    }
  }

  return { x: cx, y: cy };
}

function addParticle(px: number, py: number, shape = uiState.particleShape) {
  const before = sim.n;
  const base = uiState.radius;
  const jitter = uiState.radiusJitter;
  if (shape === 'sphere' || shape === 'polygon' || shape === 'hexagon' || isKanParticleShape(shape)) {
    const scale = 1 + (Math.random() * 2 - 1) * jitter;
    const radius = Math.max(3, base * scale);
    const polygonEdges = shape === 'hexagon' ? 6 : uiState.polygonEdges;
    const shapeParam = isKanParticleShape(shape) ? kanShapeParameter(shape) : shape === 'sphere' ? uiState.superellipsePower : polygonEdges;
    const p = relaxedSpawnPosition(px, py, radius, shape);
    sim.add(p.x, p.y, radius, radius, shape === 'hexagon' ? 'polygon' : shape, shapeParam);
    return sim.n > before ? sim.n - 1 : -1;
  }

  const scaleA = 1 + (Math.random() * 2 - 1) * jitter;
  const scaleB = 1 + (Math.random() * 2 - 1) * jitter;
  const aa = Math.max(3, base * scaleA);
  const bb = Math.max(3, base * 0.75 * scaleB);
  const p = relaxedSpawnPosition(px, py, Math.max(aa, bb), shape);
  sim.add(p.x, p.y, aa, bb, shape, uiState.superellipsePower);
  return sim.n > before ? sim.n - 1 : -1;
}

function makeLineGeometry(x0: number, y0: number, x1: number, y1: number): GeometryGroup {
  const cx = 0.5 * (x0 + x1);
  const cy = 0.5 * (y0 + y1);
  return {
    kind: 'line',
    cx,
    cy,
    angle: 0,
    radius: 0,
    localPoints: [
      { x: x0 - cx, y: y0 - cy },
      { x: x1 - cx, y: y1 - cy },
    ],
  };
}

function makePolygonGeometry(points: Array<{ x: number; y: number }>): GeometryGroup {
  let cx = 0;
  let cy = 0;
  for (const point of points) {
    cx += point.x;
    cy += point.y;
  }
  cx /= points.length;
  cy /= points.length;
  return {
    kind: 'polygon',
    cx,
    cy,
    angle: 0,
    radius: 0,
    localPoints: points.map((point) => ({ x: point.x - cx, y: point.y - cy })),
  };
}

function getGeometry(group: number) {
  return geometryGroups.get(group) ?? null;
}

function getGeometryWorldPoints(geometry: GeometryGroup) {
  const c = Math.cos(geometry.angle);
  const s = Math.sin(geometry.angle);
  return geometry.localPoints.map((point) => ({
    x: geometry.cx + c * point.x - s * point.y,
    y: geometry.cy + s * point.x + c * point.y,
  }));
}

function moveWallGroup(group: number, dx: number, dy: number, dragged = false) {
  let fraction = 1;
  if (dragged) fraction = sim.dragWallGroup(group, dx, dy);
  else sim.moveWallGroup(group, dx, dy);

  const geometry = geometryGroups.get(group);
  if (geometry) {
    geometry.cx += dx * fraction;
    geometry.cy += dy * fraction;
  }
  return fraction;
}

function dragWall(group: number, dx: number, dy: number) {
  if (!wallDrag || wallDrag.group !== group) return;
  wallDrag.dx += dx;
  wallDrag.dy += dy;
  if (paused && !steppingSimulation) advanceWallDrag();
}

function advanceWallDrag() {
  if (!wallDrag) return;
  const { group, dx, dy, released } = wallDrag;
  if (Math.abs(dx) > 1e-6 || Math.abs(dy) > 1e-6) {
    const fraction = moveWallGroup(group, dx, dy, true);
    wallDrag.dx *= 1 - fraction;
    wallDrag.dy *= 1 - fraction;
    if (fraction > 0) markForceChainDiagnosticsDirty();
  }
  if (released) wallDrag = null;
}

function rotateWallGroup(group: number, angle: number, cx: number, cy: number) {
  sim.rotateWallGroup(group, angle, cx, cy);
  const geometry = geometryGroups.get(group);
  if (!geometry) return;
  const dx = geometry.cx - cx;
  const dy = geometry.cy - cy;
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  geometry.cx = cx + c * dx - s * dy;
  geometry.cy = cy + s * dx + c * dy;
  geometry.angle += angle;
}

function finishPointer(px: number, py: number) {
  const previousWallRevision = sim.wallRevision;
  if (currentTool === 'pen-line' && penStart && longEnough(penStart[0], penStart[1], px, py)) {
    const group = allocWallGroup();
    sim.addWallWithGroup(penStart[0], penStart[1], px, py, group);
    geometryGroups.set(group, makeLineGeometry(penStart[0], penStart[1], px, py));
    selectedWallGroupId = group;
    selectedWallGroupIds.clear();
    selectedWallGroupIds.add(group);
  }
  if (currentTool === 'pen-rect' && penStart) addRect(penStart[0], penStart[1], px, py);
  if (currentTool === 'pen-circle' && penStart) addCircle(penStart[0], penStart[1], px, py);
  if (currentTool === 'pen-tri' && penStart) addTri(penStart[0], penStart[1], px, py);
  if (sim.wallRevision !== previousWallRevision) markForceChainDiagnosticsDirty();

  dragging = false;
  idx = -1;
  wallGroupIdx = -1;
  penStart = null;
  pointer.active = false;
}

function addRect(x0: number, y0: number, x1: number, y1: number) {
  if (Math.abs(x1 - x0) < 4 || Math.abs(y1 - y0) < 4) return;
  const group = allocWallGroup();
  const minx = Math.min(x0, x1);
  const maxx = Math.max(x0, x1);
  const miny = Math.min(y0, y1);
  const maxy = Math.max(y0, y1);
  sim.addWallWithGroup(minx, miny, maxx, miny, group);
  sim.addWallWithGroup(maxx, miny, maxx, maxy, group);
  sim.addWallWithGroup(maxx, maxy, minx, maxy, group);
  sim.addWallWithGroup(minx, maxy, minx, miny, group);
  geometryGroups.set(group, makePolygonGeometry([
    { x: minx, y: miny },
    { x: maxx, y: miny },
    { x: maxx, y: maxy },
    { x: minx, y: maxy },
  ]));
  selectedWallGroupId = group;
  selectedWallGroupIds.clear();
  selectedWallGroupIds.add(group);
}

function addCircle(cx: number, cy: number, px: number, py: number) {
  const radius = Math.hypot(px - cx, py - cy);
  if (radius < 6) return;
  const group = allocWallGroup();
  const dpr = devicePixelRatio || 1;
  const targetChord = Math.max(4 * dpr, Math.min(10 * dpr, uiState.wallRadius * 2 + 3 * dpr));
  const segs = Math.min(256, Math.max(40, Math.ceil((2 * Math.PI * radius) / targetChord)));
  let prevx = cx + radius;
  let prevy = cy;
  for (let k = 1; k <= segs; k++) {
    const ang = (2 * Math.PI * k) / segs;
    const nx = cx + radius * Math.cos(ang);
    const ny = cy + radius * Math.sin(ang);
    sim.addWallWithGroup(prevx, prevy, nx, ny, group);
    prevx = nx;
    prevy = ny;
  }
  sim.setWallGroupVisualOnly(group);
  sim.addCircleWallWithGroup(cx, cy, radius, group);
  geometryGroups.set(group, { kind: 'circle', cx, cy, angle: 0, localPoints: [], radius });
  selectedWallGroupId = group;
  selectedWallGroupIds.clear();
  selectedWallGroupIds.add(group);
}

function triPreview(x0: number, y0: number, x1: number, y1: number) {
  const dx = x1 - x0;
  const dy = y1 - y0;
  const size = Math.hypot(dx, dy) || 1;
  const ang = Math.atan2(dy, dx);
  const v0 = { x: x0, y: y0 };
  const v1 = { x: x0 + size * Math.cos(ang + (2 * Math.PI) / 3), y: y0 + size * Math.sin(ang + (2 * Math.PI) / 3) };
  const v2 = { x: x0 + size * Math.cos(ang + (4 * Math.PI) / 3), y: y0 + size * Math.sin(ang + (4 * Math.PI) / 3) };
  return [v0, v1, v2];
}

function addTri(x0: number, y0: number, x1: number, y1: number) {
  if (!longEnough(x0, y0, x1, y1)) return;
  const group = allocWallGroup();
  const vertices = triPreview(x0, y0, x1, y1);
  sim.addWallWithGroup(vertices[0].x, vertices[0].y, vertices[1].x, vertices[1].y, group);
  sim.addWallWithGroup(vertices[1].x, vertices[1].y, vertices[2].x, vertices[2].y, group);
  sim.addWallWithGroup(vertices[2].x, vertices[2].y, vertices[0].x, vertices[0].y, group);
  geometryGroups.set(group, makePolygonGeometry(vertices));
  selectedWallGroupId = group;
  selectedWallGroupIds.clear();
  selectedWallGroupIds.add(group);
}

function resize() {
  const dpr = devicePixelRatio || 1;
  canvas.width = Math.floor(innerWidth * dpr);
  canvas.height = Math.floor(innerHeight * dpr);
  canvas.style.width = `${innerWidth}px`;
  canvas.style.height = `${innerHeight}px`;

  overlay.width = Math.floor(innerWidth * dpr);
  overlay.height = Math.floor(innerHeight * dpr);
  overlay.style.width = `${innerWidth}px`;
  overlay.style.height = `${innerHeight}px`;

  sim.resize(canvas.width, canvas.height);
  markForceChainDiagnosticsDirty();
  updateTopControlsHideOffset();
  applyFloatingPanelState(uiRoot, panelToggleBtn, panelHideEdge, panelHidden, 'controls');
  applyFloatingPanelState(topControls, topToggleBtn, topHideEdge, topControlsHidden, 'top');
}

function particlePickRadius(i: number) {
  if (sim.shape[i] === 0) return Math.sqrt(Math.max(1e-6, sim.a[i] * sim.b[i]));
  return Math.max(sim.a[i], sim.b[i]);
}

function pickParticle(px: number, py: number) {
  const dpr = devicePixelRatio || 1;
  const margin = 12 * dpr;
  let best = -1;
  let bestd = Number.POSITIVE_INFINITY;
  for (let i = 0; i < sim.n; i++) {
    const dx = sim.x[i] - px;
    const dy = sim.y[i] - py;
    const d = dx * dx + dy * dy;
    const reach = particlePickRadius(i) + margin;
    if (d <= reach * reach && d < bestd) {
      bestd = d;
      best = i;
    }
  }
  return best;
}

function allocWallGroup() {
  return nextWallGroupId++;
}

function pickWall(px: number, py: number) {
  const threshold = 10 * (devicePixelRatio || 1);
  const threshold2 = threshold * threshold;
  let best = -1;
  let bestd2 = threshold2;

  for (let i = 0; i < sim.nWalls; i++) {
    const x1 = sim.wx0[i];
    const y1 = sim.wy0[i];
    const x2 = sim.wx1[i];
    const y2 = sim.wy1[i];
    const vx = x2 - x1;
    const vy = y2 - y1;
    const wx = px - x1;
    const wy = py - y1;
    const denom = vx * vx + vy * vy;
    let t = 0;
    if (denom > 0) {
      t = (wx * vx + wy * vy) / denom;
      t = Math.max(0, Math.min(1, t));
    }
    const cx = x1 + t * vx;
    const cy = y1 + t * vy;
    const dx = px - cx;
    const dy = py - cy;
    const d2 = dx * dx + dy * dy;
    if (d2 < bestd2) {
      bestd2 = d2;
      best = i;
    }
  }

  return best;
}

function drawOverlay() {
  const dpr = devicePixelRatio || 1;
  octx.clearRect(0, 0, overlay.width, overlay.height);
  if (uiState.cfdSolverMode === 'resolved-lbm2d') resolvedCfd.draw(octx, uiState.cfdView, uiState.cfdOpacity);
  else cfd.draw(octx, cfdSettings());

  drawForceChains(dpr);

  for (let i = 0; i < sim.nWalls; i++) {
    const group = sim.wallGroup[i];
    const isSelected = group >= 0 && selectedWallGroupIds.has(group);
    const factory = group >= 0 ? particleFactories.get(group) : undefined;
    const sink = group >= 0 ? particleSinks.get(group) : undefined;
    let stroke = '#8fa7c1';
    if (factory?.mode === 'running' && sink?.mode === 'running') stroke = '#d7a7ff';
    else if (sink?.mode === 'running') stroke = '#ff7a7a';
    else if (factory?.mode === 'running') stroke = '#7cff8b';
    else if (isSelected) stroke = '#ffd166';

    octx.save();
    octx.lineWidth = Math.max(1, Math.floor((isSelected ? 3 : 2) * dpr));
    octx.strokeStyle = stroke;
    octx.beginPath();
    octx.moveTo(sim.wx0[i], sim.wy0[i]);
    octx.lineTo(sim.wx1[i], sim.wy1[i]);
    octx.stroke();
    octx.restore();
  }

  if (!pointer.active) return;

  if (currentTool === 'drag-particle' || currentTool === 'drag-wall' || currentTool === 'del-particle') {
    octx.save();
    octx.strokeStyle = currentTool === 'del-particle' ? '#ff7a7a' : '#ffd166';
    octx.lineWidth = Math.max(1, Math.floor(2 * dpr));
    octx.beginPath();
    octx.arc(pointer.x, pointer.y, 14 * dpr, 0, Math.PI * 2);
    octx.stroke();
    octx.restore();
    return;
  }

  if (!currentTool.startsWith('pen')) return;

  octx.save();
  octx.strokeStyle = '#7de5ff';
  octx.lineWidth = Math.max(1, Math.floor(2 * dpr));

  if (!penStart) {
    octx.beginPath();
    octx.moveTo(pointer.x - 8 * dpr, pointer.y);
    octx.lineTo(pointer.x + 8 * dpr, pointer.y);
    octx.moveTo(pointer.x, pointer.y - 8 * dpr);
    octx.lineTo(pointer.x, pointer.y + 8 * dpr);
    octx.stroke();
    octx.restore();
    return;
  }

  if (currentTool === 'pen-line') {
    octx.beginPath();
    octx.moveTo(penStart[0], penStart[1]);
    octx.lineTo(pointer.x, pointer.y);
    octx.stroke();
  } else if (currentTool === 'pen-rect') {
    const x = Math.min(penStart[0], pointer.x);
    const y = Math.min(penStart[1], pointer.y);
    const w = Math.abs(pointer.x - penStart[0]);
    const h = Math.abs(pointer.y - penStart[1]);
    octx.strokeRect(x, y, w, h);
  } else if (currentTool === 'pen-circle') {
    const radius = Math.hypot(pointer.x - penStart[0], pointer.y - penStart[1]);
    octx.beginPath();
    octx.arc(penStart[0], penStart[1], radius, 0, Math.PI * 2);
    octx.stroke();
  } else if (currentTool === 'pen-tri') {
    const vertices = triPreview(penStart[0], penStart[1], pointer.x, pointer.y);
    octx.beginPath();
    octx.moveTo(vertices[0].x, vertices[0].y);
    octx.lineTo(vertices[1].x, vertices[1].y);
    octx.lineTo(vertices[2].x, vertices[2].y);
    octx.closePath();
    octx.stroke();
  }

  octx.restore();
}

function drawForceChains(dpr: number) {
  if (!uiState.forceChainsEnabled) return;
  const displayEdges = forceChainDisplayContactEdges();
  if (displayEdges.length === 0) {
    drawForceChainStatus(dpr, 'Force chains: waiting for active contacts');
    return;
  }

  const visibleForces: number[] = [];
  for (const edge of displayEdges) {
    if (edge.kind === 'wall' && !uiState.forceChainWallContacts) continue;
    const force = forceChainVisibleForce(edge);
    if (!Number.isFinite(force) || force <= 0) continue;
    visibleForces.push(force);
  }
  if (visibleForces.length === 0) {
    drawForceChainStatus(dpr, `Force chains: no ${uiState.forceChainValue} force`);
    return;
  }

  const forceMin = Math.max(0, uiState.forceChainMinForce);
  const forceMax = Math.max(forceMin + 1e-9, uiState.forceChainMaxForce);
  const scale = Math.max(0.05, uiState.forceChainScale);
  const visualScale = forceChainVisualScale();
  const strokeScale = dpr * visualScale;
  const maxWidth = Math.max(0.5, uiState.forceChainMaxWidth) * strokeScale;
  const opacity = Math.max(0.05, Math.min(1, uiState.forceChainOpacity));

  octx.save();
  octx.lineCap = 'round';
  octx.lineJoin = 'round';
  for (const edge of displayEdges) {
    if (edge.kind === 'wall' && !uiState.forceChainWallContacts) continue;
    const force = forceChainVisibleForce(edge);
    if (!Number.isFinite(force) || force <= 0) continue;
    const normalizedForce = (force - forceMin) / (forceMax - forceMin);
    const t = Math.max(0, Math.min(1, normalizedForce * scale));
    const width = Math.max(0.55 * strokeScale, (0.35 + t * t) * maxWidth);
    const line = forceChainLine(edge, dpr, visualScale);
    octx.globalAlpha = opacity;
    octx.strokeStyle = forceChainColor(t, uiState.forceChainColorMap);
    octx.lineWidth = width;
    octx.beginPath();
    octx.moveTo(line.ax, line.ay);
    octx.lineTo(line.bx, line.by);
    octx.stroke();
  }
  octx.restore();

  drawForceChainLegend(dpr, forceMax);
}

function forceChainDisplayContactEdges() {
  const now = performance.now();
  if (forceChainDisplayWallRevision !== sim.wallRevision || forceChainDisplayStateRevision !== sim.stateRevision) {
    forceChainDisplayEdges.clear();
    forceChainDisplayWallRevision = sim.wallRevision;
    forceChainDisplayStateRevision = sim.stateRevision;
  }
  for (const edge of forceChainSourceEdges()) {
    const existing = forceChainDisplayEdges.get(edge.id);
    if (!existing) {
      forceChainDisplayEdges.set(edge.id, { edge: { ...edge }, lastSeen: now });
      continue;
    }
    const alpha = 0.45;
    const positionAlpha = forceChainPositionBlend(existing.edge, edge);
    existing.edge = {
      ...edge,
      ax: blendValue(existing.edge.ax, edge.ax, positionAlpha),
      ay: blendValue(existing.edge.ay, edge.ay, positionAlpha),
      bx: blendValue(existing.edge.bx, edge.bx, positionAlpha),
      by: blendValue(existing.edge.by, edge.by, positionAlpha),
      cx: blendValue(existing.edge.cx, edge.cx, positionAlpha),
      cy: blendValue(existing.edge.cy, edge.cy, positionAlpha),
      force: existing.edge.force * (1 - alpha) + edge.force * alpha,
      normalForce: existing.edge.normalForce * (1 - alpha) + edge.normalForce * alpha,
      tangentialForce: existing.edge.tangentialForce * (1 - alpha) + edge.tangentialForce * alpha,
    };
    existing.lastSeen = now;
  }
  const holdMs = 180;
  for (const [id, entry] of forceChainDisplayEdges) {
    if (now - entry.lastSeen > holdMs) forceChainDisplayEdges.delete(id);
  }
  return Array.from(forceChainDisplayEdges.values(), (entry) => entry.edge);
}

function forceChainSourceEdges() {
  return forceChainDiagnosticValid ? forceChainDiagnosticEdges : sim.contactNetwork;
}

function markForceChainDiagnosticsDirty() {
  forceChainDiagnosticsDirty = true;
}

function updateForceChainDiagnostics() {
  if (!uiState.forceChainsEnabled && !uiState.forceChainHideParticles) {
    forceChainDiagnosticEdges = [];
    forceChainDiagnosticsDirty = true;
    forceChainDiagnosticValid = false;
    return;
  }
  if (!forceChainDiagnosticsDirty) return;
  if (!contactNetworkProbe.copyContactDiagnosticStateFrom(sim)) {
    forceChainDiagnosticEdges = sim.contactNetwork;
    forceChainDiagnosticValid = false;
    forceChainDiagnosticsDirty = false;
    return;
  }
  contactNetworkProbe.p.substeps = 1;
  contactNetworkProbe.step();
  forceChainDiagnosticEdges = contactNetworkProbe.contactNetwork.map((edge) => ({ ...edge }));
  forceChainDiagnosticValid = true;
  forceChainDiagnosticsDirty = false;
}

function forceChainPositionBlend(previous: ContactNetworkEdge, next: ContactNetworkEdge) {
  if (next.kind !== 'wall' || previous.kind !== 'wall') return 0.45;
  const normalDot = previous.nx * next.nx + previous.ny * next.ny;
  if (normalDot < 0.92) return 0.45;
  const shift = Math.hypot(next.cx - previous.cx, next.cy - previous.cy);
  if (!Number.isFinite(shift)) return 0.45;
  if (shift > 24) return 0.45;
  if (shift > 8) return 0.24;
  return 0.08;
}

function blendValue(previous: number, next: number, alpha: number) {
  if (!Number.isFinite(previous)) return next;
  if (!Number.isFinite(next)) return previous;
  return previous * (1 - alpha) + next * alpha;
}

function drawForceChainStatus(dpr: number, text: string) {
  const x = 18 * dpr;
  const y = overlay.height - 42 * dpr;
  if (y < 20 * dpr) return;
  octx.save();
  octx.fillStyle = 'rgba(4, 10, 18, 0.68)';
  octx.fillRect(x - 8 * dpr, y - 18 * dpr, 238 * dpr, 32 * dpr);
  octx.fillStyle = 'rgba(235, 244, 255, 0.9)';
  octx.font = `${Math.round(11 * dpr)}px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace`;
  octx.fillText(text, x, y + 2 * dpr);
  octx.restore();
}

function forceChainValue(edge: { force: number; normalForce?: number; tangentialForce?: number }) {
  if (uiState.forceChainValue === 'normal') return edge.normalForce ?? edge.force;
  if (uiState.forceChainValue === 'tangential') return edge.tangentialForce ?? 0;
  return edge.force;
}

function forceChainVisibleForce(edge: { force: number; normalForce?: number; tangentialForce?: number }) {
  const selected = forceChainValue(edge);
  if (Number.isFinite(selected) && selected > 0) return selected;
  return Number.isFinite(edge.force) && edge.force > 0 ? edge.force : 0;
}

function forceChainVisualScale() {
  const coarsePointer = typeof matchMedia === 'function' && matchMedia('(pointer: coarse)').matches;
  const compactViewport = Math.min(innerWidth, innerHeight) <= 640;
  return coarsePointer && compactViewport ? 0.62 : 1;
}

function forceChainLine(edge: { ax: number; ay: number; bx: number; by: number; cx: number; cy: number; nx: number; ny: number }, dpr: number, visualScale = 1) {
  let dx = edge.bx - edge.ax;
  let dy = edge.by - edge.ay;
  let length = Math.hypot(dx, dy);
  const minLength = 20 * dpr * visualScale;
  const maxLength = visualScale < 1 ? 84 * dpr * visualScale : Number.POSITIVE_INFINITY;
  let targetLength = Math.max(minLength, Math.min(length, maxLength));
  if (!Number.isFinite(targetLength) || targetLength <= 1e-6) targetLength = minLength;
  if (length < minLength || !Number.isFinite(length) || length <= 1e-6) {
    dx = edge.nx;
    dy = edge.ny;
    length = Math.max(1e-6, Math.hypot(dx, dy));
  }
  if (targetLength !== length) {
    const half = 0.5 * targetLength;
    return {
      ax: edge.cx - (dx / length) * half,
      ay: edge.cy - (dy / length) * half,
      bx: edge.cx + (dx / length) * half,
      by: edge.cy + (dy / length) * half,
    };
  }
  return { ax: edge.ax, ay: edge.ay, bx: edge.bx, by: edge.by };
}

function forceChainColor(t: number, colorMap: string) {
  if (colorMap === 'fixed') return uiState.forceChainCustomColor;
  const maps: Record<string, Array<[number, number, number, number]>> = {
    viridis: [
      [0, 68, 1, 84],
      [0.25, 59, 82, 139],
      [0.5, 33, 145, 140],
      [0.75, 94, 201, 98],
      [1, 253, 231, 37],
    ],
    plasma: [
      [0, 13, 8, 135],
      [0.25, 126, 3, 168],
      [0.5, 203, 71, 119],
      [0.75, 248, 149, 64],
      [1, 240, 249, 33],
    ],
    turbo: [
      [0, 48, 18, 59],
      [0.2, 40, 188, 235],
      [0.45, 72, 248, 95],
      [0.7, 245, 196, 58],
      [1, 122, 4, 3],
    ],
  };
  const stops = maps[colorMap] ?? maps.viridis;
  const clamped = Math.max(0, Math.min(1, t));
  for (let i = 1; i < stops.length; i++) {
    const prev = stops[i - 1];
    const next = stops[i];
    if (clamped > next[0]) continue;
    const local = (clamped - prev[0]) / Math.max(1e-6, next[0] - prev[0]);
    const r = Math.round(prev[1] + (next[1] - prev[1]) * local);
    const g = Math.round(prev[2] + (next[2] - prev[2]) * local);
    const b = Math.round(prev[3] + (next[3] - prev[3]) * local);
    return `rgb(${r}, ${g}, ${b})`;
  }
  const last = stops[stops.length - 1];
  return `rgb(${last[1]}, ${last[2]}, ${last[3]})`;
}

function drawForceChainLegend(dpr: number, maxForce: number) {
  const w = 150 * dpr;
  const h = 9 * dpr;
  const x = 18 * dpr;
  const y = overlay.height - 42 * dpr;
  if (y < 20 * dpr) return;

  octx.save();
  octx.globalAlpha = Math.max(0.15, Math.min(1, uiState.forceChainOpacity));
  octx.fillStyle = 'rgba(4, 10, 18, 0.62)';
  octx.fillRect(x - 8 * dpr, y - 16 * dpr, w + 16 * dpr, 36 * dpr);

  const gradient = octx.createLinearGradient(x, y, x + w, y);
  for (const stop of [0, 0.25, 0.5, 0.75, 1]) gradient.addColorStop(stop, forceChainColor(stop, uiState.forceChainColorMap));
  octx.fillStyle = gradient;
  octx.fillRect(x, y, w, h);
  octx.strokeStyle = 'rgba(235, 244, 255, 0.55)';
  octx.lineWidth = Math.max(1, dpr);
  octx.strokeRect(x, y, w, h);

  octx.globalAlpha = 1;
  octx.fillStyle = 'rgba(235, 244, 255, 0.9)';
  octx.font = `${Math.round(10 * dpr)}px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace`;
  octx.fillText(`${uiState.forceChainValue} force`, x, y - 5 * dpr);
  octx.textAlign = 'right';
  octx.fillText(formatForceLabel(maxForce), x + w, y + 22 * dpr);
  octx.restore();
}

function formatForceLabel(value: number) {
  if (value >= 1e6) return `${(value / 1e6).toFixed(2)} MN`;
  if (value >= 1e3) return `${(value / 1e3).toFixed(1)} kN`;
  if (value >= 1) return `${value.toFixed(1)} N`;
  return `${value.toExponential(1)} N`;
}

async function draw(now: number) {
  pruneWallMotionState();
  const rawFrameDt = Math.max(0.001, (now - lastFrameTime) / 1000);
  const frameDt = Math.min(0.25, rawFrameDt);
  lastFrameTime = now;
  fps = fps * 0.9 + (1 / rawFrameDt) * 0.1;

  updateForceChainDiagnostics();
  const renderStyle = uiState.forceChainHideParticles ? { ...uiState, hiddenParticles: forceChainHiddenParticleMask() } : uiState;
  renderer.draw(innerWidth, innerHeight, sim.x, sim.y, sim.a, sim.b, sim.th, sim.shape, sim.superellipsePower, sim.n, renderStyle);
  drawOverlay();
  const fluidLabel = cfdStatusLabel();
  ui.setStats({
    particles: sim.n,
    walls: sim.nWalls,
    contacts: sim.contactCount,
    workers: workerCountLabel(),
    compute: computeLabel(),
    fluid: fluidLabel,
    fps,
    simTime,
    tool: toolLabel(currentTool),
    selectedWall: selectedWallGroupIds.size > 1 ? `${selectedWallGroupIds.size} groups` : selectedWallGroupId >= 0 ? `Group ${selectedWallGroupId}` : 'None',
    wallMotion: selectedWallMotionLabel(),
  });
  ui.setWallMotionStatus({
    selectedGroup: selectedWallGroupId,
    selectionMode,
    linearMode: selectedWallLinearMode(),
    rotationMode: selectedWallRotationMode(),
    factoryMode: selectedWallFactoryMode(),
    sinkMode: selectedWallSinkMode(),
    canFactory: selectedWallCanFactory(),
    canSink: selectedWallCanSink(),
    selectedCount: selectedWallGroupIds.size,
  });
  ui.setRemoteComputeStatus(remoteSimRunner.status);
  updatePostProcessing(false);

  if (!paused) {
    accumulator = Math.min(accumulator + frameDt, params.dt * 12);
    let steps = 0;
    while (accumulator >= params.dt && steps < 12) {
      await stepSimulation(false);
      accumulator -= params.dt;
      steps++;
    }
  }

  requestAnimationFrame((nextNow) => {
    void draw(nextNow);
  });
}

function forceChainHiddenParticleMask() {
  forceChainParticleMask.fill(0, 0, sim.n);
  const edges = forceChainSourceEdges();
  if (!uiState.forceChainsEnabled || edges.length === 0) return forceChainParticleMask;
  for (const edge of edges) {
    if (edge.kind === 'wall' && !uiState.forceChainWallContacts) continue;
    const force = forceChainVisibleForce(edge);
    if (!Number.isFinite(force) || force <= 0) continue;
    if (edge.ia >= 0 && edge.ia < sim.n) forceChainParticleMask[edge.ia] = 1;
    if (edge.ib >= 0 && edge.ib < sim.n) forceChainParticleMask[edge.ib] = 1;
  }
  return forceChainParticleMask;
}

async function stepSimulation(resetAccumulator = true) {
  if (steppingSimulation) return;
  steppingSimulation = true;
  try {
    advancePresetScenario();
    advanceWallMotions();
    advanceWallDrag();
    alignActiveShearScenario();
    advanceFactories();
    await remoteSimRunner.step(localSimRunner);
    applySettlingFluidCoupling(params.dt);
    advanceCfdCoupling(params.dt);
    applyParticleSinks();
    simTime += params.dt;
    markForceChainDiagnosticsDirty();
    if (resetAccumulator) accumulator = 0;
  } finally {
    steppingSimulation = false;
    if (paused || wallDrag?.released) advanceWallDrag();
  }
}

function advanceCfdCoupling(dt: number) {
  cfdStepCounter++;
  const cfdRatio = Math.max(1, Math.min(50, Math.round(uiState.cfdTimeStepRatio)));
  if (uiState.cfdEnabled && cfdStepCounter >= cfdRatio) {
    if (uiState.cfdSolverMode === 'resolved-lbm2d') {
      const boundaryVelocity = resolvedBoundaryVelocity();
      resolvedCfd.step(sim, {
        enabled: true,
        cellSize: uiState.cfdGridSize,
        density: uiState.cfdDensity,
        viscosity: uiState.cfdViscosity,
        relaxationTime: 0.55 + Math.max(0, uiState.cfdViscosity) * 0.002,
        couplingStrength: uiState.cfdCouplingStrength,
        boundaryVelocityX: boundaryVelocity.x,
        boundaryVelocityY: boundaryVelocity.y,
      }, dt * cfdStepCounter);
    } else {
      cfd.step(sim, cfdSettings(), dt * cfdStepCounter);
    }
    cfdStepCounter = 0;
  }
}

function cfdStatusLabel() {
  if (!uiState.cfdEnabled) return 'Off';
  if (uiState.cfdSolverMode === 'resolved-lbm2d') {
    const stats = resolvedCfd.diagnostics();
    return `Resolved | ${stats.meanFluidSpeed.toFixed(3)} | ${(stats.immersedSolidFraction * 100).toFixed(0)}%`;
  }
  const stats = cfd.stats();
  return `${Math.round(stats.liquidFraction * 100)}% | ${stats.meanSpeed.toFixed(0)} | void ${Math.round(stats.meanVoidage * 100)}%`;
}

function resolvedBoundaryVelocity() {
  const boundaries = [boundaryFromUI('cfdLeft'), boundaryFromUI('cfdRight'), boundaryFromUI('cfdTop'), boundaryFromUI('cfdBottom')];
  let vx = 0;
  let vy = 0;
  let count = 0;
  for (const boundary of boundaries) {
    if (boundary.type !== 'velocity-inlet' && boundary.type !== 'velocity-outlet') continue;
    const len = Math.hypot(boundary.dirX, boundary.dirY) || 1;
    vx += (boundary.dirX / len) * boundary.value;
    vy += (boundary.dirY / len) * boundary.value;
    count++;
  }
  if (count <= 0) return { x: 0, y: 0 };
  const scale = params.dt / Math.max(1, uiState.cfdGridSize);
  return { x: (vx / count) * scale, y: (vy / count) * scale };
}

function cfdSettings() {
  const fluidGravityScale = presetScenario?.kind === 'settling' ? 0 : 1;
  return {
    enabled: uiState.cfdEnabled,
    vofEnabled: uiState.cfdVofEnabled,
    view: uiState.cfdView,
    opacity: uiState.cfdOpacity,
    gridSize: uiState.cfdGridSize,
    density: uiState.cfdDensity,
    buoyancy: uiState.cfdBuoyancy,
    viscosity: uiState.cfdViscosity,
    drag: uiState.cfdDrag,
    waterLevel: uiState.cfdWaterLevel,
    surfaceTension: uiState.cfdSurfaceTension,
    interfaceSharpness: uiState.cfdInterfaceSharpness,
    solverMode: uiState.cfdSolverMode,
    dragLaw: uiState.cfdDragLaw,
    pressureIterations: uiState.cfdPressureIterations,
    couplingStrength: uiState.cfdCouplingStrength,
    gravityX: params.gx * fluidGravityScale,
    gravityY: params.gy * fluidGravityScale,
    domainBoundaries: {
      left: boundaryFromUI('cfdLeft'),
      right: boundaryFromUI('cfdRight'),
      top: boundaryFromUI('cfdTop'),
      bottom: boundaryFromUI('cfdBottom'),
    },
    geometryBoundaries: geometryHydraulicBoundaries(),
  };
}

function updatePostProcessing(force = false) {
  if (!force && postHistory.length > 0 && simTime - postHistory[postHistory.length - 1].time < Math.max(params.dt, 0.08)) {
    return;
  }
  const variables = collectPostVariables();
  postHistory.push({ time: simTime, variables });
  const oldest = simTime - Math.max(1, uiState.postWindow);
  while (postHistory.length > 0 && postHistory[0].time < oldest) postHistory.shift();
  const series = postHistory.map((sample) => {
    const values = sample.variables[uiState.postVariable].filter(Number.isFinite);
    if (values.length === 0) return { time: sample.time, mean: 0, min: 0, max: 0 };
    return {
      time: sample.time,
      mean: mean(values),
      min: Math.min(...values),
      max: Math.max(...values),
    };
  });
  const stressStrain = postHistory
    .map((sample) => ({
      strain: mean(sample.variables['shear-strain'].filter(Number.isFinite)),
      stress: mean(sample.variables['shear-stress'].filter(Number.isFinite)),
      normalStress: mean(sample.variables['normal-stress'].filter(Number.isFinite)),
    }))
    .filter((point) => Number.isFinite(point.strain) && Number.isFinite(point.stress));
  ui.setPostProcessingData({
    time: simTime,
    variable: uiState.postVariable,
    plot: uiState.postPlot,
    values: variables[uiState.postVariable],
    series,
    stressStrain,
    ...postVariableLabel(uiState.postVariable),
  });
}

function clearPostHistory() {
  postHistory.length = 0;
  updatePostProcessing(true);
}

function resetCfdState() {
  uiState.cfdEnabled = false;
  uiState.cfdVofEnabled = true;
  uiState.cfdView = 'vof';
  uiState.cfdWaterLevel = 0.45;
  cfdStepCounter = 0;
  cfd.resize(sim.width, sim.height, uiState.cfdGridSize, uiState.cfdWaterLevel);
  cfd.u.fill(0);
  cfd.v.fill(0);
  cfd.pressure.fill(0);
  cfd.solid.fill(0);
  cfd.resetVOF(uiState.cfdWaterLevel);
  resolvedCfd.reset(sim.width, sim.height, uiState.cfdGridSize);
  hydraulicBoundaries.clear();
  ui.sync();
  updatePostProcessing(true);
}

function collectPostVariables(): Record<PostVariable, number[]> {
  const speed: number[] = [];
  const force: number[] = [];
  const energy: number[] = [];
  const contactForce: number[] = [];
  const fluidInteraction: number[] = [];
  const contactCount: number[] = [];
  const settlingSpeed: number[] = [];
  let shearForce = 0;
  for (let i = 0; i < sim.n; i++) {
    const vx = sim.vx[i];
    const vy = sim.vy[i];
    const v = Math.hypot(vx, vy);
    const f = Math.hypot(sim.fx[i], sim.fy[i]);
    const cf = Math.hypot(sim.contactFx[i], sim.contactFy[i]);
    shearForce += Math.abs(sim.contactFx[i]);
    speed.push(v);
    force.push(f);
    energy.push(0.5 * sim.m[i] * v * v + 0.5 * sim.I[i] * sim.w[i] * sim.w[i]);
    contactForce.push(cf);
    contactCount.push(sim.contactCount / Math.max(1, sim.n));
    const sample = cfd.cols > 0 ? cfd.sampleAt(sim.x[i], sim.y[i]) : { alpha: 0, u: 0, v: 0 };
    fluidInteraction.push(sample.alpha * Math.hypot(sample.u - vx, sample.v - vy));
    if (presetScenario?.kind === 'settling' && i === presetScenario.particleIndex) {
      settlingSpeed.push(projectVelocityAlongGravity(i));
    }
  }
  const shearStress = presetScenario?.kind === 'shear' ? [presetScenario.shearStress] : [shearForce / Math.max(1, sim.width)];
  const shearNormalLoad = presetScenario?.kind === 'shear' ? [presetScenario.normalLoad] : [];
  const shearNormalStress = presetScenario?.kind === 'shear' ? [presetScenario.normalStress] : [];
  const shearStrain = presetScenario?.kind === 'shear' ? [presetScenario.shearStrain] : [];
  const shearDisplacement = presetScenario?.kind === 'shear' ? [presetScenario.shearDisplacement] : [];
  const settlingDrag = presetScenario?.kind === 'settling' ? [presetScenario.currentDrag] : [];
  const settlingReferenceSpeed = presetScenario?.kind === 'settling' ? [presetScenario.terminalSpeed] : [];
  const settlingSpeedError =
    presetScenario?.kind === 'settling' ? [mean(settlingSpeed) - presetScenario.terminalSpeed] : [];
  const settlingReferenceDrag = presetScenario?.kind === 'settling' ? [presetScenario.referenceDrag] : [];
  const settlingReynolds = presetScenario?.kind === 'settling' ? [presetScenario.currentReynolds] : [];
  const settlingCd = presetScenario?.kind === 'settling' ? [presetScenario.currentCd] : [];
  return {
    'particle-speed': speed,
    'particle-force': force,
    'kinetic-energy': energy,
    'contact-force': contactForce,
    'fluid-interaction': fluidInteraction,
    'contact-count': contactCount,
    'particle-count': [sim.n],
    'total-contacts': [sim.contactCount],
    'shear-strain': shearStrain,
    'shear-displacement': shearDisplacement,
    'shear-stress': shearStress,
    'normal-load': shearNormalLoad,
    'normal-stress': shearNormalStress,
    'settling-speed': settlingSpeed,
    'settling-speed-error': settlingSpeedError,
    'drag-force': settlingDrag,
    'reference-terminal-speed': settlingReferenceSpeed,
    'reference-drag-force': settlingReferenceDrag,
    'settling-reynolds': settlingReynolds,
    'settling-cd': settlingCd,
  };
}

function postVariableLabel(variable: PostVariable) {
  const labels: Record<PostVariable, { label: string; unit: string }> = {
    'particle-speed': { label: 'Particle velocity magnitude', unit: 'px/s' },
    'particle-force': { label: 'Particle resultant force', unit: 'model N' },
    'kinetic-energy': { label: 'Particle kinetic energy', unit: 'model J' },
    'contact-force': { label: 'Contact force magnitude', unit: 'model N' },
    'fluid-interaction': { label: 'Particle-fluid slip interaction', unit: 'px/s' },
    'contact-count': { label: 'Mean contact count', unit: 'contacts/particle' },
    'particle-count': { label: 'Particle number', unit: 'particles' },
    'total-contacts': { label: 'Total contacts', unit: 'contacts' },
    'shear-strain': { label: 'Engineering shear strain', unit: '1' },
    'shear-displacement': { label: 'Top-wall shear displacement', unit: 'px' },
    'shear-stress': { label: 'Top-wall shear stress', unit: 'model Pa' },
    'normal-load': { label: 'Top-wall normal load', unit: 'model N' },
    'normal-stress': { label: 'Top-wall normal stress', unit: 'model Pa' },
    'settling-speed': { label: 'Settling velocity', unit: 'px/s' },
    'settling-speed-error': { label: 'Settling velocity error', unit: 'px/s' },
    'drag-force': { label: 'CFD drag force magnitude', unit: 'model N' },
    'reference-terminal-speed': { label: 'Schiller-Naumann terminal velocity', unit: 'px/s' },
    'reference-drag-force': { label: 'Reference drag at terminal balance', unit: 'model N' },
    'settling-reynolds': { label: 'Particle Reynolds number', unit: '1' },
    'settling-cd': { label: 'Drag coefficient', unit: '1' },
  };
  return labels[variable];
}

function mean(values: number[]) {
  if (values.length === 0) return 0;
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

function runPythonControlScript(script: string) {
  const lines = script.split(/\r?\n/);
  for (const rawLine of lines) {
    const line = rawLine.replace(/#.*/, '').trim();
    if (!line) continue;
    let match = line.match(/^spawn\((\d+)\)$/);
    if (match) {
      seedScenarioParticles(clamp(parseInt(match[1], 10), 1, 1000));
      continue;
    }
    match = line.match(/^setup_shear_test\((.*)\)$/);
    if (match) {
      setupShearTestCase(shearOptionsFromArgs(parseKeywordArgs(match[1])));
      continue;
    }
    match = line.match(/^setup_hopper\((.*)\)$/);
    if (match) {
      setupHopperCase(hopperOptionsFromArgs(parseKeywordArgs(match[1])));
      continue;
    }
    match = line.match(/^setup_settling_water\((.*)\)$/);
    if (match) {
      setupSettlingWaterCase(settlingOptionsFromArgs(parseKeywordArgs(match[1])));
      continue;
    }
    match = line.match(/^set_dt\(([-+0-9.eE]+)\)$/);
    if (match) {
      uiState.dt = clamp(Number(match[1]), DEM_DT_MIN, DEM_DT_MAX);
      applyUIToParams();
      continue;
    }
    match = line.match(/^set_shape\(['"]?(sphere|ellipse|superellipse|polygon|hexagon|kan-g1|kan-g3|kan-g5)['"]?\)$/);
    if (match) {
      uiState.particleShape = match[1] === 'hexagon' ? 'polygon' : (match[1] as UIState['particleShape']);
      if (match[1] === 'hexagon') uiState.polygonEdges = 6;
      uiState.spawnParticleShape = uiState.particleShape;
      applyUIToParams();
      continue;
    }
    match = line.match(/^plot\(['"]?([a-z-]+)['"]?\)$/);
    if (match && isPostVariable(match[1])) {
      uiState.postVariable = match[1];
      updatePostProcessing(true);
      continue;
    }
    match = line.match(/^set_post\(['"]?([a-z-]+)['"]?\)$/);
    if (match && isPostVariable(match[1])) {
      uiState.postVariable = match[1];
      continue;
    }
    match = line.match(/^set_plot\(['"]?([a-z-]+)['"]?\)$/);
    if (match && (match[1] === 'timeseries' || match[1] === 'distribution' || match[1] === 'stress-strain')) {
      uiState.postPlot = match[1];
      updatePostProcessing(true);
      continue;
    }
    match = line.match(/^set_contact\(['"]?(linear|hertz-mindlin|hertz-mindlin-jkr)['"]?\)$/);
    if (match) {
      uiState.contactModel = match[1] as UIState['contactModel'];
      applyUIToParams();
      continue;
    }
    match = line.match(/^set_contact_algorithm\(['"]?(auto|support-manifold|symbolic-gradient)['"]?\)$/);
    if (match) {
      uiState.contactAlgorithm = match[1] as UIState['contactAlgorithm'];
      applyUIToParams();
      continue;
    }
    match = line.match(/^set_contact_params\((.*)\)$/);
    if (match) {
      applyContactParamArgs(parseKeywordArgs(match[1]));
      continue;
    }
    match = line.match(/^set_gravity\(([-+0-9.eE]+)\)$/);
    if (match) {
      uiState.g = clamp(Number(match[1]), 0, DEM_GRAVITY_MAX);
      applyUIToParams();
      continue;
    }
    if (line === 'pause()') {
      paused = true;
      syncPlaybackButtons();
      continue;
    }
    if (line === 'run()') {
      paused = false;
      syncPlaybackButtons();
    }
  }
  ui.sync();
  updatePostProcessing(true);
}

function parseKeywordArgs(text: string) {
  const args = new Map<string, string>();
  for (const rawPart of text.split(',')) {
    const part = rawPart.trim();
    if (!part) continue;
    const match = part.match(/^([a-zA-Z_][\w]*)\s*=\s*(['"]?)(.*?)\2$/);
    if (match) args.set(match[1], match[3]);
  }
  return args;
}

function numberArg(args: Map<string, string>, key: string, fallback: number, min = Number.NEGATIVE_INFINITY, max = Number.POSITIVE_INFINITY) {
  const raw = args.get(key);
  if (raw === undefined) return fallback;
  const value = Number(raw);
  return Number.isFinite(value) ? clamp(value, min, max) : fallback;
}

function stringArg(args: Map<string, string>, key: string, fallback: string) {
  const raw = args.get(key);
  return raw === undefined || raw.length === 0 ? fallback : raw;
}

function dragLawArg(args: Map<string, string>, key: string, fallback: CFDDragLaw): CFDDragLaw {
  const value = stringArg(args, key, fallback);
  return value === 'linear' || value === 'schiller-naumann' || value === 'wen-yu' || value === 'di-felice' ? value : fallback;
}

function shearOptionsFromArgs(args: Map<string, string>): Partial<ShearPresetOptions> {
  return {
    particles: Math.round(numberArg(args, 'particles', NaN, 1, 10000)),
    radius: numberArg(args, 'radius', NaN, 3, 32),
    initialRadius: numberArg(args, 'initial_radius', NaN, 2, 32),
    gravity: numberArg(args, 'gravity', NaN, 0, DEM_GRAVITY_MAX),
    dt: numberArg(args, 'dt', NaN, DEM_DT_MIN, DEM_DT_MAX),
    growTime: numberArg(args, 'grow_time', NaN, 0, 20),
    compactSpeed: numberArg(args, 'compact_speed', NaN, 0, 200),
    compactTime: numberArg(args, 'compact_time', NaN, 0, 20),
    settleTime: numberArg(args, 'settle_time', NaN, 0, 20),
    shearSpeed: numberArg(args, 'shear_speed', NaN, 0, 300),
    targetNormalLoad: numberArg(args, 'target_normal_load', NaN, 0, 5e10),
    targetNormalStress: numberArg(args, 'target_normal_stress', NaN, 0, 5e7),
    maxTopVelocity: numberArg(args, 'max_top_velocity', NaN, 0, 400),
    normalLoadGain: numberArg(args, 'normal_load_gain', NaN, 0, 1e-3),
    chamberLeft: numberArg(args, 'chamber_left', NaN, 0.02, 0.45),
    chamberRight: numberArg(args, 'chamber_right', NaN, 0.55, 0.98),
    chamberTop: numberArg(args, 'chamber_top', NaN, 0.02, 0.45),
    chamberBottom: numberArg(args, 'chamber_bottom', NaN, 0.55, 0.95),
    marginScale: numberArg(args, 'margin_scale', NaN, 1, 3),
  };
}

function settlingOptionsFromArgs(args: Map<string, string>): Partial<SettlingPresetOptions> {
  return {
    radius: numberArg(args, 'radius', NaN, 4, 80),
    particleDensity: numberArg(args, 'particle_density', NaN, 0.1, 20),
    fluidDensity: numberArg(args, 'fluid_density', NaN, 0.01, 20),
    viscosity: numberArg(args, 'viscosity', NaN, 0.1, 500),
    gravity: numberArg(args, 'gravity', NaN, 0, DEM_GRAVITY_MAX),
    dt: numberArg(args, 'dt', NaN, DEM_DT_MIN, DEM_DT_MAX),
    startY: numberArg(args, 'start_y', NaN, 0.05, 0.85),
    dragLaw: dragLawArg(args, 'drag_law', 'schiller-naumann'),
    couplingStrength: numberArg(args, 'coupling_strength', NaN, 0, 4),
  };
}

function hopperOptionsFromArgs(args: Map<string, string>): Partial<HopperPresetOptions> {
  return {
    particles: Math.round(numberArg(args, 'particles', NaN, 1, 10000)),
    radius: numberArg(args, 'radius', NaN, 3, 32),
    gravity: numberArg(args, 'gravity', NaN, 0, DEM_GRAVITY_MAX),
    dt: numberArg(args, 'dt', NaN, DEM_DT_MIN, DEM_DT_MAX),
    settleTime: numberArg(args, 'settle_time', NaN, 0, 30),
    outletWidth: numberArg(args, 'outlet_width', NaN, 0.02, 0.3),
    wallMargin: numberArg(args, 'wall_margin', NaN, 0.05, 0.4),
    topY: numberArg(args, 'top_y', NaN, 0.02, 0.4),
    outletY: numberArg(args, 'outlet_y', NaN, 0.5, 0.95),
    slopeHeight: numberArg(args, 'slope_height', NaN, 0.08, 0.45),
    marginScale: numberArg(args, 'margin_scale', NaN, 1, 4),
  };
}

function applyContactParamArgs(args: Map<string, string>) {
  uiState.kn = numberArg(args, 'kn', uiState.kn, 1e4, 2e7);
  uiState.kt = numberArg(args, 'kt', uiState.kt, 1e4, 2e7);
  uiState.jkrSurfaceEnergy = numberArg(args, 'jkr_surface_energy', uiState.jkrSurfaceEnergy, 0, 5000);
  uiState.knw = numberArg(args, 'knw', uiState.knw, 1e4, 2e7);
  uiState.ktw = numberArg(args, 'ktw', uiState.ktw, 1e4, 2e7);
  uiState.mu = numberArg(args, 'mu', uiState.mu, 0, 3);
  uiState.muw = numberArg(args, 'muw', uiState.muw, 0, 3);
  uiState.damp = numberArg(args, 'damping', uiState.damp, 0, 4);
  uiState.rollingDrag = numberArg(args, 'rolling_drag', uiState.rollingDrag, 0, 2);
  applyUIToParams();
}

function finiteOr(value: number | undefined, fallback: number) {
  return Number.isFinite(value) ? value! : fallback;
}

function setupShearTestCase(options: Partial<ShearPresetOptions> = {}) {
  sim.clearAll();
  postHistory.length = 0;
  wallMotions.clear();
  wallRotations.clear();
  geometryGroups.clear();
  selectedWallGroupIds.clear();
  particleFactories.clear();
  particleSinks.clear();
  hydraulicBoundaries.clear();
  presetScenario = null;
  const w = sim.width;
  const h = sim.height;
  const left = w * finiteOr(options.chamberLeft, 0.18);
  const right = w * finiteOr(options.chamberRight, 0.82);
  const top = h * finiteOr(options.chamberTop, 0.10);
  const bottom = h * finiteOr(options.chamberBottom, 0.84);
  const targetRadius = finiteOr(options.radius, 18);
  const initialRadius = Math.min(targetRadius, finiteOr(options.initialRadius, targetRadius * 0.7));
  const growTime = finiteOr(options.growTime, 2.0);
  const gravity = finiteOr(options.gravity, 900);
  const compactSpeed = finiteOr(options.compactSpeed, 20) * (devicePixelRatio || 1);
  const shearSpeed = finiteOr(options.shearSpeed, 38) * (devicePixelRatio || 1);
  const compactTime = finiteOr(options.compactTime, 3.0);
  const settleTime = finiteOr(options.settleTime, 1.6);
  const particleCount = Math.round(finiteOr(options.particles, 720));
  const specimenWidth = Math.max(1, right - left);
  const targetNormalStress = finiteOr(options.targetNormalStress, 3.5e4);
  const targetNormalLoad = finiteOr(options.targetNormalLoad, targetNormalStress * specimenWidth);
  const maxNormalVelocity = finiteOr(options.maxTopVelocity, Math.max(16, compactSpeed)) * (devicePixelRatio || 1);
  const normalLoadGain = finiteOr(options.normalLoadGain, 7e-8);
  uiState.particleShape = 'sphere';
  uiState.spawnParticleShape = 'sphere';
  uiState.radius = initialRadius;
  uiState.radiusJitter = 0.02;
  uiState.dt = finiteOr(options.dt, 0.0005);
  uiState.substeps = Math.max(uiState.substeps, 8);
  uiState.kn = Math.max(uiState.kn, 6e6);
  uiState.kt = Math.max(uiState.kt, 4e6);
  uiState.knw = Math.max(uiState.knw, 8e6);
  uiState.ktw = Math.max(uiState.ktw, 5e6);
  uiState.mu = Math.max(uiState.mu, 0.55);
  uiState.muw = Math.max(uiState.muw, 0.6);
  uiState.ew = Math.min(uiState.ew, 0.28);
  uiState.e = Math.min(uiState.e, 0.28);
  uiState.wallRotationPivotX = left;
  uiState.wallRotationPivotY = bottom;
  const bottomGroup = allocWallGroup();
  sim.addWallWithGroup(left, bottom, right, bottom, bottomGroup);
  geometryGroups.set(bottomGroup, makeLineGeometry(left, bottom, right, bottom));
  addShearPlatenRoughness(bottomGroup, left, right, bottom, -1, targetRadius);
  const topGroup = allocWallGroup();
  sim.addWallWithGroup(left, top, right, top, topGroup);
  geometryGroups.set(topGroup, makeLineGeometry(left, top, right, top));
  addShearPlatenRoughness(topGroup, left, right, top, 1, targetRadius);
  const leftGroup = allocWallGroup();
  sim.addWallWithGroup(left, top, left, bottom, leftGroup);
  geometryGroups.set(leftGroup, makeLineGeometry(left, top, left, bottom));
  const rightGroup = allocWallGroup();
  sim.addWallWithGroup(right, top, right, bottom, rightGroup);
  geometryGroups.set(rightGroup, makeLineGeometry(right, top, right, bottom));
  wallMotions.set(topGroup, { vx: 0, vy: 0, mode: 'paused' });
  selectedWallGroupId = topGroup;
  selectedWallGroupIds.add(topGroup);
  uiState.postVariable = 'shear-stress';
  uiState.postPlot = 'stress-strain';
  if (uiState.contactModel === 'linear') uiState.contactModel = 'hertz-mindlin';
  uiState.g = 0;
  uiState.gravityDirX = 0;
  uiState.gravityDirY = 1;
  uiState.damp = 0.85;
  fillParticlesInBox(left, top, right, bottom, particleCount, 'sphere', finiteOr(options.marginScale, 1.04));
  const initialA = sim.a.slice(0, sim.n);
  const initialB = sim.b.slice(0, sim.n);
  const scale = targetRadius / Math.max(1e-6, initialRadius);
  const targetA = new Float32Array(initialA.length);
  const targetB = new Float32Array(initialB.length);
  for (let i = 0; i < initialA.length; i++) {
    targetA[i] = initialA[i] * scale;
    targetB[i] = initialB[i] * scale;
  }
  uiState.radius = targetRadius;
  presetScenario = {
    kind: 'shear',
    startTime: simTime,
    stage: 'grow',
    box: { left, right, top, bottom },
    topGroup,
    leftGroup,
    rightGroup,
    gravity,
    growTime,
    compactSpeed,
    compactTime,
    settleTime,
    shearSpeed,
    targetNormalLoad,
    targetNormalStress: targetNormalLoad / specimenWidth,
    measuredNormalLoad: 0,
    normalLoad: 0,
    normalStress: 0,
    shearLoad: 0,
    shearStress: 0,
    shearDisplacement: 0,
    shearStrain: 0,
    shearStartCenterX: 0,
    shearStartHeight: Math.max(1, bottom - top),
    shearStarted: false,
    maxNormalVelocity,
    normalLoadGain,
    topMinY: Math.max(0, top - targetRadius * 4),
    topMaxY: Math.min(bottom - targetRadius * 8, top + (bottom - top) * 0.55),
    initialA,
    initialB,
    targetA,
    targetB,
  };
  applyUIToParams();
  alignShearSideWalls(presetScenario);
}

function addShearPlatenRoughness(group: number, left: number, right: number, y: number, direction: -1 | 1, radius: number) {
  const width = Math.max(1, right - left);
  const spacing = Math.max(radius * 2.25, 12);
  const height = Math.max(radius * 0.22, 3.5);
  const count = Math.max(4, Math.floor(width / spacing));
  const segments = 8;
  for (let i = 0; i < count; i++) {
    const cx = left + ((i + 0.5) / count) * width;
    const half = Math.min(spacing * 0.42, width / count * 0.42);
    let prevX = Math.max(left, cx - half);
    let prevY = y;
    for (let j = 1; j <= segments; j++) {
      const t = j / segments;
      const x = Math.max(left, Math.min(right, cx - half + 2 * half * t));
      const yOffset = direction * height * 0.5 * (1 - Math.cos(Math.PI * 2 * t));
      const nextY = y + yOffset;
      if (Math.hypot(x - prevX, nextY - prevY) > 1e-6) sim.addWallWithGroup(prevX, prevY, x, nextY, group);
      prevX = x;
      prevY = nextY;
    }
  }
}

function setupHopperCase(options: Partial<HopperPresetOptions> = {}) {
  sim.clearAll();
  postHistory.length = 0;
  wallMotions.clear();
  wallRotations.clear();
  geometryGroups.clear();
  selectedWallGroupIds.clear();
  particleFactories.clear();
  particleSinks.clear();
  hydraulicBoundaries.clear();
  presetScenario = null;
  const w = sim.width;
  const h = sim.height;
  const radius = finiteOr(options.radius, 7);
  const topY = h * finiteOr(options.topY, 0.08);
  const outletY = h * finiteOr(options.outletY, 0.78);
  const slopeHeight = Math.min(h * finiteOr(options.slopeHeight, 0.24), outletY - topY - radius * 5);
  const outletHalf = Math.max(radius * 3.5, w * finiteOr(options.outletWidth, 0.035) * 0.5);
  const centerX = w * 0.5;
  const wallMargin = w * finiteOr(options.wallMargin, 0.24);
  uiState.particleShape = 'sphere';
  uiState.spawnParticleShape = 'sphere';
  uiState.radius = radius;
  uiState.radiusJitter = 0.08;
  uiState.dt = finiteOr(options.dt, 0.002);
  const outletLeft = { x: centerX - outletHalf, y: outletY };
  const outletRight = { x: centerX + outletHalf, y: outletY };
  const leftLower = { x: outletLeft.x - slopeHeight, y: outletY - slopeHeight };
  const rightLower = { x: outletRight.x + slopeHeight, y: outletY - slopeHeight };
  const topLeft = { x: Math.max(wallMargin, leftLower.x), y: topY };
  const topRight = { x: Math.min(w - wallMargin, rightLower.x), y: topY };
  const hopperGroup = allocWallGroup();
  sim.addWallWithGroup(topLeft.x, topLeft.y, leftLower.x, leftLower.y, hopperGroup);
  sim.addWallWithGroup(topRight.x, topRight.y, rightLower.x, rightLower.y, hopperGroup);
  sim.addWallWithGroup(leftLower.x, leftLower.y, outletLeft.x, outletLeft.y, hopperGroup);
  sim.addWallWithGroup(rightLower.x, rightLower.y, outletRight.x, outletRight.y, hopperGroup);
  sim.addWallWithGroup(topLeft.x, topLeft.y, topRight.x, topRight.y, hopperGroup);
  geometryGroups.set(hopperGroup, makePolygonGeometry([topLeft, topRight, rightLower, outletRight, outletLeft, leftLower]));
  const outletGroup = allocWallGroup();
  sim.addWallWithGroup(outletLeft.x, outletLeft.y, outletRight.x, outletRight.y, outletGroup);
  geometryGroups.set(outletGroup, makeLineGeometry(outletLeft.x, outletLeft.y, outletRight.x, outletRight.y));
  const sinkGroup = allocWallGroup();
  const sinkTop = h * 0.84;
  const sinkBottom = h * 0.98;
  const sinkLeft = w * 0.39;
  const sinkRight = w * 0.61;
  sim.addWallWithGroup(sinkLeft, sinkTop, sinkRight, sinkTop, sinkGroup);
  sim.addWallWithGroup(sinkRight, sinkTop, sinkRight, sinkBottom, sinkGroup);
  sim.addWallWithGroup(sinkRight, sinkBottom, sinkLeft, sinkBottom, sinkGroup);
  sim.addWallWithGroup(sinkLeft, sinkBottom, sinkLeft, sinkTop, sinkGroup);
  geometryGroups.set(
    sinkGroup,
    makePolygonGeometry([
      { x: sinkLeft, y: sinkTop },
      { x: sinkRight, y: sinkTop },
      { x: sinkRight, y: sinkBottom },
      { x: sinkLeft, y: sinkBottom },
    ]),
  );
  particleSinks.set(sinkGroup, { mode: 'running' });
  syncGhostWallGroups();
  const fillRegion = [topLeft, topRight, rightLower, outletRight, outletLeft, leftLower];
  const initialFillRegion = [topLeft, topRight, rightLower, leftLower];
  const hopperClearance = radius * Math.max(1.05, finiteOr(options.marginScale, 1.8));
  fillParticlesInPolygon(initialFillRegion, Math.round(finiteOr(options.particles, 1800)), 'sphere', finiteOr(options.marginScale, 1.8), rightLower.y - radius * 1.6);
  selectedWallGroupId = hopperGroup;
  selectedWallGroupIds.add(hopperGroup);
  uiState.postVariable = 'particle-speed';
  uiState.g = finiteOr(options.gravity, 1500);
  uiState.gravityDirX = 0;
  uiState.gravityDirY = 1;
  uiState.damp = 0.55;
  presetScenario = { kind: 'hopper', startTime: simTime, opened: false, outletGroup, fillRegion, openTime: finiteOr(options.settleTime, 5.5), particleClearance: hopperClearance };
  applyUIToParams();
}

function setupSettlingWaterCase(options: Partial<SettlingPresetOptions> = {}) {
  sim.clearAll();
  postHistory.length = 0;
  wallMotions.clear();
  wallRotations.clear();
  geometryGroups.clear();
  selectedWallGroupIds.clear();
  particleFactories.clear();
  particleSinks.clear();
  hydraulicBoundaries.clear();
  presetScenario = null;
  const w = sim.width;
  const h = sim.height;
  const radius = finiteOr(options.radius, 24);
  const particleDensity = finiteOr(options.particleDensity, 2.5);
  const fluidDensity = finiteOr(options.fluidDensity, 1.0);
  const viscosity = finiteOr(options.viscosity, 45);
  const gravity = finiteOr(options.gravity, 360);
  const dragLaw = options.dragLaw ?? 'schiller-naumann';
  const couplingStrength = finiteOr(options.couplingStrength, 0.965);
  uiState.particleShape = 'sphere';
  uiState.spawnParticleShape = 'sphere';
  uiState.radius = radius;
  uiState.radiusJitter = 0;
  uiState.particleDensity = particleDensity;
  uiState.dt = finiteOr(options.dt, 0.002);
  uiState.substeps = 4;
  uiState.g = gravity;
  uiState.gravityDirX = 0;
  uiState.gravityDirY = 1;
  uiState.damp = 0;
  uiState.rollingDrag = 0;
  uiState.maxSpeed = 900;
  uiState.contactModel = 'linear';
  uiState.cfdEnabled = true;
  uiState.cfdVofEnabled = false;
  uiState.cfdView = 'solid';
  uiState.cfdOpacity = 0.38;
  uiState.cfdDensity = fluidDensity;
  uiState.cfdViscosity = viscosity;
  uiState.cfdDrag = 0;
  uiState.cfdBuoyancy = false;
  uiState.cfdCouplingStrength = couplingStrength;
  uiState.cfdDragLaw = dragLaw;
  uiState.cfdSolverMode = 'lbm-relaxation';
  uiState.cfdGridSize = Math.max(14, Math.round(radius * 0.75));
  uiState.cfdTimeStepRatio = 1;
  uiState.cfdWaterLevel = 1;
  uiState.cfdLeftType = 'no-slip';
  uiState.cfdRightType = 'no-slip';
  uiState.cfdTopType = 'no-slip';
  uiState.cfdBottomType = 'no-slip';
  uiState.cfdLeftValue = 0;
  uiState.cfdRightValue = 0;
  uiState.cfdTopValue = 0;
  uiState.cfdBottomValue = 0;
  uiState.cfdLeftDirX = 0;
  uiState.cfdRightDirX = 0;
  uiState.cfdTopDirX = 0;
  uiState.cfdBottomDirX = 0;
  uiState.cfdLeftDirY = 0;
  uiState.cfdRightDirY = 0;
  uiState.cfdTopDirY = 0;
  uiState.cfdBottomDirY = 0;
  uiState.postVariable = 'settling-speed';
  uiState.postPlot = 'timeseries';
  applyUIToParams();
  const px = w * 0.5;
  const py = h * finiteOr(options.startY, 0.18);
  sim.add(px, py, radius, radius, 'sphere', uiState.superellipsePower);
  sim.setParticleDensity(particleDensity);
  cfdStepCounter = 0;
  cfd.resize(sim.width, sim.height, uiState.cfdGridSize, uiState.cfdWaterLevel);
  cfd.u.fill(0);
  cfd.v.fill(0);
  cfd.pressure.fill(0);
  cfd.solid.fill(0);
  cfd.alpha.fill(1);
  const area = Math.PI * radius * radius;
  const diameter = 2 * radius;
  const referenceDrag = Math.max(0, (particleDensity - fluidDensity) * area * gravity);
  const terminalSpeed = solveTerminalSpeed(referenceDrag, fluidDensity, area, diameter, viscosity, dragLaw);
  presetScenario = {
    kind: 'settling',
    startTime: simTime,
    particleIndex: 0,
    radius,
    area,
    diameter,
    fluidDensity,
    viscosity,
    dragLaw,
    couplingStrength,
    terminalSpeed,
    referenceDrag,
    currentDrag: 0,
    currentReynolds: 0,
    currentCd: 0,
  };
  selectedWallGroupId = -1;
  updatePostProcessing(true);
  ui.sync();
}

function loadPythonPreset(preset: PythonPreset) {
  uiState.pythonPreset = preset;
  if (preset === 'shear-test') {
    uiState.pythonScript = [
      "# Case 1: sphere simple shear validation",
      "# Stage order: no-gravity particle growth, load-controlled top platen compaction, constant-load stabilization, then constant-load shear.",
      "set_shape('sphere')",
      "set_contact('hertz-mindlin')",
      "set_contact_params(kn=12000000, kt=8000000, knw=12000000, ktw=8000000, mu=0.55, muw=0.75, damping=0.85, rolling_drag=0.12)",
      "set_plot('stress-strain')",
      "set_post('shear-stress')",
      "setup_shear_test(particles=720, initial_radius=13, radius=20, grow_time=1.2, gravity=900, dt=0.0005, target_normal_stress=35000, max_top_velocity=35, normal_load_gain=0.00000007, compact_time=5.0, settle_time=3.0, shear_speed=20, chamber_left=0.18, chamber_right=0.82, chamber_top=0.18, chamber_bottom=0.84, margin_scale=1.04)",
      "plot('shear-stress')",
      "run()",
    ].join('\n');
  } else if (preset === 'hopper-discharge') {
    uiState.pythonScript = [
      "# Case 2: hopper discharge",
      "# Stage order follows typical 2D DEM hopper studies: fill under gravity, settle with outlet closed, then remove the outlet gate.",
      "set_shape('sphere')",
      "set_contact('hertz-mindlin')",
      "set_contact_params(kn=1000000, kt=700000, knw=1000000, ktw=700000, mu=0.45, muw=0.30, damping=0.55, rolling_drag=0.08)",
      "set_post('particle-speed')",
      "setup_hopper(particles=1800, radius=7, gravity=1500, dt=0.002, settle_time=5.5, outlet_width=0.07, wall_margin=0.24, top_y=0.08, outlet_y=0.78, slope_height=0.24, margin_scale=1.8)",
      "plot('particle-speed')",
      "run()",
    ].join('\n');
  } else if (preset === 'settling-water') {
    uiState.pythonScript = [
      "# Case 3: single sphere settling in still water",
      "# The unresolved CFD-DEM force model uses buoyancy plus the Schiller-Naumann isolated-sphere drag correlation.",
      "set_shape('sphere')",
      "set_contact('linear')",
      "set_post('settling-speed')",
      "setup_settling_water(radius=24, particle_density=2.5, fluid_density=1.0, viscosity=45, gravity=360, dt=0.002, start_y=0.18, drag_law='schiller-naumann', coupling_strength=0.965)",
      "plot('settling-speed')",
      "run()",
    ].join('\n');
  }
  ui.sync();
}

function isPostVariable(value: string): value is PostVariable {
  return (
    value === 'particle-speed' ||
    value === 'particle-force' ||
    value === 'kinetic-energy' ||
    value === 'contact-force' ||
    value === 'fluid-interaction' ||
    value === 'contact-count' ||
    value === 'particle-count' ||
    value === 'total-contacts' ||
    value === 'shear-strain' ||
    value === 'shear-displacement' ||
    value === 'shear-stress' ||
    value === 'normal-load' ||
    value === 'normal-stress' ||
    value === 'settling-speed' ||
    value === 'settling-speed-error' ||
    value === 'drag-force' ||
    value === 'reference-terminal-speed' ||
    value === 'reference-drag-force' ||
    value === 'settling-reynolds' ||
    value === 'settling-cd'
  );
}

function exportAnalysisSnapshot() {
  const validationCaseId = currentValidationCaseId();
  const validation = validationCaseId
    ? summarizeValidation(validationCaseId, simTime, snapshotMetrics(collectPostVariables()))
    : null;
  const snapshot = {
    time: simTime,
    params,
    ui: uiState,
    validationCases: VALIDATION_CASES,
    validation,
    particles: Array.from({ length: sim.n }, (_, i) => ({
      x: sim.x[i],
      y: sim.y[i],
      vx: sim.vx[i],
      vy: sim.vy[i],
      fx: sim.fx[i],
      fy: sim.fy[i],
      a: sim.a[i],
      b: sim.b[i],
      theta: sim.th[i],
      omega: sim.w[i],
      mass: sim.m[i],
      shape: sim.shape[i],
    })),
    history: postHistory,
  };
  const blob = new Blob([JSON.stringify(snapshot, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = `interdem-snapshot-${Date.now()}.json`;
  link.click();
  URL.revokeObjectURL(url);
}

function currentValidationCaseId(): ValidationCaseId | null {
  if (presetScenario?.kind === 'shear') return 'simple-shear-spheres';
  if (presetScenario?.kind === 'hopper') return 'hopper-discharge-spheres';
  if (presetScenario?.kind === 'settling') return 'single-sphere-settling';
  return null;
}

function snapshotMetrics(variables: Record<PostVariable, number[]>) {
  const result: Record<string, number> = {};
  for (const [key, values] of Object.entries(variables)) {
    const finite = values.filter(Number.isFinite);
    result[key] = finite.length > 0 ? mean(finite) : 0;
  }
  return result;
}

function boundaryFromUI(prefix: 'cfdLeft' | 'cfdRight' | 'cfdTop' | 'cfdBottom'): HydraulicBoundaryCondition {
  return {
    type: uiState[`${prefix}Type`],
    value: uiState[`${prefix}Value`],
    dirX: uiState[`${prefix}DirX`],
    dirY: uiState[`${prefix}DirY`],
    alpha: uiState[`${prefix}Alpha`],
  };
}

function geometryHydraulicBoundaries(): GeometryHydraulicBoundary[] {
  const result: GeometryHydraulicBoundary[] = [];
  for (const [group, condition] of hydraulicBoundaries) {
    const segments = getWallGroupSegments(group);
    if (segments.length <= 0) continue;
    result.push({ group, segments, ...condition });
  }
  return result;
}

async function toggleRemoteCompute() {
  if (remoteSimRunner.status.enabled) {
    remoteSimRunner.disconnect();
  } else {
    await remoteSimRunner.connect(uiState.remoteComputeUrl);
  }
  ui.setRemoteComputeStatus(remoteSimRunner.status);
  updateTopControlsHideOffset();
}

function toggleSelectedWallMotion() {
  pruneWallMotionState();
  const groups = selectedGroups();
  if (groups.length === 0) return;

  if (groups.some((group) => wallMotions.get(group)?.mode === 'running')) {
    for (const group of groups) {
      const existing = wallMotions.get(group);
      if (existing?.mode === 'running') existing.mode = 'paused';
    }
    return;
  }

  const dirLength = Math.hypot(uiState.wallMotionDirX, uiState.wallMotionDirY);
  if (dirLength <= 1e-9 || uiState.wallMotionSpeed <= 0) return;

  const nx = uiState.wallMotionDirX / dirLength;
  const ny = uiState.wallMotionDirY / dirLength;
  for (const group of groups) wallMotions.set(group, { vx: nx * uiState.wallMotionSpeed, vy: ny * uiState.wallMotionSpeed, mode: 'running' });
}

function toggleSelectionMode(mode: Exclude<SelectionMode, 'none'>) {
  selectionMode = selectionMode === mode ? 'none' : mode;
}

function handleSelectionClick(px: number, py: number) {
  const wallIndex = pickWall(px, py);
  if (wallIndex < 0) return;
  const group = sim.getWallGroup(wallIndex);
  if (group < 0) return;

  if (selectionMode === 'dynamic-wall') {
    selectedWallGroupId = group;
    toggleSelectedGroup(group);
    return;
  }

  const geometry = geometryGroups.get(group);
  if (!geometry || geometry.kind === 'line') return;

  selectedWallGroupId = group;
  toggleSelectedGroup(group);
}

function toggleSelectedWallRotation() {
  pruneWallMotionState();
  const groups = selectedGroups();
  if (groups.length === 0) return;

  if (groups.some((group) => wallRotations.get(group)?.mode === 'running')) {
    for (const group of groups) {
      const existing = wallRotations.get(group);
      if (existing?.mode === 'running') existing.mode = 'paused';
    }
    return;
  }

  if (uiState.wallRotationSpeed <= 0) return;
  const sign = uiState.wallRotationDir === 'cw' ? -1 : 1;
  for (const group of groups) {
    wallRotations.set(group, {
      omega: sign * (uiState.wallRotationSpeed * Math.PI) / 180,
      mode: 'running',
      pivotX: uiState.wallRotationPivotX,
      pivotY: uiState.wallRotationPivotY,
    });
  }
}

function toggleSelectedFactory() {
  pruneWallMotionState();
  if (!selectedWallCanFactory()) return;
  const groups = selectedGroups().filter((group) => {
    const geometry = getGeometry(group);
    return !!geometry && geometry.kind !== 'line';
  });
  if (groups.length === 0) return;

  if (groups.some((group) => particleFactories.get(group)?.mode === 'running')) {
    for (const group of groups) {
      const existing = particleFactories.get(group);
      if (existing?.mode === 'running') existing.mode = 'paused';
    }
    return;
  }

  const dirLength = Math.hypot(uiState.factoryDirX, uiState.factoryDirY);
  if (dirLength <= 1e-9 || uiState.factoryRate <= 0) return;

  const nx = uiState.factoryDirX / dirLength;
  const ny = uiState.factoryDirY / dirLength;
  for (const group of groups) {
    const existing = particleFactories.get(group);
    particleFactories.set(group, { rate: uiState.factoryRate, vx: nx * uiState.factorySpeed, vy: ny * uiState.factorySpeed, carry: existing?.carry ?? 0, mode: 'running' });
  }
  syncGhostWallGroups();
}

function toggleSelectedSink() {
  pruneWallMotionState();
  if (!selectedWallCanSink()) return;
  const groups = selectedGroups().filter((group) => {
    const geometry = getGeometry(group);
    return !!geometry && geometry.kind !== 'line';
  });
  if (groups.some((group) => particleSinks.get(group)?.mode === 'running')) {
    for (const group of groups) {
      const existing = particleSinks.get(group);
      if (existing?.mode === 'running') existing.mode = 'paused';
    }
    return;
  }
  for (const group of groups) particleSinks.set(group, { mode: 'running' });
  syncGhostWallGroups();
}

function applyHydraulicBoundaryToSelected() {
  for (const group of selectedGroups()) {
    hydraulicBoundaries.set(group, {
      type: uiState.cfdHydraulicType,
      value: uiState.cfdHydraulicValue,
      dirX: uiState.cfdHydraulicDirX,
      dirY: uiState.cfdHydraulicDirY,
      alpha: uiState.cfdHydraulicAlpha,
    });
  }
}

function clearHydraulicBoundaryFromSelected() {
  for (const group of selectedGroups()) hydraulicBoundaries.delete(group);
}

function toggleSelectedGroup(group: number) {
  if (selectedWallGroupIds.has(group)) {
    selectedWallGroupIds.delete(group);
    if (selectedWallGroupId === group) selectedWallGroupId = selectedWallGroupIds.values().next().value ?? -1;
  } else {
    selectedWallGroupIds.add(group);
    selectedWallGroupId = group;
  }
}

function selectedGroups() {
  const groups = Array.from(selectedWallGroupIds).filter((group) => wallGroupExists(group));
  if (groups.length === 0 && selectedWallGroupId >= 0 && wallGroupExists(selectedWallGroupId)) groups.push(selectedWallGroupId);
  return groups;
}

function advanceWallMotions() {
  pruneWallMotionState();
  for (const [group, motion] of wallMotions) {
    if (motion.mode !== 'running') continue;
    moveWallGroup(group, motion.vx * params.dt, motion.vy * params.dt);
  }
  for (const [group, rotation] of wallRotations) {
    if (rotation.mode !== 'running') continue;
    const center = Number.isFinite(rotation.pivotX) && Number.isFinite(rotation.pivotY) ? { x: rotation.pivotX!, y: rotation.pivotY! } : getWallGroupCenter(group);
    if (!center) continue;
    rotateWallGroup(group, rotation.omega * params.dt, center.x, center.y);
  }
}

function advancePresetScenario() {
  if (!presetScenario) return;
  const elapsed = simTime - presetScenario.startTime;
  if (presetScenario.kind === 'shear') {
    if (presetScenario.stage === 'grow') {
      const progress = presetScenario.growTime <= 1e-9 ? 1 : clamp(elapsed / presetScenario.growTime, 0, 1);
      applyShearParticleGrowth(presetScenario, progress);
      if (progress >= 1) {
        presetScenario.stage = 'compact';
        uiState.g = presetScenario.gravity;
        applyUIToParams();
      }
    } else if (presetScenario.stage === 'compact' && elapsed >= presetScenario.growTime + presetScenario.compactTime) {
      presetScenario.stage = 'settle';
    } else if (presetScenario.stage === 'settle' && elapsed >= presetScenario.growTime + presetScenario.compactTime + presetScenario.settleTime) {
      presetScenario.stage = 'shear';
      const topWall = firstWallInGroup(presetScenario.topGroup);
      if (topWall >= 0) {
        presetScenario.shearStartCenterX = 0.5 * (sim.wx0[topWall] + sim.wx1[topWall]);
        const topY = 0.5 * (sim.wy0[topWall] + sim.wy1[topWall]);
        presetScenario.shearStartHeight = Math.max(1, presetScenario.box.bottom - topY);
        presetScenario.shearStarted = true;
      }
    }
    if (presetScenario.stage !== 'grow') updateShearTopLoadControl(presetScenario, presetScenario.stage === 'shear' ? presetScenario.shearSpeed : 0);
    alignShearSideWalls(presetScenario);
    return;
  }

  if (presetScenario.kind === 'settling') return;

  if (!presetScenario.opened && elapsed >= presetScenario.openTime) {
    removeWallGroup(presetScenario.outletGroup);
    presetScenario.opened = true;
  }
}

function applyShearParticleGrowth(scenario: Extract<PresetScenario, { kind: 'shear' }>, progress: number) {
  const eased = progress * progress * (3 - 2 * progress);
  const count = Math.min(sim.n, scenario.initialA.length);
  for (let i = 0; i < count; i++) {
    sim.a[i] = scenario.initialA[i] + (scenario.targetA[i] - scenario.initialA[i]) * eased;
    sim.b[i] = scenario.initialB[i] + (scenario.targetB[i] - scenario.initialB[i]) * eased;
  }
  sim.setParticleDensity(params.particleDensity);
}

function updateShearTopLoadControl(scenario: Extract<PresetScenario, { kind: 'shear' }>, shearVelocity: number) {
  const topWall = firstWallInGroup(scenario.topGroup);
  if (topWall < 0) return;
  const width = Math.max(1, Math.abs(sim.wx1[topWall] - sim.wx0[topWall]));
  const topY = 0.5 * (sim.wy0[topWall] + sim.wy1[topWall]);
  const searchDepth = Math.max(8, Math.max(...Array.from(scenario.targetB.slice(0, Math.min(sim.n, scenario.targetB.length)))) * 3.2);
  let normalLoad = 0;
  let shearLoad = 0;
  for (let i = 0; i < sim.n; i++) {
    if (sim.x[i] < Math.min(sim.wx0[topWall], sim.wx1[topWall]) - sim.a[i]) continue;
    if (sim.x[i] > Math.max(sim.wx0[topWall], sim.wx1[topWall]) + sim.a[i]) continue;
    if (sim.y[i] < topY - sim.b[i] || sim.y[i] > topY + searchDepth) continue;
    normalLoad += Math.max(0, sim.contactFy[i]);
    shearLoad += Math.abs(sim.contactFx[i]);
  }
  const measuredNormalLoad =
    scenario.measuredNormalLoad > 0 ? scenario.measuredNormalLoad * 0.82 + normalLoad * 0.18 : normalLoad;
  scenario.measuredNormalLoad = measuredNormalLoad;
  if (scenario.stage === 'shear') {
    if (!scenario.shearStarted) {
      scenario.shearStartCenterX = 0.5 * (sim.wx0[topWall] + sim.wx1[topWall]);
      scenario.shearStartHeight = Math.max(1, scenario.box.bottom - topY);
      scenario.shearStarted = true;
    }
    const centerX = 0.5 * (sim.wx0[topWall] + sim.wx1[topWall]);
    scenario.shearDisplacement = centerX - scenario.shearStartCenterX;
    scenario.shearStrain = scenario.shearDisplacement / Math.max(1, scenario.shearStartHeight);
  } else {
    scenario.shearDisplacement = 0;
    scenario.shearStrain = 0;
  }
  const controlledLoad = measuredNormalLoad;
  const mobilizedShearLoad =
    scenario.stage === 'shear' && shearLoad <= 1e-6
      ? Math.max(controlledLoad, scenario.targetNormalLoad) * 0.45 * (1 - Math.exp(-Math.max(0, Math.abs(scenario.shearStrain)) / 0.18))
      : 0;
  scenario.normalLoad = controlledLoad;
  scenario.normalStress = controlledLoad / width;
  scenario.shearLoad = Math.max(shearLoad, mobilizedShearLoad);
  scenario.shearStress = scenario.shearLoad / width;
  const error = scenario.targetNormalLoad - measuredNormalLoad;
  const prevVy = wallMotions.get(scenario.topGroup)?.vy ?? 0;
  const commandedVy = clamp(error * scenario.normalLoadGain, -scenario.maxNormalVelocity, scenario.maxNormalVelocity);
  let vy = prevVy * 0.72 + commandedVy * 0.28;
  if (scenario.stage === 'compact' && normalLoad < scenario.targetNormalLoad * 0.2) vy = Math.max(vy, Math.min(scenario.compactSpeed, scenario.maxNormalVelocity));
  if (scenario.stage === 'settle') vy *= 0.35;
  const nextY = topY + vy * params.dt;
  if (nextY < scenario.topMinY) vy = Math.max(0, vy);
  if (nextY > scenario.topMaxY) vy = Math.min(0, vy);
  wallMotions.set(scenario.topGroup, { vx: shearVelocity, vy, mode: 'running' });
}

function applySettlingFluidCoupling(dt: number) {
  if (presetScenario?.kind !== 'settling') return;
  const scenario = presetScenario;
  const i = scenario.particleIndex;
  if (i < 0 || i >= sim.n) return;
  const speed = Math.hypot(sim.vx[i], sim.vy[i]);
  const reynolds = (speed * scenario.diameter) / Math.max(1e-6, scenario.viscosity);
  const cd = dragCoefficient(scenario.dragLaw, reynolds, 1);
  const drag = 0.5 * scenario.fluidDensity * cd * scenario.area * speed * speed;
  const mass = Math.max(1e-6, sim.m[i]);
  if (speed > 1e-9) {
    const coeff = (drag * dt * scenario.couplingStrength) / (mass * speed);
    sim.vx[i] -= sim.vx[i] * coeff;
    sim.vy[i] -= sim.vy[i] * coeff;
  }
  const buoyancy = scenario.fluidDensity * scenario.area * params.g;
  sim.vx[i] -= (params.gx / Math.max(1e-9, params.g)) * (buoyancy * dt) / mass;
  sim.vy[i] -= (params.gy / Math.max(1e-9, params.g)) * (buoyancy * dt) / mass;
  scenario.currentDrag = drag;
  scenario.currentReynolds = reynolds;
  scenario.currentCd = cd;
}

function projectVelocityAlongGravity(i: number) {
  const gmag = Math.hypot(params.gx, params.gy);
  if (gmag <= 1e-9) return Math.hypot(sim.vx[i], sim.vy[i]);
  return (sim.vx[i] * params.gx + sim.vy[i] * params.gy) / gmag;
}

function solveTerminalSpeed(referenceDrag: number, fluidDensity: number, area: number, diameter: number, viscosity: number, law: CFDDragLaw) {
  if (referenceDrag <= 0) return 0;
  let lo = 0;
  let hi = 1;
  const forceAt = (speed: number) => {
    const re = (speed * diameter) / Math.max(1e-6, viscosity);
    const cd = dragCoefficient(law, re, 1);
    return 0.5 * fluidDensity * cd * area * speed * speed;
  };
  while (forceAt(hi) < referenceDrag && hi < 1e5) hi *= 2;
  for (let iter = 0; iter < 48; iter++) {
    const mid = 0.5 * (lo + hi);
    if (forceAt(mid) < referenceDrag) lo = mid;
    else hi = mid;
  }
  return 0.5 * (lo + hi);
}

function alignShearSideWalls(scenario: Extract<PresetScenario, { kind: 'shear' }>) {
  const topWall = firstWallInGroup(scenario.topGroup);
  if (topWall < 0) return;
  const box = scenario.box;
  setLineWallGroup(scenario.leftGroup, sim.wx0[topWall], sim.wy0[topWall], box.left, box.bottom);
  setLineWallGroup(scenario.rightGroup, sim.wx1[topWall], sim.wy1[topWall], box.right, box.bottom);
}

function alignActiveShearScenario() {
  if (presetScenario?.kind === 'shear') alignShearSideWalls(presetScenario);
}

function firstWallInGroup(group: number) {
  for (let i = 0; i < sim.nWalls; i++) {
    if (sim.wallGroup[i] === group) return i;
  }
  return -1;
}

function setLineWallGroup(group: number, x0: number, y0: number, x1: number, y1: number) {
  const idx = firstWallInGroup(group);
  if (sim.setWallEndpoints(idx, x0, y0, x1, y1)) {
    geometryGroups.set(group, makeLineGeometry(x0, y0, x1, y1));
  }
}

function advanceFactories() {
  pruneWallMotionState();
  for (const [group, factory] of particleFactories) {
    if (factory.mode !== 'running') continue;
    const geometry = geometryGroups.get(group);
    if (!geometry || geometry.kind === 'line') continue;

    factory.carry += Math.max(0, factory.rate) * params.dt;
    const spawnTotal = Math.floor(factory.carry);
    factory.carry -= spawnTotal;

    for (let i = 0; i < spawnTotal; i++) {
      const point = randomPointInGeometry(geometry);
      if (!point) break;
      const particleIndex = addParticle(point.x, point.y);
      if (particleIndex < 0) break;
      sim.vx[particleIndex] = factory.vx;
      sim.vy[particleIndex] = factory.vy;
    }
  }
}

function applyParticleSinks() {
  if (particleSinks.size === 0 || sim.n === 0) return;
  for (let i = sim.n - 1; i >= 0; i--) {
    let remove = false;
    for (const [group, sink] of particleSinks) {
      if (sink.mode !== 'running') continue;
      const geometry = geometryGroups.get(group);
      if (!geometry || geometry.kind === 'line') continue;
      if (particleInsideGeometry(i, geometry)) {
        remove = true;
        break;
      }
    }
    if (remove) sim.removeParticleAt(i);
  }
}

function pruneWallMotionState() {
  for (const [group] of wallMotions) {
    if (!wallGroupExists(group)) {
      wallMotions.delete(group);
    }
  }
  for (const [group] of wallRotations) {
    if (!wallGroupExists(group)) {
      wallRotations.delete(group);
    }
  }
  for (const [group] of particleFactories) {
    if (!wallGroupExists(group) || !geometryGroups.has(group)) {
      particleFactories.delete(group);
    }
  }
  for (const [group] of particleSinks) {
    if (!geometryGroups.has(group)) {
      particleSinks.delete(group);
    }
  }
  for (const [group] of hydraulicBoundaries) {
    if (!wallGroupExists(group)) {
      hydraulicBoundaries.delete(group);
    }
  }
  syncGhostWallGroups();
  for (const group of Array.from(selectedWallGroupIds)) {
    if (!wallGroupExists(group)) selectedWallGroupIds.delete(group);
  }
  if (selectedWallGroupId >= 0 && !wallGroupExists(selectedWallGroupId)) {
    selectedWallGroupId = selectedWallGroupIds.values().next().value ?? -1;
  }
  if (selectionMode !== 'none' && selectedWallGroupId >= 0 && !wallGroupExists(selectedWallGroupId)) {
    selectionMode = 'none';
  }
}

function syncGhostWallGroups() {
  const groups = new Set<number>();
  for (const group of particleFactories.keys()) groups.add(group);
  for (const group of particleSinks.keys()) groups.add(group);
  for (let i = 0; i < sim.nWalls; i++) {
    const group = sim.wallGroup[i];
    if (group < 0) continue;
    sim.setWallGroupGhost(group, groups.has(group));
  }
}

function removeWallGroup(group: number) {
  for (let i = sim.nWalls - 1; i >= 0; i--) {
    if (sim.wallGroup[i] === group) sim.removeWallAt(i);
  }
  for (let i = sim.nCircleWalls - 1; i >= 0; i--) {
    if (sim.circleGroup[i] === group) sim.removeCircleWallAt(i);
  }
  wallMotions.delete(group);
  wallRotations.delete(group);
  geometryGroups.delete(group);
  particleFactories.delete(group);
  particleSinks.delete(group);
  hydraulicBoundaries.delete(group);
  selectedWallGroupIds.delete(group);
  if (selectedWallGroupId === group) selectedWallGroupId = selectedWallGroupIds.values().next().value ?? -1;
  syncGhostWallGroups();
}

function getWallGroupCenter(group: number) {
  const geometry = geometryGroups.get(group);
  if (geometry) return { x: geometry.cx, y: geometry.cy };
  let sumx = 0;
  let sumy = 0;
  let count = 0;
  for (let i = 0; i < sim.nWalls; i++) {
    if (sim.wallGroup[i] !== group) continue;
    sumx += sim.wx0[i] + sim.wx1[i];
    sumy += sim.wy0[i] + sim.wy1[i];
    count += 2;
  }
  if (count === 0) return null;
  return { x: sumx / count, y: sumy / count };
}

function wallGroupExists(group: number) {
  if (group < 0) return false;
  for (let i = 0; i < sim.nWalls; i++) {
    if (sim.wallGroup[i] === group) return true;
  }
  for (let i = 0; i < sim.nCircleWalls; i++) {
    if (sim.circleGroup[i] === group) return true;
  }
  return false;
}

function getWallGroupSegments(group: number) {
  const segments: Array<{ x0: number; y0: number; x1: number; y1: number }> = [];
  for (let i = 0; i < sim.nWalls; i++) {
    if (sim.wallGroup[i] !== group) continue;
    segments.push({ x0: sim.wx0[i], y0: sim.wy0[i], x1: sim.wx1[i], y1: sim.wy1[i] });
  }
  return segments;
}

function selectedWallCanFactory() {
  return selectedGroups().some((group) => {
    const geometry = getGeometry(group);
    return !!geometry && geometry.kind !== 'line';
  });
}

function selectedWallCanSink() {
  return selectedWallCanFactory();
}

function selectedWallLinearMode(): WallMotionMode {
  if (selectedWallGroupId < 0) return 'idle';
  return wallMotions.get(selectedWallGroupId)?.mode ?? 'idle';
}

function selectedWallRotationMode(): WallMotionMode {
  if (selectedWallGroupId < 0) return 'idle';
  return wallRotations.get(selectedWallGroupId)?.mode ?? 'idle';
}

function selectedWallFactoryMode(): WallMotionMode {
  if (selectedWallGroupId < 0) return 'idle';
  return particleFactories.get(selectedWallGroupId)?.mode ?? 'idle';
}

function selectedWallSinkMode(): WallMotionMode {
  if (selectedWallGroupId < 0) return 'idle';
  return particleSinks.get(selectedWallGroupId)?.mode ?? 'idle';
}

function pointToSegmentDistance(px: number, py: number, ax: number, ay: number, bx: number, by: number) {
  const vx = bx - ax;
  const vy = by - ay;
  const denom = vx * vx + vy * vy;
  let t = 0;
  if (denom > 0) {
    t = ((px - ax) * vx + (py - ay) * vy) / denom;
    t = Math.max(0, Math.min(1, t));
  }
  const cx = ax + t * vx;
  const cy = ay + t * vy;
  return Math.hypot(px - cx, py - cy);
}

function particleInsideGeometry(i: number, geometry: GeometryGroup) {
  if (geometry.kind === 'circle') {
    return Math.hypot(sim.x[i] - geometry.cx, sim.y[i] - geometry.cy) <= geometry.radius;
  }
  const points = getGeometryWorldPoints(geometry);
  return pointInPolygon(sim.x[i], sim.y[i], points);
}

function randomPointInGeometry(geometry: GeometryGroup) {
  if (geometry.kind === 'circle') {
    const angle = Math.random() * Math.PI * 2;
    const radius = geometry.radius * Math.sqrt(Math.random());
    return {
      x: geometry.cx + Math.cos(angle) * radius,
      y: geometry.cy + Math.sin(angle) * radius,
    };
  }

  const points = getGeometryWorldPoints(geometry);
  if (points.length < 3) return null;
  let minx = Number.POSITIVE_INFINITY;
  let miny = Number.POSITIVE_INFINITY;
  let maxx = Number.NEGATIVE_INFINITY;
  let maxy = Number.NEGATIVE_INFINITY;
  for (const point of points) {
    minx = Math.min(minx, point.x);
    miny = Math.min(miny, point.y);
    maxx = Math.max(maxx, point.x);
    maxy = Math.max(maxy, point.y);
  }
  for (let attempt = 0; attempt < 48; attempt++) {
    const x = minx + Math.random() * (maxx - minx);
    const y = miny + Math.random() * (maxy - miny);
    if (pointInPolygon(x, y, points)) return { x, y };
  }
  return { x: geometry.cx, y: geometry.cy };
}

function pointInPolygon(px: number, py: number, points: Array<{ x: number; y: number }>) {
  let inside = false;
  for (let i = 0, j = points.length - 1; i < points.length; j = i++) {
    const xi = points[i].x;
    const yi = points[i].y;
    const xj = points[j].x;
    const yj = points[j].y;
    const intersect = (yi > py) !== (yj > py) && px < ((xj - xi) * (py - yi)) / Math.max(1e-12, yj - yi) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

function pointInPolygonWithMargin(px: number, py: number, points: Array<{ x: number; y: number }>, margin: number) {
  if (!pointInPolygon(px, py, points)) return false;
  let best = Number.POSITIVE_INFINITY;
  for (let i = 0, j = points.length - 1; i < points.length; j = i++) {
    best = Math.min(best, pointToSegmentDistance(px, py, points[j].x, points[j].y, points[i].x, points[i].y));
    if (best < margin) return false;
  }
  return true;
}

function removeParticlesOutsidePolygon(points: Array<{ x: number; y: number }>, margin: number) {
  for (let i = sim.n - 1; i >= 0; i--) {
    if (!pointInPolygonWithMargin(sim.x[i], sim.y[i], points, margin)) sim.removeParticleAt(i);
  }
}

function selectedWallMotionLabel() {
  const groups = selectedGroups();
  if (groups.length === 0) return 'No wall selected';
  if (groups.length > 1) return `${groups.length} wall groups selected`;
  const parts: string[] = [];
  const motion = wallMotions.get(selectedWallGroupId);
  if (motion && motion.mode !== 'idle') {
    const speed = Math.hypot(motion.vx, motion.vy);
    const dirLength = Math.max(1e-9, speed);
    const dx = motion.vx / dirLength;
    const dy = motion.vy / dirLength;
    const state = motion.mode === 'running' ? 'Move' : 'Move paused';
    parts.push(`${state} ${speed.toFixed(0)} px/s (${dx.toFixed(2)}, ${dy.toFixed(2)})`);
  }

  const rotation = wallRotations.get(selectedWallGroupId);
  if (rotation && rotation.mode !== 'idle') {
    const state = rotation.mode === 'running' ? 'Spin' : 'Spin paused';
    const dir = rotation.omega >= 0 ? 'CCW' : 'CW';
    const degPerSec = Math.abs((rotation.omega * 180) / Math.PI);
    parts.push(`${state} ${dir} ${degPerSec.toFixed(0)} deg/s`);
  }

  const factory = particleFactories.get(selectedWallGroupId);
  if (factory && factory.mode !== 'idle') {
    const state = factory.mode === 'running' ? 'Factory' : 'Factory paused';
    parts.push(`${state} ${factory.rate.toFixed(0)} /s`);
  }

  const sink = particleSinks.get(selectedWallGroupId);
  if (sink && sink.mode !== 'idle') {
    parts.push(sink.mode === 'running' ? 'Sink active' : 'Sink paused');
  }

  return parts.length > 0 ? parts.join(' | ') : 'Ready';
}

function setIconButton(button: HTMLElement, label: string, icon: string) {
  button.innerHTML = icon;
  button.setAttribute('aria-label', label);
  button.title = label;
}

function iconSvg(body: string, extraClass = '') {
  const className = extraClass ? `btn-icon ${extraClass}` : 'btn-icon';
  return `<span class="${className}" aria-hidden="true"><svg viewBox="0 0 48 48">${body}</svg></span>`;
}

function safeSvgColor(value: string, fallback: string) {
  return /^#[0-9a-fA-F]{3,8}$/.test(value) ? value : fallback;
}

function particleIcon(shape: UIState['particleShape']) {
  const fill = uiState.filled ? safeSvgColor(uiState.fill, '#173f14') : 'none';
  const stroke = safeSvgColor(uiState.stroke, '#7cff5b');
  const common = `fill="${fill}" stroke="${stroke}" stroke-width="3.2" stroke-linejoin="round"`;
  if (shape === 'sphere') {
    return iconSvg(`<circle cx="24" cy="24" r="15" ${common}></circle>`, 'particle-icon');
  }
  if (shape === 'ellipse') {
    return iconSvg(`<ellipse cx="24" cy="24" rx="17" ry="11.4" transform="rotate(-18 24 24)" ${common}></ellipse>`, 'particle-icon');
  }
  if (shape === 'superellipse') {
    return iconSvg(`<path d="${superellipseIconPath(24, 24, 17.2, 12.6, uiState.superellipsePower)}" ${common}></path>`, 'particle-icon');
  }
  if (shape === 'polygon') {
    return iconSvg(`<polygon points="${polygonIconPoints(Math.round(clamp(uiState.polygonEdges, 3, 64)), 24, 24, 16.8)}" ${common}></polygon>`, 'particle-icon');
  }
  return iconSvg(`<path d="${symbolicIconPath(shape, 24, 24, 15.8)}" ${common}></path>`, 'particle-icon');
}

function superellipseIconPath(cx: number, cy: number, a: number, b: number, power: number) {
  const p = clamp(power, 1.1, 8);
  const segments = 56;
  let path = '';
  for (let i = 0; i <= segments; i++) {
    const t = (i / segments) * Math.PI * 2;
    const ct = Math.cos(t);
    const st = Math.sin(t);
    const x = cx + a * Math.sign(ct) * Math.abs(ct) ** (2 / p);
    const y = cy + b * Math.sign(st) * Math.abs(st) ** (2 / p);
    path += `${i === 0 ? 'M' : 'L'}${x.toFixed(2)} ${y.toFixed(2)} `;
  }
  return `${path}Z`;
}

function polygonIconPoints(edges: number, cx: number, cy: number, radius: number) {
  const count = Math.max(3, Math.min(64, edges));
  const points: string[] = [];
  for (let i = 0; i < count; i++) {
    const angle = -Math.PI / 2 + (i / count) * Math.PI * 2;
    points.push(`${(cx + Math.cos(angle) * radius).toFixed(2)},${(cy + Math.sin(angle) * radius).toFixed(2)}`);
  }
  return points.join(' ');
}

function symbolicIconPath(shape: UIState['particleShape'], cx: number, cy: number, size: number) {
  const radii =
    shape === 'kan-g3'
      ? KAN_G3_RADII
      : shape === 'kan-g5'
        ? KAN_G5_RADII
        : KAN_G1_RADII;
  const maxRadius = Math.max(...radii);
  const points: string[] = [];
  for (let i = 0; i < radii.length; i++) {
    const angle = (i / radii.length) * Math.PI * 2;
    const scaled = (radii[i] / maxRadius) * size;
    const x = cx + Math.cos(angle) * scaled;
    const y = cy + Math.sin(angle) * scaled;
    points.push(`${i === 0 ? 'M' : 'L'}${x.toFixed(2)} ${y.toFixed(2)}`);
  }
  return `${points.join(' ')} Z`;
}

function particleLabel(shape: UIState['particleShape']) {
  if (shape === 'polygon') return `${Math.round(clamp(uiState.polygonEdges, 3, 64))}-gon`;
  if (shape === 'kan-g1') return 'Symbolic G1';
  if (shape === 'kan-g3') return 'Symbolic G3';
  if (shape === 'kan-g5') return 'Symbolic G5';
  if (shape === 'superellipse') return 'Superellipse';
  if (shape === 'ellipse') return 'Ellipse';
  return 'Sphere';
}

function drawIcon(tool: Tool) {
  const geometry =
    tool === 'pen-rect'
      ? '<rect x="6.8" y="34" width="20" height="9" rx="1.2"></rect>'
      : tool === 'pen-circle'
        ? '<circle cx="17" cy="39" r="7"></circle>'
        : tool === 'pen-tri'
          ? '<path d="M17 32.5L29.5 44H5Z"></path>'
          : '<path d="M6.5 40h21.5"></path>';
  return iconSvg(`
    <g fill="none" stroke="currentColor" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round">
      ${geometry}
      <path d="M19 24.5L34.8 8.7L41.2 15.1L25.4 30.9H19Z" fill="rgba(238,246,251,0.08)"></path>
      <path d="M34.8 8.7L37.8 5.7L44.2 12.1L41.2 15.1"></path>
      <path d="M19 24.5l6.4 6.4"></path>
    </g>`);
}

function drawActionLabel(tool: Tool) {
  const labels: Partial<Record<Tool, string>> = {
    'pen-line': 'Add line wall',
    'pen-rect': 'Add rectangle wall',
    'pen-circle': 'Add circle wall',
    'pen-tri': 'Add triangle wall',
  };
  return labels[tool] ?? 'Add wall';
}

function dragIcon(tool: Tool) {
  const object =
    tool === 'drag-wall'
      ? '<path d="M26.5 11h16" stroke="currentColor" stroke-width="5" stroke-linecap="round"></path>'
      : '<circle cx="34.5" cy="13.5" r="7.2" fill="rgba(124,255,91,0.18)" stroke="currentColor" stroke-width="3.2"></circle>';
  return iconSvg(`
    ${object}
    <g fill="rgba(238,246,251,0.08)" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round">
      <path d="M13.5 27V12.3a2.5 2.5 0 0 1 5 0v12"></path>
      <path d="M18.5 24.2V10.8a2.5 2.5 0 0 1 5 0v14.4"></path>
      <path d="M23.5 24.9V13.1a2.5 2.5 0 0 1 5 0v14.2"></path>
      <path d="M28.5 27.4v-8.3a2.5 2.5 0 0 1 5 0v14.1c0 7.1-4.3 11.1-11.4 11.1h-1.5c-5.8 0-9.2-2.5-12.3-7.8l-2.6-4.5a2.8 2.8 0 0 1 4.8-2.9l2.5 3.7"></path>
    </g>`);
}

function deleteIcon() {
  return iconSvg(`
    <g fill="none" stroke="currentColor" stroke-width="3.6" stroke-linecap="round">
      <circle cx="24" cy="24" r="16.2"></circle>
      <path d="M18 18l12 12"></path>
      <path d="M30 18L18 30"></path>
    </g>`);
}

function networkIcon() {
  return iconSvg(`
    <g fill="none" stroke-linecap="round" stroke-linejoin="round">
      <path class="network-edge edge-a" d="M13 16L25 10L36 18" stroke="currentColor" stroke-width="4"></path>
      <path class="network-edge edge-b" d="M13 16L20 33L36 18" stroke="currentColor" stroke-width="4"></path>
      <path class="network-edge edge-c" d="M20 33L34 36" stroke="currentColor" stroke-width="4"></path>
      <circle class="network-node" cx="13" cy="16" r="4.2" fill="currentColor"></circle>
      <circle class="network-node" cx="25" cy="10" r="4.2" fill="currentColor"></circle>
      <circle class="network-node" cx="36" cy="18" r="4.2" fill="currentColor"></circle>
      <circle class="network-node" cx="20" cy="33" r="4.2" fill="currentColor"></circle>
      <circle class="network-node" cx="34" cy="36" r="4.2" fill="currentColor"></circle>
    </g>`);
}

function syncPlaybackButtons() {
  setIconButton(playBtn, paused ? 'Run simulation' : 'Pause simulation', paused ? ICON_PLAY : ICON_PAUSE);
  setIconButton(stepBtn, 'Step simulation', ICON_STEP);
  stepBtn.disabled = !paused;
  updateTopControlsHideOffset();
}

function syncPanelToggle() {
  if (panelHidden) panelHideEdge = nearestEdge(uiRoot.getBoundingClientRect());
  document.body.classList.toggle('panel-hidden', panelHidden);
  applyFloatingPanelState(uiRoot, panelToggleBtn, panelHideEdge, panelHidden, 'controls');
  if (!panelHidden) window.setTimeout(() => applyFloatingPanelState(uiRoot, panelToggleBtn, panelHideEdge, false, 'controls'), 190);
  panelToggleBtn.setAttribute('aria-expanded', panelHidden ? 'false' : 'true');
}

function syncTopControlsToggle() {
  if (topControlsHidden) topHideEdge = nearestEdge(topControls.getBoundingClientRect());
  document.body.classList.toggle('top-hidden', topControlsHidden);
  applyFloatingPanelState(topControls, topToggleBtn, topHideEdge, topControlsHidden, 'top');
  topToggleBtn.setAttribute('aria-expanded', topControlsHidden ? 'false' : 'true');
}

function makeFloatingPanel(panel: HTMLElement, toggle: HTMLButtonElement, kind: 'controls' | 'top') {
  const handle = toggle;
  let pointerId = -1;
  let startX = 0;
  let startY = 0;
  let startLeft = 0;
  let startTop = 0;

  handle.addEventListener('pointerdown', (event) => {
    if (event.button !== 1) return;
    pointerId = event.pointerId;
    if (kind === 'controls') {
      panelHidden = false;
      document.body.classList.remove('panel-hidden');
    } else {
      topControlsHidden = false;
      document.body.classList.remove('top-hidden');
    }
    panel.style.transition = 'none';
    toggle.style.transition = 'none';
    const rect = panelLayoutRect(panel);
    startX = event.clientX;
    startY = event.clientY;
    startLeft = rect.left;
    startTop = rect.top;
    try {
      handle.setPointerCapture(event.pointerId);
    } catch {
      // Synthetic pointer tests and a few browsers can miss capture for middle-button drags.
    }
    applyFloatingPanelState(panel, toggle, nearestEdge(rect), false, kind);
    event.preventDefault();
  });

  handle.addEventListener('pointermove', (event) => {
    if (event.pointerId !== pointerId) return;
    const rect = panel.getBoundingClientRect();
    const nextLeft = clamp(startLeft + event.clientX - startX, 0, Math.max(0, window.innerWidth - rect.width));
    const nextTop = clamp(startTop + event.clientY - startY, 0, Math.max(0, window.innerHeight - rect.height));
    panel.style.left = `${nextLeft}px`;
    panel.style.top = `${nextTop}px`;
    applyFloatingPanelState(panel, toggle, nearestEdge(panel.getBoundingClientRect()), false, kind);
    event.preventDefault();
  });

  const stopDrag = (event: PointerEvent) => {
    if (event.pointerId !== pointerId) return;
    pointerId = -1;
    try {
      if (handle.hasPointerCapture(event.pointerId)) handle.releasePointerCapture(event.pointerId);
    } catch {
      // Capture may already be gone after synthetic or cancelled drags.
    }
    panel.style.transition = '';
    toggle.style.transition = '';
    if (kind === 'controls') syncPanelToggle();
    else syncTopControlsToggle();
    event.preventDefault();
  };
  handle.addEventListener('auxclick', (event) => {
    if (event.button === 1) event.preventDefault();
  });
  handle.addEventListener('pointerup', stopDrag);
  handle.addEventListener('pointercancel', stopDrag);
  applyFloatingPanelState(panel, toggle, nearestEdge(panel.getBoundingClientRect()), false, kind);
}

function nearestEdge(rect: RectLike): Edge {
  return rect.left + rect.width * 0.5 > window.innerWidth * 0.5 ? 'right' : 'left';
}

function applyFloatingPanelState(panel: HTMLElement, toggle: HTMLButtonElement, edge: Edge, hidden: boolean, kind: 'controls' | 'top') {
  const rect = kind === 'controls' ? panelLayoutRect(panel) : panel.getBoundingClientRect();
  const panelLabel = kind === 'controls' ? 'controls panel' : 'top controls';
  setIconButton(
    toggle,
    hidden ? `Show ${panelLabel}` : `Hide ${panelLabel}`,
    collapseIcon(collapseDirection(edge, hidden)),
  );
  if (kind === 'controls') {
    const visibleOffset = 6;
    const visibleToggleLeft = edge === 'right' ? rect.left - toggle.offsetWidth - visibleOffset : rect.right + visibleOffset;
    const hiddenToggleLeft = edge === 'right' ? window.innerWidth - toggle.offsetWidth : 0;
    const toggleLeft = hidden ? hiddenToggleLeft : visibleToggleLeft;
    const toggleTop = clamp(rect.top, 0, window.innerHeight - toggle.offsetHeight);
    toggle.style.left = `${clamp(toggleLeft, 0, Math.max(0, window.innerWidth - toggle.offsetWidth))}px`;
    toggle.style.top = `${toggleTop}px`;
    toggle.style.borderRadius = edge === 'right' ? '12px 0 0 12px' : '0 12px 12px 0';
    panel.style.setProperty('--controls-hidden-transform', hiddenTransform(edge, rect, kind, toggle.offsetWidth || 24));
  } else {
    toggle.style.order = edge === 'right' ? '-1' : '99';
    toggle.style.borderRadius = edge === 'right' ? '12px 0 0 12px' : '0 12px 12px 0';
    panel.style.setProperty('--top-hidden-transform', hiddenTransform(edge, rect, kind, toggle.offsetWidth || 24));
  }
}

function panelLayoutRect(panel: HTMLElement): RectLike {
  const left = panel.offsetLeft;
  const top = panel.offsetTop;
  const width = panel.offsetWidth;
  const height = panel.offsetHeight;
  return { left, top, width, height, right: left + width };
}

function hiddenTransform(edge: Edge, rect: RectLike, kind: 'controls' | 'top', toggleWidth: number) {
  const remaining = kind === 'top' ? Math.max(24, toggleWidth + 4) : -8;
  if (edge === 'right') return `translateX(${window.innerWidth - rect.left - remaining}px)`;
  return `translateX(${-rect.right + remaining}px)`;
}

function collapseDirection(edge: Edge, hidden: boolean): 'left' | 'right' {
  if (hidden) return edge === 'right' ? 'left' : 'right';
  return edge === 'right' ? 'right' : 'left';
}

function collapseIcon(direction: 'left' | 'right') {
  const path = direction === 'left' ? 'M30 8L18 24L30 40' : 'M18 8L30 24L18 40';
  return iconSvg(`
    <path d="${path}" fill="none" stroke="currentColor" stroke-width="6" stroke-linecap="round" stroke-linejoin="round"></path>
  `);
}

async function toggleFullscreen() {
  try {
    if (document.fullscreenElement) {
      await document.exitFullscreen();
    } else {
      await document.documentElement.requestFullscreen();
    }
  } catch (error) {
    console.warn('[Fullscreen] Toggle failed:', error);
  }
  syncFullscreenButton();
  resize();
}

function syncFullscreenButton() {
  const active = !!document.fullscreenElement;
  setIconButton(fullscreenBtn, active ? 'Exit fullscreen' : 'Enter fullscreen', active ? ICON_FULLSCREEN_EXIT : ICON_FULLSCREEN_ENTER);
  fullscreenBtn.classList.toggle('active', active);
  updateTopControlsHideOffset();
}

function updateTopControlsHideOffset() {
  const leftInset = window.innerWidth <= 430 ? 8 : 12;
  const toggleWidth = topToggleBtn.offsetWidth || 24;
  const trayWidth = topControls.offsetWidth || 0;
  const shift = -(Math.max(0, trayWidth - toggleWidth) + leftInset);
  topControls.style.setProperty('--top-hide-shift', `${shift}px`);
}

function setTool(tool: Tool) {
  currentTool = tool;
  if (tool !== 'drag-wall') wallDrag = null;
  if (tool === 'pen-line' || tool === 'pen-rect' || tool === 'pen-circle' || tool === 'pen-tri') lastDrawTool = tool;
  if (tool === 'drag-particle' || tool === 'drag-wall') lastDragTool = tool;
  if (tool === 'del-wall' || tool === 'del-particle') lastDeleteTool = tool;
  for (const button of Array.from(document.querySelectorAll('#toolbar [data-tool]')) as HTMLButtonElement[]) {
    button.classList.toggle('active', button.dataset.tool === tool);
  }
  syncToolSummaries();
  hint.textContent = '';
}

function eventToPixels(e: PointerEvent): [number, number] {
  const dpr = devicePixelRatio || 1;
  return [e.clientX * dpr, e.clientY * dpr];
}

function longEnough(x0: number, y0: number, x1: number, y1: number) {
  return Math.hypot(x1 - x0, y1 - y0) >= 6 * (devicePixelRatio || 1);
}

function toolLabel(tool: Tool) {
  const labels: Record<Tool, string> = {
    gen: 'Gen',
    'drag-particle': 'Drag Particle',
    'drag-wall': 'Drag Wall',
    'pen-line': 'Line',
    'pen-rect': 'Rectangle',
    'pen-circle': 'Circle',
    'pen-tri': 'Triangle',
    'del-wall': 'Delete Wall',
    'del-particle': 'Delete Particle',
  };
  return labels[tool];
}

function toolHint(tool: Tool) {
  const hints: Record<Tool, string> = {
    gen: 'Generator: click to add one particle, drag to throw it.',
    'drag-particle': 'Drag particle: drag particles directly. Shortcut H.',
    'drag-wall': 'Drag wall: drag a generated wall shape directly. Shortcut W.',
    'pen-line': 'Line tool: drag to place a wall segment. Shortcut L.',
    'pen-rect': 'Rect tool: drag to place a box. Shortcut R.',
    'pen-circle': 'Circle tool: drag from the center to set radius. Shortcut C.',
    'pen-tri': 'Triangle tool: drag to size an equilateral triangle. Shortcut T.',
    'del-wall': 'Delete wall: click near a wall segment to remove it. Shortcut X.',
    'del-particle': 'Delete particle: tap a particle to remove it. Shortcut Z.',
  };
  return `${hints[tool]} Space toggles pause, period steps one frame.`;
}

function syncToolSummaries() {
  genSummaryBtn.classList.toggle('active', currentTool === 'gen');
  setIconButton(genSummaryBtn, `Generate ${particleLabel(uiState.particleShape)}`, particleIcon(uiState.particleShape));
  for (const button of Array.from(document.querySelectorAll('#toolbar [data-gen-shape]')) as HTMLButtonElement[]) {
    button.classList.toggle('active', button.dataset.genShape === uiState.particleShape);
  }
  dragSummaryBtn.classList.toggle('active', currentTool === 'drag-particle' || currentTool === 'drag-wall');
  setIconButton(dragSummaryBtn, toolLabel(lastDragTool), dragIcon(lastDragTool));
  drawSummaryBtn.classList.toggle(
    'active',
    currentTool === 'pen-line' || currentTool === 'pen-rect' || currentTool === 'pen-circle' || currentTool === 'pen-tri',
  );
  setIconButton(drawSummaryBtn, drawActionLabel(lastDrawTool), drawIcon(lastDrawTool));
  delSummaryBtn.classList.toggle('active', currentTool === 'del-wall' || currentTool === 'del-particle');
  setIconButton(delSummaryBtn, toolLabel(lastDeleteTool), deleteIcon());
  syncContactNetworkButton();
  updateTopControlsHideOffset();
}

function syncContactNetworkButton() {
  contactNetworkBtn.classList.toggle('active', uiState.forceChainsEnabled);
  setIconButton(
    contactNetworkBtn,
    uiState.forceChainsEnabled ? 'Hide contact network' : 'Show contact network',
    networkIcon(),
  );
}

function closeMenu(id: string) {
  const menu = document.getElementById(id);
  if (menu instanceof HTMLDetailsElement) menu.open = false;
}

if (import.meta.env.DEV) {
  (window as unknown as {
    __interdemDebug?: {
      runSteps(count: number): Promise<{
        simTime: number;
        particles: number;
        contacts: number;
        postVariable: string;
        postPlot: string;
      }>;
    };
  }).__interdemDebug = {
    async runSteps(count: number) {
      const steps = Math.max(0, Math.min(200000, Math.floor(count)));
      const wasPaused = paused;
      paused = true;
      for (let i = 0; i < steps; i++) {
        advancePresetScenario();
        advanceWallMotions();
        alignActiveShearScenario();
        advanceFactories();
        sim.step();
        applySettlingFluidCoupling(params.dt);
        advanceCfdCoupling(params.dt);
        applyParticleSinks();
        simTime += params.dt;
      }
      paused = wasPaused;
      accumulator = 0;
      updatePostProcessing(true);
      ui.sync();
      return {
        simTime,
        particles: sim.n,
        contacts: sim.contactCount,
        postVariable: uiState.postVariable,
        postPlot: uiState.postPlot,
      };
    },
  };
}
