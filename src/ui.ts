import type { CFDDragLaw, CFDSolverMode, CFDView, HydraulicBoundaryType } from './cfd';
import type { ContactAlgorithm, ContactModel, ParticleShape } from './sim';

type MotionMode = 'idle' | 'running' | 'paused';
type LayerId = 'dem' | 'env' | 'cfd' | 'post';

export interface UIState {
  particleShape: ParticleShape;
  spawnParticleShape: ParticleShape;
  symbolicParticleShape: ParticleShape;
  contactModel: ContactModel;
  contactAlgorithm: ContactAlgorithm;
  particleDensity: number;
  superellipsePower: number;
  polygonEdges: number;
  useOrientationCache: boolean;
  localCpuThreads: number;
  useWebGpuSimulation: boolean;
  remoteComputeUrl: string;
  cfdEnabled: boolean;
  cfdVofEnabled: boolean;
  cfdView: CFDView;
  cfdOpacity: number;
  cfdGridSize: number;
  cfdDensity: number;
  cfdBuoyancy: boolean;
  cfdViscosity: number;
  cfdDrag: number;
  cfdWaterLevel: number;
  cfdSurfaceTension: number;
  cfdInterfaceSharpness: number;
  cfdTimeStepRatio: number;
  cfdSolverMode: CFDSolverMode;
  cfdDragLaw: CFDDragLaw;
  cfdPressureIterations: number;
  cfdCouplingStrength: number;
  cfdHydraulicType: HydraulicBoundaryType;
  cfdHydraulicValue: number;
  cfdHydraulicDirX: number;
  cfdHydraulicDirY: number;
  cfdHydraulicAlpha: number;
  cfdLeftType: HydraulicBoundaryType;
  cfdLeftValue: number;
  cfdLeftDirX: number;
  cfdLeftDirY: number;
  cfdLeftAlpha: number;
  cfdRightType: HydraulicBoundaryType;
  cfdRightValue: number;
  cfdRightDirX: number;
  cfdRightDirY: number;
  cfdRightAlpha: number;
  cfdTopType: HydraulicBoundaryType;
  cfdTopValue: number;
  cfdTopDirX: number;
  cfdTopDirY: number;
  cfdTopAlpha: number;
  cfdBottomType: HydraulicBoundaryType;
  cfdBottomValue: number;
  cfdBottomDirX: number;
  cfdBottomDirY: number;
  cfdBottomAlpha: number;
  gravityControlMode: 'manual' | 'device';
  wallMotionSpeed: number;
  wallMotionDirX: number;
  wallMotionDirY: number;
  wallRotationSpeed: number;
  wallRotationDir: 'cw' | 'ccw';
  wallRotationPivotX: number;
  wallRotationPivotY: number;
  factoryRate: number;
  factorySpeed: number;
  factoryDirX: number;
  factoryDirY: number;
  kn: number;
  kt: number;
  jkrSurfaceEnergy: number;
  knw: number;
  ktw: number;
  mu: number;
  muw: number;
  e: number;
  ew: number;
  g: number;
  gravityDirX: number;
  gravityDirY: number;
  damp: number;
  rollingDrag: number;
  dt: number;
  substeps: number;
  cell: number;
  maxSpeed: number;
  wallRadius: number;
  spawnCount: number;
  radius: number;
  radiusJitter: number;
  filled: boolean;
  fill: string;
  stroke: string;
  strokeW: number;
  postVariable: PostVariable;
  postPlot: PostPlotMode;
  postWindow: number;
  postExpandedView: boolean;
  forceChainsEnabled: boolean;
  forceChainWallContacts: boolean;
  forceChainHideParticles: boolean;
  forceChainScale: number;
  forceChainMinForce: number;
  forceChainMaxForce: number;
  forceChainMaxWidth: number;
  forceChainOpacity: number;
  forceChainValue: ForceChainValue;
  forceChainColorMap: ForceChainColorMap;
  forceChainCustomColor: string;
  pythonScript: string;
  pythonPreset: PythonPreset;
}

export type PostVariable =
  | 'particle-speed'
  | 'particle-force'
  | 'kinetic-energy'
  | 'contact-force'
  | 'fluid-interaction'
  | 'contact-count'
  | 'particle-count'
  | 'total-contacts'
  | 'shear-strain'
  | 'shear-displacement'
  | 'shear-stress'
  | 'normal-load'
  | 'normal-stress'
  | 'settling-speed'
  | 'settling-speed-error'
  | 'drag-force'
  | 'reference-terminal-speed'
  | 'reference-drag-force'
  | 'settling-reynolds'
  | 'settling-cd';
export type PostPlotMode = 'timeseries' | 'distribution' | 'stress-strain';
export type ForceChainValue = 'total' | 'normal' | 'tangential';
export type ForceChainColorMap = 'viridis' | 'plasma' | 'turbo' | 'fixed';
export type PythonPreset = 'custom' | 'shear-test' | 'hopper-discharge' | 'settling-water';

const DT_MIN_SECONDS = 0.000001;
const DT_MAX_SECONDS = 0.1;
const DT_MIN_MS = DT_MIN_SECONDS * 1000;
const DT_MAX_MS = DT_MAX_SECONDS * 1000;

export interface UIPostProcessingData {
  time: number;
  variable: PostVariable;
  plot: PostPlotMode;
  values: number[];
  series: Array<{ time: number; mean: number; min: number; max: number }>;
  stressStrain: Array<{ strain: number; stress: number; normalStress: number }>;
  label: string;
  unit: string;
}

export interface UIStats {
  particles: number;
  walls: number;
  contacts: number;
  workers: string;
  compute: string;
  fluid: string;
  fps: number;
  simTime: number;
  tool: string;
  selectedWall: string;
  wallMotion: string;
}

export interface UIWallMotionStatus {
  selectedGroup: number;
  selectionMode: 'none' | 'dynamic-wall' | 'factory' | 'sink';
  linearMode: MotionMode;
  rotationMode: MotionMode;
  factoryMode: MotionMode;
  sinkMode: MotionMode;
  canFactory: boolean;
  canSink: boolean;
  selectedCount: number;
}

export interface UIActions {
  onWallMotionToggle(): void;
  onWallRotationToggle(): void;
  onFactoryToggle(): void;
  onSinkToggle(): void;
  onSelectDynamicWall(): void;
  onSelectFactory(): void;
  onSelectSink(): void;
  onDeviceGravityToggle(): void;
  onRemoteComputeToggle(): void;
  onApplyHydraulicBoundary(): void;
  onClearHydraulicBoundary(): void;
  onPostRefresh(): void;
  onPostClear(): void;
  onPythonRun(script: string): void;
  onPythonClear(): void;
  onExportSnapshot(): void;
  onPythonPreset(preset: PythonPreset): void;
}

export interface UIDeviceGravityStatus {
  supported: boolean;
  active: boolean;
  permission: 'unknown' | 'granted' | 'denied' | 'unavailable';
  message: string;
}

export interface UIRemoteComputeStatus {
  enabled: boolean;
  connected: boolean;
  label: string;
  message: string;
  endpoint: string;
  roundTripMs: number | null;
}

export interface UIBindings {
  setStats(stats: UIStats): void;
  setWallMotionStatus(status: UIWallMotionStatus): void;
  setDeviceGravityStatus(status: UIDeviceGravityStatus): void;
  setRemoteComputeStatus(status: UIRemoteComputeStatus): void;
  setPostProcessingData(data: UIPostProcessingData): void;
  sync(): void;
}

export function mountUI(root: HTMLElement, state: UIState, onChange: () => void, actions: UIActions): UIBindings {
  root.innerHTML = '';

  const syncers: Array<() => void> = [];
  const syncAll = () => syncers.forEach((sync) => sync());
  const statEls = new Map<keyof UIStats, HTMLSpanElement>();
  let postCanvas: HTMLCanvasElement | null = null;
  let postWindow: HTMLDivElement | null = null;
  let postWindowCanvas: HTMLCanvasElement | null = null;
  let postNote: HTMLDivElement | null = null;
  let wallMotionStatus: UIWallMotionStatus = {
    selectedGroup: -1,
    selectionMode: 'none',
    linearMode: 'idle',
    rotationMode: 'idle',
    factoryMode: 'idle',
    sinkMode: 'idle',
    canFactory: false,
    canSink: false,
    selectedCount: 0,
  };
  let deviceGravityStatus: UIDeviceGravityStatus = {
    supported: false,
    active: false,
    permission: 'unavailable',
    message: 'Gravity sensor input is unavailable in this browser.',
  };
  let remoteComputeStatus: UIRemoteComputeStatus = {
    enabled: false,
    connected: false,
    label: 'Local',
    message: 'Remote compute is off. Local browser physics is active.',
    endpoint: '',
    roundTripMs: null,
  };

  const panel = document.createElement('div');
  panel.className = 'ui-panel';
  root.appendChild(panel);

  const title = document.createElement('div');
  title.className = 'ui-title';
  panel.appendChild(title);

  const demLayer = makeLayer('dem', 'DEM');
  const envLayer = makeLayer('env', 'ENV');
  const cfdLayer = makeLayer('cfd', 'CFD');
  const postLayer = makeLayer('post', 'Post');
  panel.appendChild(demLayer.body);
  panel.appendChild(envLayer.body);
  panel.appendChild(cfdLayer.body);
  panel.appendChild(postLayer.body);
  setActiveLayer('dem');

  const statsSection = makeSection('Status');
  demLayer.body.appendChild(statsSection.wrap);
  const statsGrid = document.createElement('div');
  statsGrid.className = 'ui-stats-grid';
  statsSection.body.appendChild(statsGrid);
  makeStat(statsGrid, 'Particles', 'particles');
  makeStat(statsGrid, 'Walls', 'walls');
  makeStat(statsGrid, 'Contacts', 'contacts');
  makeStat(statsGrid, 'CPUs', 'workers');
  makeStat(statsGrid, 'Compute', 'compute');
  makeStat(statsGrid, 'Fluid', 'fluid');
  makeStat(statsGrid, 'FPS', 'fps');
  makeStat(statsGrid, 'Sim time', 'simTime');
  makeStat(statsGrid, 'Tool', 'tool');
  makeStat(statsGrid, 'Selected wall', 'selectedWall');
  makeStat(statsGrid, 'Wall motion', 'wallMotion');

  makeSubheading(statsSection.body, 'Acceleration');
  mkRange(statsSection.body, 'CPU threads', 1, maxUiThreads(), 1, 'localCpuThreads', formatInteger);
  mkCheck(statsSection.body, 'WebGPU simulation', 'useWebGpuSimulation');

  const contactSection = makeSection('Contact Model & Algorithm');
  demLayer.body.appendChild(contactSection.wrap);
  mkSelect(contactSection.body, 'Model', 'contactModel', [
    { label: 'Linear spring', value: 'linear' },
    { label: 'Hertz-Mindlin', value: 'hertz-mindlin' },
    { label: 'Hertz-Mindlin JKR', value: 'hertz-mindlin-jkr' },
  ]);
  mkSelect(contactSection.body, 'Contact algorithm', 'contactAlgorithm', [
    { label: 'Symbolic gradient projection', value: 'symbolic-gradient' },
    { label: 'Auto adaptive', value: 'auto' },
    { label: 'Support manifold', value: 'support-manifold' },
  ]);
  mkRange(contactSection.body, 'kn', 1e4, 2e7, 1e4, 'kn', formatCompact);
  mkRange(contactSection.body, 'kt', 1e4, 2e7, 1e4, 'kt', formatCompact);
  mkRange(contactSection.body, 'JKR surface energy', 0, 5000, 10, 'jkrSurfaceEnergy', formatCompact);
  mkRange(contactSection.body, 'kn wall', 1e4, 2e7, 1e4, 'knw', formatCompact);
  mkRange(contactSection.body, 'kt wall', 1e4, 2e7, 1e4, 'ktw', formatCompact);
  mkRange(contactSection.body, 'Restitution', 0.02, 0.95, 0.01, 'e', formatFixed2);
  mkRange(contactSection.body, 'Restitution wall', 0.02, 0.95, 0.01, 'ew', formatFixed2);
  mkRange(contactSection.body, 'mu', 0.0, 3.0, 0.01, 'mu', formatFixed2);
  mkRange(contactSection.body, 'mu wall', 0.0, 3.0, 0.01, 'muw', formatFixed2);
  mkRange(contactSection.body, 'Damping', 0.0, 4.0, 0.05, 'damp', formatFixed2);
  mkRange(contactSection.body, 'Rolling resistance', 0.0, 2.0, 0.02, 'rollingDrag', formatFixed2);
  mkRange(contactSection.body, 'Wall radius', 0, 12, 0.5, 'wallRadius', formatFixed1);

  const steppingSection = makeSection('Stepping');
  demLayer.body.appendChild(steppingSection.wrap);
  mkTimestepControl(steppingSection.body, 'dt', 'dt');
  mkRange(steppingSection.body, 'Substeps', 1, 12, 1, 'substeps', formatInteger);
  mkRange(steppingSection.body, 'Cell size', 16, 96, 1, 'cell', formatInteger);
  mkRange(steppingSection.body, 'Max speed', 200, 4000, 50, 'maxSpeed', formatInteger);
  mkCheck(steppingSection.body, 'Cache 2D orientation', 'useOrientationCache');
  const steppingHealthNote = document.createElement('div');
  steppingHealthNote.className = 'ui-note';
  steppingSection.body.appendChild(steppingHealthNote);
  syncers.push(() => {
    steppingHealthNote.textContent = steppingHealthText(state);
  });

  const generatorSection = makeSection('Generator / Spawn');
  demLayer.body.appendChild(generatorSection.wrap);
  mkSelect(generatorSection.body, 'Gen particle shape', 'particleShape', [
    { label: 'Sphere', value: 'sphere' },
    { label: 'Ellipse', value: 'ellipse' },
    { label: 'Superellipse', value: 'superellipse' },
    { label: 'Polygon', value: 'polygon' },
  ]);
  mkSelect(generatorSection.body, 'Spawn default shape', 'spawnParticleShape', [
    { label: 'Sphere', value: 'sphere' },
    { label: 'Ellipse', value: 'ellipse' },
    { label: 'Superellipse', value: 'superellipse' },
    { label: 'Polygon', value: 'polygon' },
  ]);
  mkSelect(generatorSection.body, 'Symbolic', 'symbolicParticleShape', [
    { label: 'Symbolic G1', value: 'kan-g1' },
    { label: 'Symbolic G3', value: 'kan-g3' },
    { label: 'Symbolic G5', value: 'kan-g5' },
  ]);
  mkRange(generatorSection.body, 'Superellipse power', 1.1, 8, 0.1, 'superellipsePower', formatFixed1, false);
  mkRangeWithNumber(generatorSection.body, 'Polygon edges', 3, 64, 1, 'polygonEdges', formatInteger);
  mkRange(generatorSection.body, 'Particle density', 0.1, 12, 0.1, 'particleDensity', formatFixed1);
  mkRange(generatorSection.body, 'Spawn count', 1, 400, 1, 'spawnCount', formatInteger);
  mkRange(generatorSection.body, 'Mean radius', 4, 28, 0.5, 'radius', formatFixed1);
  mkRange(generatorSection.body, 'Radius jitter', 0, 0.9, 0.01, 'radiusJitter', formatFixed2);

  const remoteSection = makeSection('Remote Compute');
  demLayer.body.appendChild(remoteSection.wrap);
  mkText(remoteSection.body, 'Remote address', 'remoteComputeUrl', 'blank = this app server');
  const remoteActionRow = document.createElement('div');
  remoteActionRow.className = 'ui-actions';
  remoteSection.body.appendChild(remoteActionRow);
  const remoteBtn = document.createElement('button');
  remoteBtn.type = 'button';
  remoteBtn.className = 'btn secondary';
  remoteBtn.addEventListener('click', () => actions.onRemoteComputeToggle());
  remoteActionRow.appendChild(remoteBtn);
  const remoteNote = document.createElement('div');
  remoteNote.className = 'ui-note';
  remoteSection.body.appendChild(remoteNote);

  const cfdDisplaySection = makeSection('Display');
  cfdLayer.body.appendChild(cfdDisplaySection.wrap);
  mkCheck(cfdDisplaySection.body, 'Enable CFD-DEM', 'cfdEnabled');
  mkSelect(cfdDisplaySection.body, 'Fluid view', 'cfdView', [
    { label: 'None', value: 'none' },
    { label: 'VOF liquid fraction', value: 'vof' },
    { label: 'Fluid speed', value: 'speed' },
    { label: 'Pressure', value: 'pressure' },
    { label: 'Solid fraction', value: 'solid' },
    { label: 'Velocity vectors', value: 'vectors' },
  ]);
  mkRange(cfdDisplaySection.body, 'Overlay opacity', 0, 1, 0.01, 'cfdOpacity', formatFixed2);

  const cfdSolverSection = makeSection('Solver');
  cfdLayer.body.appendChild(cfdSolverSection.wrap);
  mkSelect(cfdSolverSection.body, 'CFD solver', 'cfdSolverMode', [
    { label: 'VOF projection', value: 'vof-projection' },
    { label: 'Darcy porous flow', value: 'darcy-porous' },
    { label: 'LBM relaxation', value: 'lbm-relaxation' },
    { label: 'Resolved LBM 2D', value: 'resolved-lbm2d' },
  ]);
  mkRange(cfdSolverSection.body, 'Grid size', 10, 80, 1, 'cfdGridSize', formatInteger);
  mkRange(cfdSolverSection.body, 'Fluid density', 0.1, 5, 0.1, 'cfdDensity', formatFixed1);
  mkRange(cfdSolverSection.body, 'Viscosity', 0, 60, 1, 'cfdViscosity', formatInteger);
  mkRange(cfdSolverSection.body, 'Pressure iterations', 4, 96, 1, 'cfdPressureIterations', formatInteger);

  const cfdCouplingSection = makeSection('Particle Coupling');
  cfdLayer.body.appendChild(cfdCouplingSection.wrap);
  mkCheck(cfdCouplingSection.body, 'Buoyancy', 'cfdBuoyancy');
  mkSelect(cfdCouplingSection.body, 'Drag law', 'cfdDragLaw', [
    { label: 'Linear coupling', value: 'linear' },
    { label: 'Schiller-Naumann', value: 'schiller-naumann' },
    { label: 'Wen-Yu', value: 'wen-yu' },
    { label: 'Di Felice', value: 'di-felice' },
  ]);
  mkRange(cfdCouplingSection.body, 'Particle drag', 0, 4, 0.02, 'cfdDrag', formatFixed2);
  mkRange(cfdCouplingSection.body, 'Coupling strength', 0, 4, 0.05, 'cfdCouplingStrength', formatFixed2);

  const cfdVofSection = makeSection('VOF Interface');
  cfdLayer.body.appendChild(cfdVofSection.wrap);
  mkCheck(cfdVofSection.body, 'Track VOF interface', 'cfdVofEnabled');
  mkRange(cfdVofSection.body, 'Surface tension', 0, 200, 1, 'cfdSurfaceTension', formatInteger);
  mkRange(cfdVofSection.body, 'Interface sharpening', 0, 1, 0.01, 'cfdInterfaceSharpness', formatFixed2);
  mkRange(cfdVofSection.body, 'Initial liquid level', 0, 1, 0.01, 'cfdWaterLevel', formatFixed2);

  const cfdSteppingSection = makeSection('Stepping');
  cfdLayer.body.appendChild(cfdSteppingSection.wrap);
  mkRangeWithNumber(cfdSteppingSection.body, 'CFD step ratio', 1, 50, 1, 'cfdTimeStepRatio', (value) => `${Math.round(value)} x DEM dt`);

  const cfdGeometrySection = makeSection('Selected Geometry BC');
  cfdLayer.body.appendChild(cfdGeometrySection.wrap);
  mkSelect(cfdGeometrySection.body, 'Geometry BC', 'cfdHydraulicType', hydraulicOptions());
  mkRange(cfdGeometrySection.body, 'BC value', -1000, 1000, 10, 'cfdHydraulicValue', formatInteger);
  mkRange(cfdGeometrySection.body, 'BC direction X', -1, 1, 0.05, 'cfdHydraulicDirX', formatFixed2);
  mkRange(cfdGeometrySection.body, 'BC direction Y', -1, 1, 0.05, 'cfdHydraulicDirY', formatFixed2);
  mkRange(cfdGeometrySection.body, 'BC liquid fraction', 0, 1, 0.01, 'cfdHydraulicAlpha', formatFixed2);
  const hydraulicActionRow = document.createElement('div');
  hydraulicActionRow.className = 'ui-actions';
  cfdGeometrySection.body.appendChild(hydraulicActionRow);
  const applyHydraulicBtn = document.createElement('button');
  applyHydraulicBtn.type = 'button';
  applyHydraulicBtn.className = 'btn secondary';
  applyHydraulicBtn.textContent = 'Apply to Selected Walls';
  applyHydraulicBtn.addEventListener('click', () => actions.onApplyHydraulicBoundary());
  hydraulicActionRow.appendChild(applyHydraulicBtn);
  const clearHydraulicBtn = document.createElement('button');
  clearHydraulicBtn.type = 'button';
  clearHydraulicBtn.className = 'btn secondary';
  clearHydraulicBtn.textContent = 'Clear Selected BC';
  clearHydraulicBtn.addEventListener('click', () => actions.onClearHydraulicBoundary());
  hydraulicActionRow.appendChild(clearHydraulicBtn);
  const cfdWindowSection = makeSection('Window Boundaries');
  cfdLayer.body.appendChild(cfdWindowSection.wrap);
  const boundaryTabs = document.createElement('div');
  boundaryTabs.className = 'ui-boundary-grid';
  cfdWindowSection.body.appendChild(boundaryTabs);
  mkBoundaryControls('Left', 'cfdLeft', boundaryTabs);
  mkBoundaryControls('Right', 'cfdRight', boundaryTabs);
  mkBoundaryControls('Top', 'cfdTop', boundaryTabs);
  mkBoundaryControls('Bottom', 'cfdBottom', boundaryTabs);

  const environmentSection = makeSection('Gravity');
  envLayer.body.appendChild(environmentSection.wrap);
  mkRangeWithNumber(environmentSection.body, 'g', 0, 10000, 10, 'g', formatInteger);
  mkSelect(environmentSection.body, 'Gravity source', 'gravityControlMode', [
    { label: 'Manual', value: 'manual' },
    { label: 'Gravity sensor', value: 'device' },
  ]);
  mkVectorEditor(environmentSection.body, {
    label: 'Gravity direction',
    xKey: 'gravityDirX',
    yKey: 'gravityDirY',
    zeroText: 'Enter a non-zero vector to define gravity direction.',
    unitPrefix: 'Gravity unit direction',
  });

  const deviceGravityRow = document.createElement('div');
  deviceGravityRow.className = 'ui-actions';
  environmentSection.body.appendChild(deviceGravityRow);

  const deviceGravityBtn = document.createElement('button');
  deviceGravityBtn.type = 'button';
  deviceGravityBtn.className = 'btn secondary';
  deviceGravityBtn.addEventListener('click', () => actions.onDeviceGravityToggle());
  deviceGravityRow.appendChild(deviceGravityBtn);

  const deviceGravityNote = document.createElement('div');
  deviceGravityNote.className = 'ui-note';
  environmentSection.body.appendChild(deviceGravityNote);

  const wallMotionSection = makeSection('Wall Functions');
  envLayer.body.appendChild(wallMotionSection.wrap);
  makeSubheading(wallMotionSection.body, 'Wall Kinematics');
  mkRangeWithNumber(wallMotionSection.body, 'Move speed', 0, 2000, 5, 'wallMotionSpeed', formatInteger);
  mkVectorEditor(wallMotionSection.body, {
    label: 'Move direction',
    xKey: 'wallMotionDirX',
    yKey: 'wallMotionDirY',
    zeroText: 'Enter a non-zero vector to define the wall motion direction.',
    unitPrefix: 'Unit direction',
  });
  mkRangeWithNumber(wallMotionSection.body, 'Angular speed', 0, 720, 1, 'wallRotationSpeed', formatDegreesPerSecond);
  mkSelect(wallMotionSection.body, 'Rotation dir', 'wallRotationDir', [
    { label: 'Counterclockwise', value: 'ccw' },
    { label: 'Clockwise', value: 'cw' },
  ]);
  mkRangeWithNumber(wallMotionSection.body, 'Pivot X', 0, 4096, 1, 'wallRotationPivotX', formatInteger);
  mkRangeWithNumber(wallMotionSection.body, 'Pivot Y', 0, 4096, 1, 'wallRotationPivotY', formatInteger);

  const motionActionRow = document.createElement('div');
  motionActionRow.className = 'ui-actions';
  wallMotionSection.body.appendChild(motionActionRow);

  const selectWallBtn = document.createElement('button');
  selectWallBtn.type = 'button';
  selectWallBtn.className = 'btn secondary';
  selectWallBtn.addEventListener('click', () => actions.onSelectDynamicWall());
  motionActionRow.appendChild(selectWallBtn);

  const moveBtn = document.createElement('button');
  moveBtn.type = 'button';
  moveBtn.className = 'btn secondary';
  moveBtn.addEventListener('click', () => actions.onWallMotionToggle());
  motionActionRow.appendChild(moveBtn);

  const rotateBtn = document.createElement('button');
  rotateBtn.type = 'button';
  rotateBtn.className = 'btn secondary';
  rotateBtn.addEventListener('click', () => actions.onWallRotationToggle());
  motionActionRow.appendChild(rotateBtn);

  makeSubheading(wallMotionSection.body, 'Particle Factory');
  mkRangeWithNumber(wallMotionSection.body, 'Factory rate', 0, 400, 1, 'factoryRate', formatRate);
  mkRangeWithNumber(wallMotionSection.body, 'Launch speed', 0, 2000, 5, 'factorySpeed', formatInteger);
  mkVectorEditor(wallMotionSection.body, {
    label: 'Launch direction',
    xKey: 'factoryDirX',
    yKey: 'factoryDirY',
    zeroText: 'Enter a non-zero vector to define the launch direction.',
    unitPrefix: 'Unit direction',
  });

  const factoryActionRow = document.createElement('div');
  factoryActionRow.className = 'ui-actions';
  wallMotionSection.body.appendChild(factoryActionRow);

  const selectFactoryBtn = document.createElement('button');
  selectFactoryBtn.type = 'button';
  selectFactoryBtn.className = 'btn secondary';
  selectFactoryBtn.addEventListener('click', () => actions.onSelectFactory());
  factoryActionRow.appendChild(selectFactoryBtn);

  const factoryBtn = document.createElement('button');
  factoryBtn.type = 'button';
  factoryBtn.className = 'btn secondary';
  factoryBtn.addEventListener('click', () => actions.onFactoryToggle());
  factoryActionRow.appendChild(factoryBtn);

  makeSubheading(wallMotionSection.body, 'Particle Sink');
  const sinkActionRow = document.createElement('div');
  sinkActionRow.className = 'ui-actions';
  wallMotionSection.body.appendChild(sinkActionRow);

  const selectSinkBtn = document.createElement('button');
  selectSinkBtn.type = 'button';
  selectSinkBtn.className = 'btn secondary';
  selectSinkBtn.addEventListener('click', () => actions.onSelectSink());
  sinkActionRow.appendChild(selectSinkBtn);

  const sinkBtn = document.createElement('button');
  sinkBtn.type = 'button';
  sinkBtn.className = 'btn secondary';
  sinkBtn.addEventListener('click', () => actions.onSinkToggle());
  sinkActionRow.appendChild(sinkBtn);

  const postSection = makeSection('Post Processing');
  postLayer.body.appendChild(postSection.wrap);
  mkSelect(postSection.body, 'Variable', 'postVariable', [
    { label: 'Particle velocity', value: 'particle-speed' },
    { label: 'Particle force', value: 'particle-force' },
    { label: 'Kinetic energy', value: 'kinetic-energy' },
    { label: 'Contact force', value: 'contact-force' },
    { label: 'Particle-fluid interaction', value: 'fluid-interaction' },
    { label: 'Contact count', value: 'contact-count' },
    { label: 'Particle number', value: 'particle-count' },
    { label: 'Total contacts', value: 'total-contacts' },
    { label: 'Shear strain', value: 'shear-strain' },
    { label: 'Shear displacement', value: 'shear-displacement' },
    { label: 'Shear stress', value: 'shear-stress' },
    { label: 'Normal load', value: 'normal-load' },
    { label: 'Normal stress', value: 'normal-stress' },
    { label: 'Settling speed', value: 'settling-speed' },
    { label: 'Settling speed error', value: 'settling-speed-error' },
    { label: 'Drag force', value: 'drag-force' },
    { label: 'Reference terminal speed', value: 'reference-terminal-speed' },
    { label: 'Reference drag force', value: 'reference-drag-force' },
    { label: 'Particle Reynolds', value: 'settling-reynolds' },
    { label: 'Drag coefficient', value: 'settling-cd' },
  ]);
  mkSelect(postSection.body, 'Plot', 'postPlot', [
    { label: 'Time series', value: 'timeseries' },
    { label: 'Distribution', value: 'distribution' },
    { label: 'Stress-strain', value: 'stress-strain' },
  ]);
  mkRangeWithNumber(postSection.body, 'History window', 1, 60, 1, 'postWindow', formatSeconds);
  mkCheck(postSection.body, 'Show plot on right side', 'postExpandedView');
  makeSubheading(postSection.body, 'Force Chains');
  mkCheck(postSection.body, 'Show contact network', 'forceChainsEnabled');
  mkCheck(postSection.body, 'Include wall contacts', 'forceChainWallContacts');
  mkCheck(postSection.body, 'Hide contacted particles', 'forceChainHideParticles');
  mkSelect(postSection.body, 'Force value', 'forceChainValue', [
    { label: 'Total force', value: 'total' },
    { label: 'Normal force', value: 'normal' },
    { label: 'Tangential force', value: 'tangential' },
  ]);
  mkSelect(postSection.body, 'Color map', 'forceChainColorMap', [
    { label: 'Viridis', value: 'viridis' },
    { label: 'Plasma', value: 'plasma' },
    { label: 'Turbo', value: 'turbo' },
    { label: 'Fixed color', value: 'fixed' },
  ]);
  mkColor(postSection.body, 'Fixed color', 'forceChainCustomColor');
  mkRange(postSection.body, 'Force scale', 0.25, 4, 0.05, 'forceChainScale', formatFixed2);
  mkRangeWithNumber(postSection.body, 'Force min', 0, 1e10, 1e5, 'forceChainMinForce', formatEngineeringForce);
  mkRangeWithNumber(postSection.body, 'Force max', 1, 1e10, 1e5, 'forceChainMaxForce', formatEngineeringForce);
  mkRange(postSection.body, 'Max thickness', 1, 18, 0.5, 'forceChainMaxWidth', (value) => `${value.toFixed(1)} px`);
  mkRange(postSection.body, 'Opacity', 0.1, 1, 0.05, 'forceChainOpacity', formatFixed2);
  postCanvas = document.createElement('canvas');
  postCanvas.className = 'analysis-canvas';
  postCanvas.width = 560;
  postCanvas.height = 260;
  postSection.body.appendChild(postCanvas);
  postWindow = makePostWindow();
  const postActionRow = document.createElement('div');
  postActionRow.className = 'ui-actions';
  postSection.body.appendChild(postActionRow);
  const postRefreshBtn = document.createElement('button');
  postRefreshBtn.type = 'button';
  postRefreshBtn.className = 'btn secondary';
  postRefreshBtn.textContent = 'Refresh Plot';
  postRefreshBtn.addEventListener('click', () => actions.onPostRefresh());
  postActionRow.appendChild(postRefreshBtn);
  const postClearBtn = document.createElement('button');
  postClearBtn.type = 'button';
  postClearBtn.className = 'btn secondary';
  postClearBtn.textContent = 'Clear History';
  postClearBtn.addEventListener('click', () => actions.onPostClear());
  postActionRow.appendChild(postClearBtn);
  postNote = document.createElement('div');
  postNote.className = 'ui-note';
  postSection.body.appendChild(postNote);

  const pythonSection = makeSection('Python Interface');
  postLayer.body.appendChild(pythonSection.wrap);
  mkSelect(pythonSection.body, 'Preset', 'pythonPreset', [
    { label: 'Custom script', value: 'custom' },
    { label: 'Case 1: shear test', value: 'shear-test' },
    { label: 'Case 2: hopper discharge', value: 'hopper-discharge' },
    { label: 'Case 3: particle settling', value: 'settling-water' },
  ]);
  mkTextArea(
    pythonSection.body,
    'Script',
    'pythonScript',
    "set_dt(0.001)\nset_shape('ellipse')\nspawn(25)\nplot('particle-speed')",
  );
  const pythonFile = document.createElement('input');
  pythonFile.type = 'file';
  pythonFile.accept = '.py,text/x-python,text/plain';
  pythonFile.className = 'ui-file-input';
  pythonFile.addEventListener('change', async () => {
    const file = pythonFile.files?.[0];
    if (!file) return;
    state.pythonScript = await file.text();
    syncers.forEach((sync) => sync());
  });
  pythonSection.body.appendChild(pythonFile);
  const pythonActionRow = document.createElement('div');
  pythonActionRow.className = 'ui-actions';
  pythonSection.body.appendChild(pythonActionRow);
  const pythonRunBtn = document.createElement('button');
  pythonRunBtn.type = 'button';
  pythonRunBtn.className = 'btn secondary';
  pythonRunBtn.textContent = 'Run Script';
  pythonRunBtn.addEventListener('click', () => actions.onPythonRun(state.pythonScript));
  pythonActionRow.appendChild(pythonRunBtn);
  const presetRunBtn = document.createElement('button');
  presetRunBtn.type = 'button';
  presetRunBtn.className = 'btn secondary';
  presetRunBtn.textContent = 'Load Preset';
  presetRunBtn.addEventListener('click', () => actions.onPythonPreset(state.pythonPreset));
  pythonActionRow.appendChild(presetRunBtn);
  const pythonClearBtn = document.createElement('button');
  pythonClearBtn.type = 'button';
  pythonClearBtn.className = 'btn secondary';
  pythonClearBtn.textContent = 'Clear';
  pythonClearBtn.addEventListener('click', () => actions.onPythonClear());
  pythonActionRow.appendChild(pythonClearBtn);
  const snapshotBtn = document.createElement('button');
  snapshotBtn.type = 'button';
  snapshotBtn.className = 'btn secondary';
  snapshotBtn.textContent = 'Export Snapshot';
  snapshotBtn.addEventListener('click', () => actions.onExportSnapshot());
  pythonSection.body.appendChild(snapshotBtn);
  const pythonNote = document.createElement('div');
  pythonNote.className = 'ui-note';
  pythonNote.textContent = 'Browser Python support is a lightweight control layer; upload or paste scripts for local commands and offline post-processing snapshots.';
  pythonSection.body.appendChild(pythonNote);

  const renderSection = makeSection('Rendering');
  envLayer.body.appendChild(renderSection.wrap);
  mkCheck(renderSection.body, 'Filled', 'filled');
  mkColor(renderSection.body, 'Fill', 'fill');
  mkColor(renderSection.body, 'Stroke', 'stroke');
  mkRange(renderSection.body, 'Stroke width', 0.0, 5.0, 0.1, 'strokeW', formatFixed1);

  const syncActionButtons = () => {
    const hasSelection = wallMotionStatus.selectedGroup >= 0 || wallMotionStatus.selectedCount > 0;
    moveBtn.disabled = !hasSelection;
    rotateBtn.disabled = !hasSelection;
    factoryBtn.disabled = !hasSelection || !wallMotionStatus.canFactory;
    sinkBtn.disabled = !hasSelection || !wallMotionStatus.canSink;

    const selectionSuffix = wallMotionStatus.selectedCount > 1 ? ` (${wallMotionStatus.selectedCount})` : '';
    selectWallBtn.textContent =
      wallMotionStatus.selectionMode === 'dynamic-wall' ? 'Click Walls...' : `Select Walls${selectionSuffix}`;
    selectFactoryBtn.textContent =
      wallMotionStatus.selectionMode === 'factory' ? 'Click Geometry...' : `Select Factory${selectionSuffix}`;
    selectSinkBtn.textContent =
      wallMotionStatus.selectionMode === 'sink' ? 'Click Geometry...' : `Select Sink${selectionSuffix}`;

    moveBtn.textContent =
      !hasSelection || wallMotionStatus.linearMode === 'idle'
        ? 'Start Move'
        : wallMotionStatus.linearMode === 'running'
          ? 'Stop Move'
          : 'Resume Move';

    rotateBtn.textContent =
      !hasSelection || wallMotionStatus.rotationMode === 'idle'
        ? 'Start Spin'
        : wallMotionStatus.rotationMode === 'running'
          ? 'Stop Spin'
          : 'Resume Spin';

    factoryBtn.textContent =
      !hasSelection || wallMotionStatus.factoryMode === 'idle'
        ? 'Start Factory'
        : wallMotionStatus.factoryMode === 'running'
          ? 'Pause Factory'
          : 'Resume Factory';

    sinkBtn.textContent =
      !hasSelection || wallMotionStatus.sinkMode === 'idle'
        ? 'Start Sink'
        : wallMotionStatus.sinkMode === 'running'
          ? 'Pause Sink'
          : 'Resume Sink';
  };

  const syncDeviceGravity = () => {
    const usingDevice = state.gravityControlMode === 'device';
    deviceGravityBtn.disabled = !deviceGravityStatus.supported;

    if (!deviceGravityStatus.supported) {
      deviceGravityBtn.textContent = 'Sensor Unavailable';
    } else if (usingDevice && deviceGravityStatus.active) {
      deviceGravityBtn.textContent = 'Gravity Sensor Off';
    } else if (usingDevice && deviceGravityStatus.permission === 'denied') {
      deviceGravityBtn.textContent = 'Gravity Sensor Blocked';
    } else if (usingDevice) {
      deviceGravityBtn.textContent = 'Gravity Sensor Waiting';
    } else if (deviceGravityStatus.permission === 'denied') {
      deviceGravityBtn.textContent = 'Retry Sensor Access';
    } else {
      deviceGravityBtn.textContent = 'Gravity Sensor On';
    }

    deviceGravityNote.textContent = deviceGravityStatus.message;
  };
  const syncRemoteCompute = () => {
    remoteBtn.textContent = remoteComputeStatus.enabled ? 'Disconnect Remote' : 'Connect Remote';
    remoteBtn.className = `btn secondary ${remoteComputeStatus.connected ? 'active' : remoteComputeStatus.enabled ? 'pending' : ''}`;
    const endpoint = remoteComputeStatus.endpoint ? ` Endpoint: ${remoteComputeStatus.endpoint}.` : '';
    const latency =
      remoteComputeStatus.roundTripMs === null ? '' : ` Round trip: ${remoteComputeStatus.roundTripMs.toFixed(0)} ms.`;
    const shortcut = remoteComputeStatus.enabled ? '' : ' Leave the address blank when the app was opened from the compute laptop server.';
    remoteNote.textContent = `${remoteComputeStatus.message}${shortcut}${endpoint}${latency}`;
  };
  syncActionButtons();
  syncDeviceGravity();
  syncRemoteCompute();

  return {
    setStats(stats) {
      updateStat('particles', String(stats.particles));
      updateStat('walls', String(stats.walls));
      updateStat('contacts', String(stats.contacts));
      updateStat('workers', stats.workers);
      updateStat('compute', stats.compute);
      updateStat('fluid', stats.fluid);
      updateStat('fps', `${stats.fps.toFixed(1)}`);
      updateStat('simTime', `${stats.simTime.toFixed(2)} s`);
      updateStat('tool', stats.tool);
      updateStat('selectedWall', stats.selectedWall);
      updateStat('wallMotion', stats.wallMotion);
    },
    setWallMotionStatus(status) {
      wallMotionStatus = status;
      syncActionButtons();
    },
    setDeviceGravityStatus(status) {
      deviceGravityStatus = status;
      syncDeviceGravity();
    },
    setRemoteComputeStatus(status) {
      remoteComputeStatus = status;
      syncRemoteCompute();
    },
    setPostProcessingData(data) {
      drawPostProcessing(data);
    },
    sync() {
      syncers.forEach((sync) => sync());
      syncActionButtons();
      syncDeviceGravity();
      syncRemoteCompute();
    },
  };

  function updateStat(key: keyof UIStats, text: string) {
    statEls.get(key)!.textContent = text;
  }

  function makeLayer(id: LayerId, label: string) {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'ui-tab';
    button.dataset.layer = id;
    button.textContent = label;
    button.addEventListener('click', () => setActiveLayer(id));
    title.appendChild(button);

    const body = document.createElement('div');
    body.className = 'ui-layer';
    body.dataset.layer = id;
    return { button, body };
  }

  function setActiveLayer(id: LayerId) {
    for (const tab of Array.from(title.querySelectorAll('.ui-tab')) as HTMLButtonElement[]) {
      tab.classList.toggle('active', tab.dataset.layer === id);
    }
    for (const layer of Array.from(panel.querySelectorAll('.ui-layer')) as HTMLDivElement[]) {
      layer.hidden = layer.dataset.layer !== id;
    }
  }

  function makeStat(parent: HTMLElement, label: string, key: keyof UIStats) {
    const row = document.createElement('div');
    row.className = 'ui-stat';

    const name = document.createElement('span');
    name.textContent = label;
    row.appendChild(name);

    const value = document.createElement('span');
    value.textContent = '-';
    row.appendChild(value);

    statEls.set(key, value);
    parent.appendChild(row);
  }

  function makeSection(titleText: string) {
    const wrap = document.createElement('details');
    wrap.className = 'ui-section';
    wrap.open = titleText === 'Status';

    const summary = document.createElement('summary');
    summary.textContent = titleText;
    wrap.appendChild(summary);

    const body = document.createElement('div');
    body.className = 'ui-section-body';
    wrap.appendChild(body);

    return { wrap, body };
  }

  function makeSubheading(parent: HTMLElement, text: string) {
    const heading = document.createElement('div');
    heading.className = 'ui-subheading';
    heading.textContent = text;
    parent.appendChild(heading);
  }

  function mkRange(
    parent: HTMLElement,
    label: string,
    min: number,
    max: number,
    step: number,
    key: NumericKey,
    formatter: (value: number) => string,
    showValue = true,
  ) {
    const wrap = document.createElement('label');
    wrap.className = 'ui-field';

    const header = document.createElement('div');
    header.className = 'ui-field-head';
    wrap.appendChild(header);

    const name = document.createElement('span');
    name.textContent = label;
    header.appendChild(name);

    const value = document.createElement('span');
    if (showValue) header.appendChild(value);

    const input = document.createElement('input');
    input.type = 'range';
    input.min = String(min);
    input.max = String(max);
    input.step = String(step);
    wrap.appendChild(input);

    const sync = () => {
      input.value = String(state[key]);
      if (showValue) value.textContent = formatter(state[key]);
    };

    input.addEventListener('input', () => {
      state[key] = parseFloat(input.value);
      sync();
      onChange();
      syncAll();
    });

    syncers.push(sync);
    sync();
    parent.appendChild(wrap);
  }

  function mkRangeWithNumber(
    parent: HTMLElement,
    label: string,
    min: number,
    max: number,
    step: number,
    key: NumericKey,
    formatter: (value: number) => string,
  ) {
    const wrap = document.createElement('div');
    wrap.className = 'ui-field';

    const header = document.createElement('div');
    header.className = 'ui-field-head';
    wrap.appendChild(header);

    const name = document.createElement('span');
    name.textContent = label;
    header.appendChild(name);

    const value = document.createElement('span');
    header.appendChild(value);

    const row = document.createElement('div');
    row.className = 'ui-combo-row';
    wrap.appendChild(row);

    const input = document.createElement('input');
    input.type = 'range';
    input.min = String(min);
    input.max = String(max);
    input.step = String(step);
    row.appendChild(input);

    const numberWrap = document.createElement('label');
    numberWrap.className = 'ui-number';
    row.appendChild(numberWrap);

    const numberLabel = document.createElement('span');
    numberLabel.textContent = 'Value';
    numberWrap.appendChild(numberLabel);

    const numberInput = document.createElement('input');
    numberInput.type = 'number';
    numberInput.min = String(min);
    numberInput.max = String(max);
    numberInput.step = String(step);
    numberWrap.appendChild(numberInput);

    const sync = () => {
      input.value = String(state[key]);
      numberInput.value = String(roundToStep(state[key], step));
      value.textContent = formatter(state[key]);
    };

    input.addEventListener('input', () => {
      state[key] = parseFloat(input.value);
      sync();
      onChange();
      syncAll();
    });

    numberInput.addEventListener('change', () => {
      state[key] = clampNumber(parseFloat(numberInput.value), min, max, step);
      sync();
      onChange();
      syncAll();
    });

    syncers.push(sync);
    sync();
    parent.appendChild(wrap);
  }

  function mkTimestepControl(parent: HTMLElement, label: string, key: 'dt') {
    const wrap = document.createElement('div');
    wrap.className = 'ui-field';

    const header = document.createElement('div');
    header.className = 'ui-field-head';
    wrap.appendChild(header);

    const name = document.createElement('span');
    name.textContent = label;
    header.appendChild(name);

    const value = document.createElement('span');
    value.className = 'ui-dt-readout';
    header.appendChild(value);

    const input = document.createElement('input');
    input.type = 'range';
    input.min = String(Math.log10(DT_MIN_MS));
    input.max = String(Math.log10(DT_MAX_MS));
    input.step = '0.001';
    input.setAttribute('aria-label', 'Timestep in milliseconds');
    wrap.appendChild(input);

    const editRow = document.createElement('div');
    editRow.className = 'ui-dt-edit-row';
    wrap.appendChild(editRow);

    const numberWrap = document.createElement('label');
    numberWrap.className = 'ui-number';
    editRow.appendChild(numberWrap);

    const numberLabel = document.createElement('span');
    numberLabel.textContent = 'Value (ms)';
    numberWrap.appendChild(numberLabel);

    const numberInput = document.createElement('input');
    numberInput.type = 'text';
    numberInput.inputMode = 'decimal';
    numberInput.autocomplete = 'off';
    numberInput.setAttribute('aria-label', 'Timestep value in milliseconds');
    numberWrap.appendChild(numberInput);

    const halfButton = document.createElement('button');
    halfButton.type = 'button';
    halfButton.className = 'btn secondary';
    halfButton.textContent = 'x0.5';
    halfButton.title = 'Halve timestep';
    editRow.appendChild(halfButton);

    const doubleButton = document.createElement('button');
    doubleButton.type = 'button';
    doubleButton.className = 'btn secondary';
    doubleButton.textContent = 'x2';
    doubleButton.title = 'Double timestep';
    editRow.appendChild(doubleButton);

    const clampSeconds = (seconds: number) => {
      if (!Number.isFinite(seconds)) return state[key];
      return Math.min(DT_MAX_SECONDS, Math.max(DT_MIN_SECONDS, seconds));
    };

    const secondsToSlider = (seconds: number) => Math.log10(Math.min(DT_MAX_MS, Math.max(DT_MIN_MS, seconds * 1000)));
    const sliderToSeconds = (slider: number) => 10 ** slider / 1000;

    const commit = (seconds: number) => {
      state[key] = clampSeconds(seconds);
      sync();
      onChange();
      syncAll();
    };

    const commitTextInput = () => {
      const raw = numberInput.value.trim().replace(/ms$/i, '').trim();
      const ms = Number(raw);
      commit(Number.isFinite(ms) ? ms / 1000 : state[key]);
    };

    const sync = () => {
      state[key] = clampSeconds(state[key]);
      input.value = String(secondsToSlider(state[key]));
      numberInput.value = formatTimestepMs(state[key] * 1000);
      value.textContent = formatTimestepSeconds(state[key]);
    };

    input.addEventListener('input', () => {
      commit(sliderToSeconds(parseFloat(input.value)));
    });

    numberInput.addEventListener('change', commitTextInput);
    numberInput.addEventListener('keydown', (event) => {
      if (event.key !== 'Enter') return;
      event.preventDefault();
      commitTextInput();
      numberInput.blur();
    });

    halfButton.addEventListener('click', () => {
      commit(state[key] * 0.5);
    });

    doubleButton.addEventListener('click', () => {
      commit(state[key] * 2);
    });

    syncers.push(sync);
    sync();
    parent.appendChild(wrap);
  }

  function mkVectorEditor(
    parent: HTMLElement,
    config: {
      label: string;
      xKey: VectorKey;
      yKey: VectorKey;
      zeroText: string;
      unitPrefix: string;
    },
  ) {
    const wrap = document.createElement('div');
    wrap.className = 'ui-field';

    const header = document.createElement('div');
    header.className = 'ui-field-head';
    wrap.appendChild(header);

    const name = document.createElement('span');
    name.textContent = config.label;
    header.appendChild(name);

    const value = document.createElement('span');
    header.appendChild(value);

    const grid = document.createElement('div');
    grid.className = 'ui-vector-grid';
    wrap.appendChild(grid);

    const xWrap = document.createElement('label');
    xWrap.className = 'ui-number';
    grid.appendChild(xWrap);
    const xLabel = document.createElement('span');
    xLabel.textContent = 'X';
    xWrap.appendChild(xLabel);
    const xInput = document.createElement('input');
    xInput.type = 'number';
    xInput.step = '0.1';
    xWrap.appendChild(xInput);

    const yWrap = document.createElement('label');
    yWrap.className = 'ui-number';
    grid.appendChild(yWrap);
    const yLabel = document.createElement('span');
    yLabel.textContent = 'Y';
    yWrap.appendChild(yLabel);
    const yInput = document.createElement('input');
    yInput.type = 'number';
    yInput.step = '0.1';
    yWrap.appendChild(yInput);

    const arrowBox = document.createElement('div');
    arrowBox.className = 'ui-arrow-box';
    wrap.appendChild(arrowBox);

    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.setAttribute('viewBox', '0 0 100 100');
    arrowBox.appendChild(svg);

    const circle = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
    circle.setAttribute('cx', '50');
    circle.setAttribute('cy', '50');
    circle.setAttribute('r', '36');
    circle.setAttribute('fill', 'none');
    circle.setAttribute('stroke', '#38536a');
    circle.setAttribute('stroke-width', '2');
    svg.appendChild(circle);

    const axisX = document.createElementNS('http://www.w3.org/2000/svg', 'line');
    axisX.setAttribute('x1', '12');
    axisX.setAttribute('y1', '50');
    axisX.setAttribute('x2', '88');
    axisX.setAttribute('y2', '50');
    axisX.setAttribute('stroke', '#29404f');
    axisX.setAttribute('stroke-width', '1.5');
    svg.appendChild(axisX);

    const axisY = document.createElementNS('http://www.w3.org/2000/svg', 'line');
    axisY.setAttribute('x1', '50');
    axisY.setAttribute('y1', '12');
    axisY.setAttribute('x2', '50');
    axisY.setAttribute('y2', '88');
    axisY.setAttribute('stroke', '#29404f');
    axisY.setAttribute('stroke-width', '1.5');
    svg.appendChild(axisY);

    const arrow = document.createElementNS('http://www.w3.org/2000/svg', 'line');
    arrow.setAttribute('x1', '50');
    arrow.setAttribute('y1', '50');
    arrow.setAttribute('stroke', '#7de5ff');
    arrow.setAttribute('stroke-width', '4');
    arrow.setAttribute('stroke-linecap', 'round');
    svg.appendChild(arrow);

    const arrowHead = document.createElementNS('http://www.w3.org/2000/svg', 'polygon');
    arrowHead.setAttribute('fill', '#7de5ff');
    svg.appendChild(arrowHead);

    const caption = document.createElement('div');
    caption.className = 'ui-arrow-label';
    wrap.appendChild(caption);

    let draggingPointerId = -1;

    const sync = () => {
      const dx = state[config.xKey];
      const dy = state[config.yKey];
      const len = Math.hypot(dx, dy);
      xInput.value = formatInputNumber(dx);
      yInput.value = formatInputNumber(dy);

      if (len <= 1e-9) {
        value.textContent = 'Zero';
        arrow.setAttribute('x2', '50');
        arrow.setAttribute('y2', '50');
        arrowHead.setAttribute('points', '50,50 50,50 50,50');
        caption.textContent = config.zeroText;
        return;
      }

      const nx = dx / len;
      const ny = dy / len;
      const tipX = 50 + nx * 28;
      const tipY = 50 + ny * 28;
      const baseX = 50 + nx * 18;
      const baseY = 50 + ny * 18;
      const sideX = -ny;
      const sideY = nx;

      arrow.setAttribute('x2', `${baseX}`);
      arrow.setAttribute('y2', `${baseY}`);
      arrowHead.setAttribute(
        'points',
        `${tipX},${tipY} ${baseX + sideX * 6},${baseY + sideY * 6} ${baseX - sideX * 6},${baseY - sideY * 6}`,
      );

      value.textContent = `${formatSigned2(dx)}, ${formatSigned2(dy)}`;
      caption.textContent = `${config.unitPrefix} ${formatSigned2(nx)}, ${formatSigned2(ny)}`;
    };

    const onVectorChange = () => {
      state[config.xKey] = sanitizeVectorInput(xInput.value);
      state[config.yKey] = sanitizeVectorInput(yInput.value);
      sync();
      onChange();
    };

    const updateVectorFromPointer = (clientX: number, clientY: number) => {
      const rect = svg.getBoundingClientRect();
      const localX = clientX - (rect.left + rect.width * 0.5);
      const localY = clientY - (rect.top + rect.height * 0.5);
      const len = Math.hypot(localX, localY);
      if (len <= 1e-6) return;

      const magnitude = Math.max(1e-6, Math.hypot(state[config.xKey], state[config.yKey]) || 1);
      state[config.xKey] = (localX / len) * magnitude;
      state[config.yKey] = (localY / len) * magnitude;
      sync();
      onChange();
    };

    svg.addEventListener('pointerdown', (event) => {
      draggingPointerId = event.pointerId;
      arrowBox.classList.add('dragging');
      svg.setPointerCapture(event.pointerId);
      updateVectorFromPointer(event.clientX, event.clientY);
    });

    svg.addEventListener('pointermove', (event) => {
      if (event.pointerId !== draggingPointerId) return;
      updateVectorFromPointer(event.clientX, event.clientY);
    });

    const stopArrowDrag = (event: PointerEvent) => {
      if (event.pointerId !== draggingPointerId) return;
      draggingPointerId = -1;
      arrowBox.classList.remove('dragging');
      if (svg.hasPointerCapture(event.pointerId)) svg.releasePointerCapture(event.pointerId);
    };

    svg.addEventListener('pointerup', stopArrowDrag);
    svg.addEventListener('pointercancel', stopArrowDrag);

    xInput.addEventListener('input', onVectorChange);
    yInput.addEventListener('input', onVectorChange);
    xInput.addEventListener('change', onVectorChange);
    yInput.addEventListener('change', onVectorChange);

    syncers.push(sync);
    sync();
    parent.appendChild(wrap);
  }

  function mkSelect(parent: HTMLElement, label: string, key: SelectKey, options: Array<{ label: string; value: SelectValue }>) {
    const wrap = document.createElement('label');
    wrap.className = 'ui-field';

    const header = document.createElement('div');
    header.className = 'ui-field-head';
    wrap.appendChild(header);

    const name = document.createElement('span');
    name.textContent = label;
    header.appendChild(name);

    const value = document.createElement('span');
    header.appendChild(value);

    const input = document.createElement('select');
    for (const option of options) {
      const el = document.createElement('option');
      el.textContent = option.label;
      el.value = option.value;
      input.appendChild(el);
    }
    const symbolicDisplayOption = document.createElement('option');
    symbolicDisplayOption.textContent = 'Symbolic';
    symbolicDisplayOption.value = '__symbolic__';
    symbolicDisplayOption.disabled = true;
    wrap.appendChild(input);

    const sync = () => {
      const stateValue = String(state[key]);
      const option = options.find((item) => item.value === state[key]);
      if (!option && (key === 'particleShape' || key === 'spawnParticleShape') && stateValue.startsWith('kan-')) {
        if (!symbolicDisplayOption.parentElement) input.appendChild(symbolicDisplayOption);
        input.value = symbolicDisplayOption.value;
        value.textContent = 'Symbolic';
        return;
      }
      input.value = stateValue;
      value.textContent = option?.label ?? stateValue;
    };

    input.addEventListener('input', () => {
      (state as Record<SelectKey, SelectValue>)[key] = input.value as SelectValue;
      sync();
      onChange();
      syncAll();
    });

    syncers.push(sync);
    sync();
    parent.appendChild(wrap);
  }

  function mkText(parent: HTMLElement, label: string, key: TextKey, placeholder: string) {
    const wrap = document.createElement('label');
    wrap.className = 'ui-field';

    const header = document.createElement('div');
    header.className = 'ui-field-head';
    wrap.appendChild(header);

    const name = document.createElement('span');
    name.textContent = label;
    header.appendChild(name);

    const input = document.createElement('input');
    input.type = 'text';
    input.placeholder = placeholder;
    input.autocapitalize = 'off';
    input.autocomplete = 'off';
    input.spellcheck = false;
    wrap.appendChild(input);

    const sync = () => {
      input.value = state[key];
    };

    input.addEventListener('change', () => {
      state[key] = input.value;
      onChange();
    });
    input.addEventListener('input', () => {
      state[key] = input.value;
    });

    syncers.push(sync);
    sync();
    parent.appendChild(wrap);
  }

  function mkTextArea(parent: HTMLElement, label: string, key: TextAreaKey, placeholder: string) {
    const wrap = document.createElement('label');
    wrap.className = 'ui-field';

    const header = document.createElement('div');
    header.className = 'ui-field-head';
    wrap.appendChild(header);

    const name = document.createElement('span');
    name.textContent = label;
    header.appendChild(name);

    const input = document.createElement('textarea');
    input.placeholder = placeholder;
    input.autocapitalize = 'off';
    input.autocomplete = 'off';
    input.spellcheck = false;
    wrap.appendChild(input);

    const sync = () => {
      input.value = state[key];
    };

    input.addEventListener('change', () => {
      state[key] = input.value;
      onChange();
    });
    input.addEventListener('input', () => {
      state[key] = input.value;
    });

    syncers.push(sync);
    sync();
    parent.appendChild(wrap);
  }

  function mkCheck(parent: HTMLElement, label: string, key: BooleanKey) {
    const wrap = document.createElement('label');
    wrap.className = 'ui-inline';

    const input = document.createElement('input');
    input.type = 'checkbox';
    wrap.appendChild(input);

    const text = document.createElement('span');
    text.textContent = label;
    wrap.appendChild(text);

    const sync = () => {
      input.checked = state[key];
    };

    input.addEventListener('input', () => {
      state[key] = input.checked;
      onChange();
    });

    syncers.push(sync);
    sync();
    parent.appendChild(wrap);
  }

  function mkColor(parent: HTMLElement, label: string, key: ColorKey) {
    const wrap = document.createElement('label');
    wrap.className = 'ui-inline ui-color';

    const text = document.createElement('span');
    text.textContent = label;
    wrap.appendChild(text);

    const input = document.createElement('input');
    input.type = 'color';
    wrap.appendChild(input);

    const sync = () => {
      input.value = state[key];
    };

    input.addEventListener('input', () => {
      state[key] = input.value;
      onChange();
    });

    syncers.push(sync);
    sync();
    parent.appendChild(wrap);
  }

  function mkBoundaryControls(label: string, prefix: 'cfdLeft' | 'cfdRight' | 'cfdTop' | 'cfdBottom', parent: HTMLElement) {
    const card = document.createElement('div');
    card.className = 'ui-boundary-card';
    parent.appendChild(card);
    makeSubheading(card, label);
    mkSelect(card, 'Type', `${prefix}Type`, hydraulicOptions());
    mkRange(card, 'Value', -1000, 1000, 10, `${prefix}Value`, formatInteger);
    mkRange(card, 'Dir X', -1, 1, 0.05, `${prefix}DirX`, formatFixed2);
    mkRange(card, 'Dir Y', -1, 1, 0.05, `${prefix}DirY`, formatFixed2);
    mkRange(card, 'Liquid', 0, 1, 0.01, `${prefix}Alpha`, formatFixed2);
  }

  function drawPostProcessing(data: UIPostProcessingData) {
    if (!postCanvas) return;
    drawPlotToCanvas(postCanvas, data, true);
    if (postWindow) postWindow.hidden = !state.postExpandedView;
    if (postWindowCanvas && state.postExpandedView) drawPlotToCanvas(postWindowCanvas, data, false);
  }

  function drawPlotToCanvas(canvas: HTMLCanvasElement, data: UIPostProcessingData, updateNote: boolean) {
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = '#0c141b';
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = '#29404f';
    ctx.lineWidth = 1;
    const padL = 48;
    const padR = 14;
    const padT = 28;
    const padB = 34;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;
    ctx.strokeRect(padL, padT, plotW, plotH);
    ctx.fillStyle = '#d7e6f3';
    ctx.font = '18px system-ui, sans-serif';
    ctx.fillText(`${data.label}${data.unit ? ` (${data.unit})` : ''}`, padL, 20);

    if (data.plot === 'stress-strain') {
      const points = data.stressStrain.filter((point) => Number.isFinite(point.strain) && Number.isFinite(point.stress));
      if (points.length < 2) {
        drawEmptyPlot(ctx, w, h);
        return;
      }
      const minX = Math.min(...points.map((point) => point.strain), 0);
      const maxX = Math.max(...points.map((point) => point.strain), 0.01);
      const minY = Math.min(...points.map((point) => point.stress), 0);
      const maxY = Math.max(...points.map((point) => point.stress), 1);
      const spanX = Math.max(1e-9, maxX - minX);
      const spanY = Math.max(1e-9, maxY - minY);
      ctx.strokeStyle = '#7de5ff';
      ctx.lineWidth = 2;
      ctx.beginPath();
      points.forEach((point, index) => {
        const x = padL + ((point.strain - minX) / spanX) * plotW;
        const y = padT + plotH - ((point.stress - minY) / spanY) * plotH;
        if (index === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
      const latest = points[points.length - 1];
      ctx.fillStyle = '#ffd166';
      ctx.beginPath();
      ctx.arc(
        padL + ((latest.strain - minX) / spanX) * plotW,
        padT + plotH - ((latest.stress - minY) / spanY) * plotH,
        4,
        0,
        Math.PI * 2,
      );
      ctx.fill();
      drawAxisLabels(ctx, padL, padT, plotW, plotH, minY, maxY);
      ctx.fillStyle = '#8fb4d2';
      ctx.font = '12px system-ui, sans-serif';
      ctx.fillText(`strain ${minX.toFixed(3)}`, padL, h - 10);
      ctx.textAlign = 'right';
      ctx.fillText(`${maxX.toFixed(3)}`, padL + plotW, h - 10);
      ctx.textAlign = 'left';
      if (updateNote && postNote) {
        postNote.textContent = `Stress-strain: gamma=${latest.strain.toFixed(4)}, tau=${latest.stress.toFixed(2)}, sigma_n=${latest.normalStress.toFixed(2)}.`;
      }
      return;
    }

    if (data.plot === 'distribution') {
      const values = data.values.filter(Number.isFinite);
      if (values.length === 0) {
        drawEmptyPlot(ctx, w, h);
        return;
      }
      const min = Math.min(...values);
      const max = Math.max(...values);
      const span = Math.max(1e-9, max - min);
      const bins = 18;
      const counts = new Array<number>(bins).fill(0);
      for (const value of values) {
        const idx = Math.min(bins - 1, Math.max(0, Math.floor(((value - min) / span) * bins)));
        counts[idx]++;
      }
      const peak = Math.max(1, ...counts);
      ctx.fillStyle = '#2f7ef7';
      for (let i = 0; i < bins; i++) {
        const barW = plotW / bins;
        const barH = (counts[i] / peak) * plotH;
        ctx.fillRect(padL + i * barW + 2, padT + plotH - barH, Math.max(1, barW - 4), barH);
      }
      drawAxisLabels(ctx, padL, padT, plotW, plotH, min, max);
      if (updateNote && postNote) postNote.textContent = `${values.length} samples at t=${data.time.toFixed(2)} s.`;
      return;
    }

    const series = data.series.filter((point) => Number.isFinite(point.mean));
    if (series.length < 2) {
      drawEmptyPlot(ctx, w, h);
      return;
    }
    const minT = series[0].time;
    const maxT = series[series.length - 1].time;
    const minY = Math.min(...series.map((point) => point.min));
    const maxY = Math.max(...series.map((point) => point.max));
    const spanT = Math.max(1e-9, maxT - minT);
    const spanY = Math.max(1e-9, maxY - minY);
    ctx.strokeStyle = 'rgba(125, 229, 255, 0.28)';
    ctx.beginPath();
    for (const point of series) {
      const x = padL + ((point.time - minT) / spanT) * plotW;
      const y0 = padT + plotH - ((point.min - minY) / spanY) * plotH;
      const y1 = padT + plotH - ((point.max - minY) / spanY) * plotH;
      ctx.moveTo(x, y0);
      ctx.lineTo(x, y1);
    }
    ctx.stroke();
    ctx.strokeStyle = '#7de5ff';
    ctx.lineWidth = 2;
    ctx.beginPath();
    series.forEach((point, index) => {
      const x = padL + ((point.time - minT) / spanT) * plotW;
      const y = padT + plotH - ((point.mean - minY) / spanY) * plotH;
      if (index === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
    drawAxisLabels(ctx, padL, padT, plotW, plotH, minY, maxY);
    if (updateNote && postNote) {
      const latest = series[series.length - 1];
      postNote.textContent = `${series.length} history points, latest t=${data.time.toFixed(2)} s, mean=${latest.mean.toFixed(3)}, min=${latest.min.toFixed(3)}, max=${latest.max.toFixed(3)}.`;
    }
  }

  function drawEmptyPlot(ctx: CanvasRenderingContext2D, w: number, h: number) {
    ctx.fillStyle = '#8fb4d2';
    ctx.font = '16px system-ui, sans-serif';
    ctx.fillText('No samples yet', w * 0.5 - 48, h * 0.5);
    if (postNote) postNote.textContent = 'Run the simulation or refresh after particles are present.';
  }

  function makePostWindow() {
    const wrap = document.createElement('div');
    wrap.className = 'post-window';
    wrap.hidden = true;

    const titleRow = document.createElement('div');
    titleRow.className = 'post-window-title';
    wrap.appendChild(titleRow);
    const titleText = document.createElement('strong');
    titleText.textContent = 'Post visualization';
    titleRow.appendChild(titleText);
    const refreshBtn = document.createElement('button');
    refreshBtn.type = 'button';
    refreshBtn.className = 'btn secondary';
    refreshBtn.textContent = 'Refresh';
    refreshBtn.addEventListener('click', () => actions.onPostRefresh());
    titleRow.appendChild(refreshBtn);
    const clearBtn = document.createElement('button');
    clearBtn.type = 'button';
    clearBtn.className = 'btn secondary';
    clearBtn.textContent = 'Clear';
    clearBtn.addEventListener('click', () => actions.onPostClear());
    titleRow.appendChild(clearBtn);
    const minimizeBtn = document.createElement('button');
    minimizeBtn.type = 'button';
    minimizeBtn.className = 'btn secondary';
    minimizeBtn.textContent = 'Min';
    minimizeBtn.addEventListener('click', () => {
      state.postExpandedView = false;
      onChange();
      syncers.forEach((sync) => sync());
      wrap.hidden = true;
    });
    titleRow.appendChild(minimizeBtn);

    const controls = document.createElement('div');
    controls.className = 'post-window-controls';
    wrap.appendChild(controls);
    mkSelect(controls, 'Variable', 'postVariable', [
      { label: 'Particle velocity', value: 'particle-speed' },
      { label: 'Particle force', value: 'particle-force' },
      { label: 'Kinetic energy', value: 'kinetic-energy' },
      { label: 'Contact force', value: 'contact-force' },
      { label: 'Particle-fluid interaction', value: 'fluid-interaction' },
      { label: 'Contact count', value: 'contact-count' },
      { label: 'Particle number', value: 'particle-count' },
      { label: 'Total contacts', value: 'total-contacts' },
      { label: 'Shear strain', value: 'shear-strain' },
      { label: 'Shear displacement', value: 'shear-displacement' },
      { label: 'Shear stress', value: 'shear-stress' },
      { label: 'Normal load', value: 'normal-load' },
      { label: 'Normal stress', value: 'normal-stress' },
      { label: 'Settling speed', value: 'settling-speed' },
      { label: 'Settling speed error', value: 'settling-speed-error' },
      { label: 'Drag force', value: 'drag-force' },
      { label: 'Reference terminal speed', value: 'reference-terminal-speed' },
      { label: 'Reference drag force', value: 'reference-drag-force' },
      { label: 'Particle Reynolds', value: 'settling-reynolds' },
      { label: 'Drag coefficient', value: 'settling-cd' },
    ]);
    mkSelect(controls, 'Plot', 'postPlot', [
      { label: 'Time series', value: 'timeseries' },
      { label: 'Distribution', value: 'distribution' },
      { label: 'Stress-strain', value: 'stress-strain' },
    ]);

    postWindowCanvas = document.createElement('canvas');
    postWindowCanvas.className = 'analysis-canvas';
    postWindowCanvas.width = 760;
    postWindowCanvas.height = 360;
    wrap.appendChild(postWindowCanvas);
    document.body.appendChild(wrap);
    makeDraggableWindow(wrap, titleRow);
    return wrap;
  }

  function makeDraggableWindow(wrap: HTMLElement, handle: HTMLElement) {
    let pointerId = -1;
    let sx = 0;
    let sy = 0;
    let sl = 0;
    let st = 0;
    handle.addEventListener('pointerdown', (event) => {
      if (event.button !== 0) return;
      if ((event.target as HTMLElement).closest('button, input, select')) return;
      pointerId = event.pointerId;
      const rect = wrap.getBoundingClientRect();
      sx = event.clientX;
      sy = event.clientY;
      sl = rect.left;
      st = rect.top;
      handle.setPointerCapture(event.pointerId);
      event.preventDefault();
    });
    handle.addEventListener('pointermove', (event) => {
      if (event.pointerId !== pointerId) return;
      const rect = wrap.getBoundingClientRect();
      wrap.style.left = `${Math.max(0, Math.min(window.innerWidth - rect.width, sl + event.clientX - sx))}px`;
      wrap.style.top = `${Math.max(0, Math.min(window.innerHeight - rect.height, st + event.clientY - sy))}px`;
      wrap.style.right = 'auto';
    });
    const stop = (event: PointerEvent) => {
      if (event.pointerId !== pointerId) return;
      pointerId = -1;
      if (handle.hasPointerCapture(event.pointerId)) handle.releasePointerCapture(event.pointerId);
    };
    handle.addEventListener('pointerup', stop);
    handle.addEventListener('pointercancel', stop);
  }

  function drawAxisLabels(ctx: CanvasRenderingContext2D, padL: number, padT: number, plotW: number, plotH: number, min: number, max: number) {
    ctx.fillStyle = '#afc5d8';
    ctx.font = '13px system-ui, sans-serif';
    ctx.fillText(formatPlotNumber(max), 8, padT + 5);
    ctx.fillText(formatPlotNumber(min), 8, padT + plotH);
    ctx.fillText('min', padL, padT + plotH + 23);
    ctx.fillText('max', padL + plotW - 26, padT + plotH + 23);
  }
}

function hydraulicOptions(): Array<{ label: string; value: HydraulicBoundaryType }> {
  return [
    { label: 'No-slip wall', value: 'no-slip' },
    { label: 'Velocity inlet', value: 'velocity-inlet' },
    { label: 'Velocity outlet', value: 'velocity-outlet' },
    { label: 'Pressure inlet', value: 'pressure-inlet' },
    { label: 'Pressure outlet', value: 'pressure-outlet' },
  ];
}

type NumericKey =
  | 'wallMotionSpeed'
  | 'wallRotationSpeed'
  | 'factoryRate'
  | 'factorySpeed'
  | 'kn'
  | 'kt'
  | 'jkrSurfaceEnergy'
  | 'knw'
  | 'ktw'
  | 'mu'
  | 'muw'
  | 'e'
  | 'ew'
  | 'g'
  | 'damp'
  | 'rollingDrag'
  | 'dt'
  | 'substeps'
  | 'cell'
  | 'maxSpeed'
  | 'wallRadius'
  | 'localCpuThreads'
  | 'particleDensity'
  | 'superellipsePower'
  | 'polygonEdges'
  | 'cfdOpacity'
  | 'cfdGridSize'
  | 'cfdDensity'
  | 'cfdViscosity'
  | 'cfdDrag'
  | 'cfdWaterLevel'
  | 'cfdSurfaceTension'
  | 'cfdInterfaceSharpness'
  | 'cfdTimeStepRatio'
  | 'cfdPressureIterations'
  | 'cfdCouplingStrength'
  | 'cfdHydraulicValue'
  | 'cfdHydraulicDirX'
  | 'cfdHydraulicDirY'
  | 'cfdHydraulicAlpha'
  | 'cfdLeftValue'
  | 'cfdLeftDirX'
  | 'cfdLeftDirY'
  | 'cfdLeftAlpha'
  | 'cfdRightValue'
  | 'cfdRightDirX'
  | 'cfdRightDirY'
  | 'cfdRightAlpha'
  | 'cfdTopValue'
  | 'cfdTopDirX'
  | 'cfdTopDirY'
  | 'cfdTopAlpha'
  | 'cfdBottomValue'
  | 'cfdBottomDirX'
  | 'cfdBottomDirY'
  | 'cfdBottomAlpha'
  | 'spawnCount'
  | 'postWindow'
  | 'forceChainScale'
  | 'forceChainMinForce'
  | 'forceChainMaxForce'
  | 'forceChainMaxWidth'
  | 'forceChainOpacity'
  | 'radius'
  | 'radiusJitter'
  | 'wallRotationPivotX'
  | 'wallRotationPivotY'
  | 'strokeW';

type VectorKey = 'wallMotionDirX' | 'wallMotionDirY' | 'gravityDirX' | 'gravityDirY' | 'factoryDirX' | 'factoryDirY';
type SelectKey =
  | 'particleShape'
  | 'spawnParticleShape'
  | 'symbolicParticleShape'
  | 'contactModel'
  | 'contactAlgorithm'
  | 'cfdView'
  | 'cfdSolverMode'
  | 'cfdDragLaw'
  | 'cfdHydraulicType'
  | 'cfdLeftType'
  | 'cfdRightType'
  | 'cfdTopType'
  | 'cfdBottomType'
  | 'wallRotationDir'
  | 'gravityControlMode'
  | 'postVariable'
  | 'postPlot'
  | 'forceChainValue'
  | 'forceChainColorMap'
  | 'pythonPreset';
type SelectValue = UIState[SelectKey];
type BooleanKey =
  | 'filled'
  | 'cfdEnabled'
  | 'cfdVofEnabled'
  | 'cfdBuoyancy'
  | 'postExpandedView'
  | 'forceChainsEnabled'
  | 'forceChainWallContacts'
  | 'forceChainHideParticles'
  | 'useWebGpuSimulation'
  | 'useOrientationCache';
type ColorKey = 'fill' | 'stroke' | 'forceChainCustomColor';
type TextKey = 'remoteComputeUrl';
type TextAreaKey = 'pythonScript';

function formatCompact(value: number) {
  if (value >= 1e6) return `${(value / 1e6).toFixed(2)}M`;
  if (value >= 1e3) return `${(value / 1e3).toFixed(1)}k`;
  return value.toFixed(0);
}

function formatEngineeringForce(value: number) {
  if (value >= 1e9) return `${(value / 1e9).toFixed(2)} GN`;
  if (value >= 1e6) return `${(value / 1e6).toFixed(2)} MN`;
  if (value >= 1e3) return `${(value / 1e3).toFixed(1)} kN`;
  return `${Math.round(value)} N`;
}

function formatFixed2(value: number) {
  return value.toFixed(2);
}

function formatFixed1(value: number) {
  return value.toFixed(1);
}

function formatInteger(value: number) {
  return `${Math.round(value)}`;
}

function formatMilliseconds(value: number) {
  const ms = value * 1000;
  if (ms < 0.01) return `${trimFixed(ms, 4)} ms`;
  if (ms < 1) return `${trimFixed(ms, 3)} ms`;
  return `${trimFixed(ms, 2)} ms`;
}

function formatTimestepSeconds(value: number) {
  if (value < 0.0001) return `${value.toExponential(3)} s`;
  if (value < 0.01) return `${trimFixed(value, 6)} s`;
  return `${trimFixed(value, 4)} s`;
}

function formatTimestepMs(value: number) {
  if (value < 0.01) return trimFixed(value, 4);
  if (value < 1) return trimFixed(value, 3);
  if (value < 10) return trimFixed(value, 2);
  return trimFixed(value, 1);
}

function trimFixed(value: number, digits: number) {
  return value.toFixed(digits).replace(/(\.\d*?)0+$/, '$1').replace(/\.$/, '');
}

function steppingHealthText(state: UIState) {
  const radius = Math.max(1, state.radius);
  const density = Math.max(1e-6, state.particleDensity);
  const mass = Math.PI * radius * radius * density;
  const overlap = Math.max(0.02 * radius, 0.1);
  const effectiveRadius = radius;
  const hertzRoot = Math.sqrt(Math.max(1e-9, effectiveRadius * overlap));
  const kParticle =
    state.contactModel === 'linear' ? Math.max(1, state.kn) : Math.max(1, 1.5 * Math.max(1, state.kn) * hertzRoot);
  const kWall =
    state.contactModel === 'linear' ? Math.max(1, state.knw) : Math.max(1, 1.5 * Math.max(1, state.knw) * hertzRoot);
  const kMax = Math.max(kParticle, kWall);
  const criticalDt = 0.2 * Math.sqrt(mass / kMax);
  const substepDt = state.dt / Math.max(1, Math.round(state.substeps));
  const index = substepDt / Math.max(1e-9, criticalDt);
  const status = index <= 0.7 ? 'Good' : index <= 1 ? 'Marginal' : 'Too large';
  return `Rayleigh/contact health ${status}: substep ${formatMilliseconds(substepDt)}, advised <= ${formatMilliseconds(criticalDt)} (index ${index.toFixed(2)}).`;
}

function formatSeconds(value: number) {
  return `${Math.round(value)} s`;
}

function formatPlotNumber(value: number) {
  const abs = Math.abs(value);
  if (abs >= 1000 || (abs > 0 && abs < 0.01)) return value.toExponential(1);
  return value.toFixed(abs >= 10 ? 1 : 3);
}

function formatDegreesPerSecond(value: number) {
  return `${Math.round(value)} deg/s`;
}

function formatRate(value: number) {
  return `${Math.round(value)} /s`;
}

function formatSigned2(value: number) {
  return value >= 0 ? `+${value.toFixed(2)}` : value.toFixed(2);
}

function formatInputNumber(value: number) {
  return Number.isFinite(value) ? `${Math.round(value * 100) / 100}` : '0';
}

function sanitizeVectorInput(raw: string) {
  const value = Number(raw);
  return Number.isFinite(value) ? value : 0;
}

function clampNumber(value: number, min: number, max: number, step: number) {
  if (!Number.isFinite(value)) return min;
  const clamped = Math.min(max, Math.max(min, value));
  return roundToStep(clamped, step);
}

function roundToStep(value: number, step: number) {
  if (step <= 0) return value;
  return Math.round(value / step) * step;
}

function maxUiThreads() {
  const cores = typeof navigator !== 'undefined' ? navigator.hardwareConcurrency || 8 : 8;
  return Math.max(2, Math.min(128, cores));
}
