import { Grid, makeGrid, rebuild, forEachNeighborOf, forEachNeighborPair } from './grid';
import { ellipsesAreSeparated } from './ellipse-overlap';
import {
  contactStiffnessFor,
  dampingC,
  estimateContactDiagnostics,
  normalContactForce,
  resolveTangentialContact,
  tangentialDamping,
  type ContactState,
} from './contact-models';
import {
  isKanParticleShape,
  kanBoundarySupportPointLocal,
  kanImplicitLocal,
  kanNormalLocal,
  kanPointLocal,
  kanProjectLocal,
  kanShapeParameter,
  kanSupportPointLocal,
} from './kan-shapes';

interface SupportPoint {
  x: number;
  y: number;
  lx: number;
  ly: number;
}

interface ShapeProjection {
  x: number;
  y: number;
  lx: number;
  ly: number;
  value: number;
  nx: number;
  ny: number;
  distance: number;
}

interface PairContact {
  nx: number;
  ny: number;
  tx: number;
  ty: number;
  overlap: number;
  pix: number;
  piy: number;
  pjx: number;
  pjy: number;
  feature?: number;
}

interface WallContact {
  nx: number;
  ny: number;
  tx: number;
  ty: number;
  overlap: number;
  px: number;
  py: number;
  feature: number;
  strength?: number;
}

interface PolygonVertex {
  x: number;
  y: number;
}

interface PairCandidate {
  nx: number;
  ny: number;
  overlap: number;
  pix: number;
  piy: number;
  pjx: number;
  pjy: number;
  feature?: number;
}

interface WallCandidate {
  nx: number;
  ny: number;
  overlap: number;
  px: number;
  py: number;
  feature: number;
  strength: number;
}

interface SweptWallHit {
  t: number;
  nx: number;
  ny: number;
  x: number;
  y: number;
  maxClearance?: number;
}

type SegmentPose = [ax: number, ay: number, bx: number, by: number];

interface WallDisplayAnchor {
  x: number;
  y: number;
  nx: number;
  ny: number;
}

export interface ContactNetworkEdge {
  id: string;
  ia: number;
  ib: number;
  ax: number;
  ay: number;
  bx: number;
  by: number;
  cx: number;
  cy: number;
  nx: number;
  ny: number;
  force: number;
  normalForce: number;
  tangentialForce: number;
  kind: 'particle' | 'wall';
  wallAnchor?: WallDisplayAnchor;
}

const WALL_KEY_STRIDE = 1 << 20;
const MIN_WALL_CAPACITY = 1024;
const MIN_CIRCLE_WALL_CAPACITY = 64;
const ENDPOINT_SHARED_START = 1;
const ENDPOINT_SHARED_END = 2;
const WALL_CONNECTION_EPS = 1e-3;
const OPEN_WALL_END_FADE_PX = 8;
const MIN_OPEN_ENDPOINT_STRENGTH = 0.08;
const OPEN_ENDPOINT_POINT_STRENGTH = 0.22;
const POLYGON_CIRCULAR_CONTACT_EDGES = 20;
const PENETRATION_BIAS_FRACTION = 0.12;
const MAX_BIAS_SPEED_RADIUS_FRACTION = 0.35;
const SYMBOLIC_OVERLAP_LINEAR_LIMIT_FRACTION = 0.3;
const SYMBOLIC_OVERLAP_EXTRA_FORCE_FRACTION = 0.65;
const POLYGON_OVERLAP_LINEAR_LIMIT_FRACTION = 0.08;
const POLYGON_OVERLAP_EXTRA_FORCE_FRACTION = 0.22;
const SYMBOLIC_AXIS_ACTIVE_OVERLAP_FRACTION = 0.35;
const SYMBOLIC_AXIS_ACTIVE_ABSOLUTE_BAND = 0.02;
const SYMBOLIC_AXIS_SAMPLE_OFFSETS = [-0.9, -0.6, -0.35, -0.18, 0.18, 0.35, 0.6, 0.9] as const;
const SYMBOLIC_GRADIENT_ANGLE_OFFSETS = [-1.1, -0.85, -0.62, -0.42, -0.26, -0.13, 0, 0.13, 0.26, 0.42, 0.62, 0.85, 1.1] as const;
const SUPPORT_AXIS_LOCK_DOT = 0.85;
const SUPPORT_AXIS_LOCK_ABSOLUTE_BAND = 0.035;
const SUPPORT_AXIS_LOCK_OVERLAP_FRACTION = 0.12;
const POLYGON_CONTACT_ANGULAR_DAMPING = 0.04;
const POLYGON_ROLLING_RESISTANCE_SCALE = 0.12;
const SYMBOLIC_CONTACT_ANGULAR_DAMPING = 1.5;
const POLYGON_VERTEX_DEPIN_TORQUE_FRACTION = 0.03;
const POLYGON_VERTEX_DEPIN_EXISTING_TORQUE_FRACTION = 0.18;
const POLYGON_VERTEX_DEPIN_MIN_WEIGHT = 0.78;
const POLYGON_VERTEX_DEPIN_MAX_OMEGA = 0.2;
const POLYGON_PROJECTION_SLOP_FRACTION = 0.04;
const POLYGON_CONTACT_SKIN_FRACTION = 0.008;
const POLYGON_CONTACT_SKIN_MIN = 0.12;
const POLYGON_CONTACT_SKIN_MAX = 0.3;
const POLYGON_DEGENERATE_PAIR_DISTANCE_FRACTION = 0.002;
const FRICTION_TO_ROLLING_RESISTANCE = 0.2;
const PAIR_CONTACT_RELEASE_ABSOLUTE_BAND = 0.04;
const PAIR_CONTACT_RELEASE_RADIUS_FRACTION = 0.004;
const MANIFOLD_ACTIVE_OVERLAP_FRACTION = 0.18;
const MANIFOLD_ACTIVE_ABSOLUTE_BAND = 0.03;
const MANIFOLD_MIN_NORMAL_COHERENCE = 0.25;
const SYMBOLIC_WALL_MANIFOLD_SAMPLES = 41;
const SYMBOLIC_WALL_MANIFOLD_SPAN = Math.PI;

export type ParticleShape = 'ellipse' | 'sphere' | 'superellipse' | 'polygon' | 'hexagon' | 'kan-g1' | 'kan-g3' | 'kan-g5';
export type ContactModel = 'linear' | 'hertz-mindlin' | 'hertz-mindlin-jkr';
export type ContactAlgorithm = 'auto' | 'support-manifold' | 'symbolic-gradient';
export const PARTICLE_SHAPE_SPHERE = 0;
export const PARTICLE_SHAPE_ELLIPSE = 1;
export const PARTICLE_SHAPE_SUPERELLIPSE = 2;
export const PARTICLE_SHAPE_POLYGON = 3;
export const PARTICLE_SHAPE_KAN = 4;

export interface Params {
  particleShape: ParticleShape;
  contactModel: ContactModel;
  contactAlgorithm: ContactAlgorithm;
  particleDensity: number;
  superellipsePower: number;
  polygonEdges: number;
  kn: number;
  kt: number;
  jkrSurfaceEnergy: number;
  e: number;
  knw: number;
  ktw: number;
  ew: number;
  mu: number;
  muw: number;
  g: number;
  gx: number;
  gy: number;
  damp: number;
  dt: number;
  substeps: number;
  cell: number;
  rollingDrag: number;
  maxSpeed: number;
  wallRadius: number;
  useOrientationCache: boolean;
}

export class DEMSim {
  wx0: Float32Array;
  wy0: Float32Array;
  wx1: Float32Array;
  wy1: Float32Array;
  wallGroup: Int32Array;
  wallGhost: Uint8Array;
  wallEndpointMask: Uint8Array;
  wallEndpointScaleStart: Float32Array;
  wallEndpointScaleEnd: Float32Array;
  nWalls = 0;
  circleX: Float32Array;
  circleY: Float32Array;
  circleR: Float32Array;
  circleGroup: Int32Array;
  circleGhost: Uint8Array;
  nCircleWalls = 0;

  x: Float32Array;
  y: Float32Array;
  vx: Float32Array;
  vy: Float32Array;
  ax: Float32Array;
  ay: Float32Array;
  a: Float32Array;
  b: Float32Array;
  shape: Uint8Array;
  superellipsePower: Float32Array;
  th: Float32Array;
  cth: Float32Array;
  sth: Float32Array;
  w: Float32Array;
  I: Float32Array;
  m: Float32Array;
  fx: Float32Array;
  fy: Float32Array;
  contactFx: Float32Array;
  contactFy: Float32Array;
  wallContactFx: Float32Array;
  wallContactFy: Float32Array;
  T: Float32Array;

  n = 0;
  maxN: number;
  grid: Grid;
  p: Params;
  width = 0;
  height = 0;
  contactCount = 0;
  contactNetwork: ContactNetworkEdge[] = [];
  wallRevision = 0;
  stateRevision = 0;

  private pairContacts = new Map<number, ContactState>();
  private wallContacts = new Map<number, ContactState>();
  private boundaryContacts = new Map<number, ContactState>();

  constructor(maxN: number, width: number, height: number, p: Params) {
    this.maxN = maxN;
    this.width = width;
    this.height = height;
    this.p = p;

    const mk = (n: number) => new Float32Array(n);
    this.x = mk(maxN);
    this.y = mk(maxN);
    this.vx = mk(maxN);
    this.vy = mk(maxN);
    this.ax = mk(maxN);
    this.ay = mk(maxN);
    this.a = mk(maxN);
    this.b = mk(maxN);
    this.shape = new Uint8Array(maxN);
    this.superellipsePower = mk(maxN);
    this.th = mk(maxN);
    this.cth = mk(maxN);
    this.sth = mk(maxN);
    this.w = mk(maxN);
    this.I = mk(maxN);
    this.m = mk(maxN);
    this.fx = mk(maxN);
    this.fy = mk(maxN);
    this.contactFx = mk(maxN);
    this.contactFy = mk(maxN);
    this.wallContactFx = mk(maxN);
    this.wallContactFy = mk(maxN);
    this.T = mk(maxN);

    this.grid = makeGrid(width, height, p.cell, maxN);

    this.wx0 = new Float32Array(MIN_WALL_CAPACITY);
    this.wy0 = new Float32Array(MIN_WALL_CAPACITY);
    this.wx1 = new Float32Array(MIN_WALL_CAPACITY);
    this.wy1 = new Float32Array(MIN_WALL_CAPACITY);
    this.wallGroup = new Int32Array(MIN_WALL_CAPACITY).fill(-1);
    this.wallGhost = new Uint8Array(MIN_WALL_CAPACITY);
    this.wallEndpointMask = new Uint8Array(MIN_WALL_CAPACITY);
    this.wallEndpointScaleStart = new Float32Array(MIN_WALL_CAPACITY);
    this.wallEndpointScaleEnd = new Float32Array(MIN_WALL_CAPACITY);
    this.circleX = new Float32Array(MIN_CIRCLE_WALL_CAPACITY);
    this.circleY = new Float32Array(MIN_CIRCLE_WALL_CAPACITY);
    this.circleR = new Float32Array(MIN_CIRCLE_WALL_CAPACITY);
    this.circleGroup = new Int32Array(MIN_CIRCLE_WALL_CAPACITY).fill(-1);
    this.circleGhost = new Uint8Array(MIN_CIRCLE_WALL_CAPACITY);
  }

  resize(w: number, h: number) {
    this.width = w;
    this.height = h;
    this.grid = makeGrid(w, h, this.p.cell, this.maxN);
  }

  setCellSize(cell: number) {
    const nextCell = Math.max(8, Math.round(cell));
    if (nextCell === this.p.cell) return;
    this.p.cell = nextCell;
    this.grid = makeGrid(this.width, this.height, nextCell, this.maxN);
  }

  setParticleDensity(density: number) {
    this.p.particleDensity = Math.max(0.01, density);
    for (let i = 0; i < this.n; i++) this.updateMassProperties(i);
    this.invalidateContactHistory();
  }

  setParticleOrientation(idx: number, theta: number) {
    if (idx < 0 || idx >= this.n || !Number.isFinite(theta)) return;
    this.th[idx] = theta;
    this.syncParticleOrientationCache(idx);
  }

  add(px: number, py: number, aa: number, bb: number, shape = this.p.particleShape, superellipsePower = this.shapeParameter(shape)) {
    if (this.n >= this.maxN) return;
    const i = this.n++;
    this.x[i] = px;
    this.y[i] = py;
    this.vx[i] = 0;
    this.vy[i] = 0;
    this.ax[i] = 0;
    this.ay[i] = 0;
    this.a[i] = aa;
    this.b[i] = bb;
    this.shape[i] = particleShapeCode(shape);
    this.superellipsePower[i] = shape === 'polygon' || shape === 'hexagon'
      ? clampPolygonEdges(superellipsePower)
      : isKanParticleShape(shape)
        ? kanShapeParameter(shape)
        : clampSuperellipsePower(superellipsePower);
    this.th[i] = Math.random() * Math.PI * 2;
    this.syncParticleOrientationCache(i);
    this.w[i] = 0;

    this.updateMassProperties(i);
    this.clearContactVisualizationState();
    this.stateRevision++;
  }

  private updateMassProperties(i: number) {
    const density = Math.max(0.01, this.p.particleDensity);
    const area = Math.PI * this.a[i] * this.b[i];
    this.m[i] = density * area;
    this.I[i] = 0.25 * this.m[i] * (this.a[i] * this.a[i] + this.b[i] * this.b[i]);
  }

  clearParticles() {
    this.n = 0;
    this.pairContacts.clear();
    this.wallContacts.clear();
    this.boundaryContacts.clear();
    this.clearContactVisualizationState();
    this.stateRevision++;
  }

  removeParticleAt(idx: number) {
    if (idx < 0 || idx >= this.n) return;
    const last = this.n - 1;
    if (idx !== last) {
      this.x[idx] = this.x[last];
      this.y[idx] = this.y[last];
      this.vx[idx] = this.vx[last];
      this.vy[idx] = this.vy[last];
      this.ax[idx] = this.ax[last];
      this.ay[idx] = this.ay[last];
      this.a[idx] = this.a[last];
      this.b[idx] = this.b[last];
      this.shape[idx] = this.shape[last];
      this.superellipsePower[idx] = this.superellipsePower[last];
      this.th[idx] = this.th[last];
      this.cth[idx] = this.cth[last];
      this.sth[idx] = this.sth[last];
      this.w[idx] = this.w[last];
      this.I[idx] = this.I[last];
      this.m[idx] = this.m[last];
      this.fx[idx] = this.fx[last];
      this.fy[idx] = this.fy[last];
      this.contactFx[idx] = this.contactFx[last];
      this.contactFy[idx] = this.contactFy[last];
      this.wallContactFx[idx] = this.wallContactFx[last];
      this.wallContactFy[idx] = this.wallContactFy[last];
      this.T[idx] = this.T[last];
    }
    this.n--;
    this.invalidateContactHistory();
  }

  clearWalls() {
    this.nWalls = 0;
    this.nCircleWalls = 0;
    this.wallEndpointMask.fill(0);
    this.wallGhost.fill(0);
    this.circleGhost.fill(0);
    this.wallEndpointScaleStart.fill(0);
    this.wallEndpointScaleEnd.fill(0);
    this.wallContacts.clear();
    this.clearContactVisualizationState();
    this.wallRevision++;
  }

  clearAll() {
    this.clearParticles();
    this.clearWalls();
  }

  copyContactDiagnosticStateFrom(source: DEMSim) {
    if (source.n > this.maxN) return false;
    this.width = source.width;
    this.height = source.height;
    this.p = { ...source.p };
    this.grid = makeGrid(this.width, this.height, this.p.cell, this.maxN);

    const n = source.n;
    this.n = n;
    this.x.set(source.x.subarray(0, n));
    this.y.set(source.y.subarray(0, n));
    this.vx.set(source.vx.subarray(0, n));
    this.vy.set(source.vy.subarray(0, n));
    this.ax.set(source.ax.subarray(0, n));
    this.ay.set(source.ay.subarray(0, n));
    this.a.set(source.a.subarray(0, n));
    this.b.set(source.b.subarray(0, n));
    this.shape.set(source.shape.subarray(0, n));
    this.superellipsePower.set(source.superellipsePower.subarray(0, n));
    this.th.set(source.th.subarray(0, n));
    this.cth.set(source.cth.subarray(0, n));
    this.sth.set(source.sth.subarray(0, n));
    this.w.set(source.w.subarray(0, n));
    this.I.set(source.I.subarray(0, n));
    this.m.set(source.m.subarray(0, n));
    this.fx.set(source.fx.subarray(0, n));
    this.fy.set(source.fy.subarray(0, n));
    this.contactFx.set(source.contactFx.subarray(0, n));
    this.contactFy.set(source.contactFy.subarray(0, n));
    this.wallContactFx.set(source.wallContactFx.subarray(0, n));
    this.wallContactFy.set(source.wallContactFy.subarray(0, n));
    this.T.set(source.T.subarray(0, n));

    this.ensureWallCapacityAtLeast(source.nWalls);
    this.nWalls = source.nWalls;
    this.wx0.set(source.wx0.subarray(0, source.nWalls));
    this.wy0.set(source.wy0.subarray(0, source.nWalls));
    this.wx1.set(source.wx1.subarray(0, source.nWalls));
    this.wy1.set(source.wy1.subarray(0, source.nWalls));
    this.wallGroup.set(source.wallGroup.subarray(0, source.nWalls));
    this.wallGhost.set(source.wallGhost.subarray(0, source.nWalls));
    this.wallEndpointMask.set(source.wallEndpointMask.subarray(0, source.nWalls));
    this.wallEndpointScaleStart.set(source.wallEndpointScaleStart.subarray(0, source.nWalls));
    this.wallEndpointScaleEnd.set(source.wallEndpointScaleEnd.subarray(0, source.nWalls));

    this.ensureCircleWallCapacityAtLeast(source.nCircleWalls);
    this.nCircleWalls = source.nCircleWalls;
    this.circleX.set(source.circleX.subarray(0, source.nCircleWalls));
    this.circleY.set(source.circleY.subarray(0, source.nCircleWalls));
    this.circleR.set(source.circleR.subarray(0, source.nCircleWalls));
    this.circleGroup.set(source.circleGroup.subarray(0, source.nCircleWalls));
    this.circleGhost.set(source.circleGhost.subarray(0, source.nCircleWalls));

    this.pairContacts = new Map(source.pairContacts);
    this.wallContacts = new Map(source.wallContacts);
    this.boundaryContacts = new Map(source.boundaryContacts);
    this.wallRevision = source.wallRevision;
    this.stateRevision = source.stateRevision;
    this.clearContactVisualizationState();
    return true;
  }

  invalidateContactHistory() {
    this.pairContacts.clear();
    this.wallContacts.clear();
    this.boundaryContacts.clear();
    this.clearContactVisualizationState();
    this.stateRevision++;
  }

  private clearContactVisualizationState() {
    this.contactNetwork = [];
    this.contactCount = 0;
    this.contactFx.fill(0, 0, this.n);
    this.contactFy.fill(0, 0, this.n);
  }

  addWall(x0: number, y0: number, x1: number, y1: number) {
    this.addWallWithGroup(x0, y0, x1, y1, -1);
  }

  addWallWithGroup(x0: number, y0: number, x1: number, y1: number, group: number) {
    this.ensureWallCapacity();
    const i = this.nWalls++;
    this.wx0[i] = x0;
    this.wy0[i] = y0;
    this.wx1[i] = x1;
    this.wy1[i] = y1;
    this.wallGroup[i] = group;
    this.wallGhost[i] = 0;
    this.rebuildWallEndpointMask();
    this.wallContacts.clear();
    this.clearContactVisualizationState();
    this.wallRevision++;
  }

  addCircleWallWithGroup(cx: number, cy: number, radius: number, group: number) {
    this.ensureCircleWallCapacity();
    const i = this.nCircleWalls++;
    this.circleX[i] = cx;
    this.circleY[i] = cy;
    this.circleR[i] = Math.max(1e-6, radius);
    this.circleGroup[i] = group;
    this.circleGhost[i] = 0;
    this.wallContacts.clear();
    this.clearContactVisualizationState();
    this.wallRevision++;
  }

  setWallGroupVisualOnly(group: number) {
    let changed = false;
    for (let i = 0; i < this.nWalls; i++) {
      if (this.wallGroup[i] !== group) continue;
      if (this.wallGhost[i] === 2) continue;
      this.wallGhost[i] = 2;
      changed = true;
    }
    if (changed) {
      this.wallContacts.clear();
      this.clearContactVisualizationState();
      this.wallRevision++;
    }
  }

  removeWallAt(idx: number) {
    if (idx < 0 || idx >= this.nWalls) return;
    const last = this.nWalls - 1;
    this.wx0[idx] = this.wx0[last];
    this.wy0[idx] = this.wy0[last];
    this.wx1[idx] = this.wx1[last];
    this.wy1[idx] = this.wy1[last];
    this.wallGroup[idx] = this.wallGroup[last];
    this.wallGhost[idx] = this.wallGhost[last];
    this.nWalls--;
    this.wallEndpointMask[idx] = this.wallEndpointMask[last];
    this.wallGhost[this.nWalls] = 0;
    this.wallEndpointMask[this.nWalls] = 0;
    this.wallEndpointScaleStart[idx] = this.wallEndpointScaleStart[last];
    this.wallEndpointScaleEnd[idx] = this.wallEndpointScaleEnd[last];
    this.wallEndpointScaleStart[this.nWalls] = 0;
    this.wallEndpointScaleEnd[this.nWalls] = 0;
    this.rebuildWallEndpointMask();
    this.wallContacts.clear();
    this.clearContactVisualizationState();
    this.wallRevision++;
  }

  removeCircleWallAt(idx: number) {
    if (idx < 0 || idx >= this.nCircleWalls) return;
    const last = this.nCircleWalls - 1;
    this.circleX[idx] = this.circleX[last];
    this.circleY[idx] = this.circleY[last];
    this.circleR[idx] = this.circleR[last];
    this.circleGroup[idx] = this.circleGroup[last];
    this.circleGhost[idx] = this.circleGhost[last];
    this.nCircleWalls--;
    this.circleGhost[this.nCircleWalls] = 0;
    this.wallContacts.clear();
    this.clearContactVisualizationState();
    this.wallRevision++;
  }

  getWallGroup(idx: number) {
    if (idx < 0 || idx >= this.nWalls) return -1;
    return this.wallGroup[idx];
  }

  setWallGroupGhost(group: number, ghost: boolean) {
    const value = ghost ? 1 : 0;
    let changed = false;
    for (let i = 0; i < this.nWalls; i++) {
      if (this.wallGroup[i] !== group) continue;
      if (this.wallGhost[i] === 2) continue;
      if (this.wallGhost[i] === value) continue;
      this.wallGhost[i] = value;
      changed = true;
    }
    for (let i = 0; i < this.nCircleWalls; i++) {
      if (this.circleGroup[i] !== group) continue;
      if (this.circleGhost[i] === value) continue;
      this.circleGhost[i] = value;
      changed = true;
    }
    if (changed) {
      this.wallContacts.clear();
      this.clearContactVisualizationState();
      this.wallRevision++;
    }
  }

  moveWallGroup(group: number, dx: number, dy: number) {
    if (Math.abs(dx) <= 1e-12 && Math.abs(dy) <= 1e-12) return;
    if (this.transformWallGroup(group, (x, y) => [x + dx, y + dy])) this.finishWallMotion();
  }

  dragWallGroup(group: number, dx: number, dy: number) {
    const travel = Math.hypot(dx, dy);
    if (travel <= 1e-9) return;
    const wallIndices: number[] = [];
    for (let i = 0; i < this.nWalls; i++) {
      if (this.wallGroup[i] === group && this.wallGhost[i] === 0) wallIndices.push(i);
    }
    for (let i = 0; i < this.nCircleWalls; i++) {
      if (this.circleGroup[i] === group && this.circleGhost[i] === 0) wallIndices.push(this.circleWallContactIndex(i));
    }
    if (this.n === 0 || wallIndices.length === 0) {
      this.moveWallGroup(group, dx, dy);
      return;
    }

    this.syncOrientationCache();
    let minHalfWidth = Infinity;
    const radii = new Float32Array(this.n);
    let maxRadius = 0;
    for (let i = 0; i < this.n; i++) {
      minHalfWidth = Math.min(minHalfWidth, this.a[i], this.b[i]);
      radii[i] = this.shape[i] === PARTICLE_SHAPE_SUPERELLIPSE ? Math.hypot(this.a[i], this.b[i]) : this.particleBroadRadius(i);
      maxRadius = Math.max(maxRadius, radii[i]);
    }
    // Short increments let contact propagate through the pile while the wall tracks the pointer.
    const slices = Math.min(32, Math.ceil(travel / Math.max(0.75, 0.4 * minHalfWidth)));
    const affected = new Set<number>();
    for (let slice = 0; slice < slices; slice++) {
      affected.clear();
      this.transformWallGroup(group, (x, y) => [x + dx / slices, y + dy / slices], affected);
      for (let i = 0; i < this.n; i++) {
        for (const wallIndex of wallIndices) {
          if (this.relaxDraggedWallContact(i, wallIndex, dx, dy)) affected.add(i);
        }
      }
      if (affected.size > 0) this.relaxDraggedPile(affected, radii, maxRadius);
    }
    this.finishWallMotion();
  }

  private relaxDraggedPile(affected: Set<number>, radii: Float32Array, maxRadius: number) {
    const visited = new Set<number>();
    for (let pass = 0; pass < 4; pass++) {
      let moved = false;
      visited.clear();
      rebuild(this.grid, this.x, this.y, this.n);
      for (const i of [...affected]) {
        visited.add(i);
        const range = Math.ceil((radii[i] + maxRadius) / this.grid.cell);
        forEachNeighborOf(this.grid, this.x[i], this.y[i], range, (j) => {
          if (visited.has(j)) return;
          const dx = this.x[j] - this.x[i];
          const dy = this.y[j] - this.y[i];
          const bound = radii[i] + radii[j];
          if (dx * dx + dy * dy >= bound * bound) return;
          const contact = this.solvePairContactByAlgorithm(i, j, undefined);
          if (!contact) return;
          const radius = Math.min(this.a[i], this.b[i], this.a[j], this.b[j]);
          const correction = Math.min(contact.overlap - 0.12 * radius, 0.5 * radius);
          if (correction <= 0) return;
          const share = this.m[j] / Math.max(1e-6, this.m[i] + this.m[j]);
          const ix = correction * share * contact.nx;
          const iy = correction * share * contact.ny;
          const jx = correction * (1 - share) * contact.nx;
          const jy = correction * (1 - share) * contact.ny;
          const movedI = this.shiftDraggedParticle(i, -ix, -iy);
          const movedJ = this.shiftDraggedParticle(j, jx, jy);
          if (movedI) affected.add(i);
          if (movedJ) affected.add(j);
          moved = moved || movedI || movedJ;
        });
      }
      for (const i of affected) {
        for (let wall = 0; wall < this.nWalls; wall++) {
          if (this.wallGhost[wall] === 0) moved = this.relaxDraggedWallContact(i, wall) || moved;
        }
        for (let wall = 0; wall < this.nCircleWalls; wall++) {
          if (this.circleGhost[wall] === 0) moved = this.relaxDraggedWallContact(i, this.circleWallContactIndex(wall)) || moved;
        }
      }
      if (!moved) break;
    }
  }

  private relaxDraggedWallContact(i: number, wallIndex: number, motionX = 0, motionY = 0) {
    const contact = wallIndex >= 0 ? this.solveWallContact(i, wallIndex) : this.solveCircleWallContact(i, -wallIndex - 1);
    if (!contact) return false;
    if ((motionX !== 0 || motionY !== 0) && contact.nx * motionX + contact.ny * motionY <= 0) return false;
    const correction = contact.overlap - 0.12 * Math.min(this.a[i], this.b[i]);
    if (correction <= 0) return false;
    return this.shiftDraggedParticle(i, correction * contact.nx, correction * contact.ny);
  }

  private shiftDraggedParticle(i: number, dx: number, dy: number, movingGroup?: number) {
    const x = this.x[i];
    const y = this.y[i];
    this.x[i] = Math.max(Math.min(x, 0.05), Math.min(Math.max(x, this.width - 0.05), x + dx));
    this.y[i] = Math.max(Math.min(y, 0.05), Math.min(Math.max(y, this.height - 0.05), y + dy));
    const hit = this.findSweptWallHit(i, x, y, movingGroup);
    if (hit) {
      // Stop just before crossing a solid wall, even if there is no room for full clearance.
      const fraction = Math.max(0, hit.t - 0.05 / Math.hypot(this.x[i] - x, this.y[i] - y));
      this.x[i] = x + fraction * (this.x[i] - x);
      this.y[i] = y + fraction * (this.y[i] - y);
    }
    return this.x[i] !== x || this.y[i] !== y;
  }

  rotateWallGroup(group: number, angle: number, cx: number, cy: number) {
    if (Math.abs(angle) <= 1e-12) return;
    // Break long arcs into short chords so that endpoints follow the rotation
    // instead of sweeping directly from their starting pose to their final pose.
    const parts = Math.ceil(Math.abs(angle) / (Math.PI / 36));
    const c = Math.cos(angle / parts);
    const s = Math.sin(angle / parts);
    for (let part = 0; part < parts; part++) {
      if (!this.transformWallGroup(group, (x, y) => [
        cx + c * (x - cx) - s * (y - cy),
        cy + s * (x - cx) + c * (y - cy),
      ])) return;
    }
    this.finishWallMotion();
  }

  setWallEndpoints(index: number, ax: number, ay: number, bx: number, by: number) {
    if (index < 0 || index >= this.nWalls) return false;
    const from = this.wallPose(index);
    const to: SegmentPose = [ax, ay, bx, by];
    if (from.every((coord, i) => Math.abs(coord - to[i]) <= 1e-6)) return false;
    this.writeWallPose(index, to);
    if (this.wallGhost[index] === 0) {
      this.resolveWallMotion(this.wallGroup[index], [{ from, to }], []);
    }
    this.finishWallMotion();
    return true;
  }

  private transformWallGroup(group: number, transform: (x: number, y: number) => [number, number], draggedParticles?: Set<number>) {
    const segments: Array<{ from: SegmentPose; to: SegmentPose }> = [];
    const circles: Array<{ cx: number; cy: number; dx: number; dy: number; radius: number }> = [];
    let found = false;
    for (let i = 0; i < this.nWalls; i++) {
      if (this.wallGroup[i] !== group) continue;
      const from = this.wallPose(i);
      const to: SegmentPose = [...transform(from[0], from[1]), ...transform(from[2], from[3])];
      this.writeWallPose(i, to);
      if (this.wallGhost[i] === 0) segments.push({ from, to });
      found = true;
    }
    for (let i = 0; i < this.nCircleWalls; i++) {
      if (this.circleGroup[i] !== group) continue;
      const [cx, cy] = transform(this.circleX[i], this.circleY[i]);
      const dx = cx - this.circleX[i];
      const dy = cy - this.circleY[i];
      this.circleX[i] = cx;
      this.circleY[i] = cy;
      if (this.circleGhost[i] === 0 && (dx !== 0 || dy !== 0)) circles.push({ cx, cy, dx, dy, radius: this.circleR[i] });
      found = true;
    }
    this.resolveWallMotion(group, segments, circles, draggedParticles);
    return found;
  }

  private wallPose(index: number): SegmentPose {
    return [this.wx0[index], this.wy0[index], this.wx1[index], this.wy1[index]];
  }

  private writeWallPose(index: number, [ax, ay, bx, by]: SegmentPose) {
    this.wx0[index] = ax;
    this.wy0[index] = ay;
    this.wx1[index] = bx;
    this.wy1[index] = by;
  }

  private finishWallMotion() {
    this.rebuildWallEndpointMask();
    this.wallContacts.clear();
    this.clearContactVisualizationState();
    this.wallRevision++;
  }

  private resolveWallMotion(
    group: number,
    segments: Array<{ from: SegmentPose; to: SegmentPose }>,
    circles: Array<{ cx: number; cy: number; dx: number; dy: number; radius: number }>,
    draggedParticles?: Set<number>,
  ) {
    if (segments.length === 0 && circles.length === 0) return;
    for (let i = 0; i < this.n; i++) {
      const x = this.x[i];
      const y = this.y[i];
      let first: SweptWallHit | null = null;
      for (const { from, to } of segments) {
        const hit = this.sweptMovingSegmentHit(x, y, from, to);
        if (hit && (!first || hit.t < first.t)) first = hit;
      }
      for (const { cx, cy, dx, dy, radius } of circles) {
        // Evaluate the particle path relative to the moving circle's center.
        const hit = this.sweptCircleWallHit(x + dx, y + dy, x, y, cx, cy, radius);
        if (hit && (!first || hit.t < first.t)) first = hit;
      }
      if (!first) continue;
      this.applySweptWallHit(i, first);
      if (draggedParticles) {
        const dx = this.x[i] - x;
        const dy = this.y[i] - y;
        this.x[i] = x;
        this.y[i] = y;
        this.shiftDraggedParticle(i, dx, dy, group);
        draggedParticles.add(i);
        continue;
      }
      const blocker = this.findSweptWallHit(i, x, y, group);
      if (blocker) this.applySweptWallHit(i, blocker);
    }
  }

  step() {
    this.solveStep(true);
  }

  sampleContactNetwork() {
    this.solveStep(false);
    return this.contactNetwork;
  }

  private solveStep(advance: boolean) {
    const { n, x, y, vx, vy, ax, ay, th, w, fx, fy, contactFx, contactFy, T, m, I } = this;
    if (n === 0) {
      this.contactCount = 0;
      this.contactNetwork = [];
      return;
    }

    const substeps = this.effectiveSubsteps();
    const stepDt = this.p.dt / substeps;
    const kn = Math.max(1, this.p.kn);
    const kt = Math.max(1, this.p.kt);
    const mu = Math.max(0, this.p.mu);
    const knw = Math.max(1, this.p.knw);
    const ktw = Math.max(1, this.p.ktw);
    const muw = Math.max(0, this.p.muw);
    const speedLimit = Math.max(1, this.p.maxSpeed);

    let pairContacts = this.pairContacts;
    let wallContacts = this.wallContacts;
    let boundaryContacts = this.boundaryContacts;
    let totalContacts = 0;
    const contactNetworkByKey = new Map<string, ContactNetworkEdge>();
    const rollingTorqueLimit = new Float32Array(n);

    for (let s = 0; s < (advance ? substeps : 1); s++) {
      this.syncOrientationCache();
      fx.fill(0, 0, n);
      fy.fill(0, 0, n);
      contactFx.fill(0, 0, n);
      contactFy.fill(0, 0, n);
      this.wallContactFx.fill(0, 0, n);
      this.wallContactFy.fill(0, 0, n);
      T.fill(0, 0, n);
      rollingTorqueLimit.fill(0, 0, n);

      for (let i = 0; i < n; i++) {
        fx[i] += this.p.gx * m[i];
        fy[i] += this.p.gy * m[i];
      }

      rebuild(this.grid, x, y, n);

      const nextPairContacts = new Map<number, ContactState>();
      const nextWallContacts = new Map<number, ContactState>();
      const nextBoundaryContacts = new Map<number, ContactState>();

      forEachNeighborPair(this.grid, x, y, (i, j) => {
        const key = this.pairKey(i, j);
        const prev = pairContacts.get(key);
        const contact = this.solvePairContactByAlgorithm(i, j, prev);
        if (!contact && prev) {
          const retained = this.retainedPairContactHistory(i, j, prev);
          if (retained) nextPairContacts.set(key, retained);
          return;
        }
        if (!contact) return;

        totalContacts++;

        const rix = contact.pix - x[i];
        const riy = contact.piy - y[i];
        const rjx = contact.pjx - x[j];
        const rjy = contact.pjy - y[j];

        const vix = vx[i] - w[i] * riy;
        const viy = vy[i] + w[i] * rix;
        const vjx = vx[j] - w[j] * rjy;
        const vjy = vy[j] + w[j] * rjx;
        const dvx = vjx - vix;
        const dvy = vjy - viy;

        const vn = dvx * contact.nx + dvy * contact.ny;
        const vt = dvx * contact.tx + dvy * contact.ty;

        const pairRestitution = this.p.e;
        const tangentialDampingScale = 1;
        const meff = (m[i] * m[j]) / Math.max(1e-6, m[i] + m[j]);
        const overlapForForce = this.pairOverlapForForce(i, j, contact.overlap);
        const contactStiffness = contactStiffnessFor(this.p, kn, kt, overlapForForce, this.particleRadius(i), this.particleRadius(j));
        const fnDamp = this.normalDampingForce(
          meff,
          contactStiffness.kn,
          pairRestitution,
          vn,
          overlapForForce,
          stepDt,
          Math.min(this.particleRadius(i), this.particleRadius(j)),
        );
        const normalForce = normalContactForce(contactStiffness, fnDamp);
        const Fn = normalForce.fn;
        const pairRollingLimit = this.contactRollingTorqueLimit(mu, normalForce.frictionNormal, Math.min(this.particleRadius(i), this.particleRadius(j)));
        rollingTorqueLimit[i] += pairRollingLimit;
        rollingTorqueLimit[j] += pairRollingLimit;
        const historyAlignedPair = this.isSymbolic(i) || this.isSymbolic(j) || this.isMixedPolygonSupportPair(i, j);
        const tangentialPrev = historyAlignedPair ? this.contactHistoryForNormal(prev, contact.nx, contact.ny, 0.92) : prev;

        const tangential = resolveTangentialContact(
          tangentialPrev,
          contact.feature ?? 0,
          contact.tx,
          contact.ty,
          vt,
          stepDt,
          contactStiffness.kt,
          tangentialDamping(meff, contactStiffness.kt, pairRestitution) * tangentialDampingScale,
          mu * normalForce.frictionNormal,
          {
            effectiveMass: this.tangentialEffectiveMassPair(i, j, rix, riy, rjx, rjy, contact.tx, contact.ty),
            staticVelocityThreshold: this.staticFrictionVelocityThreshold(Math.min(this.particleRadius(i), this.particleRadius(j)), stepDt),
          },
        );

        tangential.state.nx = contact.nx;
        tangential.state.ny = contact.ny;
        nextPairContacts.set(key, tangential.state);

        const Fx = Fn * contact.nx + tangential.force * contact.tx;
        const Fy = Fn * contact.ny + tangential.force * contact.ty;
        fx[i] -= Fx;
        fy[i] -= Fy;
        fx[j] += Fx;
        fy[j] += Fy;
        contactFx[i] -= Fx;
        contactFy[i] -= Fy;
        contactFx[j] += Fx;
        contactFy[j] += Fy;

        T[i] += this.cross2(rix, riy, -Fx, -Fy);
        T[j] += this.cross2(rjx, rjy, Fx, Fy);

        this.recordContactNetworkEdge(
          contactNetworkByKey,
          `p:${key}`,
          {
            id: `p:${key}`,
            ia: i,
            ib: j,
            ax: x[i],
            ay: y[i],
            bx: x[j],
            by: y[j],
            cx: 0.5 * (contact.pix + contact.pjx),
            cy: 0.5 * (contact.piy + contact.pjy),
            nx: contact.nx,
            ny: contact.ny,
            force: Math.hypot(Fx, Fy),
            normalForce: Math.abs(Fn),
            tangentialForce: Math.abs(tangential.force),
            kind: 'particle',
          },
        );
      }, this.broadPhaseNeighborRange());

      for (let i = 0; i < n; i++) {
        const groupedWallContacts = new Map<number, { wallIndex: number; contacts: WallContact[] }>();
        for (let widx = 0; widx < this.nWalls; widx++) {
          if (this.wallGhost[widx] !== 0) continue;
          const contact = this.solveWallContact(i, widx);
          if (!contact) continue;
          const groupKey = this.wallGroupKey(widx);
          const group = groupedWallContacts.get(groupKey);
          if (!group) {
            groupedWallContacts.set(groupKey, { wallIndex: widx, contacts: [contact] });
            continue;
          }
          group.contacts.push(contact);
          const best = this.pickBetterWallContact(contact, group.contacts[0]);
          if (best === contact) group.wallIndex = widx;
        }
        for (let cidx = 0; cidx < this.nCircleWalls; cidx++) {
          if (this.circleGhost[cidx] !== 0) continue;
          const contact = this.solveCircleWallContact(i, cidx);
          if (!contact) continue;
          const groupKey = this.circleWallGroupKey(cidx);
          const group = groupedWallContacts.get(groupKey);
          const wallIndex = this.circleWallContactIndex(cidx);
          if (!group) {
            groupedWallContacts.set(groupKey, { wallIndex, contacts: [contact] });
            continue;
          }
          group.contacts.push(contact);
          const best = this.pickBetterWallContact(contact, group.contacts[0]);
          if (best === contact) group.wallIndex = wallIndex;
        }

        for (const { wallIndex, contacts } of groupedWallContacts.values()) {
          const mergedContact = this.mergeWallContacts(contacts);
          if (!mergedContact) continue;
          totalContacts++;

          const key = this.wallKey(i, wallIndex);
          const prev = wallContacts.get(key);
          const contact = this.orientWallContact(mergedContact, prev);

          const rix = contact.px - x[i];
          const riy = contact.py - y[i];
          const vcx = vx[i] - w[i] * riy;
          const vcy = vy[i] + w[i] * rix;
          const vn = vcx * contact.nx + vcy * contact.ny;
          const vt = vcx * contact.tx + vcy * contact.ty;

          const strength = this.contactStrength(contact);
          const openEndpoint = contact.feature !== 0;
          const rawOverlapForForce = openEndpoint
            ? Math.min(contact.overlap, Math.max(Math.max(1, this.p.wallRadius) * 1.5, this.particleRadius(i) * 0.12))
            : contact.overlap;
          const overlapForForce = this.wallOverlapForForce(i, rawOverlapForForce);
          const wallKn = openEndpoint ? knw * strength : knw;
          const wallKt = openEndpoint ? ktw * Math.max(0.25, strength) : ktw;
          const wallMu = openEndpoint ? muw * Math.max(0.35, strength) : muw;
          const wallRestitution = this.p.ew;
          const wallTangentialDampingScale = 1;
          const endpointContactStiffness = contactStiffnessFor(
            this.p,
            wallKn,
            wallKt,
            overlapForForce,
            this.particleRadius(i),
            Number.POSITIVE_INFINITY,
          );
          const contactCt = tangentialDamping(m[i], endpointContactStiffness.kt, wallRestitution) * wallTangentialDampingScale;
          const fnDamp = this.normalDampingForce(
            m[i],
            endpointContactStiffness.kn,
            wallRestitution,
            vn,
            openEndpoint ? overlapForForce * Math.min(0.25, strength) : overlapForForce,
            stepDt,
            this.particleRadius(i),
          );
          const normalForce = normalContactForce(endpointContactStiffness, fnDamp);
          const Fn = normalForce.fn;
          rollingTorqueLimit[i] += this.contactRollingTorqueLimit(wallMu, normalForce.frictionNormal, this.particleRadius(i));
          const tangentialPrev = this.isSymbolic(i) ? this.contactHistoryForNormal(prev, contact.nx, contact.ny, 0.92) : prev;

          const tangential = resolveTangentialContact(
            tangentialPrev,
            contact.feature,
            contact.tx,
            contact.ty,
            vt,
            stepDt,
            endpointContactStiffness.kt,
            contactCt,
            wallMu * normalForce.frictionNormal,
            {
              effectiveMass: this.tangentialEffectiveMassWall(i, rix, riy, contact.tx, contact.ty),
              staticVelocityThreshold: this.staticFrictionVelocityThreshold(this.particleRadius(i), stepDt),
            },
          );

          tangential.state.nx = contact.nx;
          tangential.state.ny = contact.ny;
          nextWallContacts.set(key, tangential.state);

          const Fx = Fn * contact.nx + tangential.force * contact.tx;
          const Fy = Fn * contact.ny + tangential.force * contact.ty;
          fx[i] += Fx;
          fy[i] += Fy;
          contactFx[i] += Fx;
          contactFy[i] += Fy;
          this.wallContactFx[i] += Fx;
          this.wallContactFy[i] += Fy;
          T[i] += this.cross2(rix, riy, Fx, Fy);

          this.recordContactNetworkEdge(
            contactNetworkByKey,
            `w:${key}`,
            {
              id: `w:${key}`,
              ia: i,
              ib: -1,
              ax: x[i],
              ay: y[i],
              bx: contact.px,
              by: contact.py,
              cx: contact.px,
              cy: contact.py,
              nx: contact.nx,
              ny: contact.ny,
              force: Math.hypot(Fx, Fy),
              normalForce: Math.abs(Fn),
              tangentialForce: Math.abs(tangential.force),
              kind: 'wall',
              wallAnchor: contacts.length === 1 && contact.feature === 0
                ? this.wallDisplayAnchor(i, wallIndex, contact)
                : undefined,
            },
          );
        }
      }

      const boundarySegments: Array<[number, number, number, number]> = [
        [0, 0, this.width, 0],
        [this.width, 0, this.width, this.height],
        [this.width, this.height, 0, this.height],
        [0, this.height, 0, 0],
      ];
      const boundaryNormals: Array<[number, number]> = [
        [0, 1],
        [-1, 0],
        [0, -1],
        [1, 0],
      ];

      for (let i = 0; i < n; i++) {
        for (let bidx = 0; bidx < boundarySegments.length; bidx++) {
          const segment = boundarySegments[bidx];
          const normal = boundaryNormals[bidx];
          const contact = this.solveBoundaryContact(
            i,
            segment[0],
            segment[1],
            segment[2],
            segment[3],
            normal[0],
            normal[1],
          );
          if (!contact) continue;

          totalContacts++;

          const key = this.boundaryKey(i, bidx);
          const prev = boundaryContacts.get(key);
          const orientedContact = this.orientWallContact(contact, prev);

          const rix = orientedContact.px - x[i];
          const riy = orientedContact.py - y[i];
          const vcx = vx[i] - w[i] * riy;
          const vcy = vy[i] + w[i] * rix;
          const vn = vcx * orientedContact.nx + vcy * orientedContact.ny;
          const vt = vcx * orientedContact.tx + vcy * orientedContact.ty;

          const boundaryRestitution = this.p.ew;
          const boundaryTangentialDampingScale = 1;
          const boundaryOverlapForForce = this.wallOverlapForForce(i, orientedContact.overlap);
          const contactStiffness = contactStiffnessFor(this.p, knw, ktw, boundaryOverlapForForce, this.particleRadius(i), Number.POSITIVE_INFINITY);
          const fnDamp = this.normalDampingForce(
            m[i],
            contactStiffness.kn,
            boundaryRestitution,
            vn,
            boundaryOverlapForForce,
            stepDt,
            this.particleRadius(i),
          );
          const normalForce = normalContactForce(contactStiffness, fnDamp);
          const Fn = normalForce.fn;
          rollingTorqueLimit[i] += this.contactRollingTorqueLimit(muw, normalForce.frictionNormal, this.particleRadius(i));
          const tangentialPrev = this.isSymbolic(i)
            ? this.contactHistoryForNormal(prev, orientedContact.nx, orientedContact.ny, 0.92)
            : prev;

          const tangential = resolveTangentialContact(
            tangentialPrev,
            orientedContact.feature,
            orientedContact.tx,
            orientedContact.ty,
            vt,
            stepDt,
            contactStiffness.kt,
            tangentialDamping(m[i], contactStiffness.kt, boundaryRestitution) * boundaryTangentialDampingScale,
            muw * normalForce.frictionNormal,
            {
              effectiveMass: this.tangentialEffectiveMassWall(i, rix, riy, orientedContact.tx, orientedContact.ty),
              staticVelocityThreshold: this.staticFrictionVelocityThreshold(this.particleRadius(i), stepDt),
            },
          );

          tangential.state.nx = orientedContact.nx;
          tangential.state.ny = orientedContact.ny;
          nextBoundaryContacts.set(key, tangential.state);

          const Fx = Fn * orientedContact.nx + tangential.force * orientedContact.tx;
          const Fy = Fn * orientedContact.ny + tangential.force * orientedContact.ty;
          fx[i] += Fx;
          fy[i] += Fy;
          contactFx[i] += Fx;
          contactFy[i] += Fy;
          this.wallContactFx[i] += Fx;
          this.wallContactFy[i] += Fy;
          T[i] += this.cross2(rix, riy, Fx, Fy);

          this.recordContactNetworkEdge(
            contactNetworkByKey,
            `b:${key}`,
            {
              id: `b:${key}`,
              ia: i,
              ib: -1,
              ax: x[i],
              ay: y[i],
              bx: orientedContact.px,
              by: orientedContact.py,
              cx: orientedContact.px,
              cy: orientedContact.py,
              nx: orientedContact.nx,
              ny: orientedContact.ny,
              force: Math.hypot(Fx, Fy),
              normalForce: Math.abs(Fn),
              tangentialForce: Math.abs(tangential.force),
              kind: 'wall',
              wallAnchor: this.boundaryDisplayAnchor(i, segment, normal),
            },
          );
        }
      }

      // A diagnostic sample uses the current geometry without stepping the
      // particles or advancing persistent contact history.
      if (!advance) break;
      pairContacts = nextPairContacts;
      wallContacts = nextWallContacts;
      boundaryContacts = nextBoundaryContacts;

      for (let i = 0; i < n; i++) {
        const axi = fx[i] / Math.max(1e-6, m[i]);
        const ayi = fy[i] / Math.max(1e-6, m[i]);
        const dampF = 1 / (1 + Math.max(0, this.p.damp) * stepDt);

        vx[i] = (vx[i] + (ax[i] + axi) * 0.5 * stepDt) * dampF;
        vy[i] = (vy[i] + (ay[i] + ayi) * 0.5 * stepDt) * dampF;
        ax[i] = axi;
        ay[i] = ayi;

        const vmag = Math.hypot(vx[i], vy[i]);
        if (vmag > speedLimit) {
          const scale = speedLimit / vmag;
          vx[i] *= scale;
          vy[i] *= scale;
        }

        const prevX = x[i];
        const prevY = y[i];
        x[i] += vx[i] * stepDt + 0.5 * ax[i] * stepDt * stepDt;
        y[i] += vy[i] * stepDt + 0.5 * ay[i] * stepDt * stepDt;

        const polygonDepinningTorque = this.polygonVertexDepinningTorque(i, this.wallContactFx[i], this.wallContactFy[i], T[i]);
        const rollingLimit = this.effectiveRollingTorqueLimit(i, rollingTorqueLimit[i]);
        const torque = this.isSymbolic(i)
          ? T[i]
          : this.applyStaticRollingResistance(T[i], rollingLimit) + polygonDepinningTorque;
        const alph = torque / Math.max(1e-6, I[i]);
        const rollingDamp = this.isNonCircularPolygon(i) ? this.p.rollingDrag * POLYGON_ROLLING_RESISTANCE_SCALE : this.p.rollingDrag;
        const polygonContactDamp =
          this.isNonCircularPolygon(i) &&
          contactFx[i] * contactFx[i] + contactFy[i] * contactFy[i] > 1e-12
            ? POLYGON_CONTACT_ANGULAR_DAMPING
            : 0;
        const symbolicContactDamp =
          this.shape[i] === PARTICLE_SHAPE_KAN &&
          contactFx[i] * contactFx[i] + contactFy[i] * contactFy[i] > 1e-12
            ? SYMBOLIC_CONTACT_ANGULAR_DAMPING
            : 0;
        const wDamp = 1 / (1 + Math.max(0, this.p.damp + rollingDamp + polygonContactDamp + symbolicContactDamp) * stepDt);
        w[i] = (w[i] + alph * stepDt) * wDamp;
        th[i] += w[i] * stepDt + 0.5 * alph * stepDt * stepDt;
        if (this.p.useOrientationCache) this.syncParticleOrientationCache(i);
        this.enforceSweptWallConstraints(i, prevX, prevY);
      }
    }

    this.pairContacts = pairContacts;
    this.wallContacts = wallContacts;
    this.boundaryContacts = boundaryContacts;
    this.contactCount = totalContacts;
    this.contactNetwork = Array.from(contactNetworkByKey.values());
  }

  private recordContactNetworkEdge(contactNetworkByKey: Map<string, ContactNetworkEdge>, key: string, edge: ContactNetworkEdge) {
    const existing = contactNetworkByKey.get(key);
    if (!existing || edge.force >= existing.force) contactNetworkByKey.set(key, edge);
  }

  private wallDisplayAnchor(i: number, index: number, contact: WallContact): WallDisplayAnchor | undefined {
    // Keep the display tied to the particle's position. The solver's surface
    // sample can move along the wall as the particle rotates or compresses.
    if (index < 0) {
      const circle = -index - 1;
      const cx = this.circleX[circle];
      const cy = this.circleY[circle];
      if (Math.hypot(this.x[i] - cx, this.y[i] - cy) <= 1e-9) return undefined;
      const point = this.closestPointOnCircle(this.x[i], this.y[i], cx, cy, this.circleR[circle]);
      const side = point.signedDistance < 0 ? -1 : 1;
      return { x: point.x, y: point.y, nx: side * point.ux, ny: side * point.uy };
    }
    const [ax, ay, bx, by] = this.wallPose(index);
    const point = this.closestPointOnSegment(this.x[i], this.y[i], ax, ay, bx, by);
    if (point.t <= 1e-6 || point.t >= 1 - 1e-6) return undefined;
    const length = Math.hypot(bx - ax, by - ay);
    if (length <= 1e-9) return undefined;
    const nx = (ay - by) / length;
    const ny = (bx - ax) / length;
    const side = nx * contact.nx + ny * contact.ny < 0 ? -1 : 1;
    return { x: point.x, y: point.y, nx: side * nx, ny: side * ny };
  }

  private boundaryDisplayAnchor(i: number, [ax, ay, bx, by]: SegmentPose, [nx, ny]: [number, number]): WallDisplayAnchor {
    const { x, y } = this.closestPointOnSegment(this.x[i], this.y[i], ax, ay, bx, by);
    return { x, y, nx, ny };
  }

  private polygonVertexDepinningTorque(i: number, wallFx: number, wallFy: number, existingTorque: number) {
    if (!this.isNonCircularPolygon(i)) return 0;
    const wallForce = Math.hypot(wallFx, wallFy);
    if (wallForce <= 1e-9) return 0;
    const radius = this.particleRadius(i);
    const torqueScale = wallForce * radius;
    if (Math.abs(existingTorque) > torqueScale * POLYGON_VERTEX_DEPIN_EXISTING_TORQUE_FRACTION) return 0;
    const quietScale = Math.max(0, 1 - Math.abs(this.w[i]) / POLYGON_VERTEX_DEPIN_MAX_OMEGA);
    if (quietScale <= 0) return 0;

    const support = this.polygonSupportVertexInfo(i, -wallFx / wallForce, -wallFy / wallForce);
    if (support.weight < POLYGON_VERTEX_DEPIN_MIN_WEIGHT) return 0;
    const vertexScale = (support.weight - POLYGON_VERTEX_DEPIN_MIN_WEIGHT) / (1 - POLYGON_VERTEX_DEPIN_MIN_WEIGHT);
    const direction =
      Math.abs(existingTorque) > torqueScale * 1e-4
        ? Math.sign(existingTorque)
        : Math.abs(this.w[i]) > 1e-5
          ? Math.sign(this.w[i])
          : support.direction;
    return direction * torqueScale * POLYGON_VERTEX_DEPIN_TORQUE_FRACTION * vertexScale * quietScale;
  }

  private effectiveRollingTorqueLimit(i: number, limit: number) {
    return this.isNonCircularPolygon(i) ? limit * POLYGON_ROLLING_RESISTANCE_SCALE : limit;
  }

  private polygonSupportVertexInfo(i: number, dirx: number, diry: number) {
    const sides = this.polygonEdges(i);
    const c = this.orientationCos(i);
    const s = this.orientationSin(i);
    const dlx = c * dirx + s * diry;
    const dly = -s * dirx + c * diry;
    const dl = Math.hypot(dlx, dly) || 1;
    const ux = dlx / dl;
    const uy = dly / dl;
    const round = this.polygonRoundRadius(i, sides);
    const coreA = Math.max(1e-6, this.a[i] - round);
    const coreB = Math.max(1e-6, this.b[i] - round);
    const angleOffset = Math.PI / sides;
    const sector = (2 * Math.PI) / sides;
    let bestIndex = 0;
    let bestDot = -Number.MAX_VALUE;
    for (let k = 0; k < sides; k++) {
      const angle = angleOffset + k * sector;
      const dot = coreA * Math.cos(angle) * ux + coreB * Math.sin(angle) * uy;
      if (dot > bestDot) {
        bestDot = dot;
        bestIndex = k;
      }
    }

    const prevIndex = (bestIndex + sides - 1) % sides;
    const nextIndex = (bestIndex + 1) % sides;
    const prevAngle = angleOffset + prevIndex * sector;
    const nextAngle = angleOffset + nextIndex * sector;
    const prevDot = coreA * Math.cos(prevAngle) * ux + coreB * Math.sin(prevAngle) * uy;
    const nextDot = coreA * Math.cos(nextAngle) * ux + coreB * Math.sin(nextAngle) * uy;
    const faceBand = Math.max(0.15, round * 0.65, Math.min(coreA, coreB) * 0.025);
    const weight = this.smoothstep(Math.max(0, Math.min(1, (bestDot - Math.max(prevDot, nextDot)) / faceBand)));
    let direction = prevDot > nextDot ? 1 : -1;
    if (Math.abs(prevDot - nextDot) <= Math.max(1e-9, faceBand * 1e-3)) {
      direction = Math.sin((i + 1) * 12.9898 + (bestIndex + 1) * 78.233) >= 0 ? 1 : -1;
    }
    return { weight, direction };
  }

  enforceSweptWallConstraints(i: number, prevX: number, prevY: number) {
    if (!Number.isFinite(prevX) || !Number.isFinite(prevY) || !Number.isFinite(this.x[i]) || !Number.isFinite(this.y[i])) return;
    if (this.x[i] !== prevX || this.y[i] !== prevY) {
      const hit = this.findSweptWallHit(i, prevX, prevY);
      if (hit) {
        this.applySweptWallHit(i, hit);
        // A full clearance correction can reach another wall in a narrow gap.
        if (this.findSweptWallHit(i, prevX, prevY)) {
          this.x[i] = prevX;
          this.y[i] = prevY;
        }
      }
    }
    if (this.shape[i] === PARTICLE_SHAPE_POLYGON) {
      const x = this.x[i];
      const y = this.y[i];
      this.projectPolygonOutOfWalls(i);
      this.projectPolygonInsideBoundary(i);
      if ((this.x[i] !== x || this.y[i] !== y) && this.findSweptWallHit(i, x, y)) {
        this.x[i] = x;
        this.y[i] = y;
      }
    }
  }

  private findSweptWallHit(i: number, prevX: number, prevY: number, excludedGroup?: number): SweptWallHit | null {
    const x = this.x[i];
    const y = this.y[i];
    let best: SweptWallHit | null = null;
    for (let widx = 0; widx < this.nWalls; widx++) {
      if (this.wallGhost[widx] !== 0 || this.wallGroup[widx] === excludedGroup) continue;
      const hit = this.sweptSegmentWallHit(prevX, prevY, x, y, this.wx0[widx], this.wy0[widx], this.wx1[widx], this.wy1[widx]);
      if (hit && (!best || hit.t < best.t)) best = hit;
    }
    for (let cidx = 0; cidx < this.nCircleWalls; cidx++) {
      if (this.circleGhost[cidx] !== 0 || this.circleGroup[cidx] === excludedGroup) continue;
      const hit = this.sweptCircleWallHit(prevX, prevY, x, y, this.circleX[cidx], this.circleY[cidx], this.circleR[cidx]);
      if (hit && (!best || hit.t < best.t)) best = hit;
    }
    return best;
  }

  private sweptSegmentWallHit(prevX: number, prevY: number, x: number, y: number, ax: number, ay: number, bx: number, by: number): SweptWallHit | null {
    if (Math.max(prevX, x) < Math.min(ax, bx) || Math.min(prevX, x) > Math.max(ax, bx) ||
        Math.max(prevY, y) < Math.min(ay, by) || Math.min(prevY, y) > Math.max(ay, by)) return null;
    const sx = bx - ax;
    const sy = by - ay;
    const start = this.cross2(sx, sy, prevX - ax, prevY - ay);
    const end = this.cross2(sx, sy, x - ax, y - ay);
    if (start === 0 || start * end > 0) return null;

    const t = start / (start - end);
    const hitX = prevX + (x - prevX) * t;
    const hitY = prevY + (y - prevY) * t;
    const offset = (hitX - ax) * sx + (hitY - ay) * sy;
    const lengthSquared = sx * sx + sy * sy;
    if (offset < 0 || offset > lengthSquared) return null;

    const side = Math.sign(start) / Math.sqrt(lengthSquared);
    return { t, nx: -sy * side, ny: sx * side, x: hitX, y: hitY };
  }

  private sweptMovingSegmentHit(x: number, y: number, [ax, ay, bx, by]: SegmentPose, [nextAx, nextAy, nextBx, nextBy]: SegmentPose): SweptWallHit | null {
    if (x < Math.min(ax, bx, nextAx, nextBx) || x > Math.max(ax, bx, nextAx, nextBx) ||
        y < Math.min(ay, by, nextAy, nextBy) || y > Math.max(ay, by, nextAy, nextBy)) return null;
    const sx = bx - ax;
    const sy = by - ay;
    const nextSx = nextBx - nextAx;
    const nextSy = nextBy - nextAy;
    const nextLength = Math.hypot(nextSx, nextSy);
    if (nextLength <= 1e-9) return null;

    // The signed cross product of the line direction and relative particle
    // position is quadratic when both wall endpoints move linearly.
    const px = x - ax;
    const py = y - ay;
    const dx = ax - nextAx;
    const dy = ay - nextAy;
    const dsx = nextSx - sx;
    const dsy = nextSy - sy;
    const a = this.cross2(dsx, dsy, dx, dy);
    const b = this.cross2(sx, sy, dx, dy) + this.cross2(dsx, dsy, px, py);
    const c = this.cross2(sx, sy, px, py);
    let times: number[];
    if (Math.abs(a) <= 1e-12) {
      if (Math.abs(b) <= 1e-12) return null;
      times = [-c / b];
    } else {
      const discriminant = b * b - 4 * a * c;
      if (discriminant <= 0) return null;
      const q = -0.5 * (b + (b < 0 ? -1 : 1) * Math.sqrt(discriminant));
      const t0 = q / a;
      const t1 = c / q;
      times = [Math.min(t0, t1), Math.max(t0, t1)];
    }
    for (const time of times) {
      if (time <= 0 || time > 1 + 1e-9) continue;
      const t = Math.min(1, time);
      const wallX = sx + t * dsx;
      const wallY = sy + t * dsy;
      const lengthSquared = wallX * wallX + wallY * wallY;
      if (lengthSquared <= 1e-18) continue;
      const fraction = ((px + t * dx) * wallX + (py + t * dy) * wallY) / lengthSquared;
      if (fraction < 0 || fraction > 1) continue;

      const side = -Math.sign(2 * a * t + b) / nextLength;
      return { t, nx: -nextSy * side, ny: nextSx * side, x: nextAx + fraction * nextSx, y: nextAy + fraction * nextSy };
    }
    return null;
  }

  private sweptCircleWallHit(prevX: number, prevY: number, x: number, y: number, cx: number, cy: number, radius: number): SweptWallHit | null {
    if (radius <= 1e-9 ||
        Math.max(prevX, x) < cx - radius || Math.min(prevX, x) > cx + radius ||
        Math.max(prevY, y) < cy - radius || Math.min(prevY, y) > cy + radius) return null;
    const dx = x - prevX;
    const dy = y - prevY;
    const a = dx * dx + dy * dy;
    if (a <= 1e-12) return null;

    const sx = prevX - cx;
    const sy = prevY - cy;
    const b = 2 * (sx * dx + sy * dy);
    const c = sx * sx + sy * sy - radius * radius;
    const disc = b * b - 4 * a * c;
    if (disc <= 0 || c === 0) return null;

    const outside = c > 0;
    const t = (-b + (outside ? -1 : 1) * Math.sqrt(disc)) / (2 * a);
    if (t <= 0 || t > 1) return null;
    const hitX = prevX + t * dx;
    const hitY = prevY + t * dy;
    const side = (outside ? 1 : -1) / radius;
    return { t, nx: (hitX - cx) * side, ny: (hitY - cy) * side, x: hitX, y: hitY, maxClearance: outside ? undefined : radius };
  }

  private sweptWallClearance(i: number, nx: number, ny: number) {
    const supportRadius = this.supportRadiusAlong(i, nx, ny);
    const eps = Math.max(0.05, Math.min(1, supportRadius * 0.01));
    return supportRadius + Math.max(0, this.p.wallRadius) + eps;
  }

  private supportRadiusAlong(i: number, nx: number, ny: number) {
    const p = this.supportPointWorld(i, -nx, -ny);
    return Math.max(0.1, (this.x[i] - p.x) * nx + (this.y[i] - p.y) * ny);
  }

  private applySweptWallHit(i: number, hit: SweptWallHit) {
    if (this.p.useOrientationCache) this.syncParticleOrientationCache(i);
    const clearance = Math.min(this.sweptWallClearance(i, hit.nx, hit.ny), hit.maxClearance ?? Infinity);
    this.x[i] = hit.x + clearance * hit.nx;
    this.y[i] = hit.y + clearance * hit.ny;
    const vn = this.vx[i] * hit.nx + this.vy[i] * hit.ny;
    if (vn < 0) {
      const restitution = Math.max(0, Math.min(1, this.p.ew));
      this.vx[i] -= (1 + restitution) * vn * hit.nx;
      this.vy[i] -= (1 + restitution) * vn * hit.ny;
    }
  }

  private projectPolygonOutOfWalls(i: number) {
    if (this.nWalls <= 0 && this.nCircleWalls <= 0) return;
    for (let pass = 0; pass < 4; pass++) {
      let moved = false;
      for (let widx = 0; widx < this.nWalls; widx++) {
        if (this.wallGhost[widx] !== 0) continue;
        const contact = this.solveWallContact(i, widx);
        if (contact) moved = this.projectPolygonOutOfWallContact(i, contact) || moved;
      }
      for (let cidx = 0; cidx < this.nCircleWalls; cidx++) {
        if (this.circleGhost[cidx] !== 0) continue;
        const contact = this.solveCircleWallContact(i, cidx);
        if (contact) moved = this.projectPolygonOutOfWallContact(i, contact) || moved;
      }
      if (!moved) return;
    }
  }

  private projectPolygonOutOfWallContact(i: number, contact: WallContact) {
    if (!Number.isFinite(contact.overlap) || contact.overlap <= 0) return false;
    const slop = this.polygonProjectionSlop(i);
    const correction = contact.overlap - slop;
    if (correction <= 0) return false;
    this.x[i] += contact.nx * correction;
    this.y[i] += contact.ny * correction;
    const vn = this.vx[i] * contact.nx + this.vy[i] * contact.ny;
    if (vn < 0) {
      const restitution = Math.max(0, Math.min(1, this.p.ew));
      this.vx[i] -= (1 + restitution) * vn * contact.nx;
      this.vy[i] -= (1 + restitution) * vn * contact.ny;
    }
    return correction > 1e-9;
  }

  private polygonProjectionSlop(i: number) {
    return Math.max(0.25, Math.min(2, this.particleRadius(i) * POLYGON_PROJECTION_SLOP_FRACTION));
  }

  private projectPolygonInsideBoundary(i: number) {
    const boundarySegments: Array<[number, number, number, number, number, number]> = [
      [0, 0, this.width, 0, 0, 1],
      [this.width, 0, this.width, this.height, -1, 0],
      [this.width, this.height, 0, this.height, 0, -1],
      [0, this.height, 0, 0, 1, 0],
    ];
    for (const [ax, ay, bx, by, nx, ny] of boundarySegments) {
      const contact = this.solveBoundaryContact(i, ax, ay, bx, by, nx, ny);
      if (!contact || contact.overlap <= 0) continue;
      const correction = contact.overlap - this.polygonProjectionSlop(i);
      if (correction <= 0) continue;
      this.x[i] += contact.nx * correction;
      this.y[i] += contact.ny * correction;
      const vn = this.vx[i] * contact.nx + this.vy[i] * contact.ny;
      if (vn < 0) {
        const restitution = Math.max(0, Math.min(1, this.p.ew));
        this.vx[i] -= (1 + restitution) * vn * contact.nx;
        this.vy[i] -= (1 + restitution) * vn * contact.ny;
      }
    }
  }

  private ensureWallCapacity() {
    if (this.nWalls < this.wx0.length) return;
    const nextLen = this.wx0.length * 2;
    this.wx0 = this.growFloat32(this.wx0, nextLen);
    this.wy0 = this.growFloat32(this.wy0, nextLen);
    this.wx1 = this.growFloat32(this.wx1, nextLen);
    this.wy1 = this.growFloat32(this.wy1, nextLen);
    this.wallGroup = this.growInt32(this.wallGroup, nextLen, -1);
    this.wallGhost = this.growUint8(this.wallGhost, nextLen);
    this.wallEndpointMask = this.growUint8(this.wallEndpointMask, nextLen);
    this.wallEndpointScaleStart = this.growFloat32(this.wallEndpointScaleStart, nextLen);
    this.wallEndpointScaleEnd = this.growFloat32(this.wallEndpointScaleEnd, nextLen);
  }

  private ensureWallCapacityAtLeast(required: number) {
    while (required > this.wx0.length) {
      const nextLen = this.wx0.length * 2;
      this.wx0 = this.growFloat32(this.wx0, nextLen);
      this.wy0 = this.growFloat32(this.wy0, nextLen);
      this.wx1 = this.growFloat32(this.wx1, nextLen);
      this.wy1 = this.growFloat32(this.wy1, nextLen);
      this.wallGroup = this.growInt32(this.wallGroup, nextLen, -1);
      this.wallGhost = this.growUint8(this.wallGhost, nextLen);
      this.wallEndpointMask = this.growUint8(this.wallEndpointMask, nextLen);
      this.wallEndpointScaleStart = this.growFloat32(this.wallEndpointScaleStart, nextLen);
      this.wallEndpointScaleEnd = this.growFloat32(this.wallEndpointScaleEnd, nextLen);
    }
  }

  private ensureCircleWallCapacity() {
    if (this.nCircleWalls < this.circleX.length) return;
    const nextLen = this.circleX.length * 2;
    this.circleX = this.growFloat32(this.circleX, nextLen);
    this.circleY = this.growFloat32(this.circleY, nextLen);
    this.circleR = this.growFloat32(this.circleR, nextLen);
    this.circleGroup = this.growInt32(this.circleGroup, nextLen, -1);
    this.circleGhost = this.growUint8(this.circleGhost, nextLen);
  }

  private ensureCircleWallCapacityAtLeast(required: number) {
    while (required > this.circleX.length) {
      const nextLen = this.circleX.length * 2;
      this.circleX = this.growFloat32(this.circleX, nextLen);
      this.circleY = this.growFloat32(this.circleY, nextLen);
      this.circleR = this.growFloat32(this.circleR, nextLen);
      this.circleGroup = this.growInt32(this.circleGroup, nextLen, -1);
      this.circleGhost = this.growUint8(this.circleGhost, nextLen);
    }
  }

  private effectiveSubsteps() {
    let minMass = Number.POSITIVE_INFINITY;
    let minRadius = Number.POSITIVE_INFINITY;
    let maxVelocity = 0;
    for (let i = 0; i < this.n; i++) {
      minMass = Math.min(minMass, this.m[i]);
      minRadius = Math.min(minRadius, this.particleRadius(i));
      maxVelocity = Math.max(maxVelocity, Math.hypot(this.vx[i], this.vy[i]));
    }
    if (!Number.isFinite(minMass) || !Number.isFinite(minRadius)) return Math.max(1, Math.round(this.p.substeps));
    const diagnostics = estimateContactDiagnostics(this.p, minMass, minRadius, this.p.dt, this.p.substeps);
    const travelLimit = Math.max(0.75, Math.min(minRadius * 0.2, Math.max(1, this.p.wallRadius) + minRadius * 0.05));
    const velocitySubsteps = maxVelocity > 1e-6 ? Math.ceil((maxVelocity * this.p.dt) / travelLimit) : 1;
    return Math.min(64, Math.max(1, Math.round(this.p.substeps), diagnostics.recommendedSubsteps, velocitySubsteps));
  }

  private growFloat32(src: Float32Array, nextLen: number) {
    const next = new Float32Array(nextLen);
    next.set(src);
    return next;
  }

  private growInt32(src: Int32Array, nextLen: number, fillValue: number) {
    const next = new Int32Array(nextLen);
    next.fill(fillValue);
    next.set(src);
    return next;
  }

  private growUint8(src: Uint8Array, nextLen: number) {
    const next = new Uint8Array(nextLen);
    next.set(src);
    return next;
  }

  private pairKey(i: number, j: number) {
    return i < j ? i * this.maxN + j : j * this.maxN + i;
  }

  private wallKey(i: number, wallIndex: number) {
    return i * WALL_KEY_STRIDE + this.wallContactId(wallIndex);
  }

  private wallGroupKey(wallIndex: number) {
    const group = this.wallGroup[wallIndex];
    return group >= 0 ? group : -(wallIndex + 1);
  }

  private wallContactId(wallIndex: number) {
    if (wallIndex < 0) {
      const cidx = -wallIndex - 1;
      const group = this.circleGroup[cidx];
      return group >= 0 ? group * 2 + 1 : (this.nWalls + cidx) * 2 + 2;
    }
    const group = this.wallGroup[wallIndex];
    return group >= 0 ? group * 2 + 1 : wallIndex * 2 + 2;
  }

  private circleWallGroupKey(circleIndex: number) {
    const group = this.circleGroup[circleIndex];
    return group >= 0 ? group : -(this.nWalls + circleIndex + 1);
  }

  private circleWallContactIndex(circleIndex: number) {
    return -circleIndex - 1;
  }

  private isBetterWallContact(candidate: WallContact, current: WallContact) {
    if (candidate.overlap > current.overlap + 1e-6) return true;
    if (current.overlap > candidate.overlap + 1e-6) return false;
    return this.wallFeaturePriority(candidate.feature) > this.wallFeaturePriority(current.feature);
  }

  private wallFeaturePriority(feature: number) {
    return feature === 0 ? 1 : 0;
  }

  private boundaryKey(i: number, boundaryIndex: number) {
    return i * 8 + boundaryIndex;
  }

  private closestPointOnSegment(px: number, py: number, ax: number, ay: number, bx: number, by: number) {
    const abx = bx - ax;
    const aby = by - ay;
    const denom = abx * abx + aby * aby;
    let t = 0;
    if (denom > 0) {
      t = ((px - ax) * abx + (py - ay) * aby) / denom;
      t = Math.min(1, Math.max(0, t));
    }
    return { x: ax + t * abx, y: ay + t * aby, t };
  }

  private centerSegmentDistance(i: number, ax: number, ay: number, bx: number, by: number) {
    const c = this.closestPointOnSegment(this.x[i], this.y[i], ax, ay, bx, by);
    return Math.hypot(this.x[i] - c.x, this.y[i] - c.y);
  }

  private particleRadius(i: number) {
    return Math.sqrt(Math.max(1e-6, this.a[i] * this.b[i]));
  }

  private particleBroadRadius(i: number) {
    const base = this.isSphere(i) ? this.particleRadius(i) : Math.max(this.a[i], this.b[i]);
    return this.isSymbolic(i) ? base * 1.35 : base * 1.05;
  }

  private broadPhaseNeighborRange() {
    let maxRadius = 1;
    for (let i = 0; i < this.n; i++) maxRadius = Math.max(maxRadius, this.particleBroadRadius(i));
    return Math.ceil((2 * maxRadius) / Math.max(1, this.p.cell));
  }

  private solvePairContactByAlgorithm(i: number, j: number, prev: ContactState | undefined) {
    const symbolicPair = this.isSymbolic(i) || this.isSymbolic(j);
    const supportPair = symbolicPair || this.isMixedPolygonSupportPair(i, j);
    if (this.p.contactAlgorithm === 'symbolic-gradient') {
      if ((this.isSphere(i) || this.isCircularPolygon(i)) && (this.isSphere(j) || this.isCircularPolygon(j))) {
        return this.solvePairContactSphere(i, j);
      }
      if (this.shape[i] === PARTICLE_SHAPE_POLYGON && this.shape[j] === PARTICLE_SHAPE_POLYGON) {
        return this.solvePairContact(i, j);
      }
      const symbolicGradientContact = this.solvePairContactSymbolicGradient(i, j, prev);
      if (symbolicGradientContact) return symbolicGradientContact;
      if (symbolicPair) return null;
      return supportPair ? this.solvePairContactSupportManifold(i, j, prev) : this.solvePairContact(i, j);
    }
    if (this.p.contactAlgorithm === 'support-manifold' && supportPair) {
      return this.solvePairContactSupportManifold(i, j, prev);
    }
    return supportPair ? this.solvePairContactSupportManifold(i, j, prev) : this.solvePairContact(i, j);
  }

  private solvePairContactSymbolicGradient(i: number, j: number, prev: ContactState | undefined) {
    const candidates: PairCandidate[] = [];
    let dx = this.x[j] - this.x[i];
    let dy = this.y[j] - this.y[i];
    const dl = Math.hypot(dx, dy);
    if (dl > this.particleBroadRadius(i) + this.particleBroadRadius(j)) return null;

    if (dl > 1e-12) {
      dx /= dl;
      dy /= dl;
      this.addSymbolicGradientDirectionalCandidates(candidates, i, j, i, j, dx, dy);
      this.addSymbolicGradientDirectionalCandidates(candidates, i, j, j, i, -dx, -dy);
    }

    if (prev?.nx !== undefined && prev?.ny !== undefined) {
      const prevDot = dl > 1e-12 ? Math.abs(prev.nx * dx + prev.ny * dy) : 0;
      if (prevDot < 0.94) {
        this.addSymbolicGradientDirectionalCandidates(candidates, i, j, i, j, prev.nx, prev.ny);
        this.addSymbolicGradientDirectionalCandidates(candidates, i, j, j, i, -prev.nx, -prev.ny);
      }
    }

    return this.mergePairCandidates(candidates);
  }

  private addSymbolicGradientDirectionalCandidates(
    candidates: PairCandidate[],
    i: number,
    j: number,
    intruder: number,
    target: number,
    dirx: number,
    diry: number,
  ) {
    const dl = Math.hypot(dirx, diry);
    if (dl <= 1e-12) return;
    const ux = dirx / dl;
    const uy = diry / dl;
    for (const offset of SYMBOLIC_GRADIENT_ANGLE_OFFSETS) {
      const c = Math.cos(offset);
      const s = Math.sin(offset);
      const rx = ux * c - uy * s;
      const ry = ux * s + uy * c;
      const p = this.gradientBoundaryPointWorld(intruder, rx, ry);
      this.addSymbolicGradientProjectionCandidate(candidates, i, j, intruder, target, p.x, p.y);
    }
  }

  private addSymbolicGradientProjectionCandidate(
    candidates: PairCandidate[],
    i: number,
    j: number,
    intruder: number,
    target: number,
    pointX: number,
    pointY: number,
  ) {
    if (intruder === target) return;
    const projection = this.projectPointOntoParticle(target, pointX, pointY);
    if (projection.value <= 0) return;

    let nx = target === j ? -projection.nx : projection.nx;
    let ny = target === j ? -projection.ny : projection.ny;
    const nl = Math.hypot(nx, ny);
    if (nl <= 1e-12) return;
    nx /= nl;
    ny /= nl;
    const centerDot = (this.x[j] - this.x[i]) * nx + (this.y[j] - this.y[i]) * ny;
    if (centerDot < -0.25 * Math.max(1, this.particleRadius(i), this.particleRadius(j))) return;

    const pix = target === i ? projection.x : pointX;
    const piy = target === i ? projection.y : pointY;
    const pjx = target === j ? projection.x : pointX;
    const pjy = target === j ? projection.y : pointY;
    const overlap = -((pjx - pix) * nx + (pjy - piy) * ny);
    if (!Number.isFinite(overlap) || overlap <= 1e-5) return;
    candidates.push({ nx, ny, overlap, pix, piy, pjx, pjy });
  }

  private gradientBoundaryPointWorld(i: number, dirx: number, diry: number): SupportPoint {
    if (this.shape[i] === PARTICLE_SHAPE_POLYGON) return this.supportPointWorld(i, dirx, diry);
    const c = this.orientationCos(i);
    const s = this.orientationSin(i);
    const dlx = c * dirx + s * diry;
    const dly = -s * dirx + c * diry;
    const p = this.gradientBoundaryPointLocal(i, dlx, dly);
    return {
      x: this.x[i] + c * p.lx - s * p.ly,
      y: this.y[i] + s * p.lx + c * p.ly,
      lx: p.lx,
      ly: p.ly,
    };
  }

  private gradientBoundaryPointLocal(i: number, dirx: number, diry: number) {
    if (this.isSymbolic(i)) {
      const angle = Math.atan2(this.a[i] * diry, this.b[i] * dirx);
      return kanPointLocal(this.superellipsePower[i], angle, this.a[i], this.b[i]);
    }
    const radius = this.isSphere(i) ? this.particleRadius(i) : 1;
    const p = this.isSphere(i) ? 2 : this.shapePower(i);
    const a = this.isSphere(i) ? radius : this.a[i];
    const b = this.isSphere(i) ? radius : this.b[i];
    const dl = Math.hypot(dirx, diry);
    if (dl <= 1e-12) return { lx: a, ly: 0 };
    const ux = dirx / dl;
    const uy = diry / dl;
    const denom = Math.pow(Math.abs(ux) / Math.max(1e-12, a), p) + Math.pow(Math.abs(uy) / Math.max(1e-12, b), p);
    const scale = denom > 1e-18 ? Math.pow(1 / denom, 1 / p) : 0;
    const lx = ux * scale;
    const ly = uy * scale;
    if (!Number.isFinite(lx) || !Number.isFinite(ly)) return { lx: a, ly: 0 };
    return { lx, ly };
  }

  private projectPointOntoParticle(i: number, wx: number, wy: number): ShapeProjection {
    const c = this.orientationCos(i);
    const s = this.orientationSin(i);
    const dx = wx - this.x[i];
    const dy = wy - this.y[i];
    const lx = c * dx + s * dy;
    const ly = -s * dx + c * dy;
    const projection = this.projectLocalPointOntoParticle(i, lx, ly);
    const nx = c * projection.nx - s * projection.ny;
    const ny = s * projection.nx + c * projection.ny;
    const nl = Math.hypot(nx, ny) || 1;
    return {
      x: this.x[i] + c * projection.x - s * projection.y,
      y: this.y[i] + s * projection.x + c * projection.y,
      lx: projection.x,
      ly: projection.y,
      value: projection.value,
      nx: nx / nl,
      ny: ny / nl,
      distance: projection.distance,
    };
  }

  private projectLocalPointOntoParticle(i: number, lx: number, ly: number) {
    if (this.isSymbolic(i)) return kanProjectLocal(this.superellipsePower[i], lx, ly, this.a[i], this.b[i]);
    if (this.shape[i] === PARTICLE_SHAPE_POLYGON && !this.isCircularPolygon(i)) return this.projectLocalPointOntoPolygon(i, lx, ly);
    const radius = this.isSphere(i) || this.isCircularPolygon(i) ? this.particleRadius(i) : 0;
    const a = radius > 0 ? radius : this.a[i];
    const b = radius > 0 ? radius : this.b[i];
    const p = radius > 0 ? 2 : this.shapePower(i);
    return this.projectLocalPointOntoSuperellipse(lx, ly, a, b, p);
  }

  private superellipseImplicitLocal(lx: number, ly: number, a: number, b: number, p: number) {
    const ax = Math.max(1e-12, a);
    const by = Math.max(1e-12, b);
    const sx = lx / ax;
    const sy = ly / by;
    const value = 1 - Math.pow(Math.abs(sx), p) - Math.pow(Math.abs(sy), p);
    const gx = -(p * Math.sign(sx) * Math.pow(Math.abs(sx), Math.max(0, p - 1))) / ax;
    const gy = -(p * Math.sign(sy) * Math.pow(Math.abs(sy), Math.max(0, p - 1))) / by;
    const gl = Math.hypot(gx, gy);
    let nx = lx / ax;
    let ny = ly / by;
    const nl0 = Math.hypot(nx, ny);
    if (nl0 > 1e-12) {
      nx /= nl0;
      ny /= nl0;
    } else {
      nx = 1;
      ny = 0;
    }
    if (gl > 1e-12) {
      nx = -gx / gl;
      ny = -gy / gl;
    }
    return { value, gx, gy, nx, ny };
  }

  private projectLocalPointOntoSuperellipse(lx: number, ly: number, a: number, b: number, p: number) {
    const original = this.superellipseImplicitLocal(lx, ly, a, b, p);
    let qx = lx;
    let qy = ly;
    let sample = original;
    for (let iter = 0; iter < 4; iter++) {
      const g2 = sample.gx * sample.gx + sample.gy * sample.gy;
      if (!Number.isFinite(g2) || g2 <= 1e-18 || Math.abs(sample.value) <= 1e-5) break;
      const step = sample.value / g2;
      const nx = qx - step * sample.gx;
      const ny = qy - step * sample.gy;
      if (!Number.isFinite(nx) || !Number.isFinite(ny)) break;
      qx = nx;
      qy = ny;
      sample = this.superellipseImplicitLocal(qx, qy, a, b, p);
    }
    if (Math.abs(sample.value) > Math.abs(original.value) || !Number.isFinite(qx) || !Number.isFinite(qy)) {
      const radial = this.gradientBoundaryPointLocalForAxes(lx, ly, a, b, p);
      qx = radial.lx;
      qy = radial.ly;
      sample = this.superellipseImplicitLocal(qx, qy, a, b, p);
    }
    return { ...sample, value: original.value, x: qx, y: qy, distance: Math.hypot(lx - qx, ly - qy) };
  }

  private gradientBoundaryPointLocalForAxes(dirx: number, diry: number, a: number, b: number, p: number) {
    const dl = Math.hypot(dirx, diry);
    if (dl <= 1e-12) return { lx: a, ly: 0 };
    const ux = dirx / dl;
    const uy = diry / dl;
    const denom = Math.pow(Math.abs(ux) / Math.max(1e-12, a), p) + Math.pow(Math.abs(uy) / Math.max(1e-12, b), p);
    const scale = denom > 1e-18 ? Math.pow(1 / denom, 1 / p) : 0;
    return { lx: ux * scale, ly: uy * scale };
  }

  private projectLocalPointOntoPolygon(i: number, lx: number, ly: number) {
    const vertices = this.polygonCoreVerticesLocal(i);
    const round = this.polygonRoundRadius(i, vertices.length);
    let closestX = vertices[0].x;
    let closestY = vertices[0].y;
    let closestD2 = Number.POSITIVE_INFINITY;
    let nearestEdgeNx = 1;
    let nearestEdgeNy = 0;
    let nearestInsideDistance = Number.POSITIVE_INFINITY;
    let maxSigned = -Number.POSITIVE_INFINITY;
    let maxNx = 1;
    let maxNy = 0;

    for (let k = 0; k < vertices.length; k++) {
      const p0 = vertices[k];
      const p1 = vertices[(k + 1) % vertices.length];
      const ex = p1.x - p0.x;
      const ey = p1.y - p0.y;
      const el = Math.hypot(ex, ey) || 1;
      const onx = ey / el;
      const ony = -ex / el;
      const signed = (lx - p0.x) * onx + (ly - p0.y) * ony;
      if (signed > maxSigned) {
        maxSigned = signed;
        maxNx = onx;
        maxNy = ony;
      }
      if (-signed < nearestInsideDistance) {
        nearestInsideDistance = -signed;
        nearestEdgeNx = onx;
        nearestEdgeNy = ony;
      }
      const q = this.closestPointOnSegment(lx, ly, p0.x, p0.y, p1.x, p1.y);
      const dx = lx - q.x;
      const dy = ly - q.y;
      const d2 = dx * dx + dy * dy;
      if (d2 < closestD2) {
        closestD2 = d2;
        closestX = q.x;
        closestY = q.y;
      }
    }

    const outsideCore = maxSigned > 0;
    let nx = maxNx;
    let ny = maxNy;
    let signedCoreDistance = maxSigned;
    if (outsideCore) {
      const dx = lx - closestX;
      const dy = ly - closestY;
      const dl = Math.hypot(dx, dy);
      if (dl > 1e-12) {
        nx = dx / dl;
        ny = dy / dl;
        signedCoreDistance = dl;
      }
    } else {
      nx = nearestEdgeNx;
      ny = nearestEdgeNy;
      signedCoreDistance = -Math.max(0, nearestInsideDistance);
    }
    const qx = closestX + nx * round;
    const qy = closestY + ny * round;
    const value = round - signedCoreDistance;
    return { value, gx: -nx, gy: -ny, nx, ny, x: qx, y: qy, distance: Math.hypot(lx - qx, ly - qy) };
  }

  private solvePairContact(i: number, j: number): PairContact | null {
    if (this.isSphere(i) && this.isSphere(j)) {
      return this.solvePairContactSphere(i, j);
    }
    if ((this.isSphere(i) || this.isCircularPolygon(i)) && (this.isSphere(j) || this.isCircularPolygon(j))) {
      return this.solvePairContactSphere(i, j);
    }
    if (this.isSymbolic(i) || this.isSymbolic(j)) {
      return this.solvePairContactSupportManifold(i, j);
    }
    if (this.isMixedPolygonSupportPair(i, j)) {
      return this.solvePairContactSupportManifold(i, j);
    }
    if (this.shape[i] === PARTICLE_SHAPE_POLYGON && this.shape[j] === PARTICLE_SHAPE_POLYGON) {
      if (this.isCircularPolygon(i) || this.isCircularPolygon(j)) return this.solvePairContactEllipse(i, j);
      return this.solvePairContactPolygons(i, j);
    }
    return this.solvePairContactEllipse(i, j);
  }

  private solvePairContactSphere(i: number, j: number): PairContact | null {
    let nx = this.x[j] - this.x[i];
    let ny = this.y[j] - this.y[i];
    let dist = Math.hypot(nx, ny);
    if (dist <= 1e-12) {
      nx = 1;
      ny = 0;
      dist = 1;
    } else {
      nx /= dist;
      ny /= dist;
    }

    const ri = this.particleRadius(i);
    const rj = this.particleRadius(j);
    const overlap = ri + rj - dist;
    if (overlap <= 0) return null;

    return {
      nx,
      ny,
      tx: -ny,
      ty: nx,
      overlap,
      pix: this.x[i] + nx * ri,
      piy: this.y[i] + ny * ri,
      pjx: this.x[j] - nx * rj,
      pjy: this.y[j] - ny * rj,
    };
  }

  private retainedPairContactHistory(i: number, j: number, prev: ContactState): ContactState | null {
    if (prev.nx === undefined || prev.ny === undefined) return null;
    let nx = prev.nx;
    let ny = prev.ny;
    const nl = Math.hypot(nx, ny);
    if (nl <= 1e-12) return null;
    nx /= nl;
    ny /= nl;
    if ((this.x[j] - this.x[i]) * nx + (this.y[j] - this.y[i]) * ny < 0) {
      nx = -nx;
      ny = -ny;
    }
    const pi = this.supportPointWorld(i, nx, ny);
    const pj = this.supportPointWorld(j, -nx, -ny);
    const signedOverlap = -((pj.x - pi.x) * nx + (pj.y - pi.y) * ny);
    const releaseBand = this.pairContactReleaseBand(i, j);
    if (signedOverlap < -releaseBand) return null;
    return { tx: 0, ty: 0, feature: prev.feature, nx, ny };
  }

  private solvePairContactSymbolicCenterline(i: number, j: number): PairContact | null {
    let nx = this.x[j] - this.x[i];
    let ny = this.y[j] - this.y[i];
    let dist = Math.hypot(nx, ny);
    if (dist <= 1e-12) {
      nx = 1;
      ny = 0;
      dist = 1;
    } else {
      nx /= dist;
      ny /= dist;
    }

    const pi = this.symbolicRadialPointWorld(i, nx, ny);
    const pj = this.symbolicRadialPointWorld(j, -nx, -ny);
    const overlap = (pi.x - pj.x) * nx + (pi.y - pj.y) * ny;
    if (overlap <= 0) return null;

    return {
      nx,
      ny,
      tx: -ny,
      ty: nx,
      overlap,
      pix: pi.x,
      piy: pi.y,
      pjx: pj.x,
      pjy: pj.y,
    };
  }

  private solvePairContactEllipse(i: number, j: number): PairContact | null {
    let nx = this.x[j] - this.x[i];
    let ny = this.y[j] - this.y[i];
    const nr = Math.hypot(nx, ny);
    if (nr <= 1e-12) return null;
    const sphereI = this.isSphere(i);
    const sphereJ = this.isSphere(j);
    if ((sphereI || this.shape[i] === PARTICLE_SHAPE_ELLIPSE) &&
        (sphereJ || this.shape[j] === PARTICLE_SHAPE_ELLIPSE)) {
      const radiusI = sphereI ? this.particleRadius(i) : 0;
      const radiusJ = sphereJ ? this.particleRadius(j) : 0;
      if (ellipsesAreSeparated(nx, ny,
        sphereI ? radiusI : this.a[i], sphereI ? radiusI : this.b[i], this.orientationCos(i), this.orientationSin(i),
        sphereJ ? radiusJ : this.a[j], sphereJ ? radiusJ : this.b[j], this.orientationCos(j), this.orientationSin(j),
      )) return null;
    }
    nx /= nr;
    ny /= nr;

    let pi: SupportPoint | null = null;
    let pj: SupportPoint | null = null;

    for (let iter = 0; iter < 5; iter++) {
      pi = this.supportPointWorld(i, nx, ny);
      pj = this.supportPointWorld(j, -nx, -ny);

      const ni = this.surfaceNormalWorld(i, pi.lx, pi.ly);
      const nj = this.surfaceNormalWorld(j, pj.lx, pj.ly);
      const avgx = ni.x - nj.x;
      const avgy = ni.y - nj.y;
      const al = Math.hypot(avgx, avgy);

      if (al > 1e-9) {
        nx = avgx / al;
        ny = avgy / al;
      } else {
        const gx = pj.x - pi.x;
        const gy = pj.y - pi.y;
        const gl = Math.hypot(gx, gy);
        if (gl > 1e-9) {
          nx = gx / gl;
          ny = gy / gl;
        }
      }
    }

    pi = this.supportPointWorld(i, nx, ny);
    pj = this.supportPointWorld(j, -nx, -ny);

    const gap = (pj.x - pi.x) * nx + (pj.y - pi.y) * ny;
    const overlap = -gap;
    if (overlap <= 0) return null;

    return {
      nx,
      ny,
      tx: -ny,
      ty: nx,
      overlap,
      pix: pi.x,
      piy: pi.y,
      pjx: pj.x,
      pjy: pj.y,
    };
  }

  private solvePairContactSupportManifold(i: number, j: number, prev?: ContactState): PairContact | null {
    const seed = this.solvePairContactEllipse(i, j) ?? this.solvePairContactSymbolicCenterline(i, j);
    if (!seed) return null;

    const candidates: PairCandidate[] = [];
    this.addSupportAxisCandidate(candidates, i, j, seed.nx, seed.ny);
    const cx = this.x[j] - this.x[i];
    const cy = this.y[j] - this.y[i];
    const cl = Math.hypot(cx, cy);
    if (cl > 1e-12) this.addSupportAxisCandidate(candidates, i, j, cx / cl, cy / cl);
    const prevCandidate = prev?.nx !== undefined && prev?.ny !== undefined
      ? this.supportAxisCandidate(i, j, prev.nx, prev.ny)
      : null;
    if (prevCandidate) candidates.push(prevCandidate);

    for (const offset of SYMBOLIC_AXIS_SAMPLE_OFFSETS) {
      const c = Math.cos(offset);
      const s = Math.sin(offset);
      this.addSupportAxisCandidate(candidates, i, j, seed.nx * c - seed.ny * s, seed.nx * s + seed.ny * c);
    }

    const merged = this.mergeSupportAxisCandidates(candidates);
    if (!merged) return null;
    if (prevCandidate && this.shouldKeepPreviousSupportAxis(prevCandidate, merged, i, j)) {
      return this.smoothSupportPairContact(i, j, this.pairContactFromCandidate(prevCandidate), prev);
    }
    return this.smoothSupportPairContact(i, j, merged, prev);
  }

  private addSupportAxisCandidate(candidates: PairCandidate[], i: number, j: number, nxRaw: number, nyRaw: number) {
    const candidate = this.supportAxisCandidate(i, j, nxRaw, nyRaw);
    if (candidate) candidates.push(candidate);
  }

  private supportAxisCandidate(i: number, j: number, nxRaw: number, nyRaw: number): PairCandidate | null {
    let nx = nxRaw;
    let ny = nyRaw;
    const nl = Math.hypot(nx, ny);
    if (nl <= 1e-12) return null;
    nx /= nl;
    ny /= nl;
    if ((this.x[j] - this.x[i]) * nx + (this.y[j] - this.y[i]) * ny < 0) {
      nx = -nx;
      ny = -ny;
    }
    const pi = this.supportPointWorld(i, nx, ny);
    const pj = this.supportPointWorld(j, -nx, -ny);
    const overlap = -((pj.x - pi.x) * nx + (pj.y - pi.y) * ny);
    if (overlap <= 0 || !Number.isFinite(overlap)) return null;
    return { nx, ny, overlap, pix: pi.x, piy: pi.y, pjx: pj.x, pjy: pj.y };
  }

  private shouldKeepPreviousSupportAxis(prevCandidate: PairCandidate, merged: PairContact, i: number, j: number) {
    const normalDot = prevCandidate.nx * merged.nx + prevCandidate.ny * merged.ny;
    if (normalDot < SUPPORT_AXIS_LOCK_DOT) return false;
    const minRadius = Math.min(this.particleRadius(i), this.particleRadius(j));
    const g5Pair = this.isSymbolicG5(i) || this.isSymbolicG5(j);
    const symbolicPair = g5Pair || this.isSymbolic(i) || this.isSymbolic(j);
    const absoluteBand = g5Pair ? 0.055 : symbolicPair ? 0.045 : SUPPORT_AXIS_LOCK_ABSOLUTE_BAND;
    const overlapFraction = g5Pair ? 0.18 : symbolicPair ? 0.15 : SUPPORT_AXIS_LOCK_OVERLAP_FRACTION;
    const band = Math.max(
      absoluteBand,
      minRadius * 0.006,
      Math.max(prevCandidate.overlap, merged.overlap) * overlapFraction,
    );
    return prevCandidate.overlap <= merged.overlap + band;
  }

  private pairContactFromCandidate(candidate: PairCandidate): PairContact {
    return { ...candidate, tx: -candidate.ny, ty: candidate.nx };
  }

  private mergeSupportAxisCandidates(candidates: PairCandidate[]): PairContact | null {
    if (candidates.length <= 0) return null;
    let best = candidates[0];
    for (const candidate of candidates) {
      if (candidate.overlap < best.overlap) best = candidate;
    }
    const band = Math.max(SYMBOLIC_AXIS_ACTIVE_ABSOLUTE_BAND, best.overlap * SYMBOLIC_AXIS_ACTIVE_OVERLAP_FRACTION);
    let sumW = 0;
    let nx = 0;
    let ny = 0;
    let pix = 0;
    let piy = 0;
    let pjx = 0;
    let pjy = 0;
    for (const candidate of candidates) {
      const delta = candidate.overlap - best.overlap;
      if (delta < -1e-9 || delta > band) continue;
      const w = Math.max(1e-6, band - delta + band * 0.1);
      sumW += w;
      nx += candidate.nx * w;
      ny += candidate.ny * w;
      pix += candidate.pix * w;
      piy += candidate.piy * w;
      pjx += candidate.pjx * w;
      pjy += candidate.pjy * w;
    }
    const nl = Math.hypot(nx, ny);
    if (sumW <= 1e-12 || nl <= 1e-12 || nl / sumW < MANIFOLD_MIN_NORMAL_COHERENCE) {
      return { ...best, tx: -best.ny, ty: best.nx };
    }
    const nnx = nx / nl;
    const nny = ny / nl;
    return {
      nx: nnx,
      ny: nny,
      tx: -nny,
      ty: nnx,
      overlap: best.overlap,
      pix: pix / sumW,
      piy: piy / sumW,
      pjx: pjx / sumW,
      pjy: pjy / sumW,
      feature: best.feature ?? 0,
    };
  }

  private smoothSupportPairContact(i: number, j: number, contact: PairContact, prev: ContactState | undefined) {
    if (!prev || prev.nx === undefined || prev.ny === undefined) return contact;
    const dot = contact.nx * prev.nx + contact.ny * prev.ny;
    if (dot <= 0.45) return contact;
    const blend = this.supportContactNormalBlend(i, j);
    const nxRaw = contact.nx * (1 - blend) + prev.nx * blend;
    const nyRaw = contact.ny * (1 - blend) + prev.ny * blend;
    const len = Math.hypot(nxRaw, nyRaw);
    if (len <= 1e-12) return contact;
    const nx = nxRaw / len;
    const ny = nyRaw / len;
    const pi = this.supportPointWorld(i, nx, ny);
    const pj = this.supportPointWorld(j, -nx, -ny);
    const overlap = -((pj.x - pi.x) * nx + (pj.y - pi.y) * ny);
    if (overlap <= 0) return contact;
    return { nx, ny, tx: -ny, ty: nx, overlap, pix: pi.x, piy: pi.y, pjx: pj.x, pjy: pj.y };
  }

  private solvePairContactPolygons(i: number, j: number): PairContact | null {
    const vi = this.polygonCoreVerticesWorld(i);
    const vj = this.polygonCoreVerticesWorld(j);
    const ri = this.polygonRoundRadius(i, vi.length);
    const rj = this.polygonRoundRadius(j, vj.length);
    const totalRadius = ri + rj;
    const candidates: PairCandidate[] = [];

    for (let va = 0; va < vi.length; va++) {
      const vertex = vi[va];
      for (let b0 = 0; b0 < vj.length; b0++) {
        const b1 = (b0 + 1) % vj.length;
        const q = this.closestPointOnSegment(vertex.x, vertex.y, vj[b0].x, vj[b0].y, vj[b1].x, vj[b1].y);
        this.addPolygonPairCandidate(candidates, vertex.x, vertex.y, q.x, q.y, ri, rj, totalRadius, i, j, 10000 + va * 128 + b0);
      }
    }
    for (let vb = 0; vb < vj.length; vb++) {
      const vertex = vj[vb];
      for (let a0 = 0; a0 < vi.length; a0++) {
        const a1 = (a0 + 1) % vi.length;
        const q = this.closestPointOnSegment(vertex.x, vertex.y, vi[a0].x, vi[a0].y, vi[a1].x, vi[a1].y);
        this.addPolygonPairCandidate(candidates, q.x, q.y, vertex.x, vertex.y, ri, rj, totalRadius, i, j, 20000 + vb * 128 + a0);
      }
    }
    for (let a0 = 0; a0 < vi.length; a0++) {
      const a1 = (a0 + 1) % vi.length;
      for (let b0 = 0; b0 < vj.length; b0++) {
        const b1 = (b0 + 1) % vj.length;
        const q = this.closestPointsBetweenSegments(vi[a0], vi[a1], vj[b0], vj[b1]);
        this.addPolygonPairCandidate(candidates, q.ax, q.ay, q.bx, q.by, ri, rj, totalRadius, i, j, 30000 + a0 * 128 + b0);
      }
    }

    const featureContact = this.mergePairCandidates(candidates);
    const satContact = this.solveRoundedPolygonSatContact(i, j, vi, vj, totalRadius);
    if (!featureContact) return satContact;
    if (!satContact) return featureContact;
    return satContact.overlap > featureContact.overlap * 1.15 ? satContact : featureContact;
  }

  private solveWallContact(i: number, widx: number): WallContact | null {
    return this.solveSegmentContact(i, widx, this.wx0[widx], this.wy0[widx], this.wx1[widx], this.wy1[widx]);
  }

  private solveBoundaryContact(
    i: number,
    ax: number,
    ay: number,
    bx: number,
    by: number,
    nx: number,
    ny: number,
  ): WallContact | null {
    if (this.isSphere(i)) {
      return this.solveBoundaryContactSphere(i, ax, ay, nx, ny);
    }
    if (this.isCircularPolygon(i)) {
      return this.solveBoundaryContactSphere(i, ax, ay, nx, ny);
    }
    if (this.shape[i] === PARTICLE_SHAPE_POLYGON) {
      return this.solveBoundaryContactPolygon(i, ax, ay, bx, by, nx, ny);
    }
    return this.solveBoundaryContactEllipse(i, ax, ay, bx, by, nx, ny);
  }

  private solveBoundaryContactSphere(i: number, ax: number, ay: number, nx: number, ny: number): WallContact | null {
    const radius = this.particleRadius(i);
    const signedDistance = (this.x[i] - ax) * nx + (this.y[i] - ay) * ny;
    const overlap = radius - signedDistance;
    if (overlap <= 0) return null;

    return {
      nx,
      ny,
      tx: -ny,
      ty: nx,
      overlap,
      px: this.x[i] - nx * radius,
      py: this.y[i] - ny * radius,
      feature: 0,
    };
  }

  private solveBoundaryContactEllipse(
    i: number,
    ax: number,
    ay: number,
    _bx: number,
    _by: number,
    nx: number,
    ny: number,
  ): WallContact | null {
    if (this.useSymbolicWallManifold(i)) {
      const sampled = this.solveSymbolicBoundaryContact(i, ax, ay, nx, ny);
      if (sampled) return sampled;
    }

    const p = this.supportPointWorld(i, -nx, -ny);
    const signedDistance = (p.x - ax) * nx + (p.y - ay) * ny;
    const overlap = -signedDistance;
    if (overlap <= 0) return null;

    return {
      nx,
      ny,
      tx: -ny,
      ty: nx,
      overlap,
      px: p.x,
      py: p.y,
      feature: 0,
    };
  }

  private useSymbolicWallManifold(i: number) {
    return this.shape[i] === PARTICLE_SHAPE_KAN && this.p.contactAlgorithm === 'symbolic-gradient';
  }

  private symbolicBoundaryPointAtAngleWorld(i: number, angle: number) {
    const c = this.orientationCos(i);
    const s = this.orientationSin(i);
    const p = kanPointLocal(this.superellipsePower[i], angle, this.a[i], this.b[i]);
    return {
      x: this.x[i] + c * p.lx - s * p.ly,
      y: this.y[i] + s * p.lx + c * p.ly,
    };
  }

  private symbolicWallFacingAngle(i: number, dirx: number, diry: number) {
    const c = this.orientationCos(i);
    const s = this.orientationSin(i);
    const dlx = c * dirx + s * diry;
    const dly = -s * dirx + c * diry;
    if (Math.hypot(dlx, dly) <= 1e-12) return 0;
    return Math.atan2(this.b[i] * dly, this.a[i] * dlx);
  }

  private forEachSymbolicWallSample(i: number, dirx: number, diry: number, visit: (x: number, y: number) => void) {
    const base = this.symbolicWallFacingAngle(i, dirx, diry);
    const denom = Math.max(1, SYMBOLIC_WALL_MANIFOLD_SAMPLES - 1);
    for (let sample = 0; sample < SYMBOLIC_WALL_MANIFOLD_SAMPLES; sample++) {
      const offset = -0.5 * SYMBOLIC_WALL_MANIFOLD_SPAN + (SYMBOLIC_WALL_MANIFOLD_SPAN * sample) / denom;
      const point = this.symbolicBoundaryPointAtAngleWorld(i, base + offset);
      visit(point.x, point.y);
    }
  }

  private solveSymbolicBoundaryContact(i: number, ax: number, ay: number, nx: number, ny: number): WallContact | null {
    const candidates: WallCandidate[] = [];
    this.forEachSymbolicWallSample(i, -nx, -ny, (px, py) => {
      const signedDistance = (px - ax) * nx + (py - ay) * ny;
      const overlap = -signedDistance;
      if (overlap <= 0) return;
      candidates.push({ nx, ny, overlap, px, py, feature: 0, strength: 1 });
    });
    return this.mergeSymbolicWallCandidates(i, candidates);
  }

  private solveSymbolicSegmentContact(
    i: number,
    ax: number,
    ay: number,
    bx: number,
    by: number,
    wallRadius: number,
    startFade: number,
    endFade: number,
  ): WallContact | null {
    const segx = bx - ax;
    const segy = by - ay;
    const segl = Math.hypot(segx, segy);
    if (segl <= 1e-12) return null;

    const centerClosest = this.closestPointOnSegment(this.x[i], this.y[i], ax, ay, bx, by);
    let dirx = this.x[i] - centerClosest.x;
    let diry = this.y[i] - centerClosest.y;
    let dirLength = Math.hypot(dirx, diry);
    if (dirLength <= 1e-9) {
      dirx = -segy / segl;
      diry = segx / segl;
      dirLength = 1;
    }
    dirx /= dirLength;
    diry /= dirLength;

    const candidates: WallCandidate[] = [];
    this.forEachSymbolicWallSample(i, -dirx, -diry, (px, py) => {
      const wallPoint = this.closestPointOnSegment(px, py, ax, ay, bx, by);
      let nx = px - wallPoint.x;
      let ny = py - wallPoint.y;
      let distance = Math.hypot(nx, ny);
      if (distance <= 1e-9) {
        nx = dirx;
        ny = diry;
        distance = 0;
      } else {
        nx /= distance;
        ny /= distance;
      }
      const overlap = wallRadius - distance;
      if (overlap <= 0) return;
      const endpoint = this.openEndpointContact(wallPoint.t, segl, startFade, endFade);
      candidates.push({ nx, ny, overlap, px, py, feature: endpoint.feature, strength: endpoint.strength });
    });
    return this.mergeSymbolicWallCandidates(i, candidates);
  }

  private solveSymbolicPointContact(
    i: number,
    cx: number,
    cy: number,
    wallRadius: number,
    feature: number,
    strength: number,
  ): WallContact | null {
    if (wallRadius <= 0) return null;

    let dirx = this.x[i] - cx;
    let diry = this.y[i] - cy;
    let dirLength = Math.hypot(dirx, diry);
    if (dirLength <= 1e-12) {
      dirx = this.vx[i];
      diry = this.vy[i];
      dirLength = Math.hypot(dirx, diry);
      if (dirLength <= 1e-12) {
        dirx = 1;
        diry = 0;
        dirLength = 1;
      }
    }
    dirx /= dirLength;
    diry /= dirLength;

    const candidates: WallCandidate[] = [];
    this.forEachSymbolicWallSample(i, -dirx, -diry, (px, py) => {
      let nx = px - cx;
      let ny = py - cy;
      const distance = Math.hypot(nx, ny);
      if (distance <= 1e-9) return;
      nx /= distance;
      ny /= distance;
      const overlap = wallRadius - distance;
      if (overlap <= 0) return;
      candidates.push({ nx, ny, overlap, px, py, feature, strength });
    });
    return this.mergeSymbolicWallCandidates(i, candidates);
  }

  private solveSymbolicCircleContact(i: number, cidx: number): WallContact | null {
    const wallRadius = Math.max(0, this.p.wallRadius);
    const cx = this.circleX[cidx];
    const cy = this.circleY[cidx];
    const radius = this.circleR[cidx];
    const centerClosest = this.closestPointOnCircle(this.x[i], this.y[i], cx, cy, radius);
    const side = centerClosest.signedDistance >= 0 ? 1 : -1;
    const dirx = -centerClosest.ux * side;
    const diry = -centerClosest.uy * side;

    const candidates: WallCandidate[] = [];
    this.forEachSymbolicWallSample(i, dirx, diry, (px, py) => {
      const closest = this.closestPointOnCircle(px, py, cx, cy, radius);
      const nx = closest.ux * side;
      const ny = closest.uy * side;
      const signedGap = closest.signedDistance * side;
      const overlap = wallRadius - signedGap;
      if (overlap <= 0) return;
      candidates.push({ nx, ny, overlap, px, py, feature: 0, strength: 1 });
    });
    return this.mergeSymbolicWallCandidates(i, candidates);
  }

  private mergeSymbolicWallCandidates(i: number, candidates: WallCandidate[]): WallContact | null {
    if (candidates.length <= 0) return null;
    const active = this.activeWallCandidates(candidates);
    let best = active[0];
    let maxOverlap = best.overlap;
    for (const candidate of active) maxOverlap = Math.max(maxOverlap, candidate.overlap);
    const forcePointBand = Math.max(MANIFOLD_ACTIVE_ABSOLUTE_BAND, maxOverlap * 0.08);
    let forcePoint = best;
    let forcePointMoment = -1;
    let sumW = 0;
    let nx = 0;
    let ny = 0;
    let strength = 0;
    for (const candidate of active) {
      if (candidate.overlap > best.overlap) best = candidate;
      if (candidate.overlap >= maxOverlap - forcePointBand) {
        const moment = this.symbolicWallMomentArm(i, candidate);
        if (moment > forcePointMoment) {
          forcePoint = candidate;
          forcePointMoment = moment;
        }
      }
      const w = Math.max(1e-6, candidate.overlap);
      sumW += w;
      nx += candidate.nx * w;
      ny += candidate.ny * w;
      strength += candidate.strength * w;
    }
    const nl = Math.hypot(nx, ny);
    const nnx = sumW > 1e-12 && nl > 1e-12 && nl / sumW >= MANIFOLD_MIN_NORMAL_COHERENCE ? nx / nl : best.nx;
    const nny = sumW > 1e-12 && nl > 1e-12 && nl / sumW >= MANIFOLD_MIN_NORMAL_COHERENCE ? ny / nl : best.ny;
    return {
      nx: nnx,
      ny: nny,
      tx: -nny,
      ty: nnx,
      overlap: best.overlap,
      px: forcePoint.px,
      py: forcePoint.py,
      feature: forcePoint.feature,
      strength: sumW > 1e-12 ? strength / sumW : best.strength,
    };
  }

  private symbolicWallMomentArm(i: number, candidate: WallCandidate) {
    const rix = candidate.px - this.x[i];
    const riy = candidate.py - this.y[i];
    return Math.abs(rix * candidate.ny - riy * candidate.nx);
  }

  private solveBoundaryContactPolygon(
    i: number,
    ax: number,
    ay: number,
    bx: number,
    by: number,
    nx: number,
    ny: number,
  ): WallContact | null {
    const vertices = this.polygonCoreVerticesWorld(i);
    const round = this.polygonRoundRadius(i, vertices.length);
    const candidates: WallCandidate[] = [];

    for (const v of vertices) {
      const q = this.closestPointOnSegment(v.x, v.y, ax, ay, bx, by);
      const signedDistance = (v.x - q.x) * nx + (v.y - q.y) * ny;
      const overlap = round - signedDistance;
      if (overlap <= 0) continue;
      candidates.push({
        nx,
        ny,
        overlap,
        px: v.x - nx * round,
        py: v.y - ny * round,
        feature: 0,
        strength: 1,
      });
    }

    for (let k = 0; k < vertices.length; k++) {
      const a0 = vertices[k];
      const a1 = vertices[(k + 1) % vertices.length];
      const q = this.closestPointsBetweenSegments(a0, a1, { x: ax, y: ay }, { x: bx, y: by });
      const signedDistance = (q.ax - q.bx) * nx + (q.ay - q.by) * ny;
      const overlap = round - signedDistance;
      if (overlap <= 0) continue;
      candidates.push({
        nx,
        ny,
        overlap,
        px: q.ax - nx * round,
        py: q.ay - ny * round,
        feature: 0,
        strength: 1,
      });
    }

    return this.mergeWallCandidateManifold(candidates);
  }

  private solveSegmentContact(i: number, widx: number, ax: number, ay: number, bx: number, by: number): WallContact | null {
    if (this.isSphere(i) || this.isCircularPolygon(i)) {
      return this.solveSegmentContactSphere(i, widx, ax, ay, bx, by);
    }
    return this.solveSegmentContactEllipse(i, widx, ax, ay, bx, by);
  }

  private solveCircleWallContact(i: number, cidx: number): WallContact | null {
    if (this.isSphere(i) || this.isCircularPolygon(i)) return this.solveCircleWallContactSphere(i, cidx);
    if (this.shape[i] === PARTICLE_SHAPE_POLYGON) return this.solveCircleWallContactPolygon(i, cidx);
    return this.solveCircleWallContactEllipse(i, cidx);
  }

  private closestPointOnCircle(px: number, py: number, cx: number, cy: number, radius: number) {
    let dx = px - cx;
    let dy = py - cy;
    let d = Math.hypot(dx, dy);
    if (d <= 1e-12) {
      dx = 1;
      dy = 0;
      d = 1;
    }
    const ux = dx / d;
    const uy = dy / d;
    return { x: cx + ux * radius, y: cy + uy * radius, ux, uy, signedDistance: d - radius };
  }

  private solveCircleWallContactSphere(i: number, cidx: number): WallContact | null {
    const wallRadius = Math.max(0, this.p.wallRadius);
    const c = this.closestPointOnCircle(this.x[i], this.y[i], this.circleX[cidx], this.circleY[cidx], this.circleR[cidx]);
    const side = c.signedDistance >= 0 ? 1 : -1;
    const distance = Math.abs(c.signedDistance);
    const radius = this.particleRadius(i);
    const overlap = radius + wallRadius - distance;
    if (overlap <= 0) return null;
    const nx = c.ux * side;
    const ny = c.uy * side;
    return {
      nx,
      ny,
      tx: -ny,
      ty: nx,
      overlap,
      px: this.x[i] - nx * radius,
      py: this.y[i] - ny * radius,
      feature: 0,
      strength: 1,
    };
  }

  private solveCircleWallContactEllipse(i: number, cidx: number): WallContact | null {
    if (this.useSymbolicWallManifold(i)) {
      const sampled = this.solveSymbolicCircleContact(i, cidx);
      if (sampled) return sampled;
    }

    const wallRadius = Math.max(0, this.p.wallRadius);
    const cx = this.circleX[cidx];
    const cy = this.circleY[cidx];
    const radius = this.circleR[cidx];
    const centerClosest = this.closestPointOnCircle(this.x[i], this.y[i], cx, cy, radius);
    const side = centerClosest.signedDistance >= 0 ? 1 : -1;
    let nx = centerClosest.ux * side;
    let ny = centerClosest.uy * side;
    let p: SupportPoint | null = null;
    let closest = centerClosest;

    for (let iter = 0; iter < 4; iter++) {
      p = this.supportPointWorld(i, -nx, -ny);
      closest = this.closestPointOnCircle(p.x, p.y, cx, cy, radius);
      nx = closest.ux * side;
      ny = closest.uy * side;
    }

    p = this.supportPointWorld(i, -nx, -ny);
    closest = this.closestPointOnCircle(p.x, p.y, cx, cy, radius);
    const signedGap = closest.signedDistance * side;
    const overlap = wallRadius - signedGap;
    if (overlap <= 0) return null;
    return {
      nx,
      ny,
      tx: -ny,
      ty: nx,
      overlap,
      px: p.x,
      py: p.y,
      feature: 0,
      strength: 1,
    };
  }

  private solveCircleWallContactPolygon(i: number, cidx: number): WallContact | null {
    const cx = this.circleX[cidx];
    const cy = this.circleY[cidx];
    const circleRadius = this.circleR[cidx];
    const wallRadius = Math.max(0, this.p.wallRadius);
    const vertices = this.polygonCoreVerticesWorld(i);
    const round = this.polygonRoundRadius(i, vertices.length);
    const totalRadius = round + wallRadius;
    const candidates: WallCandidate[] = [];

    for (const vertex of vertices) {
      this.addPolygonCircleWallCandidate(candidates, vertex.x, vertex.y, cx, cy, circleRadius, round, totalRadius);
    }

    for (let k = 0; k < vertices.length; k++) {
      const a0 = vertices[k];
      const a1 = vertices[(k + 1) % vertices.length];
      const closest = this.closestPointOnSegment(cx, cy, a0.x, a0.y, a1.x, a1.y);
      this.addPolygonCircleWallCandidate(candidates, closest.x, closest.y, cx, cy, circleRadius, round, totalRadius);
    }

    return this.mergeWallCandidateManifold(candidates);
  }

  private solveSegmentContactSphere(i: number, widx: number, ax: number, ay: number, bx: number, by: number): WallContact | null {
    const segx = bx - ax;
    const segy = by - ay;
    const segl = Math.hypot(segx, segy);
    const wallRadius = Math.max(0, this.p.wallRadius);
    if (segl <= 1e-12) return this.solvePointContactSphere(i, ax, ay, wallRadius, 1, 1);
    const startShared = (this.wallEndpointMask[widx] & ENDPOINT_SHARED_START) !== 0;
    const endShared = (this.wallEndpointMask[widx] & ENDPOINT_SHARED_END) !== 0;
    return this.solveCapsuleSegmentContactSphere(i, ax, ay, bx, by, wallRadius, startShared, endShared);
  }

  private solveSegmentContactEllipse(i: number, widx: number, ax: number, ay: number, bx: number, by: number): WallContact | null {
    const segx = bx - ax;
    const segy = by - ay;
    const segl = Math.hypot(segx, segy);
    const wallRadius = Math.max(0, this.p.wallRadius);
    if (
      segl > 1e-12 &&
      this.centerSegmentDistance(i, ax, ay, bx, by) >
        Math.max(this.a[i], this.b[i]) + wallRadius + OPEN_WALL_END_FADE_PX
    ) {
      return null;
    }
    if (segl <= 1e-12) return this.solvePointContactEllipse(i, ax, ay, wallRadius, 1, 1);
    const startShared = (this.wallEndpointMask[widx] & ENDPOINT_SHARED_START) !== 0;
    const endShared = (this.wallEndpointMask[widx] & ENDPOINT_SHARED_END) !== 0;
    if (this.shape[i] === PARTICLE_SHAPE_POLYGON && !this.isCircularPolygon(i)) {
      return this.solveCapsuleSegmentContactPolygon(i, ax, ay, bx, by, wallRadius, startShared, endShared);
    }
    return this.solveCapsuleSegmentContactEllipse(i, ax, ay, bx, by, wallRadius, startShared, endShared);
  }

  private capsuleFeature(t: number, startShared: boolean, endShared: boolean) {
    if (t <= 1e-6) return startShared ? 0 : 1;
    if (t >= 1 - 1e-6) return endShared ? 0 : 2;
    return 0;
  }

  private solveCapsuleSegmentContactSphere(
    i: number,
    ax: number,
    ay: number,
    bx: number,
    by: number,
    wallRadius: number,
    startShared: boolean,
    endShared: boolean,
  ): WallContact | null {
    const c = this.closestPointOnSegment(this.x[i], this.y[i], ax, ay, bx, by);
    let nx = this.x[i] - c.x;
    let ny = this.y[i] - c.y;
    let nl = Math.hypot(nx, ny);
    if (nl <= 1e-12) {
      const segx = bx - ax;
      const segy = by - ay;
      const segl = Math.hypot(segx, segy) || 1;
      nx = -segy / segl;
      ny = segx / segl;
      if (this.vx[i] * nx + this.vy[i] * ny < 0) {
        nx = -nx;
        ny = -ny;
      }
      nl = 0;
    } else {
      nx /= nl;
      ny /= nl;
    }

    const radius = this.particleRadius(i);
    const overlap = radius + wallRadius - nl;
    if (overlap <= 0) return null;
    return {
      nx,
      ny,
      tx: -ny,
      ty: nx,
      overlap,
      px: this.x[i] - nx * radius,
      py: this.y[i] - ny * radius,
      feature: this.capsuleFeature(c.t, startShared, endShared),
      strength: 1,
    };
  }

  private solveCapsuleSegmentContactEllipse(
    i: number,
    ax: number,
    ay: number,
    bx: number,
    by: number,
    wallRadius: number,
    startShared: boolean,
    endShared: boolean,
  ): WallContact | null {
    const segx = bx - ax;
    const segy = by - ay;
    const segl = Math.hypot(segx, segy);
    if (segl <= 1e-12) return null;
    const ux = segx / segl;
    const uy = segy / segl;
    const startFade = startShared ? 0 : this.openEndpointFade(i, wallRadius, false);
    const endFade = endShared ? 0 : this.openEndpointFade(i, wallRadius, false);
    const startTrim = startShared ? 0 : Math.min(startFade, segl * 0.45);
    const endTrim = endShared ? 0 : Math.min(endFade, segl * 0.45);
    const canUseInterior = startTrim + endTrim < segl - 1e-6;
    let best = canUseInterior
      ? this.solveCoreSegmentContactEllipse(
          i,
          ax + ux * startTrim,
          ay + uy * startTrim,
          bx - ux * endTrim,
          by - uy * endTrim,
          wallRadius,
          0,
          0,
        )
      : null;
    if (!startShared) best = this.pickBetterWallContact(best, this.solvePointContactEllipse(i, ax, ay, wallRadius, 1, OPEN_ENDPOINT_POINT_STRENGTH));
    if (!endShared) best = this.pickBetterWallContact(best, this.solvePointContactEllipse(i, bx, by, wallRadius, 2, OPEN_ENDPOINT_POINT_STRENGTH));
    return best;
  }

  private solveCapsuleSegmentContactPolygon(
    i: number,
    ax: number,
    ay: number,
    bx: number,
    by: number,
    wallRadius: number,
    startShared: boolean,
    endShared: boolean,
  ): WallContact | null {
    const vertices = this.polygonCoreVerticesWorld(i);
    const round = this.polygonRoundRadius(i, vertices.length);
    const totalRadius = round + wallRadius;
    const segLength = Math.hypot(bx - ax, by - ay);
    const startFade = startShared ? 0 : this.openEndpointFade(i, wallRadius, false);
    const endFade = endShared ? 0 : this.openEndpointFade(i, wallRadius, false);
    const candidates: WallCandidate[] = [];

    for (const v of vertices) {
      const q = this.closestPointOnSegment(v.x, v.y, ax, ay, bx, by);
      this.addPolygonWallCandidate(candidates, i, v.x, v.y, q.x, q.y, round, totalRadius, q.t, segLength, startFade, endFade, ax, ay, bx, by);
    }
    for (let k = 0; k < vertices.length; k++) {
      const p0 = vertices[k];
      const p1 = vertices[(k + 1) % vertices.length];
      const q = this.closestPointsBetweenSegments(p0, p1, { x: ax, y: ay }, { x: bx, y: by });
      const wallClosest = this.closestPointOnSegment(q.ax, q.ay, ax, ay, bx, by);
      this.addPolygonWallCandidate(
        candidates,
        i,
        q.ax,
        q.ay,
        wallClosest.x,
        wallClosest.y,
        round,
        totalRadius,
        wallClosest.t,
        segLength,
        startFade,
        endFade,
        ax,
        ay,
        bx,
        by,
      );
    }

    let best = this.mergeWallCandidateManifold(candidates);
    if (!startShared) best = this.pickBetterWallContact(best, this.solvePointContactEllipse(i, ax, ay, wallRadius, 1, OPEN_ENDPOINT_POINT_STRENGTH));
    if (!endShared) best = this.pickBetterWallContact(best, this.solvePointContactEllipse(i, bx, by, wallRadius, 2, OPEN_ENDPOINT_POINT_STRENGTH));
    return best;
  }

  private solveCoreSegmentContactSphere(
    i: number,
    ax: number,
    ay: number,
    bx: number,
    by: number,
    wallRadius: number,
    startFade: number,
    endFade: number,
  ): WallContact | null {
    const segx = bx - ax;
    const segy = by - ay;
    const segl = Math.hypot(segx, segy);
    if (segl <= 1e-12) return null;

    const c = this.closestPointOnSegment(this.x[i], this.y[i], ax, ay, bx, by);
    const endpoint = this.openEndpointContact(c.t, segl, startFade, endFade);
    let nx = this.x[i] - c.x;
    let ny = this.y[i] - c.y;
    let nl = Math.hypot(nx, ny);

    if (nl <= 1e-12) {
      nx = -segy / segl;
      ny = segx / segl;
      if (this.vx[i] * nx + this.vy[i] * ny < 0) {
        nx = -nx;
        ny = -ny;
      }
      nl = 0;
    } else {
      nx /= nl;
      ny /= nl;
    }

    const radius = this.particleRadius(i);
    const overlap = radius + wallRadius - nl;
    if (overlap <= 0) return null;

    return {
      nx,
      ny,
      tx: -ny,
      ty: nx,
      overlap,
      px: this.x[i] - nx * radius,
      py: this.y[i] - ny * radius,
      feature: endpoint.feature,
      strength: endpoint.strength,
    };
  }

  private solveCoreSegmentContactEllipse(
    i: number,
    ax: number,
    ay: number,
    bx: number,
    by: number,
    wallRadius: number,
    startFade: number,
    endFade: number,
  ): WallContact | null {
    const segx = bx - ax;
    const segy = by - ay;
    const segl = Math.hypot(segx, segy);
    if (segl <= 1e-12) return null;

    if (this.useSymbolicWallManifold(i)) {
      const sampled = this.solveSymbolicSegmentContact(i, ax, ay, bx, by, wallRadius, startFade, endFade);
      if (sampled) return sampled;
    }

    const c = this.closestPointOnSegment(this.x[i], this.y[i], ax, ay, bx, by);
    const endpoint = this.openEndpointContact(c.t, segl, startFade, endFade);
    let iterC = c;
    let iterEndpoint = endpoint;
    let nx = this.x[i] - c.x;
    let ny = this.y[i] - c.y;
    let nl = Math.hypot(nx, ny);

    if (nl <= 1e-12) {
      nx = -segy / segl;
      ny = segx / segl;
      if (this.vx[i] * nx + this.vy[i] * ny < 0) {
        nx = -nx;
        ny = -ny;
      }
    } else {
      nx /= nl;
      ny /= nl;
    }

    let p: SupportPoint | null = null;
    for (let iter = 0; iter < 4; iter++) {
      p = this.supportPointWorld(i, -nx, -ny);
      iterC = this.closestPointOnSegment(p.x, p.y, ax, ay, bx, by);
      iterEndpoint = this.openEndpointContact(iterC.t, segl, startFade, endFade);
      const gx = p.x - iterC.x;
      const gy = p.y - iterC.y;
      const gl = Math.hypot(gx, gy);
      if (gl > 1e-9) {
        nx = gx / gl;
        ny = gy / gl;
      }
    }

    p = this.supportPointWorld(i, -nx, -ny);
    iterC = this.closestPointOnSegment(p.x, p.y, ax, ay, bx, by);
    iterEndpoint = this.openEndpointContact(iterC.t, segl, startFade, endFade);
    const gap = (p.x - iterC.x) * nx + (p.y - iterC.y) * ny;
    const supportOverlap = wallRadius - gap;
    if (supportOverlap <= 0) return null;

    return {
      nx,
      ny,
      tx: -ny,
      ty: nx,
      overlap: supportOverlap,
      px: p.x,
      py: p.y,
      feature: iterEndpoint.feature,
      strength: iterEndpoint.strength,
    };
  }

  private solvePointContactSphere(
    i: number,
    cx: number,
    cy: number,
    wallRadius: number,
    feature: number,
    strength = 1,
  ): WallContact | null {
    if (wallRadius <= 0) return null;

    let nx = this.x[i] - cx;
    let ny = this.y[i] - cy;
    let nl = Math.hypot(nx, ny);
    if (nl <= 1e-12) {
      nx = this.vx[i];
      ny = this.vy[i];
      nl = Math.hypot(nx, ny);
      if (nl <= 1e-12) {
        nx = 1;
        ny = 0;
        nl = 1;
      }
    }
    nx /= nl;
    ny /= nl;

    const radius = this.particleRadius(i);
    const overlap = radius + wallRadius - nl;
    if (overlap <= 0) return null;

    return {
      nx,
      ny,
      tx: -ny,
      ty: nx,
      overlap,
      px: this.x[i] - nx * radius,
      py: this.y[i] - ny * radius,
      feature,
      strength,
    };
  }

  private solvePointContactEllipse(
    i: number,
    cx: number,
    cy: number,
    wallRadius: number,
    feature: number,
    strength = 1,
  ): WallContact | null {
    if (wallRadius <= 0) return null;

    if (this.useSymbolicWallManifold(i)) {
      const sampled = this.solveSymbolicPointContact(i, cx, cy, wallRadius, feature, strength);
      if (sampled) return sampled;
    }

    let nx = this.x[i] - cx;
    let ny = this.y[i] - cy;
    let nl = Math.hypot(nx, ny);
    if (nl <= 1e-12) {
      nx = this.vx[i];
      ny = this.vy[i];
      nl = Math.hypot(nx, ny);
      if (nl <= 1e-12) {
        nx = 1;
        ny = 0;
        nl = 1;
      }
    }
    nx /= nl;
    ny /= nl;

    let p: SupportPoint | null = null;
    for (let iter = 0; iter < 4; iter++) {
      p = this.supportPointWorld(i, -nx, -ny);
      const gx = p.x - cx;
      const gy = p.y - cy;
      const gl = Math.hypot(gx, gy);
      if (gl > 1e-9) {
        nx = gx / gl;
        ny = gy / gl;
      }
    }

    p = this.supportPointWorld(i, -nx, -ny);
    const gap = Math.hypot(p.x - cx, p.y - cy);
    const overlap = wallRadius - gap;
    if (overlap <= 0) return null;

    return {
      nx,
      ny,
      tx: -ny,
      ty: nx,
      overlap,
      px: p.x,
      py: p.y,
      feature,
      strength,
    };
  }

  private openEndpointFade(i: number, wallRadius: number, sharedEndpoint: boolean) {
    if (sharedEndpoint) return 0;
    return Math.max(OPEN_WALL_END_FADE_PX, this.particleRadius(i) * 0.45, wallRadius * 2);
  }

  private openEndpointContact(t: number, segLength: number, startFade: number, endFade: number) {
    const distanceToStart = t * segLength;
    const distanceToEnd = (1 - t) * segLength;
    if (startFade > 0 && distanceToStart < startFade) {
      return { feature: 1, strength: this.endpointStrength(distanceToStart, startFade) };
    }
    if (endFade > 0 && distanceToEnd < endFade) {
      return { feature: 2, strength: this.endpointStrength(distanceToEnd, endFade) };
    }
    return { feature: 0, strength: 1 };
  }

  private endpointStrength(distance: number, fade: number) {
    const t = Math.max(0, Math.min(1, distance / Math.max(1e-6, fade)));
    const eased = t * t * (3 - 2 * t);
    return MIN_OPEN_ENDPOINT_STRENGTH + (1 - MIN_OPEN_ENDPOINT_STRENGTH) * eased;
  }

  private contactStrength(contact: WallContact) {
    return Math.max(MIN_OPEN_ENDPOINT_STRENGTH, Math.min(1, contact.strength ?? 1));
  }

  private wallEndpointTrim(endpointRadius: number, segLength: number, sharedEndpoint: boolean) {
    const openTrim = sharedEndpoint ? 0 : OPEN_WALL_END_FADE_PX;
    return Math.min(Math.max(openTrim, Math.max(0, endpointRadius)), Math.max(0, segLength * 0.5 - 1e-6));
  }

  private pickBetterWallContact(current: WallContact | null, candidate: WallContact | null) {
    if (!candidate) return current;
    if (!current) return candidate;
    return this.isBetterWallContact(candidate, current) ? candidate : current;
  }

  private orientWallContact(contact: WallContact, prev: ContactState | undefined): WallContact {
    if (!prev || prev.nx === undefined || prev.ny === undefined) return contact;
    if (contact.nx * prev.nx + contact.ny * prev.ny >= 0) return contact;
    return { ...contact, nx: -contact.nx, ny: -contact.ny, tx: -contact.tx, ty: -contact.ty };
  }

  private mergeWallContacts(contacts: WallContact[]) {
    if (contacts.length <= 0) return null;
    if (contacts.length === 1) return contacts[0];

    let best = contacts[0];
    let sumW = 0;
    let nx = 0;
    let ny = 0;
    let px = 0;
    let py = 0;
    let overlap = 0;
    let strength = 0;
    for (const c of contacts) {
      if (this.isBetterWallContact(c, best)) best = c;
      const w = Math.max(1e-6, c.overlap);
      sumW += w;
      nx += c.nx * w;
      ny += c.ny * w;
      px += c.px * w;
      py += c.py * w;
      overlap += c.overlap * w;
      strength += this.contactStrength(c) * w;
    }

    if (sumW <= 1e-12) return best;
    const nl = Math.hypot(nx, ny);
    if (nl <= 1e-12) return best;

    const nxf = nx / nl;
    const nyf = ny / nl;
    return {
      nx: nxf,
      ny: nyf,
      tx: -nyf,
      ty: nxf,
      overlap: best.overlap,
      px: px / sumW,
      py: py / sumW,
      feature: best.feature,
      strength: strength / sumW,
    };
  }

  private mergeWallCandidateManifold(candidates: WallCandidate[]): WallContact | null {
    if (candidates.length <= 0) return null;
    const active = this.activeWallCandidates(candidates);
    let sumW = 0;
    let nx = 0;
    let ny = 0;
    let px = 0;
    let py = 0;
    let overlap = 0;
    let strength = 0;
    let best = active[0];
    for (const candidate of active) {
      if (candidate.overlap > best.overlap) best = candidate;
      const w = Math.max(1e-6, candidate.overlap);
      sumW += w;
      nx += candidate.nx * w;
      ny += candidate.ny * w;
      px += candidate.px * w;
      py += candidate.py * w;
      overlap += candidate.overlap * w;
      strength += candidate.strength * w;
    }
    const nl = Math.hypot(nx, ny);
    if (sumW <= 1e-12 || nl <= 1e-12 || nl / sumW < MANIFOLD_MIN_NORMAL_COHERENCE) {
      return { ...best, tx: -best.ny, ty: best.nx };
    }
    const nnx = nx / nl;
    const nny = ny / nl;
    return {
      nx: nnx,
      ny: nny,
      tx: -nny,
      ty: nnx,
      overlap: best.overlap,
      px: px / sumW,
      py: py / sumW,
      feature: best.feature,
      strength: strength / sumW,
    };
  }

  private mergePairCandidates(candidates: PairCandidate[]): PairContact | null {
    if (candidates.length <= 0) return null;
    const active = this.activePairCandidates(candidates);
    let sumW = 0;
    let nx = 0;
    let ny = 0;
    let pix = 0;
    let piy = 0;
    let pjx = 0;
    let pjy = 0;
    let overlap = 0;
    let best = active[0];
    for (const candidate of active) {
      if (candidate.overlap > best.overlap) best = candidate;
      const w = Math.max(1e-6, candidate.overlap);
      sumW += w;
      nx += candidate.nx * w;
      ny += candidate.ny * w;
      pix += candidate.pix * w;
      piy += candidate.piy * w;
      pjx += candidate.pjx * w;
      pjy += candidate.pjy * w;
      overlap += candidate.overlap * w;
    }
    const nl = Math.hypot(nx, ny);
    if (sumW <= 1e-12 || nl <= 1e-12 || nl / sumW < MANIFOLD_MIN_NORMAL_COHERENCE) {
      return { ...best, tx: -best.ny, ty: best.nx };
    }
    const nnx = nx / nl;
    const nny = ny / nl;
    return {
      nx: nnx,
      ny: nny,
      tx: -nny,
      ty: nnx,
      overlap: best.overlap,
      pix: pix / sumW,
      piy: piy / sumW,
      pjx: pjx / sumW,
      pjy: pjy / sumW,
    };
  }

  private solveRoundedPolygonSatContact(
    i: number,
    j: number,
    vi: PolygonVertex[],
    vj: PolygonVertex[],
    totalRadius: number,
  ): PairContact | null {
    let bestNx = 1;
    let bestNy = 0;
    let bestOverlap = Number.POSITIVE_INFINITY;
    const testAxes = (vertices: PolygonVertex[]) => {
      for (let k = 0; k < vertices.length; k++) {
        const a = vertices[k];
        const b = vertices[(k + 1) % vertices.length];
        const ex = b.x - a.x;
        const ey = b.y - a.y;
        const el = Math.hypot(ex, ey);
        if (el <= 1e-9) continue;

        let nx = -ey / el;
        let ny = ex / el;
        if ((this.x[j] - this.x[i]) * nx + (this.y[j] - this.y[i]) * ny < 0) {
          nx = -nx;
          ny = -ny;
        }

        const ai = this.projectPolygonVertices(vi, nx, ny);
        const aj = this.projectPolygonVertices(vj, nx, ny);
        const gap = aj.min - ai.max;
        const overlap = totalRadius - gap;
        if (overlap <= 0) return false;
        if (overlap < bestOverlap) {
          bestOverlap = overlap;
          bestNx = nx;
          bestNy = ny;
        }
      }
      return true;
    };

    if (!testAxes(vi) || !testAxes(vj) || !Number.isFinite(bestOverlap)) return null;

    const manifold = this.polygonIntersectionCentroid(vi, vj);
    const pi = manifold ?? this.supportPointWorld(i, bestNx, bestNy);
    const pj = manifold ?? this.supportPointWorld(j, -bestNx, -bestNy);
    return {
      nx: bestNx,
      ny: bestNy,
      tx: -bestNy,
      ty: bestNx,
      overlap: bestOverlap,
      pix: pi.x,
      piy: pi.y,
      pjx: pj.x,
      pjy: pj.y,
      feature: 40000,
    };
  }

  private polygonIntersectionCentroid(a: PolygonVertex[], b: PolygonVertex[]) {
    const points: PolygonVertex[] = [];
    for (const point of a) {
      if (this.pointInsideConvexPolygon(point, b)) this.pushUniquePoint(points, point);
    }
    for (const point of b) {
      if (this.pointInsideConvexPolygon(point, a)) this.pushUniquePoint(points, point);
    }
    for (let i = 0; i < a.length; i++) {
      const a0 = a[i];
      const a1 = a[(i + 1) % a.length];
      for (let j = 0; j < b.length; j++) {
        const p = this.segmentIntersectionPoint(a0, a1, b[j], b[(j + 1) % b.length]);
        if (p) this.pushUniquePoint(points, p);
      }
    }
    if (points.length <= 0) return null;
    let x = 0;
    let y = 0;
    for (const point of points) {
      x += point.x;
      y += point.y;
    }
    return { x: x / points.length, y: y / points.length, lx: 0, ly: 0 };
  }

  private pointInsideConvexPolygon(point: PolygonVertex, vertices: PolygonVertex[]) {
    if (vertices.length < 3) return false;
    const orientation = this.polygonSignedArea(vertices);
    const sign = orientation >= 0 ? 1 : -1;
    const eps = 1e-7;
    for (let i = 0; i < vertices.length; i++) {
      const a = vertices[i];
      const b = vertices[(i + 1) % vertices.length];
      const cross = (b.x - a.x) * (point.y - a.y) - (b.y - a.y) * (point.x - a.x);
      if (cross * sign < -eps) return false;
    }
    return true;
  }

  private polygonSignedArea(vertices: PolygonVertex[]) {
    let area = 0;
    for (let i = 0; i < vertices.length; i++) {
      const a = vertices[i];
      const b = vertices[(i + 1) % vertices.length];
      area += a.x * b.y - b.x * a.y;
    }
    return 0.5 * area;
  }

  private segmentIntersectionPoint(a0: PolygonVertex, a1: PolygonVertex, b0: PolygonVertex, b1: PolygonVertex): PolygonVertex | null {
    const ax = a1.x - a0.x;
    const ay = a1.y - a0.y;
    const bx = b1.x - b0.x;
    const by = b1.y - b0.y;
    const den = ax * by - ay * bx;
    if (Math.abs(den) <= 1e-9) return null;
    const cx = b0.x - a0.x;
    const cy = b0.y - a0.y;
    const ta = (cx * by - cy * bx) / den;
    const tb = (cx * ay - cy * ax) / den;
    if (ta < -1e-7 || ta > 1 + 1e-7 || tb < -1e-7 || tb > 1 + 1e-7) return null;
    return { x: a0.x + ax * ta, y: a0.y + ay * ta };
  }

  private pushUniquePoint(points: PolygonVertex[], point: PolygonVertex) {
    for (const existing of points) {
      if ((existing.x - point.x) ** 2 + (existing.y - point.y) ** 2 <= 1e-8) return;
    }
    points.push({ x: point.x, y: point.y });
  }

  private projectPolygonVertices(vertices: PolygonVertex[], nx: number, ny: number) {
    let min = Number.POSITIVE_INFINITY;
    let max = Number.NEGATIVE_INFINITY;
    for (const vertex of vertices) {
      const projection = vertex.x * nx + vertex.y * ny;
      min = Math.min(min, projection);
      max = Math.max(max, projection);
    }
    return { min, max };
  }

  private activeWallCandidates(candidates: WallCandidate[]) {
    let maxOverlap = 0;
    for (const candidate of candidates) maxOverlap = Math.max(maxOverlap, candidate.overlap);
    const band = Math.max(MANIFOLD_ACTIVE_ABSOLUTE_BAND, maxOverlap * MANIFOLD_ACTIVE_OVERLAP_FRACTION);
    return candidates.filter((candidate) => candidate.overlap >= maxOverlap - band);
  }

  private activePairCandidates(candidates: PairCandidate[]) {
    let maxOverlap = 0;
    for (const candidate of candidates) maxOverlap = Math.max(maxOverlap, candidate.overlap);
    const band = Math.max(MANIFOLD_ACTIVE_ABSOLUTE_BAND, maxOverlap * MANIFOLD_ACTIVE_OVERLAP_FRACTION);
    return candidates.filter((candidate) => candidate.overlap >= maxOverlap - band);
  }

  private normalDampingForce(
    mEff: number,
    stiffness: number,
    restitution: number,
    normalVelocity: number,
    overlap: number,
    dt: number,
    radius: number,
  ) {
    const responseTime = Math.max(dt, Math.PI * Math.sqrt(Math.max(1e-6, mEff) / Math.max(1, stiffness)));
    const bias = Math.min(
      Math.max(0, overlap) * PENETRATION_BIAS_FRACTION / Math.max(1e-9, responseTime),
      Math.max(1, radius) * MAX_BIAS_SPEED_RADIUS_FRACTION / Math.max(1e-9, responseTime),
    );
    const biasedNormalVelocity = normalVelocity - bias;
    return biasedNormalVelocity < 0 ? -dampingC(mEff, stiffness, restitution) * biasedNormalVelocity : 0;
  }

  private contactRollingTorqueLimit(slidingFriction: number, normalForce: number, radius: number) {
    if (normalForce <= 0 || radius <= 0) return 0;
    const coeff = Math.max(0, this.p.rollingDrag, Math.max(0, slidingFriction) * FRICTION_TO_ROLLING_RESISTANCE);
    return coeff * normalForce * radius;
  }

  private tangentialEffectiveMassPair(
    i: number,
    j: number,
    rix: number,
    riy: number,
    rjx: number,
    rjy: number,
    tx: number,
    ty: number,
  ) {
    const ci = this.cross2(rix, riy, tx, ty);
    const cj = this.cross2(rjx, rjy, tx, ty);
    const invMass =
      1 / Math.max(1e-9, this.m[i]) +
      1 / Math.max(1e-9, this.m[j]) +
      (ci * ci) / Math.max(1e-9, this.I[i]) +
      (cj * cj) / Math.max(1e-9, this.I[j]);
    return invMass > 1e-12 ? 1 / invMass : 0;
  }

  private tangentialEffectiveMassWall(i: number, rix: number, riy: number, tx: number, ty: number) {
    const ci = this.cross2(rix, riy, tx, ty);
    const invMass = 1 / Math.max(1e-9, this.m[i]) + (ci * ci) / Math.max(1e-9, this.I[i]);
    return invMass > 1e-12 ? 1 / invMass : 0;
  }

  private staticFrictionVelocityThreshold(radius: number, stepDt: number) {
    if (stepDt <= 0) return 0;
    return Math.max(0.25, Math.min(18, (Math.max(1, radius) * 0.0012) / stepDt));
  }

  private applyStaticRollingResistance(torque: number, limit: number) {
    if (!Number.isFinite(torque) || !Number.isFinite(limit) || limit <= 0) return torque;
    const magnitude = Math.abs(torque);
    if (magnitude <= limit) return 0;
    return torque - Math.sign(torque) * limit;
  }

  private addPolygonPairCandidate(
    candidates: PairCandidate[],
    ax: number,
    ay: number,
    bx: number,
    by: number,
    radiusA: number,
    radiusB: number,
    totalRadius: number,
    i: number,
    j: number,
    feature: number,
  ) {
    let nx = bx - ax;
    let ny = by - ay;
    let dist = Math.hypot(nx, ny);
    const primitiveDistance = dist;
    if (dist <= this.polygonDegeneratePairDistance(totalRadius)) return;
    nx /= dist;
    ny /= dist;
    const overlap = totalRadius - primitiveDistance;
    if (overlap <= 0) return;
    candidates.push({
      nx,
      ny,
      overlap,
      pix: ax + nx * radiusA,
      piy: ay + ny * radiusA,
      pjx: bx - nx * radiusB,
      pjy: by - ny * radiusB,
      feature,
    });
  }

  private polygonDegeneratePairDistance(totalRadius: number) {
    return Math.max(1e-5, totalRadius * POLYGON_DEGENERATE_PAIR_DISTANCE_FRACTION);
  }

  private addPolygonWallCandidate(
    candidates: WallCandidate[],
    i: number,
    px: number,
    py: number,
    wx: number,
    wy: number,
    polygonRadius: number,
    totalRadius: number,
    wallT: number,
    segLength: number,
    startFade: number,
    endFade: number,
    ax: number,
    ay: number,
    bx: number,
    by: number,
  ) {
    let nx = px - wx;
    let ny = py - wy;
    let dist = Math.hypot(nx, ny);
    if (dist <= 1e-9) {
      const segx = bx - ax;
      const segy = by - ay;
      const segl = Math.hypot(segx, segy) || 1;
      nx = -segy / segl;
      ny = segx / segl;
      if ((this.x[i] - wx) * nx + (this.y[i] - wy) * ny < 0) {
        nx = -nx;
        ny = -ny;
      }
      dist = 1;
    } else {
      nx /= dist;
      ny /= dist;
    }
    const overlap = totalRadius - Math.hypot(px - wx, py - wy);
    if (overlap <= 0) return;
    const endpoint = this.openEndpointContact(wallT, segLength, startFade, endFade);
    candidates.push({
      nx,
      ny,
      overlap,
      px: px - nx * polygonRadius,
      py: py - ny * polygonRadius,
      feature: endpoint.feature,
      strength: endpoint.strength,
    });
  }

  private addPolygonCircleWallCandidate(
    candidates: WallCandidate[],
    px: number,
    py: number,
    cx: number,
    cy: number,
    circleRadius: number,
    polygonRadius: number,
    totalRadius: number,
  ) {
    let dx = px - cx;
    let dy = py - cy;
    let distanceFromCenter = Math.hypot(dx, dy);
    if (distanceFromCenter <= 1e-9) {
      dx = 1;
      dy = 0;
      distanceFromCenter = 1;
    }
    const ux = dx / distanceFromCenter;
    const uy = dy / distanceFromCenter;
    const signedDistance = distanceFromCenter - circleRadius;
    const side = signedDistance >= 0 ? 1 : -1;
    const gap = Math.abs(signedDistance);
    const overlap = totalRadius - gap;
    if (overlap <= 0) return;

    const nx = ux * side;
    const ny = uy * side;
    candidates.push({
      nx,
      ny,
      overlap,
      px: px - nx * polygonRadius,
      py: py - ny * polygonRadius,
      feature: 0,
      strength: 1,
    });
  }

  private polygonCoreVerticesWorld(i: number): PolygonVertex[] {
    const local = this.polygonCoreVerticesLocal(i);
    const c = this.orientationCos(i);
    const s = this.orientationSin(i);
    return local.map((vertex) => ({
      x: this.x[i] + c * vertex.x - s * vertex.y,
      y: this.y[i] + s * vertex.x + c * vertex.y,
    }));
  }

  private polygonCoreVerticesLocal(i: number): PolygonVertex[] {
    const sides = this.polygonEdges(i);
    const round = this.polygonRoundRadius(i, sides);
    const coreA = Math.max(1e-6, this.a[i] - round);
    const coreB = Math.max(1e-6, this.b[i] - round);
    const angleOffset = Math.PI / sides;
    const vertices: PolygonVertex[] = [];
    for (let k = 0; k < sides; k++) {
      const a = angleOffset + (2 * Math.PI * k) / sides;
      const lx = coreA * Math.cos(a);
      const ly = coreB * Math.sin(a);
      vertices.push({ x: lx, y: ly });
    }
    return vertices;
  }

  private closestPointsBetweenSegments(a0: PolygonVertex, a1: PolygonVertex, b0: PolygonVertex, b1: PolygonVertex) {
    const ax = a1.x - a0.x;
    const ay = a1.y - a0.y;
    const bx = b1.x - b0.x;
    const by = b1.y - b0.y;
    const al = Math.hypot(ax, ay);
    const bl = Math.hypot(bx, by);
    if (al <= 1e-12 || bl <= 1e-12) {
      const q = this.closestPointOnSegment(a0.x, a0.y, b0.x, b0.y, b1.x, b1.y);
      return { ax: a0.x, ay: a0.y, bx: q.x, by: q.y };
    }
    const adx = ax / al;
    const ady = ay / al;
    const bdx = bx / bl;
    const bdy = by / bl;
    const cross = adx * bdy - ady * bdx;
    if (Math.abs(cross) < 1e-5) {
      const bStart = (b0.x - a0.x) * adx + (b0.y - a0.y) * ady;
      const bEnd = (b1.x - a0.x) * adx + (b1.y - a0.y) * ady;
      const lo = Math.max(0, Math.min(bStart, bEnd));
      const hi = Math.min(al, Math.max(bStart, bEnd));
      if (hi >= lo) {
        const mid = 0.5 * (lo + hi);
        const pax = a0.x + adx * mid;
        const pay = a0.y + ady * mid;
        const q = this.closestPointOnSegment(pax, pay, b0.x, b0.y, b1.x, b1.y);
        return { ax: pax, ay: pay, bx: q.x, by: q.y };
      }
    }

    const candidates = [
      this.segmentPointCandidate(a0, b0, b1, true),
      this.segmentPointCandidate(a1, b0, b1, true),
      this.segmentPointCandidate(b0, a0, a1, false),
      this.segmentPointCandidate(b1, a0, a1, false),
    ];
    let best = candidates[0];
    for (const candidate of candidates) {
      if (candidate.d2 < best.d2) best = candidate;
    }
    return best;
  }

  private segmentPointCandidate(point: PolygonVertex, s0: PolygonVertex, s1: PolygonVertex, pointOnA: boolean) {
    const q = this.closestPointOnSegment(point.x, point.y, s0.x, s0.y, s1.x, s1.y);
    const d2 = (point.x - q.x) ** 2 + (point.y - q.y) ** 2;
    return pointOnA
      ? { ax: point.x, ay: point.y, bx: q.x, by: q.y, d2 }
      : { ax: q.x, ay: q.y, bx: point.x, by: point.y, d2 };
  }

  private effectiveWallRadius(widx: number, feature: number, t: number, segLength: number) {
    const wallRadius = Math.max(0, this.p.wallRadius);
    if (wallRadius <= 0 || feature === 0) return wallRadius;

    const mask = this.wallEndpointMask[widx];
    const shared = feature === 1 ? (mask & ENDPOINT_SHARED_START) !== 0 : (mask & ENDPOINT_SHARED_END) !== 0;
    if (shared) {
      const scale = feature === 1 ? this.wallEndpointScaleStart[widx] : this.wallEndpointScaleEnd[widx];
      return wallRadius * Math.max(0, Math.min(1, scale));
    }

    const distanceToEnd = feature === 1 ? t * segLength : (1 - t) * segLength;
    const fadeLength = Math.max(OPEN_WALL_END_FADE_PX, wallRadius * 1.5);
    const scale = Math.max(0, Math.min(1, distanceToEnd / Math.max(1e-6, fadeLength)));
    return wallRadius * scale;
  }

  private rebuildWallEndpointMask() {
    this.wallEndpointMask.fill(0, 0, this.nWalls);
    this.wallEndpointScaleStart.fill(0, 0, this.nWalls);
    this.wallEndpointScaleEnd.fill(0, 0, this.nWalls);
    const eps2 = WALL_CONNECTION_EPS * WALL_CONNECTION_EPS;
    for (let i = 0; i < this.nWalls; i++) {
      const group = this.wallGroup[i];
      if (group < 0) continue;
      for (let j = i + 1; j < this.nWalls; j++) {
        if (this.wallGroup[j] !== group) continue;
        if (this.samePoint(this.wx0[i], this.wy0[i], this.wx0[j], this.wy0[j], eps2)) this.linkWallEndpoints(i, 1, j, 1);
        if (this.samePoint(this.wx0[i], this.wy0[i], this.wx1[j], this.wy1[j], eps2)) this.linkWallEndpoints(i, 1, j, 2);
        if (this.samePoint(this.wx1[i], this.wy1[i], this.wx0[j], this.wy0[j], eps2)) this.linkWallEndpoints(i, 2, j, 1);
        if (this.samePoint(this.wx1[i], this.wy1[i], this.wx1[j], this.wy1[j], eps2)) this.linkWallEndpoints(i, 2, j, 2);
      }
    }
  }

  private samePoint(ax: number, ay: number, bx: number, by: number, eps2: number) {
    const dx = ax - bx;
    const dy = ay - by;
    return dx * dx + dy * dy <= eps2;
  }

  private linkWallEndpoints(i: number, featureI: 1 | 2, j: number, featureJ: 1 | 2) {
    if (featureI === 1) this.wallEndpointMask[i] |= ENDPOINT_SHARED_START;
    else this.wallEndpointMask[i] |= ENDPOINT_SHARED_END;

    if (featureJ === 1) this.wallEndpointMask[j] |= ENDPOINT_SHARED_START;
    else this.wallEndpointMask[j] |= ENDPOINT_SHARED_END;

    const di = this.endpointDirection(i, featureI);
    const dj = this.endpointDirection(j, featureJ);
    const scale = this.cornerRadiusScale(di.x, di.y, dj.x, dj.y);
    if (featureI === 1) this.wallEndpointScaleStart[i] = Math.max(this.wallEndpointScaleStart[i], scale);
    else this.wallEndpointScaleEnd[i] = Math.max(this.wallEndpointScaleEnd[i], scale);
    if (featureJ === 1) this.wallEndpointScaleStart[j] = Math.max(this.wallEndpointScaleStart[j], scale);
    else this.wallEndpointScaleEnd[j] = Math.max(this.wallEndpointScaleEnd[j], scale);
  }

  private endpointDirection(widx: number, feature: 1 | 2) {
    const dx = feature === 1 ? this.wx1[widx] - this.wx0[widx] : this.wx0[widx] - this.wx1[widx];
    const dy = feature === 1 ? this.wy1[widx] - this.wy0[widx] : this.wy0[widx] - this.wy1[widx];
    const len = Math.hypot(dx, dy);
    if (len <= 1e-12) return { x: 1, y: 0 };
    return { x: dx / len, y: dy / len };
  }

  private cornerRadiusScale(ax: number, ay: number, bx: number, by: number) {
    const dot = Math.max(-1, Math.min(1, ax * bx + ay * by));
    return 0.08 * Math.sqrt(Math.max(0, 0.5 * (1 - dot)));
  }

  private isSphere(i: number) {
    return this.shape[i] === PARTICLE_SHAPE_SPHERE;
  }

  private isCircularPolygon(i: number) {
    return this.shape[i] === PARTICLE_SHAPE_POLYGON && this.polygonEdges(i) >= POLYGON_CIRCULAR_CONTACT_EDGES;
  }

  private isNonCircularPolygon(i: number) {
    return this.shape[i] === PARTICLE_SHAPE_POLYGON && !this.isCircularPolygon(i);
  }

  private isSymbolic(i: number) {
    return this.shape[i] === PARTICLE_SHAPE_KAN;
  }

  private isSymbolicG5(i: number) {
    return this.isSymbolic(i) && this.superellipsePower[i] >= 4.5;
  }

  private supportContactNormalBlend(i: number, j: number) {
    if (this.isSymbolicG5(i) || this.isSymbolicG5(j)) return 0.55;
    if (this.isSymbolic(i) || this.isSymbolic(j)) return 0.45;
    return 0.35;
  }

  private isSharpSupportParticle(i: number) {
    return this.isSymbolic(i) || (this.shape[i] === PARTICLE_SHAPE_POLYGON && !this.isCircularPolygon(i));
  }

  private isMixedPolygonSupportPair(i: number, j: number) {
    if (this.shape[i] === PARTICLE_SHAPE_POLYGON && this.shape[j] === PARTICLE_SHAPE_POLYGON) return false;
    return this.isSharpSupportParticle(i) || this.isSharpSupportParticle(j);
  }

  private pairOverlapForForce(i: number, j: number, overlap: number) {
    if (
      (this.shape[i] === PARTICLE_SHAPE_POLYGON && !this.isCircularPolygon(i)) ||
      (this.shape[j] === PARTICLE_SHAPE_POLYGON && !this.isCircularPolygon(j))
    ) {
      return this.sharpPolygonOverlapForForce(overlap, Math.min(this.particleRadius(i), this.particleRadius(j)));
    }
    if (!this.isSymbolic(i) && !this.isSymbolic(j)) return overlap;
    const minRadius = Math.min(this.particleRadius(i), this.particleRadius(j));
    const limit = Math.max(0.75, SYMBOLIC_OVERLAP_LINEAR_LIMIT_FRACTION * minRadius);
    if (overlap <= limit) return overlap;
    return limit + (overlap - limit) * SYMBOLIC_OVERLAP_EXTRA_FORCE_FRACTION;
  }

  private wallOverlapForForce(i: number, overlap: number) {
    if (this.shape[i] === PARTICLE_SHAPE_POLYGON && !this.isCircularPolygon(i)) {
      return this.sharpPolygonOverlapForForce(overlap, this.particleRadius(i));
    }
    return overlap;
  }

  private sharpPolygonOverlapForForce(overlap: number, radius: number) {
    const limit = Math.max(0.5, POLYGON_OVERLAP_LINEAR_LIMIT_FRACTION * Math.max(1, radius));
    if (overlap <= limit) return overlap;
    return limit + (overlap - limit) * POLYGON_OVERLAP_EXTRA_FORCE_FRACTION;
  }

  private pairContactReleaseBand(i: number, j: number) {
    const minRadius = Math.min(this.particleRadius(i), this.particleRadius(j));
    const scale = this.isSymbolic(i) || this.isSymbolic(j) || this.isMixedPolygonSupportPair(i, j) ? 1.5 : 1;
    return Math.max(PAIR_CONTACT_RELEASE_ABSOLUTE_BAND, minRadius * PAIR_CONTACT_RELEASE_RADIUS_FRACTION * scale);
  }

  private contactHistoryForNormal(prev: ContactState | undefined, nx: number, ny: number, minDot: number) {
    if (!prev || prev.nx === undefined || prev.ny === undefined) return prev;
    return prev.nx * nx + prev.ny * ny >= minDot ? prev : undefined;
  }

  private shapePower(i: number) {
    if (this.shape[i] !== PARTICLE_SHAPE_SUPERELLIPSE) return 2;
    return clampSuperellipsePower(this.superellipsePower[i]);
  }

  private polygonEdges(i: number) {
    return clampPolygonEdges(this.superellipsePower[i]);
  }

  private shapeParameter(shape: ParticleShape) {
    if (isKanParticleShape(shape)) return kanShapeParameter(shape);
    return shape === 'polygon' || shape === 'hexagon' ? this.p.polygonEdges : this.p.superellipsePower;
  }

  private syncOrientationCache() {
    if (!this.p.useOrientationCache) return;
    for (let i = 0; i < this.n; i++) this.syncParticleOrientationCache(i);
  }

  private syncParticleOrientationCache(i: number) {
    this.cth[i] = Math.cos(this.th[i]);
    this.sth[i] = Math.sin(this.th[i]);
  }

  private orientationCos(i: number) {
    return this.p.useOrientationCache ? this.cth[i] : Math.cos(this.th[i]);
  }

  private orientationSin(i: number) {
    return this.p.useOrientationCache ? this.sth[i] : Math.sin(this.th[i]);
  }

  private supportPointWorld(i: number, dirx: number, diry: number): SupportPoint {
    if (this.shape[i] === PARTICLE_SHAPE_POLYGON) return this.polygonSupportPointWorld(i, dirx, diry, this.polygonEdges(i));

    const c = this.orientationCos(i);
    const s = this.orientationSin(i);

    const dlx = c * dirx + s * diry;
    const dly = -s * dirx + c * diry;
    if (this.shape[i] === PARTICLE_SHAPE_KAN) {
      const support =
        this.p.contactAlgorithm === 'symbolic-gradient'
          ? kanBoundarySupportPointLocal(this.superellipsePower[i], dlx, dly, this.a[i], this.b[i])
          : kanSupportPointLocal(this.superellipsePower[i], dlx, dly, this.a[i], this.b[i]);
      const { lx, ly } = support;
      return {
        x: this.x[i] + c * lx - s * ly,
        y: this.y[i] + s * lx + c * ly,
        lx,
        ly,
      };
    }

    const p = this.shapePower(i);
    const ux = this.a[i] * dlx;
    const uy = this.b[i] * dly;
    const q = p / (p - 1);
    const l = Math.pow(Math.pow(Math.abs(ux), q) + Math.pow(Math.abs(uy), q), 1 / q);
    let lx = this.a[i];
    let ly = 0;
    if (Number.isFinite(l) && l > 1e-12) {
      lx = this.a[i] * Math.sign(ux) * Math.pow(Math.abs(ux) / l, 1 / (p - 1));
      ly = this.b[i] * Math.sign(uy) * Math.pow(Math.abs(uy) / l, 1 / (p - 1));
    }
    if (!Number.isFinite(lx) || !Number.isFinite(ly)) {
      lx = this.a[i];
      ly = 0;
    }

    return {
      x: this.x[i] + c * lx - s * ly,
      y: this.y[i] + s * lx + c * ly,
      lx,
      ly,
    };
  }

  private symbolicRadialPointWorld(i: number, dirx: number, diry: number): SupportPoint {
    if (this.shape[i] !== PARTICLE_SHAPE_KAN) return this.supportPointWorld(i, dirx, diry);
    const c = this.orientationCos(i);
    const s = this.orientationSin(i);
    const dlx = c * dirx + s * diry;
    const dly = -s * dirx + c * diry;
    const angle = Math.atan2(this.a[i] * dly, this.b[i] * dlx);
    const p = kanPointLocal(this.superellipsePower[i], angle, this.a[i], this.b[i]);
    return {
      x: this.x[i] + c * p.lx - s * p.ly,
      y: this.y[i] + s * p.lx + c * p.ly,
      lx: p.lx,
      ly: p.ly,
    };
  }

  private surfaceNormalWorld(i: number, lx: number, ly: number) {
    if (this.shape[i] === PARTICLE_SHAPE_POLYGON) return this.polygonNormalWorld(i, lx, ly);

    const c = this.orientationCos(i);
    const s = this.orientationSin(i);
    if (this.shape[i] === PARTICLE_SHAPE_KAN) {
      const local =
        this.p.contactAlgorithm === 'symbolic-gradient'
          ? (() => {
              const implicit = kanImplicitLocal(this.superellipsePower[i], lx, ly, this.a[i], this.b[i]);
              return { x: implicit.nx, y: implicit.ny };
            })()
          : kanNormalLocal(this.superellipsePower[i], lx, ly, this.a[i], this.b[i]);
      const nx = c * local.x - s * local.y;
      const ny = s * local.x + c * local.y;
      const nl = Math.hypot(nx, ny);
      return { x: nx / Math.max(1e-12, nl), y: ny / Math.max(1e-12, nl) };
    }

    const p = this.shapePower(i);
    const sx = lx / Math.max(1e-12, this.a[i]);
    const sy = ly / Math.max(1e-12, this.b[i]);
    const nlx = (Math.sign(sx) * Math.pow(Math.abs(sx), p - 1)) / Math.max(1e-12, this.a[i]);
    const nly = (Math.sign(sy) * Math.pow(Math.abs(sy), p - 1)) / Math.max(1e-12, this.b[i]);
    const nx = c * nlx - s * nly;
    const ny = s * nlx + c * nly;
    const nl = Math.hypot(nx, ny);
    return { x: nx / Math.max(1e-12, nl), y: ny / Math.max(1e-12, nl) };
  }

  private polygonSupportPointWorld(i: number, dirx: number, diry: number, sides: number): SupportPoint {
    const c = this.orientationCos(i);
    const s = this.orientationSin(i);
    const dlx = c * dirx + s * diry;
    const dly = -s * dirx + c * diry;
    const dl = Math.hypot(dlx, dly) || 1;
    const ux = dlx / dl;
    const uy = dly / dl;
    const round = this.polygonRoundRadius(i, sides);
    const coreA = Math.max(1e-6, this.a[i] - round);
    const coreB = Math.max(1e-6, this.b[i] - round);
    const angleOffset = Math.PI / sides;
    const sector = (2 * Math.PI) / sides;
    let bestIndex = 0;
    let bestDot = -Number.MAX_VALUE;
    for (let k = 0; k < sides; k++) {
      const angle = angleOffset + k * sector;
      const vx = coreA * Math.cos(angle);
      const vy = coreB * Math.sin(angle);
      const dot = vx * ux + vy * uy;
      if (dot > bestDot) {
        bestDot = dot;
        bestIndex = k;
      }
    }

    const prevIndex = (bestIndex + sides - 1) % sides;
    const nextIndex = (bestIndex + 1) % sides;
    const bestAngle = angleOffset + bestIndex * sector;
    const prevAngle = angleOffset + prevIndex * sector;
    const nextAngle = angleOffset + nextIndex * sector;
    const bx = coreA * Math.cos(bestAngle);
    const by = coreB * Math.sin(bestAngle);
    const pvx = coreA * Math.cos(prevAngle);
    const pvy = coreB * Math.sin(prevAngle);
    const nvx = coreA * Math.cos(nextAngle);
    const nvy = coreB * Math.sin(nextAngle);
    const prevDot = pvx * ux + pvy * uy;
    const nextDot = nvx * ux + nvy * uy;
    const usePrev = prevDot > nextDot;
    const ax = usePrev ? pvx : nvx;
    const ay = usePrev ? pvy : nvy;
    const secondDot = usePrev ? prevDot : nextDot;
    const faceBand = Math.max(0.15, round * 0.65, Math.min(coreA, coreB) * 0.025);
    const vertexWeight = this.smoothstep(Math.max(0, Math.min(1, (bestDot - secondDot) / faceBand)));
    let lx = 0.5 * (bx + ax) + (bx - 0.5 * (bx + ax)) * vertexWeight;
    let ly = 0.5 * (by + ay) + (by - 0.5 * (by + ay)) * vertexWeight;
    lx += ux * round;
    ly += uy * round;
    return {
      x: this.x[i] + c * lx - s * ly,
      y: this.y[i] + s * lx + c * ly,
      lx,
      ly,
    };
  }

  private polygonRoundRadius(i: number, sides: number) {
    const radius = Math.min(this.a[i], this.b[i]);
    return Math.min(POLYGON_CONTACT_SKIN_MAX, Math.max(POLYGON_CONTACT_SKIN_MIN, radius * POLYGON_CONTACT_SKIN_FRACTION));
  }

  private smoothstep(value: number) {
    return value * value * (3 - 2 * value);
  }

  private polygonNormalWorld(i: number, lx: number, ly: number) {
    const c = this.orientationCos(i);
    const s = this.orientationSin(i);
    const sides = this.polygonEdges(i);
    const round = this.polygonRoundRadius(i, sides);
    const coreA = Math.max(1e-6, this.a[i] - round);
    const coreB = Math.max(1e-6, this.b[i] - round);
    const angleOffset = Math.PI / sides;
    const sector = (2 * Math.PI) / sides;
    let bestX = 0;
    let bestY = 0;
    let bestD2 = Number.POSITIVE_INFINITY;
    for (let k = 0; k < sides; k++) {
      const a0 = angleOffset + k * sector;
      const a1 = angleOffset + ((k + 1) % sides) * sector;
      const x0 = coreA * Math.cos(a0);
      const y0 = coreB * Math.sin(a0);
      const x1 = coreA * Math.cos(a1);
      const y1 = coreB * Math.sin(a1);
      const ex = x1 - x0;
      const ey = y1 - y0;
      const el2 = ex * ex + ey * ey;
      const t = el2 > 1e-12 ? Math.max(0, Math.min(1, ((lx - x0) * ex + (ly - y0) * ey) / el2)) : 0;
      const qx = x0 + ex * t;
      const qy = y0 + ey * t;
      const dx = lx - qx;
      const dy = ly - qy;
      const d2 = dx * dx + dy * dy;
      if (d2 < bestD2) {
        bestD2 = d2;
        bestX = qx;
        bestY = qy;
      }
    }
    let nlx = lx - bestX;
    let nly = ly - bestY;
    let nll = Math.hypot(nlx, nly);
    if (nll <= 1e-9) {
      nlx = lx / Math.max(1e-12, this.a[i]);
      nly = ly / Math.max(1e-12, this.b[i]);
      nll = Math.hypot(nlx, nly) || 1;
    }
    nlx /= nll;
    nly /= nll;
    const nx = c * nlx - s * nly;
    const ny = s * nlx + c * nly;
    const nl = Math.hypot(nx, ny) || 1;
    return { x: nx / nl, y: ny / nl };
  }

  private cross2(ax: number, ay: number, bx: number, by: number) {
    return ax * by - ay * bx;
  }
}

export function particleShapeCode(shape: ParticleShape) {
  if (shape === 'sphere') return PARTICLE_SHAPE_SPHERE;
  if (shape === 'superellipse') return PARTICLE_SHAPE_SUPERELLIPSE;
  if (shape === 'polygon' || shape === 'hexagon') return PARTICLE_SHAPE_POLYGON;
  if (isKanParticleShape(shape)) return PARTICLE_SHAPE_KAN;
  return PARTICLE_SHAPE_ELLIPSE;
}

export function clampSuperellipsePower(value: number) {
  return Math.min(8, Math.max(1.1, Number.isFinite(value) ? value : 4));
}

export function clampPolygonEdges(value: number) {
  return Math.round(Math.min(64, Math.max(3, Number.isFinite(value) ? value : 6)));
}
