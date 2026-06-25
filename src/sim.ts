import { Grid, makeGrid, rebuild, forEachNeighborPair } from './grid';
import {
  contactStiffnessFor,
  dampingC,
  estimateContactDiagnostics,
  normalContactForce,
  resolveTangentialContact,
  tangentialDamping,
  type ContactState,
} from './contact-models';
import { isKanParticleShape, kanNormalLocal, kanPointLocal, kanShapeParameter, kanSupportPointLocal } from './kan-shapes';

interface SupportPoint {
  x: number;
  y: number;
  lx: number;
  ly: number;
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
const SYMBOLIC_AXIS_ACTIVE_OVERLAP_FRACTION = 0.35;
const SYMBOLIC_AXIS_ACTIVE_ABSOLUTE_BAND = 0.02;
const SYMBOLIC_AXIS_SAMPLE_OFFSETS = [-0.9, -0.6, -0.35, -0.18, 0.18, 0.35, 0.6, 0.9] as const;
const SUPPORT_AXIS_LOCK_DOT = 0.85;
const SUPPORT_AXIS_LOCK_ABSOLUTE_BAND = 0.035;
const SUPPORT_AXIS_LOCK_OVERLAP_FRACTION = 0.12;
const PAIR_CONTACT_RELEASE_ABSOLUTE_BAND = 0.04;
const PAIR_CONTACT_RELEASE_RADIUS_FRACTION = 0.004;
const MANIFOLD_ACTIVE_OVERLAP_FRACTION = 0.18;
const MANIFOLD_ACTIVE_ABSOLUTE_BAND = 0.03;
const MANIFOLD_MIN_NORMAL_COHERENCE = 0.25;

export type ParticleShape = 'ellipse' | 'sphere' | 'superellipse' | 'polygon' | 'hexagon' | 'kan-g1' | 'kan-g3' | 'kan-g5';
export type ContactModel = 'linear' | 'hertz-mindlin' | 'hertz-mindlin-jkr';
export const PARTICLE_SHAPE_SPHERE = 0;
export const PARTICLE_SHAPE_ELLIPSE = 1;
export const PARTICLE_SHAPE_SUPERELLIPSE = 2;
export const PARTICLE_SHAPE_POLYGON = 3;
export const PARTICLE_SHAPE_KAN = 4;

export interface Params {
  particleShape: ParticleShape;
  contactModel: ContactModel;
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
    let changed = false;
    for (let i = 0; i < this.nWalls; i++) {
      if (this.wallGroup[i] !== group) continue;
      this.wx0[i] += dx;
      this.wy0[i] += dy;
      this.wx1[i] += dx;
      this.wy1[i] += dy;
      changed = true;
    }
    for (let i = 0; i < this.nCircleWalls; i++) {
      if (this.circleGroup[i] !== group) continue;
      this.circleX[i] += dx;
      this.circleY[i] += dy;
      changed = true;
    }
    if (changed) {
      this.rebuildWallEndpointMask();
      this.wallContacts.clear();
      this.clearContactVisualizationState();
      this.wallRevision++;
    }
  }

  rotateWallGroup(group: number, angle: number, cx: number, cy: number) {
    if (Math.abs(angle) <= 1e-12) return;
    const c = Math.cos(angle);
    const s = Math.sin(angle);
    let changed = false;
    for (let i = 0; i < this.nWalls; i++) {
      if (this.wallGroup[i] !== group) continue;

      const x0 = this.wx0[i] - cx;
      const y0 = this.wy0[i] - cy;
      const x1 = this.wx1[i] - cx;
      const y1 = this.wy1[i] - cy;

      this.wx0[i] = cx + c * x0 - s * y0;
      this.wy0[i] = cy + s * x0 + c * y0;
      this.wx1[i] = cx + c * x1 - s * y1;
      this.wy1[i] = cy + s * x1 + c * y1;
      changed = true;
    }
    for (let i = 0; i < this.nCircleWalls; i++) {
      if (this.circleGroup[i] !== group) continue;
      const x = this.circleX[i] - cx;
      const y = this.circleY[i] - cy;
      this.circleX[i] = cx + c * x - s * y;
      this.circleY[i] = cy + s * x + c * y;
      changed = true;
    }
    if (changed) {
      this.rebuildWallEndpointMask();
      this.wallContacts.clear();
      this.clearContactVisualizationState();
      this.wallRevision++;
    }
  }

  step() {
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

    for (let s = 0; s < substeps; s++) {
      this.syncOrientationCache();
      fx.fill(0, 0, n);
      fy.fill(0, 0, n);
      contactFx.fill(0, 0, n);
      contactFy.fill(0, 0, n);
      T.fill(0, 0, n);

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
        const symbolicPair = this.isSymbolic(i) || this.isSymbolic(j);
        const sharpSupportPair = symbolicPair || this.isMixedPolygonSupportPair(i, j);
        let contact = sharpSupportPair ? this.solvePairContactSupportManifold(i, j, prev) : this.solvePairContact(i, j);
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
        const tangentialPrev = sharpSupportPair ? this.contactHistoryForNormal(prev, contact.nx, contact.ny, 0.92) : prev;

        const tangential = resolveTangentialContact(
          tangentialPrev,
          0,
          contact.tx,
          contact.ty,
          vt,
          stepDt,
          contactStiffness.kt,
          tangentialDamping(meff, contactStiffness.kt, pairRestitution) * tangentialDampingScale,
          mu * normalForce.frictionNormal,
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
          const overlapForForce = openEndpoint
            ? Math.min(contact.overlap, Math.max(Math.max(1, this.p.wallRadius) * 1.5, this.particleRadius(i) * 0.12))
            : contact.overlap;
          const wallKn = openEndpoint ? knw * strength : knw;
          const wallKt = openEndpoint ? ktw * strength * 0.1 : ktw;
          const wallMu = openEndpoint ? 0 : muw;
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
          const contactStiffness = contactStiffnessFor(this.p, knw, ktw, orientedContact.overlap, this.particleRadius(i), Number.POSITIVE_INFINITY);
          const fnDamp = this.normalDampingForce(
            m[i],
            contactStiffness.kn,
            boundaryRestitution,
            vn,
            orientedContact.overlap,
            stepDt,
            this.particleRadius(i),
          );
          const normalForce = normalContactForce(contactStiffness, fnDamp);
          const Fn = normalForce.fn;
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
            },
          );
        }
      }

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

        const alph = T[i] / Math.max(1e-6, I[i]);
        const polygonContactDamp =
          this.shape[i] === PARTICLE_SHAPE_POLYGON &&
          !this.isCircularPolygon(i) &&
          contactFx[i] * contactFx[i] + contactFy[i] * contactFy[i] > 1e-12
            ? 6
            : 0;
        const symbolicContactDamp =
          this.shape[i] === PARTICLE_SHAPE_KAN &&
          contactFx[i] * contactFx[i] + contactFy[i] * contactFy[i] > 1e-12
            ? 1.5
            : 0;
        const wDamp = 1 / (1 + Math.max(0, this.p.damp + this.p.rollingDrag + polygonContactDamp + symbolicContactDamp) * stepDt);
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

  private enforceSweptWallConstraints(i: number, prevX: number, prevY: number) {
    if (this.shape[i] !== PARTICLE_SHAPE_POLYGON) return;
    if (!Number.isFinite(prevX) || !Number.isFinite(prevY) || !Number.isFinite(this.x[i]) || !Number.isFinite(this.y[i])) return;
    const motion = Math.hypot(this.x[i] - prevX, this.y[i] - prevY);
    if (motion > 1e-9) {
      const hit = this.findSweptWallHit(i, prevX, prevY);
      if (hit) this.applySweptWallHit(i, hit);
    }
    this.projectPolygonOutOfWalls(i);
    this.projectPolygonInsideBoundary(i);
  }

  private findSweptWallHit(i: number, prevX: number, prevY: number): SweptWallHit | null {
    let best: SweptWallHit | null = null;
    for (let widx = 0; widx < this.nWalls; widx++) {
      if (this.wallGhost[widx] !== 0) continue;
      const hit = this.sweptSegmentWallHit(i, prevX, prevY, this.wx0[widx], this.wy0[widx], this.wx1[widx], this.wy1[widx]);
      if (hit && (!best || hit.t < best.t)) best = hit;
    }
    for (let cidx = 0; cidx < this.nCircleWalls; cidx++) {
      if (this.circleGhost[cidx] !== 0) continue;
      const hit = this.sweptCircleWallHit(i, prevX, prevY, this.circleX[cidx], this.circleY[cidx], this.circleR[cidx]);
      if (hit && (!best || hit.t < best.t)) best = hit;
    }
    return best;
  }

  private sweptSegmentWallHit(i: number, prevX: number, prevY: number, ax: number, ay: number, bx: number, by: number): SweptWallHit | null {
    const segx = bx - ax;
    const segy = by - ay;
    const segl = Math.hypot(segx, segy);
    if (segl <= 1e-9) return null;

    const ux = segx / segl;
    const uy = segy / segl;
    const baseNx = -uy;
    const baseNy = ux;
    const startSide = (prevX - ax) * baseNx + (prevY - ay) * baseNy;
    const endSide = (this.x[i] - ax) * baseNx + (this.y[i] - ay) * baseNy;
    if (Math.abs(startSide) <= 1e-9 || startSide * endSide > 0) return null;

    const denom = startSide - endSide;
    if (Math.abs(denom) <= 1e-12) return null;
    const t = startSide / denom;
    if (t <= 0 || t >= 1) return null;

    const hitX = prevX + (this.x[i] - prevX) * t;
    const hitY = prevY + (this.y[i] - prevY) * t;
    const wallT = (hitX - ax) * ux + (hitY - ay) * uy;
    if (wallT < 0 || wallT > segl) return null;

    const side = startSide >= 0 ? 1 : -1;
    const nx = baseNx * side;
    const ny = baseNy * side;
    const clearance = this.sweptWallClearance(i, nx, ny);
    return { t, nx, ny, x: hitX + nx * clearance, y: hitY + ny * clearance };
  }

  private sweptCircleWallHit(i: number, prevX: number, prevY: number, cx: number, cy: number, radius: number): SweptWallHit | null {
    if (radius <= 1e-9) return null;
    const dx = this.x[i] - prevX;
    const dy = this.y[i] - prevY;
    const a = dx * dx + dy * dy;
    if (a <= 1e-12) return null;

    const sx = prevX - cx;
    const sy = prevY - cy;
    const startSigned = Math.hypot(sx, sy) - radius;
    const endSigned = Math.hypot(this.x[i] - cx, this.y[i] - cy) - radius;
    if (Math.abs(startSigned) <= 1e-9 || startSigned * endSigned > 0) return null;

    const b = 2 * (sx * dx + sy * dy);
    const c = sx * sx + sy * sy - radius * radius;
    const disc = b * b - 4 * a * c;
    if (disc < 0) return null;

    const sqrtDisc = Math.sqrt(disc);
    const roots = [(-b - sqrtDisc) / (2 * a), (-b + sqrtDisc) / (2 * a)];
    let t = Number.POSITIVE_INFINITY;
    for (const root of roots) {
      if (root > 0 && root < 1) t = Math.min(t, root);
    }
    if (!Number.isFinite(t)) return null;

    const hitX = prevX + dx * t;
    const hitY = prevY + dy * t;
    let rx = hitX - cx;
    let ry = hitY - cy;
    let rl = Math.hypot(rx, ry);
    if (rl <= 1e-9) {
      rx = sx;
      ry = sy;
      rl = Math.hypot(rx, ry);
      if (rl <= 1e-9) return null;
    }

    const side = startSigned >= 0 ? 1 : -1;
    const nx = (rx / rl) * side;
    const ny = (ry / rl) * side;
    const clearance = this.sweptWallClearance(i, nx, ny);
    return { t, nx, ny, x: hitX + nx * clearance, y: hitY + ny * clearance };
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
    this.x[i] = hit.x;
    this.y[i] = hit.y;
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
    const eps = Math.max(0.05, Math.min(1, this.particleRadius(i) * 0.01));
    const correction = contact.overlap + eps;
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
      const eps = Math.max(0.05, Math.min(1, this.particleRadius(i) * 0.01));
      this.x[i] += contact.nx * (contact.overlap + eps);
      this.y[i] += contact.ny * (contact.overlap + eps);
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

  private ensureCircleWallCapacity() {
    if (this.nCircleWalls < this.circleX.length) return;
    const nextLen = this.circleX.length * 2;
    this.circleX = this.growFloat32(this.circleX, nextLen);
    this.circleY = this.growFloat32(this.circleY, nextLen);
    this.circleR = this.growFloat32(this.circleR, nextLen);
    this.circleGroup = this.growInt32(this.circleGroup, nextLen, -1);
    this.circleGhost = this.growUint8(this.circleGhost, nextLen);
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
    const band = Math.max(
      SUPPORT_AXIS_LOCK_ABSOLUTE_BAND,
      minRadius * 0.006,
      Math.max(prevCandidate.overlap, merged.overlap) * SUPPORT_AXIS_LOCK_OVERLAP_FRACTION,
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
    };
  }

  private smoothSupportPairContact(i: number, j: number, contact: PairContact, prev: ContactState | undefined) {
    if (!prev || prev.nx === undefined || prev.ny === undefined) return contact;
    const dot = contact.nx * prev.nx + contact.ny * prev.ny;
    if (dot <= 0.45) return contact;
    const blend = 0.35;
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

    for (const vertex of vi) {
      for (let b0 = 0; b0 < vj.length; b0++) {
        const b1 = (b0 + 1) % vj.length;
        const q = this.closestPointOnSegment(vertex.x, vertex.y, vj[b0].x, vj[b0].y, vj[b1].x, vj[b1].y);
        this.addPolygonPairCandidate(candidates, vertex.x, vertex.y, q.x, q.y, ri, rj, totalRadius, i, j);
      }
    }
    for (const vertex of vj) {
      for (let a0 = 0; a0 < vi.length; a0++) {
        const a1 = (a0 + 1) % vi.length;
        const q = this.closestPointOnSegment(vertex.x, vertex.y, vi[a0].x, vi[a0].y, vi[a1].x, vi[a1].y);
        this.addPolygonPairCandidate(candidates, q.x, q.y, vertex.x, vertex.y, ri, rj, totalRadius, i, j);
      }
    }
    for (let a0 = 0; a0 < vi.length; a0++) {
      const a1 = (a0 + 1) % vi.length;
      for (let b0 = 0; b0 < vj.length; b0++) {
        const b1 = (b0 + 1) % vj.length;
        const q = this.closestPointsBetweenSegments(vi[a0], vi[a1], vj[b0], vj[b1]);
        this.addPolygonPairCandidate(candidates, q.ax, q.ay, q.bx, q.by, ri, rj, totalRadius, i, j);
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
    void prev;
    return contact;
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

    const pi = this.supportPointWorld(i, bestNx, bestNy);
    const pj = this.supportPointWorld(j, -bestNx, -bestNy);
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
    };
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
  ) {
    let nx = bx - ax;
    let ny = by - ay;
    let dist = Math.hypot(nx, ny);
    const primitiveDistance = dist;
    if (dist <= 1e-9) {
      nx = this.x[j] - this.x[i];
      ny = this.y[j] - this.y[i];
      dist = Math.hypot(nx, ny) || 1;
    }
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
    });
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
    const sides = this.polygonEdges(i);
    const round = this.polygonRoundRadius(i, sides);
    const coreA = Math.max(1e-6, this.a[i] - round);
    const coreB = Math.max(1e-6, this.b[i] - round);
    const c = this.orientationCos(i);
    const s = this.orientationSin(i);
    const angleOffset = Math.PI / sides;
    const vertices: PolygonVertex[] = [];
    for (let k = 0; k < sides; k++) {
      const a = angleOffset + (2 * Math.PI * k) / sides;
      const lx = coreA * Math.cos(a);
      const ly = coreB * Math.sin(a);
      vertices.push({
        x: this.x[i] + c * lx - s * ly,
        y: this.y[i] + s * lx + c * ly,
      });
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

  private isSymbolic(i: number) {
    return this.shape[i] === PARTICLE_SHAPE_KAN;
  }

  private isSharpSupportParticle(i: number) {
    return this.isSymbolic(i) || (this.shape[i] === PARTICLE_SHAPE_POLYGON && !this.isCircularPolygon(i));
  }

  private isMixedPolygonSupportPair(i: number, j: number) {
    if (this.shape[i] === PARTICLE_SHAPE_POLYGON && this.shape[j] === PARTICLE_SHAPE_POLYGON) return false;
    return this.isSharpSupportParticle(i) || this.isSharpSupportParticle(j);
  }

  private pairOverlapForForce(i: number, j: number, overlap: number) {
    if (!this.isSymbolic(i) && !this.isSymbolic(j)) return overlap;
    const minRadius = Math.min(this.particleRadius(i), this.particleRadius(j));
    const limit = Math.max(0.75, SYMBOLIC_OVERLAP_LINEAR_LIMIT_FRACTION * minRadius);
    if (overlap <= limit) return overlap;
    return limit + (overlap - limit) * SYMBOLIC_OVERLAP_EXTRA_FORCE_FRACTION;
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
      const { lx, ly } = kanSupportPointLocal(this.superellipsePower[i], dlx, dly, this.a[i], this.b[i]);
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
      const local = kanNormalLocal(this.superellipsePower[i], lx, ly, this.a[i], this.b[i]);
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
    return Math.max(0.75, Math.min(radius * 0.18, radius * Math.sin(Math.PI / Math.max(3, sides)) * 0.35));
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
