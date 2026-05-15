import { Grid, makeGrid, rebuild, forEachNeighborPair } from './grid';

interface ContactState {
  tx: number;
  ty: number;
  feature: number;
}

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
}

const WALL_KEY_STRIDE = 1 << 20;
const MIN_WALL_CAPACITY = 1024;
const ENDPOINT_SHARED_START = 1;
const ENDPOINT_SHARED_END = 2;
const WALL_CONNECTION_EPS = 1e-3;
const OPEN_WALL_END_FADE_PX = 3;

export type ParticleShape = 'ellipse' | 'sphere' | 'superellipse';
export type ContactModel = 'linear' | 'hertz-mindlin' | 'hertz-mindlin-jkr';
export const PARTICLE_SHAPE_SPHERE = 0;
export const PARTICLE_SHAPE_ELLIPSE = 1;
export const PARTICLE_SHAPE_SUPERELLIPSE = 2;

export interface Params {
  particleShape: ParticleShape;
  contactModel: ContactModel;
  particleDensity: number;
  superellipsePower: number;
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

  add(px: number, py: number, aa: number, bb: number, shape = this.p.particleShape, superellipsePower = this.p.superellipsePower) {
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
    this.superellipsePower[i] = clampSuperellipsePower(superellipsePower);
    this.th[i] = Math.random() * Math.PI * 2;
    this.w[i] = 0;

    this.updateMassProperties(i);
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
    this.contactCount = 0;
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
    this.wallEndpointMask.fill(0);
    this.wallGhost.fill(0);
    this.wallEndpointScaleStart.fill(0);
    this.wallEndpointScaleEnd.fill(0);
    this.wallContacts.clear();
    this.contactCount = 0;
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
    this.contactCount = 0;
    this.stateRevision++;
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
    this.wallRevision++;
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
      if (this.wallGhost[i] === value) continue;
      this.wallGhost[i] = value;
      changed = true;
    }
    if (changed) {
      this.wallContacts.clear();
      this.wallRevision++;
    }
  }

  moveWallGroup(group: number, dx: number, dy: number) {
    if (Math.abs(dx) <= 1e-12 && Math.abs(dy) <= 1e-12) return;
    for (let i = 0; i < this.nWalls; i++) {
      if (this.wallGroup[i] !== group) continue;
      this.wx0[i] += dx;
      this.wy0[i] += dy;
      this.wx1[i] += dx;
      this.wy1[i] += dy;
    }
    this.wallContacts.clear();
    this.wallRevision++;
  }

  rotateWallGroup(group: number, angle: number, cx: number, cy: number) {
    if (Math.abs(angle) <= 1e-12) return;
    const c = Math.cos(angle);
    const s = Math.sin(angle);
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
    }
    this.wallContacts.clear();
    this.wallRevision++;
  }

  step() {
    const { n, x, y, vx, vy, ax, ay, th, w, fx, fy, contactFx, contactFy, T, m, I } = this;
    if (n === 0) {
      this.contactCount = 0;
      return;
    }

    const substeps = Math.max(1, Math.round(this.p.substeps));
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

    for (let s = 0; s < substeps; s++) {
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
        const contact = this.solvePairContact(i, j);
        if (!contact) return;

        totalContacts++;

        const key = this.pairKey(i, j);
        const prev = pairContacts.get(key);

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

        const meff = (m[i] * m[j]) / Math.max(1e-6, m[i] + m[j]);
        const contactStiffness = this.contactStiffness(kn, kt, contact.overlap, this.particleRadius(i), this.particleRadius(j));
        const fnElastic = contactStiffness.fnElastic;
        const fnDamp = vn < 0 ? -this.dampingC(meff, contactStiffness.kn, this.p.e) * vn : 0;
        const normalForce = this.normalContactForce(contactStiffness, fnDamp);
        const Fn = normalForce.fn;

        const tangential = this.resolveTangentialContact(
          prev,
          0,
          contact.tx,
          contact.ty,
          vt,
          stepDt,
          contactStiffness.kt,
          this.tangentialDamping(meff, contactStiffness.kt, this.p.e),
          mu * normalForce.frictionNormal,
        );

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
      });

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

        for (const { wallIndex, contacts } of groupedWallContacts.values()) {
          const contact = this.mergeWallContacts(contacts);
          if (!contact) continue;
          totalContacts++;

          const key = this.wallKey(i, wallIndex);
          const prev = wallContacts.get(key);

          const rix = contact.px - x[i];
          const riy = contact.py - y[i];
          const vcx = vx[i] - w[i] * riy;
          const vcy = vy[i] + w[i] * rix;
          const vn = vcx * contact.nx + vcy * contact.ny;
          const vt = vcx * contact.tx + vcy * contact.ty;

          const endpointScale = this.isSphere(i) ? 0.45 : 0.22;
          const endpointKtScale = this.isSphere(i) ? 0.12 : 0.04;
          const endpointMuScale = 0;
          const endpointCtScale = this.isSphere(i) ? 0.35 : 0.15;
          const wallKn = contact.feature === 0 ? knw : knw * endpointScale;
          const wallKt = contact.feature === 0 ? ktw : ktw * endpointKtScale;
          const wallMu = contact.feature === 0 ? muw : muw * endpointMuScale;
          const effectiveOverlap =
            contact.feature === 0 ? contact.overlap : Math.min(contact.overlap, Math.max(0.75, this.particleRadius(i) * 0.18));
          const contactStiffness = this.contactStiffness(wallKn, wallKt, contact.overlap, this.particleRadius(i), Number.POSITIVE_INFINITY);
          const endpointContactStiffness =
            contact.feature === 0
              ? contactStiffness
              : this.contactStiffness(wallKn, wallKt, effectiveOverlap, this.particleRadius(i), Number.POSITIVE_INFINITY);
          const wallCt =
            contact.feature === 0
              ? this.tangentialDamping(m[i], endpointContactStiffness.kt, this.p.ew)
              : this.tangentialDamping(m[i], endpointContactStiffness.kt, this.p.ew) * 0.4;
          const contactCt = contact.feature === 0 ? wallCt : wallCt * endpointCtScale / 0.4;
          const fnElastic = endpointContactStiffness.fnElastic;
          const fnDamp = vn < 0 ? -this.dampingC(m[i], endpointContactStiffness.kn, this.p.ew) * vn : 0;
          const normalForce = this.normalContactForce(endpointContactStiffness, fnDamp);
          const Fn = normalForce.fn;

          const tangential = this.resolveTangentialContact(
            prev,
            contact.feature,
            contact.tx,
            contact.ty,
            vt,
            stepDt,
            endpointContactStiffness.kt,
            contactCt,
            wallMu * normalForce.frictionNormal,
          );

          nextWallContacts.set(key, tangential.state);

          const Fx = Fn * contact.nx + tangential.force * contact.tx;
          const Fy = Fn * contact.ny + tangential.force * contact.ty;
          fx[i] += Fx;
          fy[i] += Fy;
          contactFx[i] += Fx;
          contactFy[i] += Fy;
          T[i] += this.cross2(rix, riy, Fx, Fy);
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

          const rix = contact.px - x[i];
          const riy = contact.py - y[i];
          const vcx = vx[i] - w[i] * riy;
          const vcy = vy[i] + w[i] * rix;
          const vn = vcx * contact.nx + vcy * contact.ny;
          const vt = vcx * contact.tx + vcy * contact.ty;

          const contactStiffness = this.contactStiffness(knw, ktw, contact.overlap, this.particleRadius(i), Number.POSITIVE_INFINITY);
          const fnElastic = contactStiffness.fnElastic;
          const fnDamp = vn < 0 ? -this.dampingC(m[i], contactStiffness.kn, this.p.ew) * vn : 0;
          const normalForce = this.normalContactForce(contactStiffness, fnDamp);
          const Fn = normalForce.fn;

          const tangential = this.resolveTangentialContact(
            prev,
            contact.feature,
            contact.tx,
            contact.ty,
            vt,
            stepDt,
            contactStiffness.kt,
            this.tangentialDamping(m[i], contactStiffness.kt, this.p.ew),
            muw * normalForce.frictionNormal,
          );

          nextBoundaryContacts.set(key, tangential.state);

          const Fx = Fn * contact.nx + tangential.force * contact.tx;
          const Fy = Fn * contact.ny + tangential.force * contact.ty;
          fx[i] += Fx;
          fy[i] += Fy;
          contactFx[i] += Fx;
          contactFy[i] += Fy;
          T[i] += this.cross2(rix, riy, Fx, Fy);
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

        x[i] += vx[i] * stepDt + 0.5 * ax[i] * stepDt * stepDt;
        y[i] += vy[i] * stepDt + 0.5 * ay[i] * stepDt * stepDt;

        const alph = T[i] / Math.max(1e-6, I[i]);
        const wDamp = 1 / (1 + Math.max(0, this.p.damp + this.p.rollingDrag) * stepDt);
        w[i] = (w[i] + alph * stepDt) * wDamp;
        th[i] += w[i] * stepDt + 0.5 * alph * stepDt * stepDt;
      }
    }

    this.pairContacts = pairContacts;
    this.wallContacts = wallContacts;
    this.boundaryContacts = boundaryContacts;
    this.contactCount = totalContacts;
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
    const group = this.wallGroup[wallIndex];
    return group >= 0 ? group * 2 + 1 : wallIndex * 2 + 2;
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

  private dampingC(mEff: number, K: number, restitution = this.p.e) {
    const e = Math.min(0.999, Math.max(1e-4, restitution));
    const loge = Math.log(e);
    const z = -loge / Math.sqrt(Math.PI * Math.PI + loge * loge);
    return 2 * z * Math.sqrt(K * Math.max(1e-6, mEff));
  }

  private tangentialDamping(mEff: number, K: number, restitution = this.p.e) {
    return 0.5 * this.dampingC(mEff, K, restitution);
  }

  private contactStiffness(kn: number, kt: number, overlap: number, radiusA: number, radiusB: number) {
    if (this.p.contactModel === 'linear') {
      return { fnElastic: kn * overlap, kn, kt, adhesion: 0 };
    }
    const delta = Math.max(1e-9, overlap);
    const reff = this.effectiveRadius(radiusA, radiusB);
    const root = Math.sqrt(Math.max(1e-9, reff * delta));
    const normalK = Math.max(1, 1.5 * kn * root);
    const tangentialK = Math.max(1, kt * root);
    const adhesion =
      this.p.contactModel === 'hertz-mindlin-jkr'
        ? Math.max(0, 1.5 * Math.PI * Math.max(0, this.p.jkrSurfaceEnergy) * reff)
        : 0;
    return {
      fnElastic: kn * Math.sqrt(Math.max(1e-9, reff)) * delta * Math.sqrt(delta) - adhesion,
      kn: normalK,
      kt: tangentialK,
      adhesion,
    };
  }

  private normalContactForce(contact: { fnElastic: number; adhesion: number }, fnDamp: number) {
    if (contact.adhesion > 0) {
      const fn = Math.max(-contact.adhesion, contact.fnElastic + fnDamp);
      return { fn, frictionNormal: Math.max(0, fn + contact.adhesion) };
    }
    const fn = Math.max(0, contact.fnElastic + fnDamp);
    return { fn, frictionNormal: fn };
  }

  private effectiveRadius(radiusA: number, radiusB: number) {
    const ra = Math.max(1e-6, radiusA);
    if (!Number.isFinite(radiusB)) return ra;
    const rb = Math.max(1e-6, radiusB);
    return (ra * rb) / Math.max(1e-6, ra + rb);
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
    const endpointFeature = c.t < 0.02 ? 1 : c.t > 0.98 ? 2 : 0;
    return Math.hypot(this.x[i] - c.x, this.y[i] - c.y);
  }

  private particleRadius(i: number) {
    return Math.sqrt(Math.max(1e-6, this.a[i] * this.b[i]));
  }

  private solvePairContact(i: number, j: number): PairContact | null {
    if (this.isSphere(i) && this.isSphere(j)) {
      return this.solvePairContactSphere(i, j);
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
      feature: endpointFeature,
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

  private solveSegmentContact(i: number, widx: number, ax: number, ay: number, bx: number, by: number): WallContact | null {
    if (this.isSphere(i)) {
      return this.solveSegmentContactSphere(i, widx, ax, ay, bx, by);
    }
    return this.solveSegmentContactEllipse(i, widx, ax, ay, bx, by);
  }

  private solveSegmentContactSphere(i: number, widx: number, ax: number, ay: number, bx: number, by: number): WallContact | null {
    const segx = bx - ax;
    const segy = by - ay;
    const segl = Math.hypot(segx, segy);
    const wallRadius = Math.max(0, this.p.wallRadius);
    const startShared = (this.wallEndpointMask[widx] & ENDPOINT_SHARED_START) !== 0;
    const endShared = (this.wallEndpointMask[widx] & ENDPOINT_SHARED_END) !== 0;
    const startRadius = startShared ? this.effectiveWallRadius(widx, 1, 0, segl) : wallRadius;
    const endRadius = endShared ? this.effectiveWallRadius(widx, 2, 1, segl) : wallRadius;
    let best: WallContact | null = null;
    best = this.pickBetterWallContact(best, this.solvePointContactSphere(i, ax, ay, startRadius, startShared ? 0 : 1));
    best = this.pickBetterWallContact(best, this.solvePointContactSphere(i, bx, by, endRadius, endShared ? 0 : 2));
    if (segl <= 1e-12) return best;

    const trimStart = this.wallEndpointTrim(startRadius, segl, startShared);
    const trimEnd = this.wallEndpointTrim(endRadius, segl, endShared);
    if (trimStart + trimEnd >= segl - 1e-9) return best;
    const invSeg = 1 / segl;
    const dirx = segx * invSeg;
    const diry = segy * invSeg;
    const cax = ax + dirx * trimStart;
    const cay = ay + diry * trimStart;
    const cbx = bx - dirx * trimEnd;
    const cby = by - diry * trimEnd;
    best = this.pickBetterWallContact(best, this.solveCoreSegmentContactSphere(i, cax, cay, cbx, cby, wallRadius));
    return best;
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
    const startShared = (this.wallEndpointMask[widx] & ENDPOINT_SHARED_START) !== 0;
    const endShared = (this.wallEndpointMask[widx] & ENDPOINT_SHARED_END) !== 0;
    const startRadius = startShared ? this.effectiveWallRadius(widx, 1, 0, segl) : wallRadius;
    const endRadius = endShared ? this.effectiveWallRadius(widx, 2, 1, segl) : wallRadius;
    let best: WallContact | null = null;
    best = this.pickBetterWallContact(best, this.solvePointContactEllipse(i, ax, ay, startRadius, startShared ? 0 : 1));
    best = this.pickBetterWallContact(best, this.solvePointContactEllipse(i, bx, by, endRadius, endShared ? 0 : 2));
    if (segl <= 1e-12) return best;

    const trimStart = this.wallEndpointTrim(startRadius, segl, startShared);
    const trimEnd = this.wallEndpointTrim(endRadius, segl, endShared);
    if (trimStart + trimEnd >= segl - 1e-9) return best;
    const invSeg = 1 / segl;
    const dirx = segx * invSeg;
    const diry = segy * invSeg;
    const cax = ax + dirx * trimStart;
    const cay = ay + diry * trimStart;
    const cbx = bx - dirx * trimEnd;
    const cby = by - diry * trimEnd;
    best = this.pickBetterWallContact(best, this.solveCoreSegmentContactEllipse(i, cax, cay, cbx, cby, wallRadius));
    return best;
  }

  private solveCoreSegmentContactSphere(
    i: number,
    ax: number,
    ay: number,
    bx: number,
    by: number,
    wallRadius: number,
  ): WallContact | null {
    const segx = bx - ax;
    const segy = by - ay;
    const segl = Math.hypot(segx, segy);
    if (segl <= 1e-12) return null;

    const c = this.closestPointOnSegment(this.x[i], this.y[i], ax, ay, bx, by);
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
      feature: 0,
    };
  }

  private solveCoreSegmentContactEllipse(
    i: number,
    ax: number,
    ay: number,
    bx: number,
    by: number,
    wallRadius: number,
  ): WallContact | null {
    const segx = bx - ax;
    const segy = by - ay;
    const segl = Math.hypot(segx, segy);
    if (segl <= 1e-12) return null;

    let c = this.closestPointOnSegment(this.x[i], this.y[i], ax, ay, bx, by);
    let endpointFeature = c.t < 0.02 ? 1 : c.t > 0.98 ? 2 : 0;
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
      c = this.closestPointOnSegment(p.x, p.y, ax, ay, bx, by);
      endpointFeature = c.t < 0.02 ? 1 : c.t > 0.98 ? 2 : 0;
      const gx = p.x - c.x;
      const gy = p.y - c.y;
      const gl = Math.hypot(gx, gy);
      if (gl > 1e-9) {
        nx = gx / gl;
        ny = gy / gl;
      }
    }

    p = this.supportPointWorld(i, -nx, -ny);
    c = this.closestPointOnSegment(p.x, p.y, ax, ay, bx, by);
    endpointFeature = c.t < 0.02 ? 1 : c.t > 0.98 ? 2 : 0;
    const gap = (p.x - c.x) * nx + (p.y - c.y) * ny;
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
      feature: endpointFeature,
    };
  }

  private solvePointContactSphere(i: number, cx: number, cy: number, wallRadius: number, feature: number): WallContact | null {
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
    };
  }

  private solvePointContactEllipse(i: number, cx: number, cy: number, wallRadius: number, feature: number): WallContact | null {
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
    };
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
    for (const c of contacts) {
      if (this.isBetterWallContact(c, best)) best = c;
      const w = Math.max(1e-6, c.overlap);
      sumW += w;
      nx += c.nx * w;
      ny += c.ny * w;
      px += c.px * w;
      py += c.py * w;
      overlap += c.overlap * w;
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
      overlap: overlap / sumW,
      px: px / sumW,
      py: py / sumW,
      feature: 0,
    };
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

  private shapePower(i: number) {
    if (this.shape[i] !== PARTICLE_SHAPE_SUPERELLIPSE) return 2;
    return clampSuperellipsePower(this.superellipsePower[i]);
  }

  private supportPointWorld(i: number, dirx: number, diry: number): SupportPoint {
    const theta = this.th[i];
    const c = Math.cos(theta);
    const s = Math.sin(theta);

    const dlx = c * dirx + s * diry;
    const dly = -s * dirx + c * diry;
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

  private surfaceNormalWorld(i: number, lx: number, ly: number) {
    const theta = this.th[i];
    const c = Math.cos(theta);
    const s = Math.sin(theta);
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

  private cross2(ax: number, ay: number, bx: number, by: number) {
    return ax * by - ay * bx;
  }

  private resolveTangentialContact(
    prev: ContactState | undefined,
    feature: number,
    tx: number,
    ty: number,
    vt: number,
    dt: number,
    kt: number,
    ct: number,
    limit: number,
  ) {
    let tangentialDisp = 0;
    const tangentAligned = prev ? prev.tx * tx + prev.ty * ty >= 0.5 : false;
    const featureCompatible = prev ? prev.feature === feature || prev.feature === 0 || feature === 0 : false;
    if (prev && tangentAligned && featureCompatible) {
      tangentialDisp = prev.tx * tx + prev.ty * ty;
    }
    tangentialDisp += vt * dt;

    let Ft = -kt * tangentialDisp - ct * vt;
    if (Math.abs(Ft) > limit) {
      Ft = Math.sign(Ft) * limit;
      tangentialDisp = kt > 0 ? (-Ft - ct * vt) / kt : 0;
    }

    return {
      force: Ft,
      state: { tx: tx * tangentialDisp, ty: ty * tangentialDisp, feature },
    };
  }
}

export function particleShapeCode(shape: ParticleShape) {
  if (shape === 'sphere') return PARTICLE_SHAPE_SPHERE;
  if (shape === 'superellipse') return PARTICLE_SHAPE_SUPERELLIPSE;
  return PARTICLE_SHAPE_ELLIPSE;
}

export function clampSuperellipsePower(value: number) {
  return Math.min(8, Math.max(1.1, Number.isFinite(value) ? value : 4));
}
