import { makeGrid, rebuild, forEachNeighborPair } from './grid';
import { PARTICLE_SHAPE_SPHERE, PARTICLE_SHAPE_SUPERELLIPSE, type Params } from './sim';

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

interface StepPayload {
  type: 'compute';
  requestId: number;
  workerIndex: number;
  workerCount: number;
  n: number;
  maxN: number;
  width: number;
  height: number;
  nWalls: number;
  params: Params;
  wallRevision: number;
  stateRevision: number;
  x: Float32Array;
  y: Float32Array;
  vx: Float32Array;
  vy: Float32Array;
  a: Float32Array;
  b: Float32Array;
  shape: Uint8Array;
  superellipsePower: Float32Array;
  th: Float32Array;
  w: Float32Array;
  m: Float32Array;
  wx0: Float32Array;
  wy0: Float32Array;
  wx1: Float32Array;
  wy1: Float32Array;
  wallGroup: Int32Array;
  wallGhost: Uint8Array;
  wallEndpointMask: Uint8Array;
  wallEndpointScaleStart: Float32Array;
  wallEndpointScaleEnd: Float32Array;
}

interface StepResult {
  type: 'result';
  requestId: number;
  fx: Float32Array;
  fy: Float32Array;
  torque: Float32Array;
  contactCount: number;
}

const WALL_KEY_STRIDE = 1 << 20;
const ENDPOINT_SHARED_START = 1;
const ENDPOINT_SHARED_END = 2;
const OPEN_WALL_END_FADE_PX = 3;

let pairContacts = new Map<number, ContactState>();
let wallContacts = new Map<number, ContactState>();
let boundaryContacts = new Map<number, ContactState>();
let lastWallRevision = -1;
let lastStateRevision = -1;

self.onmessage = (event: MessageEvent<StepPayload>) => {
  const payload = event.data;
  if (payload.type !== 'compute') return;

  if (payload.stateRevision !== lastStateRevision) {
    pairContacts.clear();
    wallContacts.clear();
    boundaryContacts.clear();
    lastStateRevision = payload.stateRevision;
    lastWallRevision = payload.wallRevision;
  } else if (payload.wallRevision !== lastWallRevision) {
    wallContacts.clear();
    lastWallRevision = payload.wallRevision;
  }

  const result = computeChunk(payload);
  (self as unknown as Worker).postMessage(result, [result.fx.buffer, result.fy.buffer, result.torque.buffer]);
};

function computeChunk(payload: StepPayload): StepResult {
  const {
    requestId,
    workerIndex,
    workerCount,
    n,
    maxN,
    width,
    height,
    nWalls,
    params,
    x,
    y,
    vx,
    vy,
    a,
    b,
    shape,
    superellipsePower,
    th,
    w,
    m,
    wx0,
    wy0,
    wx1,
    wy1,
    wallGroup,
    wallGhost,
    wallEndpointMask,
    wallEndpointScaleStart,
    wallEndpointScaleEnd,
  } = payload;

  const start = Math.floor((n * workerIndex) / workerCount);
  const end = Math.floor((n * (workerIndex + 1)) / workerCount);

  const fx = new Float32Array(n);
  const fy = new Float32Array(n);
  const torque = new Float32Array(n);
  let contactCount = 0;

  if (start >= end) {
    return { type: 'result', requestId, fx, fy, torque, contactCount };
  }

  const kn = Math.max(1, params.kn);
  const kt = Math.max(1, params.kt);
  const mu = Math.max(0, params.mu);
  const knw = Math.max(1, params.knw);
  const ktw = Math.max(1, params.ktw);
  const muw = Math.max(0, params.muw);
  const stepDt = params.dt / Math.max(1, Math.round(params.substeps));

  const grid = makeGrid(width, height, params.cell, maxN);
  rebuild(grid, x, y, n);

  const nextPairContacts = new Map<number, ContactState>();
  const nextWallContacts = new Map<number, ContactState>();
  const nextBoundaryContacts = new Map<number, ContactState>();

  forEachNeighborPair(grid, x, y, (i, j) => {
    if (i < start || i >= end) return;
    const contact = solvePairContact(i, j, x, y, a, b, shape, superellipsePower, th);
    if (!contact) return;

    contactCount++;

    const key = pairKey(i, j, maxN);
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
    const contactStiffness = contactStiffnessFor(
      params,
      kn,
      kt,
      contact.overlap,
      particleRadius(i, a, b),
      particleRadius(j, a, b),
    );
    const fnElastic = contactStiffness.fnElastic;
    const fnDamp = vn < 0 ? -dampingC(meff, contactStiffness.kn, params.e) * vn : 0;
    const normalForce = normalContactForce(contactStiffness, fnDamp);
    const fn = normalForce.fn;

    const tangential = resolveTangentialContact(
      prev,
      0,
      contact.tx,
      contact.ty,
      vt,
      stepDt,
      contactStiffness.kt,
      tangentialDamping(meff, contactStiffness.kt, params.e),
      mu * normalForce.frictionNormal,
    );
    nextPairContacts.set(key, tangential.state);

    const fxContact = fn * contact.nx + tangential.force * contact.tx;
    const fyContact = fn * contact.ny + tangential.force * contact.ty;
    fx[i] -= fxContact;
    fy[i] -= fyContact;
    fx[j] += fxContact;
    fy[j] += fyContact;
    torque[i] += cross2(rix, riy, -fxContact, -fyContact);
    torque[j] += cross2(rjx, rjy, fxContact, fyContact);
  });

  for (let i = start; i < end; i++) {
    const groupedWallContacts = new Map<number, { wallIndex: number; contacts: WallContact[] }>();
    for (let widx = 0; widx < nWalls; widx++) {
      if (wallGhost[widx] !== 0) continue;
      const contact = solveSegmentContact(
        i,
        widx,
        wx0[widx],
        wy0[widx],
        wx1[widx],
        wy1[widx],
        x,
        y,
        a,
        b,
        shape,
        superellipsePower,
        th,
        wallEndpointMask,
        wallEndpointScaleStart,
        wallEndpointScaleEnd,
        params.wallRadius,
      );
      if (!contact) continue;

      const groupKey = wallGroup[widx] >= 0 ? wallGroup[widx] : -(widx + 1);
      const group = groupedWallContacts.get(groupKey);
      if (!group) {
        groupedWallContacts.set(groupKey, { wallIndex: widx, contacts: [contact] });
        continue;
      }
      group.contacts.push(contact);
      if (isBetterWallContact(contact, group.contacts[0])) group.wallIndex = widx;
    }

    for (const { wallIndex, contacts } of groupedWallContacts.values()) {
      const contact = mergeWallContacts(contacts);
      if (!contact) continue;
      contactCount++;

      const key = wallKey(i, wallIndex, wallGroup);
      const prev = wallContacts.get(key);

      const rix = contact.px - x[i];
      const riy = contact.py - y[i];
      const vcx = vx[i] - w[i] * riy;
      const vcy = vy[i] + w[i] * rix;
      const vn = vcx * contact.nx + vcy * contact.ny;
      const vt = vcx * contact.tx + vcy * contact.ty;

      const endpointScale = shape[i] === PARTICLE_SHAPE_SPHERE ? 0.45 : 0.22;
      const endpointKtScale = shape[i] === PARTICLE_SHAPE_SPHERE ? 0.12 : 0.04;
      const endpointMuScale = 0;
      const endpointCtScale = shape[i] === PARTICLE_SHAPE_SPHERE ? 0.35 : 0.15;
      const wallKn = contact.feature === 0 ? knw : knw * endpointScale;
      const wallKt = contact.feature === 0 ? ktw : ktw * endpointKtScale;
      const wallMu = contact.feature === 0 ? muw : muw * endpointMuScale;
      const effectiveOverlap =
        contact.feature === 0 ? contact.overlap : Math.min(contact.overlap, Math.max(0.75, particleRadius(i, a, b) * 0.18));
      const contactStiffness = contactStiffnessFor(
        params,
        wallKn,
        wallKt,
        effectiveOverlap,
        particleRadius(i, a, b),
        Number.POSITIVE_INFINITY,
      );
      const wallCt =
        contact.feature === 0
          ? tangentialDamping(m[i], contactStiffness.kt, params.ew)
          : tangentialDamping(m[i], contactStiffness.kt, params.ew) * endpointCtScale;
      const fnElastic = contactStiffness.fnElastic;
      const fnDamp = vn < 0 ? -dampingC(m[i], contactStiffness.kn, params.ew) * vn : 0;
      const normalForce = normalContactForce(contactStiffness, fnDamp);
      const fn = normalForce.fn;

      const tangential = resolveTangentialContact(
        prev,
        contact.feature,
        contact.tx,
        contact.ty,
        vt,
        stepDt,
        contactStiffness.kt,
        wallCt,
        wallMu * normalForce.frictionNormal,
      );
      nextWallContacts.set(key, tangential.state);

      const fxContact = fn * contact.nx + tangential.force * contact.tx;
      const fyContact = fn * contact.ny + tangential.force * contact.ty;
      fx[i] += fxContact;
      fy[i] += fyContact;
      torque[i] += cross2(rix, riy, fxContact, fyContact);
    }
  }

  const boundarySegments: Array<[number, number, number, number]> = [
    [0, 0, width, 0],
    [width, 0, width, height],
    [width, height, 0, height],
    [0, height, 0, 0],
  ];
  const boundaryNormals: Array<[number, number]> = [
    [0, 1],
    [-1, 0],
    [0, -1],
    [1, 0],
  ];

  for (let i = start; i < end; i++) {
    for (let bidx = 0; bidx < boundarySegments.length; bidx++) {
      const segment = boundarySegments[bidx];
      const normal = boundaryNormals[bidx];
      const contact = solveBoundaryContact(
        i,
        segment[0],
        segment[1],
        segment[2],
        segment[3],
        normal[0],
        normal[1],
        x,
        y,
        a,
        b,
        shape,
        superellipsePower,
        th,
      );
      if (!contact) continue;

      contactCount++;

      const key = boundaryKey(i, bidx);
      const prev = boundaryContacts.get(key);

      const rix = contact.px - x[i];
      const riy = contact.py - y[i];
      const vcx = vx[i] - w[i] * riy;
      const vcy = vy[i] + w[i] * rix;
      const vn = vcx * contact.nx + vcy * contact.ny;
      const vt = vcx * contact.tx + vcy * contact.ty;

      const contactStiffness = contactStiffnessFor(
        params,
        knw,
        ktw,
        contact.overlap,
        particleRadius(i, a, b),
        Number.POSITIVE_INFINITY,
      );
      const fnElastic = contactStiffness.fnElastic;
      const fnDamp = vn < 0 ? -dampingC(m[i], contactStiffness.kn, params.ew) * vn : 0;
      const normalForce = normalContactForce(contactStiffness, fnDamp);
      const fn = normalForce.fn;

      const tangential = resolveTangentialContact(
        prev,
        contact.feature,
        contact.tx,
        contact.ty,
        vt,
        stepDt,
        contactStiffness.kt,
        tangentialDamping(m[i], contactStiffness.kt, params.ew),
        muw * normalForce.frictionNormal,
      );
      nextBoundaryContacts.set(key, tangential.state);

      const fxContact = fn * contact.nx + tangential.force * contact.tx;
      const fyContact = fn * contact.ny + tangential.force * contact.ty;
      fx[i] += fxContact;
      fy[i] += fyContact;
      torque[i] += cross2(rix, riy, fxContact, fyContact);
    }
  }

  pairContacts = nextPairContacts;
  wallContacts = nextWallContacts;
  boundaryContacts = nextBoundaryContacts;

  return { type: 'result', requestId, fx, fy, torque, contactCount };
}

function pairKey(i: number, j: number, maxN: number) {
  return i < j ? i * maxN + j : j * maxN + i;
}

function wallKey(i: number, wallIndex: number, wallGroup: Int32Array) {
  return i * WALL_KEY_STRIDE + wallContactId(wallIndex, wallGroup);
}

function wallContactId(wallIndex: number, wallGroup: Int32Array) {
  const group = wallGroup[wallIndex];
  return group >= 0 ? group * 2 + 1 : wallIndex * 2 + 2;
}

function boundaryKey(i: number, boundaryIndex: number) {
  return i * 8 + boundaryIndex;
}

function dampingC(mEff: number, k: number, restitution: number) {
  const e = Math.min(0.999, Math.max(1e-4, restitution));
  const loge = Math.log(e);
  const z = -loge / Math.sqrt(Math.PI * Math.PI + loge * loge);
  return 2 * z * Math.sqrt(k * Math.max(1e-6, mEff));
}

function tangentialDamping(mEff: number, k: number, restitution: number) {
  return 0.5 * dampingC(mEff, k, restitution);
}

function contactStiffnessFor(params: Params, kn: number, kt: number, overlap: number, radiusA: number, radiusB: number) {
  if (params.contactModel === 'linear') {
    return { fnElastic: kn * overlap, kn, kt, adhesion: 0 };
  }
  const delta = Math.max(1e-9, overlap);
  const reff = effectiveRadius(radiusA, radiusB);
  const root = Math.sqrt(Math.max(1e-9, reff * delta));
  const adhesion =
    params.contactModel === 'hertz-mindlin-jkr'
      ? Math.max(0, 1.5 * Math.PI * Math.max(0, params.jkrSurfaceEnergy) * reff)
      : 0;
  return {
    fnElastic: kn * Math.sqrt(Math.max(1e-9, reff)) * delta * Math.sqrt(delta) - adhesion,
    kn: Math.max(1, 1.5 * kn * root),
    kt: Math.max(1, kt * root),
    adhesion,
  };
}

function normalContactForce(contact: { fnElastic: number; adhesion: number }, fnDamp: number) {
  if (contact.adhesion > 0) {
    const fn = Math.max(-contact.adhesion, contact.fnElastic + fnDamp);
    return { fn, frictionNormal: Math.max(0, fn + contact.adhesion) };
  }
  const fn = Math.max(0, contact.fnElastic + fnDamp);
  return { fn, frictionNormal: fn };
}

function effectiveRadius(radiusA: number, radiusB: number) {
  const ra = Math.max(1e-6, radiusA);
  if (!Number.isFinite(radiusB)) return ra;
  const rb = Math.max(1e-6, radiusB);
  return (ra * rb) / Math.max(1e-6, ra + rb);
}

function particleRadius(i: number, a: Float32Array, b: Float32Array) {
  return Math.sqrt(Math.max(1e-6, a[i] * b[i]));
}

function solvePairContact(
  i: number,
  j: number,
  x: Float32Array,
  y: Float32Array,
  a: Float32Array,
  b: Float32Array,
  shape: Uint8Array,
  superellipsePower: Float32Array,
  th: Float32Array,
): PairContact | null {
  if (shape[i] === PARTICLE_SHAPE_SPHERE && shape[j] === PARTICLE_SHAPE_SPHERE) {
    return solvePairContactSphere(i, j, x, y, a, b);
  }
  return solvePairContactEllipse(i, j, x, y, a, b, shape, superellipsePower, th);
}

function solvePairContactSphere(
  i: number,
  j: number,
  x: Float32Array,
  y: Float32Array,
  a: Float32Array,
  b: Float32Array,
): PairContact | null {
  let nx = x[j] - x[i];
  let ny = y[j] - y[i];
  let dist = Math.hypot(nx, ny);
  if (dist <= 1e-12) {
    nx = 1;
    ny = 0;
    dist = 1;
  } else {
    nx /= dist;
    ny /= dist;
  }

  const ri = particleRadius(i, a, b);
  const rj = particleRadius(j, a, b);
  const overlap = ri + rj - dist;
  if (overlap <= 0) return null;

  return {
    nx,
    ny,
    tx: -ny,
    ty: nx,
    overlap,
    pix: x[i] + nx * ri,
    piy: y[i] + ny * ri,
    pjx: x[j] - nx * rj,
    pjy: y[j] - ny * rj,
  };
}

function solvePairContactEllipse(
  i: number,
  j: number,
  x: Float32Array,
  y: Float32Array,
  a: Float32Array,
  b: Float32Array,
  shape: Uint8Array,
  superellipsePower: Float32Array,
  th: Float32Array,
): PairContact | null {
  let nx = x[j] - x[i];
  let ny = y[j] - y[i];
  const nr = Math.hypot(nx, ny);
  if (nr <= 1e-12) return null;
  nx /= nr;
  ny /= nr;

  let pi: SupportPoint | null = null;
  let pj: SupportPoint | null = null;
  for (let iter = 0; iter < 5; iter++) {
    pi = supportPointWorld(i, nx, ny, x, y, a, b, shape, superellipsePower, th);
    pj = supportPointWorld(j, -nx, -ny, x, y, a, b, shape, superellipsePower, th);
    const ni = surfaceNormalWorld(i, pi.lx, pi.ly, a, b, shape, superellipsePower, th);
    const nj = surfaceNormalWorld(j, pj.lx, pj.ly, a, b, shape, superellipsePower, th);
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

  pi = supportPointWorld(i, nx, ny, x, y, a, b, shape, superellipsePower, th);
  pj = supportPointWorld(j, -nx, -ny, x, y, a, b, shape, superellipsePower, th);
  const gap = (pj.x - pi.x) * nx + (pj.y - pi.y) * ny;
  const overlap = -gap;
  if (overlap <= 0) return null;

  return { nx, ny, tx: -ny, ty: nx, overlap, pix: pi.x, piy: pi.y, pjx: pj.x, pjy: pj.y };
}

function solveBoundaryContact(
  i: number,
  ax: number,
  ay: number,
  bx: number,
  by: number,
  nx: number,
  ny: number,
  x: Float32Array,
  y: Float32Array,
  a: Float32Array,
  b: Float32Array,
  shape: Uint8Array,
  superellipsePower: Float32Array,
  th: Float32Array,
): WallContact | null {
  if (shape[i] === PARTICLE_SHAPE_SPHERE) {
    const radius = particleRadius(i, a, b);
    const signedDistance = (x[i] - ax) * nx + (y[i] - ay) * ny;
    const overlap = radius - signedDistance;
    if (overlap <= 0) return null;
    return { nx, ny, tx: -ny, ty: nx, overlap, px: x[i] - nx * radius, py: y[i] - ny * radius, feature: 0 };
  }

  const p = supportPointWorld(i, -nx, -ny, x, y, a, b, shape, superellipsePower, th);
  const signedDistance = (p.x - ax) * nx + (p.y - ay) * ny;
  const overlap = -signedDistance;
  if (overlap <= 0) return null;
  return { nx, ny, tx: -ny, ty: nx, overlap, px: p.x, py: p.y, feature: 0 };
}

function solveSegmentContact(
  i: number,
  widx: number,
  ax: number,
  ay: number,
  bx: number,
  by: number,
  x: Float32Array,
  y: Float32Array,
  a: Float32Array,
  b: Float32Array,
  shape: Uint8Array,
  superellipsePower: Float32Array,
  th: Float32Array,
  wallEndpointMask: Uint8Array,
  wallEndpointScaleStart: Float32Array,
  wallEndpointScaleEnd: Float32Array,
  wallRadius: number,
): WallContact | null {
  if (shape[i] === PARTICLE_SHAPE_SPHERE) {
    return solveSegmentContactSphere(i, widx, ax, ay, bx, by, x, y, a, b, wallEndpointMask, wallEndpointScaleStart, wallEndpointScaleEnd, wallRadius);
  }
  return solveSegmentContactEllipse(i, widx, ax, ay, bx, by, x, y, a, b, shape, superellipsePower, th, wallEndpointMask, wallEndpointScaleStart, wallEndpointScaleEnd, wallRadius);
}

function solveSegmentContactSphere(
  i: number,
  widx: number,
  ax: number,
  ay: number,
  bx: number,
  by: number,
  x: Float32Array,
  y: Float32Array,
  a: Float32Array,
  b: Float32Array,
  wallEndpointMask: Uint8Array,
  wallEndpointScaleStart: Float32Array,
  wallEndpointScaleEnd: Float32Array,
  wallRadius: number,
): WallContact | null {
  const segx = bx - ax;
  const segy = by - ay;
  const segl = Math.hypot(segx, segy);
  const radius = Math.max(0, wallRadius);
  const startShared = (wallEndpointMask[widx] & ENDPOINT_SHARED_START) !== 0;
  const endShared = (wallEndpointMask[widx] & ENDPOINT_SHARED_END) !== 0;
  const startRadius = startShared
    ? effectiveWallRadius(widx, 1, 0, segl, wallEndpointMask, wallEndpointScaleStart, wallEndpointScaleEnd, radius)
    : radius;
  const endRadius = endShared
    ? effectiveWallRadius(widx, 2, 1, segl, wallEndpointMask, wallEndpointScaleStart, wallEndpointScaleEnd, radius)
    : radius;
  let best: WallContact | null = null;
  best = pickBetterWallContact(
    best,
    solvePointContactSphere(i, ax, ay, startRadius, startShared ? 0 : 1, x, y, a, b),
  );
  best = pickBetterWallContact(
    best,
    solvePointContactSphere(i, bx, by, endRadius, endShared ? 0 : 2, x, y, a, b),
  );

  if (segl <= 1e-12) return best;

  const trimStart = wallEndpointTrim(startRadius, segl, startShared);
  const trimEnd = wallEndpointTrim(endRadius, segl, endShared);
  if (trimStart + trimEnd >= segl - 1e-9) return best;
  const invSeg = 1 / segl;
  const dirx = segx * invSeg;
  const diry = segy * invSeg;
  const cax = ax + dirx * trimStart;
  const cay = ay + diry * trimStart;
  const cbx = bx - dirx * trimEnd;
  const cby = by - diry * trimEnd;
  best = pickBetterWallContact(
    best,
    solveCoreSegmentContactSphere(i, cax, cay, cbx, cby, radius, x, y, a, b),
  );
  return best;
}

function solveSegmentContactEllipse(
  i: number,
  widx: number,
  ax: number,
  ay: number,
  bx: number,
  by: number,
  x: Float32Array,
  y: Float32Array,
  a: Float32Array,
  b: Float32Array,
  shape: Uint8Array,
  superellipsePower: Float32Array,
  th: Float32Array,
  wallEndpointMask: Uint8Array,
  wallEndpointScaleStart: Float32Array,
  wallEndpointScaleEnd: Float32Array,
  wallRadius: number,
): WallContact | null {
  const segx = bx - ax;
  const segy = by - ay;
  const segl = Math.hypot(segx, segy);
  const radius = Math.max(0, wallRadius);
  if (
    segl > 1e-12 &&
    centerSegmentDistance(i, ax, ay, bx, by, x, y) > Math.max(a[i], b[i]) + radius + OPEN_WALL_END_FADE_PX
  ) {
    return null;
  }
  const startShared = (wallEndpointMask[widx] & ENDPOINT_SHARED_START) !== 0;
  const endShared = (wallEndpointMask[widx] & ENDPOINT_SHARED_END) !== 0;
  const startRadius = startShared
    ? effectiveWallRadius(widx, 1, 0, segl, wallEndpointMask, wallEndpointScaleStart, wallEndpointScaleEnd, radius)
    : radius;
  const endRadius = endShared
    ? effectiveWallRadius(widx, 2, 1, segl, wallEndpointMask, wallEndpointScaleStart, wallEndpointScaleEnd, radius)
    : radius;
  let best: WallContact | null = null;
  best = pickBetterWallContact(
    best,
    solvePointContactEllipse(i, ax, ay, startRadius, startShared ? 0 : 1, x, y, a, b, shape, superellipsePower, th),
  );
  best = pickBetterWallContact(
    best,
    solvePointContactEllipse(i, bx, by, endRadius, endShared ? 0 : 2, x, y, a, b, shape, superellipsePower, th),
  );

  if (segl <= 1e-12) return best;

  const trimStart = wallEndpointTrim(startRadius, segl, startShared);
  const trimEnd = wallEndpointTrim(endRadius, segl, endShared);
  if (trimStart + trimEnd >= segl - 1e-9) return best;
  const invSeg = 1 / segl;
  const dirx = segx * invSeg;
  const diry = segy * invSeg;
  const cax = ax + dirx * trimStart;
  const cay = ay + diry * trimStart;
  const cbx = bx - dirx * trimEnd;
  const cby = by - diry * trimEnd;
  best = pickBetterWallContact(
    best,
    solveCoreSegmentContactEllipse(i, cax, cay, cbx, cby, radius, x, y, a, b, shape, superellipsePower, th),
  );
  return best;
}

function solveCoreSegmentContactSphere(
  i: number,
  ax: number,
  ay: number,
  bx: number,
  by: number,
  wallRadius: number,
  x: Float32Array,
  y: Float32Array,
  a: Float32Array,
  b: Float32Array,
): WallContact | null {
  const segx = bx - ax;
  const segy = by - ay;
  const segl = Math.hypot(segx, segy);
  if (segl <= 1e-12) return null;

  const c = closestPointOnSegment(x[i], y[i], ax, ay, bx, by);
  const endpointFeature = c.t < 0.02 ? 1 : c.t > 0.98 ? 2 : 0;
  let nx = x[i] - c.x;
  let ny = y[i] - c.y;
  let nl = Math.hypot(nx, ny);
  if (nl <= 1e-12) {
    nx = -segy / segl;
    ny = segx / segl;
    nl = 0;
  } else {
    nx /= nl;
    ny /= nl;
  }

  const radius = particleRadius(i, a, b);
  const overlap = radius + wallRadius - nl;
  if (overlap <= 0) return null;
  return { nx, ny, tx: -ny, ty: nx, overlap, px: x[i] - nx * radius, py: y[i] - ny * radius, feature: endpointFeature };
}

function solveCoreSegmentContactEllipse(
  i: number,
  ax: number,
  ay: number,
  bx: number,
  by: number,
  wallRadius: number,
  x: Float32Array,
  y: Float32Array,
  a: Float32Array,
  b: Float32Array,
  shape: Uint8Array,
  superellipsePower: Float32Array,
  th: Float32Array,
): WallContact | null {
  const segx = bx - ax;
  const segy = by - ay;
  const segl = Math.hypot(segx, segy);
  if (segl <= 1e-12) return null;

  let c = closestPointOnSegment(x[i], y[i], ax, ay, bx, by);
  let endpointFeature = c.t < 0.02 ? 1 : c.t > 0.98 ? 2 : 0;
  let nx = x[i] - c.x;
  let ny = y[i] - c.y;
  let nl = Math.hypot(nx, ny);
  if (nl <= 1e-12) {
    nx = -segy / segl;
    ny = segx / segl;
  } else {
    nx /= nl;
    ny /= nl;
  }

  let p: SupportPoint | null = null;
  for (let iter = 0; iter < 4; iter++) {
    p = supportPointWorld(i, -nx, -ny, x, y, a, b, shape, superellipsePower, th);
    c = closestPointOnSegment(p.x, p.y, ax, ay, bx, by);
    endpointFeature = c.t < 0.02 ? 1 : c.t > 0.98 ? 2 : 0;
    const gx = p.x - c.x;
    const gy = p.y - c.y;
    const gl = Math.hypot(gx, gy);
    if (gl > 1e-9) {
      nx = gx / gl;
      ny = gy / gl;
    }
  }

  p = supportPointWorld(i, -nx, -ny, x, y, a, b, shape, superellipsePower, th);
  c = closestPointOnSegment(p.x, p.y, ax, ay, bx, by);
  endpointFeature = c.t < 0.02 ? 1 : c.t > 0.98 ? 2 : 0;
  const gap = (p.x - c.x) * nx + (p.y - c.y) * ny;
  const overlap = wallRadius - gap;
  if (overlap <= 0) return null;
  return { nx, ny, tx: -ny, ty: nx, overlap, px: p.x, py: p.y, feature: endpointFeature };
}

function solvePointContactSphere(
  i: number,
  cx: number,
  cy: number,
  wallRadius: number,
  feature: number,
  x: Float32Array,
  y: Float32Array,
  a: Float32Array,
  b: Float32Array,
): WallContact | null {
  if (wallRadius <= 0) return null;

  let nx = x[i] - cx;
  let ny = y[i] - cy;
  let nl = Math.hypot(nx, ny);
  if (nl <= 1e-12) {
    nx = 1;
    ny = 0;
    nl = 1;
  }
  nx /= nl;
  ny /= nl;

  const radius = particleRadius(i, a, b);
  const overlap = radius + wallRadius - nl;
  if (overlap <= 0) return null;
  return { nx, ny, tx: -ny, ty: nx, overlap, px: x[i] - nx * radius, py: y[i] - ny * radius, feature };
}

function solvePointContactEllipse(
  i: number,
  cx: number,
  cy: number,
  wallRadius: number,
  feature: number,
  x: Float32Array,
  y: Float32Array,
  a: Float32Array,
  b: Float32Array,
  shape: Uint8Array,
  superellipsePower: Float32Array,
  th: Float32Array,
): WallContact | null {
  if (wallRadius <= 0) return null;

  let nx = x[i] - cx;
  let ny = y[i] - cy;
  let nl = Math.hypot(nx, ny);
  if (nl <= 1e-12) {
    nx = 1;
    ny = 0;
    nl = 1;
  }
  nx /= nl;
  ny /= nl;

  let p: SupportPoint | null = null;
  for (let iter = 0; iter < 4; iter++) {
    p = supportPointWorld(i, -nx, -ny, x, y, a, b, shape, superellipsePower, th);
    const gx = p.x - cx;
    const gy = p.y - cy;
    const gl = Math.hypot(gx, gy);
    if (gl > 1e-9) {
      nx = gx / gl;
      ny = gy / gl;
    }
  }

  p = supportPointWorld(i, -nx, -ny, x, y, a, b, shape, superellipsePower, th);
  const gap = Math.hypot(p.x - cx, p.y - cy);
  const overlap = wallRadius - gap;
  if (overlap <= 0) return null;
  return { nx, ny, tx: -ny, ty: nx, overlap, px: p.x, py: p.y, feature };
}

function wallEndpointTrim(endpointRadius: number, segLength: number, sharedEndpoint: boolean) {
  const openTrim = sharedEndpoint ? 0 : OPEN_WALL_END_FADE_PX;
  return Math.min(Math.max(openTrim, Math.max(0, endpointRadius)), Math.max(0, segLength * 0.5 - 1e-6));
}

function pickBetterWallContact(current: WallContact | null, candidate: WallContact | null) {
  if (!candidate) return current;
  if (!current) return candidate;
  return isBetterWallContact(candidate, current) ? candidate : current;
}

function mergeWallContacts(contacts: WallContact[]) {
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
    if (isBetterWallContact(c, best)) best = c;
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

function closestPointOnSegment(px: number, py: number, ax: number, ay: number, bx: number, by: number) {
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

function centerSegmentDistance(i: number, ax: number, ay: number, bx: number, by: number, x: Float32Array, y: Float32Array) {
  const c = closestPointOnSegment(x[i], y[i], ax, ay, bx, by);
  return Math.hypot(x[i] - c.x, y[i] - c.y);
}

function effectiveWallRadius(
  widx: number,
  feature: number,
  t: number,
  segLength: number,
  wallEndpointMask: Uint8Array,
  wallEndpointScaleStart: Float32Array,
  wallEndpointScaleEnd: Float32Array,
  wallRadius: number,
) {
  const radius = Math.max(0, wallRadius);
  if (radius <= 0 || feature === 0) return radius;
  const mask = wallEndpointMask[widx];
  const shared = feature === 1 ? (mask & ENDPOINT_SHARED_START) !== 0 : (mask & ENDPOINT_SHARED_END) !== 0;
  if (shared) {
    const scale = feature === 1 ? wallEndpointScaleStart[widx] : wallEndpointScaleEnd[widx];
    return radius * Math.max(0, Math.min(1, scale));
  }
  const distanceToEnd = feature === 1 ? t * segLength : (1 - t) * segLength;
  const fadeLength = Math.max(OPEN_WALL_END_FADE_PX, radius * 1.5);
  const scale = Math.max(0, Math.min(1, distanceToEnd / Math.max(1e-6, fadeLength)));
  return radius * scale;
}

function isBetterWallContact(candidate: WallContact, current: WallContact) {
  if (candidate.overlap > current.overlap + 1e-6) return true;
  if (current.overlap > candidate.overlap + 1e-6) return false;
  return wallFeaturePriority(candidate.feature) > wallFeaturePriority(current.feature);
}

function wallFeaturePriority(feature: number) {
  return feature === 0 ? 1 : 0;
}

function shapePower(i: number, shape: Uint8Array, superellipsePower: Float32Array) {
  if (shape[i] !== PARTICLE_SHAPE_SUPERELLIPSE) return 2;
  const value = superellipsePower[i];
  return Math.min(8, Math.max(1.1, Number.isFinite(value) ? value : 4));
}

function supportPointWorld(
  i: number,
  dirx: number,
  diry: number,
  x: Float32Array,
  y: Float32Array,
  a: Float32Array,
  b: Float32Array,
  shape: Uint8Array,
  superellipsePower: Float32Array,
  th: Float32Array,
): SupportPoint {
  const theta = th[i];
  const c = Math.cos(theta);
  const s = Math.sin(theta);
  const dlx = c * dirx + s * diry;
  const dly = -s * dirx + c * diry;
  const p = shapePower(i, shape, superellipsePower);
  const ux = a[i] * dlx;
  const uy = b[i] * dly;
  const q = p / (p - 1);
  const l = Math.pow(Math.pow(Math.abs(ux), q) + Math.pow(Math.abs(uy), q), 1 / q);
  let lx = a[i];
  let ly = 0;
  if (Number.isFinite(l) && l > 1e-12) {
    lx = a[i] * Math.sign(ux) * Math.pow(Math.abs(ux) / l, 1 / (p - 1));
    ly = b[i] * Math.sign(uy) * Math.pow(Math.abs(uy) / l, 1 / (p - 1));
  }
  if (!Number.isFinite(lx) || !Number.isFinite(ly)) {
    lx = a[i];
    ly = 0;
  }
  return { x: x[i] + c * lx - s * ly, y: y[i] + s * lx + c * ly, lx, ly };
}

function surfaceNormalWorld(
  i: number,
  lx: number,
  ly: number,
  a: Float32Array,
  b: Float32Array,
  shape: Uint8Array,
  superellipsePower: Float32Array,
  th: Float32Array,
) {
  const theta = th[i];
  const c = Math.cos(theta);
  const s = Math.sin(theta);
  const p = shapePower(i, shape, superellipsePower);
  const sx = lx / Math.max(1e-12, a[i]);
  const sy = ly / Math.max(1e-12, b[i]);
  const nlx = (Math.sign(sx) * Math.pow(Math.abs(sx), p - 1)) / Math.max(1e-12, a[i]);
  const nly = (Math.sign(sy) * Math.pow(Math.abs(sy), p - 1)) / Math.max(1e-12, b[i]);
  const nx = c * nlx - s * nly;
  const ny = s * nlx + c * nly;
  const nl = Math.hypot(nx, ny);
  return { x: nx / Math.max(1e-12, nl), y: ny / Math.max(1e-12, nl) };
}

function cross2(ax: number, ay: number, bx: number, by: number) {
  return ax * by - ay * bx;
}

function resolveTangentialContact(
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

  let ft = -kt * tangentialDisp - ct * vt;
  if (Math.abs(ft) > limit) {
    ft = Math.sign(ft) * limit;
    tangentialDisp = kt > 0 ? (-ft - ct * vt) / kt : 0;
  }

  return {
    force: ft,
    state: { tx: tx * tangentialDisp, ty: ty * tangentialDisp, feature },
  };
}
