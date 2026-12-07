import { makeGrid, rebuild, forEachNeighborPair } from './grid';
import { PARTICLE_SHAPE_ELLIPSE, PARTICLE_SHAPE_KAN, PARTICLE_SHAPE_POLYGON, PARTICLE_SHAPE_SPHERE, PARTICLE_SHAPE_SUPERELLIPSE, type Params } from './sim';
import { ellipsesAreSeparated } from './ellipse-overlap';
import {
  contactStiffnessFor,
  dampingC,
  normalContactForce,
  resolveTangentialContact,
  tangentialDamping,
  type ContactState,
} from './contact-models';
import { kanBoundarySupportPointLocal, kanImplicitLocal, kanNormalLocal, kanPointLocal, kanProjectLocal, kanSupportPointLocal } from './kan-shapes';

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

interface WallCandidate {
  nx: number;
  ny: number;
  overlap: number;
  px: number;
  py: number;
  feature: number;
  strength: number;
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
  nCircleWalls: number;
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
  I: Float32Array;
  wx0: Float32Array;
  wy0: Float32Array;
  wx1: Float32Array;
  wy1: Float32Array;
  wallGroup: Int32Array;
  wallGhost: Uint8Array;
  wallEndpointMask: Uint8Array;
  wallEndpointScaleStart: Float32Array;
  wallEndpointScaleEnd: Float32Array;
  circleX: Float32Array;
  circleY: Float32Array;
  circleR: Float32Array;
  circleGroup: Int32Array;
  circleGhost: Uint8Array;
}

interface StepResult {
  type: 'result';
  requestId: number;
  fx: Float32Array;
  fy: Float32Array;
  torque: Float32Array;
  rollingTorqueLimit: Float32Array;
  contactCount: number;
}

const WALL_KEY_STRIDE = 1 << 20;
const ENDPOINT_SHARED_START = 1;
const ENDPOINT_SHARED_END = 2;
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
const POLYGON_CONTACT_SKIN_FRACTION = 0.008;
const POLYGON_CONTACT_SKIN_MIN = 0.12;
const POLYGON_CONTACT_SKIN_MAX = 0.3;
const POLYGON_DEGENERATE_PAIR_DISTANCE_FRACTION = 0.002;
const FRICTION_TO_ROLLING_RESISTANCE = 0.2;
const SUPPORT_AXIS_LOCK_ABSOLUTE_BAND = 0.035;
const SUPPORT_AXIS_LOCK_OVERLAP_FRACTION = 0.12;
const PAIR_CONTACT_RELEASE_ABSOLUTE_BAND = 0.04;
const PAIR_CONTACT_RELEASE_RADIUS_FRACTION = 0.004;
const MANIFOLD_ACTIVE_OVERLAP_FRACTION = 0.18;
const MANIFOLD_ACTIVE_ABSOLUTE_BAND = 0.03;
const MANIFOLD_MIN_NORMAL_COHERENCE = 0.25;
const SYMBOLIC_WALL_MANIFOLD_SAMPLES = 41;
const SYMBOLIC_WALL_MANIFOLD_SPAN = Math.PI;

let pairContacts = new Map<number, ContactState>();
let wallContacts = new Map<number, ContactState>();
let boundaryContacts = new Map<number, ContactState>();
let lastWallRevision = -1;
let lastStateRevision = -1;
let orientationCosCache: Float32Array | null = null;
let orientationSinCache: Float32Array | null = null;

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
  (self as unknown as Worker).postMessage(result, [result.fx.buffer, result.fy.buffer, result.torque.buffer, result.rollingTorqueLimit.buffer]);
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
    nCircleWalls,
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
    I,
    wx0,
    wy0,
    wx1,
    wy1,
    wallGroup,
    wallGhost,
    wallEndpointMask,
    wallEndpointScaleStart,
    wallEndpointScaleEnd,
    circleX,
    circleY,
    circleR,
    circleGroup,
    circleGhost,
  } = payload;

  const start = Math.floor((n * workerIndex) / workerCount);
  const end = Math.floor((n * (workerIndex + 1)) / workerCount);

  const fx = new Float32Array(n);
  const fy = new Float32Array(n);
  const torque = new Float32Array(n);
  const rollingTorqueLimit = new Float32Array(n);
  let contactCount = 0;
  syncOrientationCache(params.useOrientationCache, th, n);

  if (start >= end) {
    return { type: 'result', requestId, fx, fy, torque, rollingTorqueLimit, contactCount };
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
    const key = pairKey(i, j, maxN);
    const prev = pairContacts.get(key);
    const contact = solvePairContactByAlgorithm(i, j, prev, params, x, y, a, b, shape, superellipsePower, th);
    if (!contact && prev) {
      const retained = retainedPairContactHistory(i, j, prev, x, y, a, b, shape, superellipsePower, th);
      if (retained) nextPairContacts.set(key, retained);
      return;
    }
    if (!contact) return;

    contactCount++;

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

    const pairRestitution = params.e;
    const tangentialDampingScale = 1;
    const meff = (m[i] * m[j]) / Math.max(1e-6, m[i] + m[j]);
    const overlapForForce = pairOverlapForForce(i, j, contact.overlap, shape, a, b, superellipsePower);
    const contactStiffness = contactStiffnessFor(
      params,
      kn,
      kt,
      overlapForForce,
      particleRadius(i, a, b),
      particleRadius(j, a, b),
    );
    const fnElastic = contactStiffness.fnElastic;
    const fnDamp = normalDampingForce(
      meff,
      contactStiffness.kn,
      pairRestitution,
      vn,
      overlapForForce,
      stepDt,
      Math.min(particleRadius(i, a, b), particleRadius(j, a, b)),
    );
    const normalForce = normalContactForce(contactStiffness, fnDamp);
    const fn = normalForce.fn;
    const pairRollingLimit = contactRollingTorqueLimit(params, mu, normalForce.frictionNormal, Math.min(particleRadius(i, a, b), particleRadius(j, a, b)));
    rollingTorqueLimit[i] += pairRollingLimit;
    rollingTorqueLimit[j] += pairRollingLimit;
    const historyAlignedPair =
      shape[i] === PARTICLE_SHAPE_KAN ||
      shape[j] === PARTICLE_SHAPE_KAN ||
      isMixedPolygonSupportPair(i, j, shape, superellipsePower);
    const tangentialPrev = historyAlignedPair ? contactHistoryForNormal(prev, contact.nx, contact.ny, 0.92) : prev;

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
        effectiveMass: tangentialEffectiveMassPair(i, j, rix, riy, rjx, rjy, contact.tx, contact.ty, m, I),
        staticVelocityThreshold: staticFrictionVelocityThreshold(Math.min(particleRadius(i, a, b), particleRadius(j, a, b)), stepDt),
      },
    );
    tangential.state.nx = contact.nx;
    tangential.state.ny = contact.ny;
    nextPairContacts.set(key, tangential.state);

    const fxContact = fn * contact.nx + tangential.force * contact.tx;
    const fyContact = fn * contact.ny + tangential.force * contact.ty;
    fx[i] -= fxContact;
    fy[i] -= fyContact;
    fx[j] += fxContact;
    fy[j] += fyContact;
    torque[i] += cross2(rix, riy, -fxContact, -fyContact);
    torque[j] += cross2(rjx, rjy, fxContact, fyContact);
  }, broadPhaseNeighborRange(n, a, b, shape, params.cell));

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
        params.contactAlgorithm === 'symbolic-gradient',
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
    for (let cidx = 0; cidx < nCircleWalls; cidx++) {
      if (circleGhost[cidx] !== 0) continue;
      const contact = solveCircleWallContact(
        i,
        cidx,
        x,
        y,
        a,
        b,
        shape,
        superellipsePower,
        th,
        circleX,
        circleY,
        circleR,
        params.wallRadius,
        params.contactAlgorithm === 'symbolic-gradient',
      );
      if (!contact) continue;
      const groupKey = circleGroup[cidx] >= 0 ? circleGroup[cidx] : -(nWalls + cidx + 1);
      const wallIndex = -cidx - 1;
      const group = groupedWallContacts.get(groupKey);
      if (!group) {
        groupedWallContacts.set(groupKey, { wallIndex, contacts: [contact] });
        continue;
      }
      group.contacts.push(contact);
      if (isBetterWallContact(contact, group.contacts[0])) group.wallIndex = wallIndex;
    }

    for (const { wallIndex, contacts } of groupedWallContacts.values()) {
      const mergedContact = mergeWallContacts(contacts);
      if (!mergedContact) continue;
      contactCount++;

      const key = wallKey(i, wallIndex, wallGroup);
      const prev = wallContacts.get(key);
      const contact = orientWallContact(mergedContact, prev);

      const rix = contact.px - x[i];
      const riy = contact.py - y[i];
      const vcx = vx[i] - w[i] * riy;
      const vcy = vy[i] + w[i] * rix;
      const vn = vcx * contact.nx + vcy * contact.ny;
      const vt = vcx * contact.tx + vcy * contact.ty;

      const strength = contactStrength(contact);
      const openEndpoint = contact.feature !== 0;
      const rawOverlapForForce = openEndpoint
        ? Math.min(contact.overlap, Math.max(Math.max(1, params.wallRadius) * 1.5, particleRadius(i, a, b) * 0.12))
        : contact.overlap;
      const overlapForForce = wallOverlapForForce(i, rawOverlapForForce, shape, a, b, superellipsePower);
      const wallKn = openEndpoint ? knw * strength : knw;
      const wallKt = openEndpoint ? ktw * Math.max(0.25, strength) : ktw;
      const wallMu = openEndpoint ? muw * Math.max(0.35, strength) : muw;
      const wallRestitution = params.ew;
      const wallTangentialDampingScale = 1;
      const contactStiffness = contactStiffnessFor(
        params,
        wallKn,
        wallKt,
        overlapForForce,
        particleRadius(i, a, b),
        Number.POSITIVE_INFINITY,
      );
      const wallCt = tangentialDamping(m[i], contactStiffness.kt, wallRestitution) * wallTangentialDampingScale;
      const fnElastic = contactStiffness.fnElastic;
      const fnDamp = normalDampingForce(
        m[i],
        contactStiffness.kn,
        wallRestitution,
        vn,
        openEndpoint ? overlapForForce * Math.min(0.25, strength) : overlapForForce,
        stepDt,
        particleRadius(i, a, b),
      );
      const normalForce = normalContactForce(contactStiffness, fnDamp);
      const fn = normalForce.fn;
      rollingTorqueLimit[i] += contactRollingTorqueLimit(params, wallMu, normalForce.frictionNormal, particleRadius(i, a, b));
      const tangentialPrev = shape[i] === PARTICLE_SHAPE_KAN ? contactHistoryForNormal(prev, contact.nx, contact.ny, 0.92) : prev;

      const tangential = resolveTangentialContact(
        tangentialPrev,
        contact.feature,
        contact.tx,
        contact.ty,
        vt,
        stepDt,
        contactStiffness.kt,
        wallCt,
        wallMu * normalForce.frictionNormal,
        {
          effectiveMass: tangentialEffectiveMassWall(i, rix, riy, contact.tx, contact.ty, m, I),
          staticVelocityThreshold: staticFrictionVelocityThreshold(particleRadius(i, a, b), stepDt),
        },
      );
      tangential.state.nx = contact.nx;
      tangential.state.ny = contact.ny;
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
        params.contactAlgorithm === 'symbolic-gradient',
      );
      if (!contact) continue;

      contactCount++;

      const key = boundaryKey(i, bidx);
      const prev = boundaryContacts.get(key);
      const orientedContact = orientWallContact(contact, prev);

      const rix = orientedContact.px - x[i];
      const riy = orientedContact.py - y[i];
      const vcx = vx[i] - w[i] * riy;
      const vcy = vy[i] + w[i] * rix;
      const vn = vcx * orientedContact.nx + vcy * orientedContact.ny;
      const vt = vcx * orientedContact.tx + vcy * orientedContact.ty;

      const boundaryRestitution = params.ew;
      const boundaryTangentialDampingScale = 1;
      const boundaryOverlapForForce = wallOverlapForForce(i, orientedContact.overlap, shape, a, b, superellipsePower);
      const contactStiffness = contactStiffnessFor(
        params,
        knw,
        ktw,
        boundaryOverlapForForce,
        particleRadius(i, a, b),
        Number.POSITIVE_INFINITY,
      );
      const fnElastic = contactStiffness.fnElastic;
      const fnDamp = normalDampingForce(
        m[i],
        contactStiffness.kn,
        boundaryRestitution,
        vn,
        boundaryOverlapForForce,
        stepDt,
        particleRadius(i, a, b),
      );
      const normalForce = normalContactForce(contactStiffness, fnDamp);
      const fn = normalForce.fn;
      rollingTorqueLimit[i] += contactRollingTorqueLimit(params, muw, normalForce.frictionNormal, particleRadius(i, a, b));
      const tangentialPrev =
        shape[i] === PARTICLE_SHAPE_KAN ? contactHistoryForNormal(prev, orientedContact.nx, orientedContact.ny, 0.92) : prev;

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
          effectiveMass: tangentialEffectiveMassWall(i, rix, riy, orientedContact.tx, orientedContact.ty, m, I),
          staticVelocityThreshold: staticFrictionVelocityThreshold(particleRadius(i, a, b), stepDt),
        },
      );
      tangential.state.nx = orientedContact.nx;
      tangential.state.ny = orientedContact.ny;
      nextBoundaryContacts.set(key, tangential.state);

      const fxContact = fn * orientedContact.nx + tangential.force * orientedContact.tx;
      const fyContact = fn * orientedContact.ny + tangential.force * orientedContact.ty;
      fx[i] += fxContact;
      fy[i] += fyContact;
      torque[i] += cross2(rix, riy, fxContact, fyContact);
    }
  }

  pairContacts = nextPairContacts;
  wallContacts = nextWallContacts;
  boundaryContacts = nextBoundaryContacts;

  return { type: 'result', requestId, fx, fy, torque, rollingTorqueLimit, contactCount };
}

function pairKey(i: number, j: number, maxN: number) {
  return i < j ? i * maxN + j : j * maxN + i;
}

function wallKey(i: number, wallIndex: number, wallGroup: Int32Array) {
  return i * WALL_KEY_STRIDE + wallContactId(wallIndex, wallGroup);
}

function wallContactId(wallIndex: number, wallGroup: Int32Array) {
  if (wallIndex < 0) return 900000 + (-wallIndex - 1);
  const group = wallGroup[wallIndex];
  return group >= 0 ? group * 2 + 1 : wallIndex * 2 + 2;
}

function boundaryKey(i: number, boundaryIndex: number) {
  return i * 8 + boundaryIndex;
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

function particleBroadRadius(i: number, a: Float32Array, b: Float32Array, shape: Uint8Array) {
  const base = shape[i] === PARTICLE_SHAPE_SPHERE ? particleRadius(i, a, b) : Math.max(a[i], b[i]);
  return shape[i] === PARTICLE_SHAPE_KAN ? base * 1.35 : base * 1.05;
}

function broadPhaseNeighborRange(n: number, a: Float32Array, b: Float32Array, shape: Uint8Array, cell: number) {
  let maxRadius = 1;
  for (let i = 0; i < n; i++) maxRadius = Math.max(maxRadius, particleBroadRadius(i, a, b, shape));
  return Math.ceil((2 * maxRadius) / Math.max(1, cell));
}

function normalDampingForce(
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

function contactRollingTorqueLimit(params: Params, slidingFriction: number, normalForce: number, radius: number) {
  if (normalForce <= 0 || radius <= 0) return 0;
  const coeff = Math.max(0, params.rollingDrag, Math.max(0, slidingFriction) * FRICTION_TO_ROLLING_RESISTANCE);
  return coeff * normalForce * radius;
}

function tangentialEffectiveMassPair(
  i: number,
  j: number,
  rix: number,
  riy: number,
  rjx: number,
  rjy: number,
  tx: number,
  ty: number,
  m: Float32Array,
  inertia: Float32Array,
) {
  const ci = cross2(rix, riy, tx, ty);
  const cj = cross2(rjx, rjy, tx, ty);
  const invMass =
    1 / Math.max(1e-9, m[i]) +
    1 / Math.max(1e-9, m[j]) +
    (ci * ci) / Math.max(1e-9, inertia[i]) +
    (cj * cj) / Math.max(1e-9, inertia[j]);
  return invMass > 1e-12 ? 1 / invMass : 0;
}

function tangentialEffectiveMassWall(
  i: number,
  rix: number,
  riy: number,
  tx: number,
  ty: number,
  m: Float32Array,
  inertia: Float32Array,
) {
  const ci = cross2(rix, riy, tx, ty);
  const invMass = 1 / Math.max(1e-9, m[i]) + (ci * ci) / Math.max(1e-9, inertia[i]);
  return invMass > 1e-12 ? 1 / invMass : 0;
}

function staticFrictionVelocityThreshold(radius: number, stepDt: number) {
  if (stepDt <= 0) return 0;
  return Math.max(0.25, Math.min(18, (Math.max(1, radius) * 0.0012) / stepDt));
}

function solvePairContactByAlgorithm(
  i: number,
  j: number,
  prev: ContactState | undefined,
  params: Params,
  x: Float32Array,
  y: Float32Array,
  a: Float32Array,
  b: Float32Array,
  shape: Uint8Array,
  superellipsePower: Float32Array,
  th: Float32Array,
) {
  const symbolicPair = shape[i] === PARTICLE_SHAPE_KAN || shape[j] === PARTICLE_SHAPE_KAN;
  const supportPair = symbolicPair || isMixedPolygonSupportPair(i, j, shape, superellipsePower);
  if (params.contactAlgorithm === 'symbolic-gradient') {
    if (
      (shape[i] === PARTICLE_SHAPE_SPHERE || isCircularPolygon(i, shape, superellipsePower)) &&
      (shape[j] === PARTICLE_SHAPE_SPHERE || isCircularPolygon(j, shape, superellipsePower))
    ) {
      return solvePairContactSphere(i, j, x, y, a, b);
    }
    if (shape[i] === PARTICLE_SHAPE_POLYGON && shape[j] === PARTICLE_SHAPE_POLYGON) {
      return solvePairContact(i, j, x, y, a, b, shape, superellipsePower, th);
    }
    const symbolicGradientContact = solvePairContactSymbolicGradient(i, j, prev, x, y, a, b, shape, superellipsePower, th);
    if (symbolicGradientContact) return symbolicGradientContact;
    if (symbolicPair) return null;
    return supportPair
      ? solvePairContactSupportManifold(i, j, prev, x, y, a, b, shape, superellipsePower, th)
      : solvePairContact(i, j, x, y, a, b, shape, superellipsePower, th);
  }
  if (params.contactAlgorithm === 'support-manifold' && supportPair) {
    return solvePairContactSupportManifold(i, j, prev, x, y, a, b, shape, superellipsePower, th);
  }
  return supportPair
    ? solvePairContactSupportManifold(i, j, prev, x, y, a, b, shape, superellipsePower, th)
    : solvePairContact(i, j, x, y, a, b, shape, superellipsePower, th);
}

function solvePairContactSymbolicGradient(
  i: number,
  j: number,
  prev: ContactState | undefined,
  x: Float32Array,
  y: Float32Array,
  a: Float32Array,
  b: Float32Array,
  shape: Uint8Array,
  superellipsePower: Float32Array,
  th: Float32Array,
) {
  const candidates: PairCandidate[] = [];
  let dx = x[j] - x[i];
  let dy = y[j] - y[i];
  const dl = Math.hypot(dx, dy);
  if (dl > particleBroadRadius(i, a, b, shape) + particleBroadRadius(j, a, b, shape)) return null;

  if (dl > 1e-12) {
    dx /= dl;
    dy /= dl;
    addSymbolicGradientDirectionalCandidates(candidates, i, j, i, j, dx, dy, x, y, a, b, shape, superellipsePower, th);
    addSymbolicGradientDirectionalCandidates(candidates, i, j, j, i, -dx, -dy, x, y, a, b, shape, superellipsePower, th);
  }

  if (prev?.nx !== undefined && prev?.ny !== undefined) {
    const prevDot = dl > 1e-12 ? Math.abs(prev.nx * dx + prev.ny * dy) : 0;
    if (prevDot < 0.94) {
      addSymbolicGradientDirectionalCandidates(candidates, i, j, i, j, prev.nx, prev.ny, x, y, a, b, shape, superellipsePower, th);
      addSymbolicGradientDirectionalCandidates(candidates, i, j, j, i, -prev.nx, -prev.ny, x, y, a, b, shape, superellipsePower, th);
    }
  }

  return mergePairCandidates(candidates);
}

function addSymbolicGradientDirectionalCandidates(
  candidates: PairCandidate[],
  i: number,
  j: number,
  intruder: number,
  target: number,
  dirx: number,
  diry: number,
  x: Float32Array,
  y: Float32Array,
  a: Float32Array,
  b: Float32Array,
  shape: Uint8Array,
  superellipsePower: Float32Array,
  th: Float32Array,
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
    const p = gradientBoundaryPointWorld(intruder, rx, ry, x, y, a, b, shape, superellipsePower, th);
    addSymbolicGradientProjectionCandidate(candidates, i, j, intruder, target, p.x, p.y, x, y, a, b, shape, superellipsePower, th);
  }
}

function addSymbolicGradientProjectionCandidate(
  candidates: PairCandidate[],
  i: number,
  j: number,
  intruder: number,
  target: number,
  pointX: number,
  pointY: number,
  x: Float32Array,
  y: Float32Array,
  a: Float32Array,
  b: Float32Array,
  shape: Uint8Array,
  superellipsePower: Float32Array,
  th: Float32Array,
) {
  if (intruder === target) return;
  const projection = projectPointOntoParticle(target, pointX, pointY, x, y, a, b, shape, superellipsePower, th);
  if (projection.value <= 0) return;

  let nx = target === j ? -projection.nx : projection.nx;
  let ny = target === j ? -projection.ny : projection.ny;
  const nl = Math.hypot(nx, ny);
  if (nl <= 1e-12) return;
  nx /= nl;
  ny /= nl;
  const centerDot = (x[j] - x[i]) * nx + (y[j] - y[i]) * ny;
  if (centerDot < -0.25 * Math.max(1, particleRadius(i, a, b), particleRadius(j, a, b))) return;

  const pix = target === i ? projection.x : pointX;
  const piy = target === i ? projection.y : pointY;
  const pjx = target === j ? projection.x : pointX;
  const pjy = target === j ? projection.y : pointY;
  const overlap = -((pjx - pix) * nx + (pjy - piy) * ny);
  if (!Number.isFinite(overlap) || overlap <= 1e-5) return;
  candidates.push({ nx, ny, overlap, pix, piy, pjx, pjy });
}

function gradientBoundaryPointWorld(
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
  if (shape[i] === PARTICLE_SHAPE_POLYGON) return supportPointWorld(i, dirx, diry, x, y, a, b, shape, superellipsePower, th);
  const c = orientationCos(i, th);
  const s = orientationSin(i, th);
  const dlx = c * dirx + s * diry;
  const dly = -s * dirx + c * diry;
  const p = gradientBoundaryPointLocal(i, dlx, dly, a, b, shape, superellipsePower);
  return { x: x[i] + c * p.lx - s * p.ly, y: y[i] + s * p.lx + c * p.ly, lx: p.lx, ly: p.ly };
}

function gradientBoundaryPointLocal(
  i: number,
  dirx: number,
  diry: number,
  a: Float32Array,
  b: Float32Array,
  shape: Uint8Array,
  superellipsePower: Float32Array,
) {
  if (shape[i] === PARTICLE_SHAPE_KAN) {
    const angle = Math.atan2(a[i] * diry, b[i] * dirx);
    return kanPointLocal(superellipsePower[i], angle, a[i], b[i]);
  }
  const radius = shape[i] === PARTICLE_SHAPE_SPHERE ? particleRadius(i, a, b) : 1;
  const p = shape[i] === PARTICLE_SHAPE_SPHERE ? 2 : shapePower(i, shape, superellipsePower);
  const ax = shape[i] === PARTICLE_SHAPE_SPHERE ? radius : a[i];
  const by = shape[i] === PARTICLE_SHAPE_SPHERE ? radius : b[i];
  const dl = Math.hypot(dirx, diry);
  if (dl <= 1e-12) return { lx: ax, ly: 0 };
  const ux = dirx / dl;
  const uy = diry / dl;
  const denom = Math.pow(Math.abs(ux) / Math.max(1e-12, ax), p) + Math.pow(Math.abs(uy) / Math.max(1e-12, by), p);
  const scale = denom > 1e-18 ? Math.pow(1 / denom, 1 / p) : 0;
  const lx = ux * scale;
  const ly = uy * scale;
  if (!Number.isFinite(lx) || !Number.isFinite(ly)) return { lx: ax, ly: 0 };
  return { lx, ly };
}

function projectPointOntoParticle(
  i: number,
  wx: number,
  wy: number,
  x: Float32Array,
  y: Float32Array,
  a: Float32Array,
  b: Float32Array,
  shape: Uint8Array,
  superellipsePower: Float32Array,
  th: Float32Array,
): ShapeProjection {
  const c = orientationCos(i, th);
  const s = orientationSin(i, th);
  const dx = wx - x[i];
  const dy = wy - y[i];
  const lx = c * dx + s * dy;
  const ly = -s * dx + c * dy;
  const projection = projectLocalPointOntoParticle(i, lx, ly, a, b, shape, superellipsePower);
  const nx = c * projection.nx - s * projection.ny;
  const ny = s * projection.nx + c * projection.ny;
  const nl = Math.hypot(nx, ny) || 1;
  return {
    x: x[i] + c * projection.x - s * projection.y,
    y: y[i] + s * projection.x + c * projection.y,
    lx: projection.x,
    ly: projection.y,
    value: projection.value,
    nx: nx / nl,
    ny: ny / nl,
    distance: projection.distance,
  };
}

function projectLocalPointOntoParticle(
  i: number,
  lx: number,
  ly: number,
  a: Float32Array,
  b: Float32Array,
  shape: Uint8Array,
  superellipsePower: Float32Array,
) {
  if (shape[i] === PARTICLE_SHAPE_KAN) return kanProjectLocal(superellipsePower[i], lx, ly, a[i], b[i]);
  if (shape[i] === PARTICLE_SHAPE_POLYGON && !isCircularPolygon(i, shape, superellipsePower)) {
    return projectLocalPointOntoPolygon(i, lx, ly, a, b, superellipsePower);
  }
  const radius = shape[i] === PARTICLE_SHAPE_SPHERE || isCircularPolygon(i, shape, superellipsePower) ? particleRadius(i, a, b) : 0;
  const ax = radius > 0 ? radius : a[i];
  const by = radius > 0 ? radius : b[i];
  const p = radius > 0 ? 2 : shapePower(i, shape, superellipsePower);
  return projectLocalPointOntoSuperellipse(lx, ly, ax, by, p);
}

function superellipseImplicitLocal(lx: number, ly: number, a: number, b: number, p: number) {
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

function projectLocalPointOntoSuperellipse(lx: number, ly: number, a: number, b: number, p: number) {
  const original = superellipseImplicitLocal(lx, ly, a, b, p);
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
    sample = superellipseImplicitLocal(qx, qy, a, b, p);
  }
  if (Math.abs(sample.value) > Math.abs(original.value) || !Number.isFinite(qx) || !Number.isFinite(qy)) {
    const radial = gradientBoundaryPointLocalForAxes(lx, ly, a, b, p);
    qx = radial.lx;
    qy = radial.ly;
    sample = superellipseImplicitLocal(qx, qy, a, b, p);
  }
  return { ...sample, value: original.value, x: qx, y: qy, distance: Math.hypot(lx - qx, ly - qy) };
}

function gradientBoundaryPointLocalForAxes(dirx: number, diry: number, a: number, b: number, p: number) {
  const dl = Math.hypot(dirx, diry);
  if (dl <= 1e-12) return { lx: a, ly: 0 };
  const ux = dirx / dl;
  const uy = diry / dl;
  const denom = Math.pow(Math.abs(ux) / Math.max(1e-12, a), p) + Math.pow(Math.abs(uy) / Math.max(1e-12, b), p);
  const scale = denom > 1e-18 ? Math.pow(1 / denom, 1 / p) : 0;
  return { lx: ux * scale, ly: uy * scale };
}

function projectLocalPointOntoPolygon(i: number, lx: number, ly: number, a: Float32Array, b: Float32Array, superellipsePower: Float32Array) {
  const vertices = polygonCoreVerticesLocal(i, a, b, superellipsePower);
  const round = polygonRoundRadius(i, vertices.length, a, b);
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
    const q = closestPointOnSegment(lx, ly, p0.x, p0.y, p1.x, p1.y);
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
  if (shape[i] === PARTICLE_SHAPE_POLYGON && shape[j] === PARTICLE_SHAPE_POLYGON) {
    if (isCircularPolygon(i, shape, superellipsePower) || isCircularPolygon(j, shape, superellipsePower)) {
      return solvePairContactEllipse(i, j, x, y, a, b, shape, superellipsePower, th);
    }
    return solvePairContactPolygons(i, j, x, y, a, b, shape, superellipsePower, th);
  }
  if (shape[i] === PARTICLE_SHAPE_KAN || shape[j] === PARTICLE_SHAPE_KAN) {
    return solvePairContactSupportManifold(i, j, undefined, x, y, a, b, shape, superellipsePower, th);
  }
  if (isMixedPolygonSupportPair(i, j, shape, superellipsePower)) {
    return solvePairContactSupportManifold(i, j, undefined, x, y, a, b, shape, superellipsePower, th);
  }
  const orientedContact = solvePairContactEllipse(i, j, x, y, a, b, shape, superellipsePower, th);
  return orientedContact;
}

function solvePairContactPolygons(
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
  const vi = polygonCoreVerticesWorld(i, x, y, a, b, superellipsePower, th);
  const vj = polygonCoreVerticesWorld(j, x, y, a, b, superellipsePower, th);
  const ri = polygonRoundRadius(i, vi.length, a, b);
  const rj = polygonRoundRadius(j, vj.length, a, b);
  const totalRadius = ri + rj;
  const candidates: PairCandidate[] = [];

  for (let va = 0; va < vi.length; va++) {
    const vertex = vi[va];
    for (let b0 = 0; b0 < vj.length; b0++) {
      const b1 = (b0 + 1) % vj.length;
      const q = closestPointOnSegment(vertex.x, vertex.y, vj[b0].x, vj[b0].y, vj[b1].x, vj[b1].y);
      addPolygonPairCandidate(candidates, vertex.x, vertex.y, q.x, q.y, ri, rj, totalRadius, i, j, x, y, 10000 + va * 128 + b0);
    }
  }

  for (let vb = 0; vb < vj.length; vb++) {
    const vertex = vj[vb];
    for (let a0 = 0; a0 < vi.length; a0++) {
      const a1 = (a0 + 1) % vi.length;
      const q = closestPointOnSegment(vertex.x, vertex.y, vi[a0].x, vi[a0].y, vi[a1].x, vi[a1].y);
      addPolygonPairCandidate(candidates, q.x, q.y, vertex.x, vertex.y, ri, rj, totalRadius, i, j, x, y, 20000 + vb * 128 + a0);
    }
  }

  for (let a0 = 0; a0 < vi.length; a0++) {
    const a1 = (a0 + 1) % vi.length;
    for (let b0 = 0; b0 < vj.length; b0++) {
      const b1 = (b0 + 1) % vj.length;
      const q = closestPointsBetweenSegments(vi[a0], vi[a1], vj[b0], vj[b1]);
      addPolygonPairCandidate(candidates, q.ax, q.ay, q.bx, q.by, ri, rj, totalRadius, i, j, x, y, 30000 + a0 * 128 + b0);
    }
  }

  const featureContact = mergePairCandidates(candidates);
  const satContact = solveRoundedPolygonSatContact(i, j, vi, vj, totalRadius, x, y, a, b, shape, superellipsePower, th);
  if (!featureContact) return satContact;
  if (!satContact) return featureContact;
  return satContact.overlap > featureContact.overlap * 1.15 ? satContact : featureContact;
}

function solveRoundedPolygonSatContact(
  i: number,
  j: number,
  vi: PolygonVertex[],
  vj: PolygonVertex[],
  totalRadius: number,
  x: Float32Array,
  y: Float32Array,
  a: Float32Array,
  b: Float32Array,
  shape: Uint8Array,
  superellipsePower: Float32Array,
  th: Float32Array,
): PairContact | null {
  let bestNx = 1;
  let bestNy = 0;
  let bestOverlap = Number.POSITIVE_INFINITY;
  const testAxes = (vertices: PolygonVertex[]) => {
    for (let k = 0; k < vertices.length; k++) {
      const p0 = vertices[k];
      const p1 = vertices[(k + 1) % vertices.length];
      const ex = p1.x - p0.x;
      const ey = p1.y - p0.y;
      const el = Math.hypot(ex, ey);
      if (el <= 1e-9) continue;

      let nx = -ey / el;
      let ny = ex / el;
      if ((x[j] - x[i]) * nx + (y[j] - y[i]) * ny < 0) {
        nx = -nx;
        ny = -ny;
      }

      const ai = projectPolygonVertices(vi, nx, ny);
      const aj = projectPolygonVertices(vj, nx, ny);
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

  const manifold = polygonIntersectionCentroid(vi, vj);
  const pi = manifold ?? supportPointWorld(i, bestNx, bestNy, x, y, a, b, shape, superellipsePower, th);
  const pj = manifold ?? supportPointWorld(j, -bestNx, -bestNy, x, y, a, b, shape, superellipsePower, th);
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

function polygonIntersectionCentroid(a: PolygonVertex[], b: PolygonVertex[]) {
  const points: PolygonVertex[] = [];
  for (const point of a) {
    if (pointInsideConvexPolygon(point, b)) pushUniquePoint(points, point);
  }
  for (const point of b) {
    if (pointInsideConvexPolygon(point, a)) pushUniquePoint(points, point);
  }
  for (let i = 0; i < a.length; i++) {
    const a0 = a[i];
    const a1 = a[(i + 1) % a.length];
    for (let j = 0; j < b.length; j++) {
      const p = segmentIntersectionPoint(a0, a1, b[j], b[(j + 1) % b.length]);
      if (p) pushUniquePoint(points, p);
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

function pointInsideConvexPolygon(point: PolygonVertex, vertices: PolygonVertex[]) {
  if (vertices.length < 3) return false;
  const orientation = polygonSignedArea(vertices);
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

function polygonSignedArea(vertices: PolygonVertex[]) {
  let area = 0;
  for (let i = 0; i < vertices.length; i++) {
    const a = vertices[i];
    const b = vertices[(i + 1) % vertices.length];
    area += a.x * b.y - b.x * a.y;
  }
  return 0.5 * area;
}

function segmentIntersectionPoint(a0: PolygonVertex, a1: PolygonVertex, b0: PolygonVertex, b1: PolygonVertex): PolygonVertex | null {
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

function pushUniquePoint(points: PolygonVertex[], point: PolygonVertex) {
  for (const existing of points) {
    if ((existing.x - point.x) ** 2 + (existing.y - point.y) ** 2 <= 1e-8) return;
  }
  points.push({ x: point.x, y: point.y });
}

function projectPolygonVertices(vertices: PolygonVertex[], nx: number, ny: number) {
  let min = Number.POSITIVE_INFINITY;
  let max = Number.NEGATIVE_INFINITY;
  for (const vertex of vertices) {
    const projection = vertex.x * nx + vertex.y * ny;
    min = Math.min(min, projection);
    max = Math.max(max, projection);
  }
  return { min, max };
}

function addPolygonPairCandidate(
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
  x: Float32Array,
  y: Float32Array,
  feature: number,
) {
  let nx = bx - ax;
  let ny = by - ay;
  let dist = Math.hypot(nx, ny);
  const primitiveDistance = dist;
  if (dist <= polygonDegeneratePairDistance(totalRadius)) return;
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

function polygonDegeneratePairDistance(totalRadius: number) {
  return Math.max(1e-5, totalRadius * POLYGON_DEGENERATE_PAIR_DISTANCE_FRACTION);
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

function retainedPairContactHistory(
  i: number,
  j: number,
  prev: ContactState,
  x: Float32Array,
  y: Float32Array,
  a: Float32Array,
  b: Float32Array,
  shape: Uint8Array,
  superellipsePower: Float32Array,
  th: Float32Array,
): ContactState | null {
  if (prev.nx === undefined || prev.ny === undefined) return null;
  let nx = prev.nx;
  let ny = prev.ny;
  const nl = Math.hypot(nx, ny);
  if (nl <= 1e-12) return null;
  nx /= nl;
  ny /= nl;
  if ((x[j] - x[i]) * nx + (y[j] - y[i]) * ny < 0) {
    nx = -nx;
    ny = -ny;
  }
  const pi = supportPointWorld(i, nx, ny, x, y, a, b, shape, superellipsePower, th);
  const pj = supportPointWorld(j, -nx, -ny, x, y, a, b, shape, superellipsePower, th);
  const signedOverlap = -((pj.x - pi.x) * nx + (pj.y - pi.y) * ny);
  const releaseBand = pairContactReleaseBand(i, j, a, b, shape, superellipsePower);
  if (signedOverlap < -releaseBand) return null;
  return { tx: 0, ty: 0, feature: prev.feature, nx, ny };
}

function solvePairContactSymbolicCenterline(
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
  let dist = Math.hypot(nx, ny);
  if (dist <= 1e-12) {
    nx = 1;
    ny = 0;
    dist = 1;
  } else {
    nx /= dist;
    ny /= dist;
  }

  const pi = symbolicRadialPointWorld(i, nx, ny, x, y, a, b, shape, superellipsePower, th);
  const pj = symbolicRadialPointWorld(j, -nx, -ny, x, y, a, b, shape, superellipsePower, th);
  const overlap = (pi.x - pj.x) * nx + (pi.y - pj.y) * ny;
  if (overlap <= 0) return null;

  return { nx, ny, tx: -ny, ty: nx, overlap, pix: pi.x, piy: pi.y, pjx: pj.x, pjy: pj.y };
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
  const sphereI = shape[i] === PARTICLE_SHAPE_SPHERE;
  const sphereJ = shape[j] === PARTICLE_SHAPE_SPHERE;
  if ((sphereI || shape[i] === PARTICLE_SHAPE_ELLIPSE) &&
      (sphereJ || shape[j] === PARTICLE_SHAPE_ELLIPSE)) {
    const radiusI = sphereI ? particleRadius(i, a, b) : 0;
    const radiusJ = sphereJ ? particleRadius(j, a, b) : 0;
    if (ellipsesAreSeparated(nx, ny,
      sphereI ? radiusI : a[i], sphereI ? radiusI : b[i], orientationCos(i, th), orientationSin(i, th),
      sphereJ ? radiusJ : a[j], sphereJ ? radiusJ : b[j], orientationCos(j, th), orientationSin(j, th),
    )) return null;
  }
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

function smoothSupportPairContact(
  i: number,
  j: number,
  contact: PairContact,
  prev: ContactState | undefined,
  x: Float32Array,
  y: Float32Array,
  a: Float32Array,
  b: Float32Array,
  shape: Uint8Array,
  superellipsePower: Float32Array,
  th: Float32Array,
) {
  if (!prev || prev.nx === undefined || prev.ny === undefined) return contact;
  const dot = contact.nx * prev.nx + contact.ny * prev.ny;
  if (dot <= 0.45) return contact;
  const blend = supportContactNormalBlend(i, j, shape, superellipsePower);
  const nxRaw = contact.nx * (1 - blend) + prev.nx * blend;
  const nyRaw = contact.ny * (1 - blend) + prev.ny * blend;
  const len = Math.hypot(nxRaw, nyRaw);
  if (len <= 1e-12) return contact;
  const nx = nxRaw / len;
  const ny = nyRaw / len;
  const pi = supportPointWorld(i, nx, ny, x, y, a, b, shape, superellipsePower, th);
  const pj = supportPointWorld(j, -nx, -ny, x, y, a, b, shape, superellipsePower, th);
  const overlap = -((pj.x - pi.x) * nx + (pj.y - pi.y) * ny);
  if (overlap <= 0) return contact;
  return { nx, ny, tx: -ny, ty: nx, overlap, pix: pi.x, piy: pi.y, pjx: pj.x, pjy: pj.y };
}

function solvePairContactSupportManifold(
  i: number,
  j: number,
  prev: ContactState | undefined,
  x: Float32Array,
  y: Float32Array,
  a: Float32Array,
  b: Float32Array,
  shape: Uint8Array,
  superellipsePower: Float32Array,
  th: Float32Array,
): PairContact | null {
  const seed =
    solvePairContactEllipse(i, j, x, y, a, b, shape, superellipsePower, th) ??
    solvePairContactSymbolicCenterline(i, j, x, y, a, b, shape, superellipsePower, th);
  if (!seed) return null;

  const candidates: PairCandidate[] = [];
  addSupportAxisCandidate(candidates, i, j, seed.nx, seed.ny, x, y, a, b, shape, superellipsePower, th);
  const cx = x[j] - x[i];
  const cy = y[j] - y[i];
  const cl = Math.hypot(cx, cy);
  if (cl > 1e-12) addSupportAxisCandidate(candidates, i, j, cx / cl, cy / cl, x, y, a, b, shape, superellipsePower, th);
  const prevCandidate = prev?.nx !== undefined && prev?.ny !== undefined
    ? supportAxisCandidate(i, j, prev.nx, prev.ny, x, y, a, b, shape, superellipsePower, th)
    : null;
  if (prevCandidate) candidates.push(prevCandidate);

  for (const offset of SYMBOLIC_AXIS_SAMPLE_OFFSETS) {
    const c = Math.cos(offset);
    const s = Math.sin(offset);
    addSupportAxisCandidate(candidates, i, j, seed.nx * c - seed.ny * s, seed.nx * s + seed.ny * c, x, y, a, b, shape, superellipsePower, th);
  }

  const merged = mergeSupportAxisCandidates(candidates);
  if (!merged) return null;
  if (prevCandidate && shouldKeepPreviousSupportAxis(prevCandidate, merged, i, j, a, b, shape, superellipsePower)) {
    return smoothSupportPairContact(i, j, pairContactFromCandidate(prevCandidate), prev, x, y, a, b, shape, superellipsePower, th);
  }
  return smoothSupportPairContact(i, j, merged, prev, x, y, a, b, shape, superellipsePower, th);
}

function addSupportAxisCandidate(
  candidates: PairCandidate[],
  i: number,
  j: number,
  nxRaw: number,
  nyRaw: number,
  x: Float32Array,
  y: Float32Array,
  a: Float32Array,
  b: Float32Array,
  shape: Uint8Array,
  superellipsePower: Float32Array,
  th: Float32Array,
) {
  const candidate = supportAxisCandidate(i, j, nxRaw, nyRaw, x, y, a, b, shape, superellipsePower, th);
  if (candidate) candidates.push(candidate);
}

function supportAxisCandidate(
  i: number,
  j: number,
  nxRaw: number,
  nyRaw: number,
  x: Float32Array,
  y: Float32Array,
  a: Float32Array,
  b: Float32Array,
  shape: Uint8Array,
  superellipsePower: Float32Array,
  th: Float32Array,
): PairCandidate | null {
  let nx = nxRaw;
  let ny = nyRaw;
  const nl = Math.hypot(nx, ny);
  if (nl <= 1e-12) return null;
  nx /= nl;
  ny /= nl;
  if ((x[j] - x[i]) * nx + (y[j] - y[i]) * ny < 0) {
    nx = -nx;
    ny = -ny;
  }
  const pi = supportPointWorld(i, nx, ny, x, y, a, b, shape, superellipsePower, th);
  const pj = supportPointWorld(j, -nx, -ny, x, y, a, b, shape, superellipsePower, th);
  const overlap = -((pj.x - pi.x) * nx + (pj.y - pi.y) * ny);
  if (overlap <= 0 || !Number.isFinite(overlap)) return null;
  return { nx, ny, overlap, pix: pi.x, piy: pi.y, pjx: pj.x, pjy: pj.y };
}

function shouldKeepPreviousSupportAxis(
  prevCandidate: PairCandidate,
  merged: PairContact,
  i: number,
  j: number,
  a: Float32Array,
  b: Float32Array,
  shape: Uint8Array,
  superellipsePower: Float32Array,
) {
  const normalDot = prevCandidate.nx * merged.nx + prevCandidate.ny * merged.ny;
  if (normalDot < SUPPORT_AXIS_LOCK_DOT) return false;
  const minRadius = Math.min(particleRadius(i, a, b), particleRadius(j, a, b));
  const g5Pair = isSymbolicG5(i, shape, superellipsePower) || isSymbolicG5(j, shape, superellipsePower);
  const symbolicPair = g5Pair || shape[i] === PARTICLE_SHAPE_KAN || shape[j] === PARTICLE_SHAPE_KAN;
  const absoluteBand = g5Pair ? 0.055 : symbolicPair ? 0.045 : SUPPORT_AXIS_LOCK_ABSOLUTE_BAND;
  const overlapFraction = g5Pair ? 0.18 : symbolicPair ? 0.15 : SUPPORT_AXIS_LOCK_OVERLAP_FRACTION;
  const band = Math.max(
    absoluteBand,
    minRadius * 0.006,
    Math.max(prevCandidate.overlap, merged.overlap) * overlapFraction,
  );
  return prevCandidate.overlap <= merged.overlap + band;
}

function pairContactFromCandidate(candidate: PairCandidate): PairContact {
  return { ...candidate, tx: -candidate.ny, ty: candidate.nx };
}

function mergeSupportAxisCandidates(candidates: PairCandidate[]): PairContact | null {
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

function mergePairCandidates(candidates: PairCandidate[]): PairContact | null {
  if (candidates.length <= 0) return null;
  let best = candidates[0];
  for (const candidate of candidates) {
    if (candidate.overlap > best.overlap) best = candidate;
  }
  const band = Math.max(MANIFOLD_ACTIVE_ABSOLUTE_BAND, best.overlap * MANIFOLD_ACTIVE_OVERLAP_FRACTION);
  let sumW = 0;
  let nx = 0;
  let ny = 0;
  let pix = 0;
  let piy = 0;
  let pjx = 0;
  let pjy = 0;
  for (const candidate of candidates) {
    if (candidate.overlap < best.overlap - band) continue;
    const w = Math.max(1e-6, candidate.overlap);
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

function isSharpSupportParticle(i: number, shape: Uint8Array, superellipsePower: Float32Array) {
  return shape[i] === PARTICLE_SHAPE_KAN || (shape[i] === PARTICLE_SHAPE_POLYGON && polygonEdges(i, superellipsePower) < 20);
}

function isSymbolicG5(i: number, shape: Uint8Array, superellipsePower: Float32Array) {
  return shape[i] === PARTICLE_SHAPE_KAN && superellipsePower[i] >= 4.5;
}

function supportContactNormalBlend(i: number, j: number, shape: Uint8Array, superellipsePower: Float32Array) {
  if (isSymbolicG5(i, shape, superellipsePower) || isSymbolicG5(j, shape, superellipsePower)) return 0.55;
  if (shape[i] === PARTICLE_SHAPE_KAN || shape[j] === PARTICLE_SHAPE_KAN) return 0.45;
  return 0.35;
}

function isMixedPolygonSupportPair(i: number, j: number, shape: Uint8Array, superellipsePower: Float32Array) {
  if (shape[i] === PARTICLE_SHAPE_POLYGON && shape[j] === PARTICLE_SHAPE_POLYGON) return false;
  return isSharpSupportParticle(i, shape, superellipsePower) || isSharpSupportParticle(j, shape, superellipsePower);
}

function pairOverlapForForce(
  i: number,
  j: number,
  overlap: number,
  shape: Uint8Array,
  a: Float32Array,
  b: Float32Array,
  superellipsePower: Float32Array,
) {
  if (
    (shape[i] === PARTICLE_SHAPE_POLYGON && polygonEdges(i, superellipsePower) < POLYGON_CIRCULAR_CONTACT_EDGES) ||
    (shape[j] === PARTICLE_SHAPE_POLYGON && polygonEdges(j, superellipsePower) < POLYGON_CIRCULAR_CONTACT_EDGES)
  ) {
    return sharpPolygonOverlapForForce(overlap, Math.min(particleRadius(i, a, b), particleRadius(j, a, b)));
  }
  if (shape[i] !== PARTICLE_SHAPE_KAN && shape[j] !== PARTICLE_SHAPE_KAN) return overlap;
  const minRadius = Math.min(particleRadius(i, a, b), particleRadius(j, a, b));
  const limit = Math.max(0.75, SYMBOLIC_OVERLAP_LINEAR_LIMIT_FRACTION * minRadius);
  if (overlap <= limit) return overlap;
  return limit + (overlap - limit) * SYMBOLIC_OVERLAP_EXTRA_FORCE_FRACTION;
}

function wallOverlapForForce(
  i: number,
  overlap: number,
  shape: Uint8Array,
  a: Float32Array,
  b: Float32Array,
  superellipsePower: Float32Array,
) {
  if (shape[i] === PARTICLE_SHAPE_POLYGON && polygonEdges(i, superellipsePower) < POLYGON_CIRCULAR_CONTACT_EDGES) {
    return sharpPolygonOverlapForForce(overlap, particleRadius(i, a, b));
  }
  return overlap;
}

function sharpPolygonOverlapForForce(overlap: number, radius: number) {
  const limit = Math.max(0.5, POLYGON_OVERLAP_LINEAR_LIMIT_FRACTION * Math.max(1, radius));
  if (overlap <= limit) return overlap;
  return limit + (overlap - limit) * POLYGON_OVERLAP_EXTRA_FORCE_FRACTION;
}

function pairContactReleaseBand(
  i: number,
  j: number,
  a: Float32Array,
  b: Float32Array,
  shape: Uint8Array,
  superellipsePower: Float32Array,
) {
  const minRadius = Math.min(particleRadius(i, a, b), particleRadius(j, a, b));
  const scale =
    shape[i] === PARTICLE_SHAPE_KAN ||
    shape[j] === PARTICLE_SHAPE_KAN ||
    isMixedPolygonSupportPair(i, j, shape, superellipsePower)
      ? 1.5
      : 1;
  return Math.max(PAIR_CONTACT_RELEASE_ABSOLUTE_BAND, minRadius * PAIR_CONTACT_RELEASE_RADIUS_FRACTION * scale);
}

function contactHistoryForNormal(prev: ContactState | undefined, nx: number, ny: number, minDot: number) {
  if (!prev || prev.nx === undefined || prev.ny === undefined) return prev;
  return prev.nx * nx + prev.ny * ny >= minDot ? prev : undefined;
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
  useSymbolicGradient = false,
): WallContact | null {
  if (shape[i] === PARTICLE_SHAPE_SPHERE || isCircularPolygon(i, shape, superellipsePower)) {
    const radius = particleRadius(i, a, b);
    const signedDistance = (x[i] - ax) * nx + (y[i] - ay) * ny;
    const overlap = radius - signedDistance;
    if (overlap <= 0) return null;
    return { nx, ny, tx: -ny, ty: nx, overlap, px: x[i] - nx * radius, py: y[i] - ny * radius, feature: 0 };
  }

  if (shape[i] === PARTICLE_SHAPE_POLYGON) {
    return solveBoundaryContactPolygon(i, ax, ay, bx, by, nx, ny, x, y, a, b, superellipsePower, th);
  }

  if (shape[i] === PARTICLE_SHAPE_KAN && useSymbolicGradient) {
    const sampled = solveSymbolicBoundaryContact(i, ax, ay, nx, ny, x, y, a, b, superellipsePower, th);
    if (sampled) return sampled;
  }

  const p = supportPointWorld(i, -nx, -ny, x, y, a, b, shape, superellipsePower, th, useSymbolicGradient);
  const signedDistance = (p.x - ax) * nx + (p.y - ay) * ny;
  const overlap = -signedDistance;
  if (overlap <= 0) return null;
  return { nx, ny, tx: -ny, ty: nx, overlap, px: p.x, py: p.y, feature: 0 };
}

function symbolicBoundaryPointAtAngleWorld(
  i: number,
  angle: number,
  x: Float32Array,
  y: Float32Array,
  a: Float32Array,
  b: Float32Array,
  superellipsePower: Float32Array,
  th: Float32Array,
) {
  const c = orientationCos(i, th);
  const s = orientationSin(i, th);
  const point = kanPointLocal(superellipsePower[i], angle, a[i], b[i]);
  return {
    x: x[i] + c * point.lx - s * point.ly,
    y: y[i] + s * point.lx + c * point.ly,
  };
}

function symbolicWallFacingAngle(
  i: number,
  dirx: number,
  diry: number,
  a: Float32Array,
  b: Float32Array,
  th: Float32Array,
) {
  const c = orientationCos(i, th);
  const s = orientationSin(i, th);
  const dlx = c * dirx + s * diry;
  const dly = -s * dirx + c * diry;
  if (Math.hypot(dlx, dly) <= 1e-12) return 0;
  return Math.atan2(b[i] * dly, a[i] * dlx);
}

function forEachSymbolicWallSample(
  i: number,
  dirx: number,
  diry: number,
  x: Float32Array,
  y: Float32Array,
  a: Float32Array,
  b: Float32Array,
  superellipsePower: Float32Array,
  th: Float32Array,
  visit: (x: number, y: number) => void,
) {
  const base = symbolicWallFacingAngle(i, dirx, diry, a, b, th);
  const denom = Math.max(1, SYMBOLIC_WALL_MANIFOLD_SAMPLES - 1);
  for (let sample = 0; sample < SYMBOLIC_WALL_MANIFOLD_SAMPLES; sample++) {
    const offset = -0.5 * SYMBOLIC_WALL_MANIFOLD_SPAN + (SYMBOLIC_WALL_MANIFOLD_SPAN * sample) / denom;
    const point = symbolicBoundaryPointAtAngleWorld(i, base + offset, x, y, a, b, superellipsePower, th);
    visit(point.x, point.y);
  }
}

function solveSymbolicBoundaryContact(
  i: number,
  ax: number,
  ay: number,
  nx: number,
  ny: number,
  x: Float32Array,
  y: Float32Array,
  a: Float32Array,
  b: Float32Array,
  superellipsePower: Float32Array,
  th: Float32Array,
): WallContact | null {
  const candidates: WallCandidate[] = [];
  forEachSymbolicWallSample(i, -nx, -ny, x, y, a, b, superellipsePower, th, (px, py) => {
    const signedDistance = (px - ax) * nx + (py - ay) * ny;
    const overlap = -signedDistance;
    if (overlap <= 0) return;
    candidates.push({ nx, ny, overlap, px, py, feature: 0, strength: 1 });
  });
  return mergeSymbolicWallCandidates(i, candidates, x, y);
}

function solveSymbolicSegmentContact(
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
  superellipsePower: Float32Array,
  th: Float32Array,
  startFade: number,
  endFade: number,
): WallContact | null {
  const segx = bx - ax;
  const segy = by - ay;
  const segl = Math.hypot(segx, segy);
  if (segl <= 1e-12) return null;

  const centerClosest = closestPointOnSegment(x[i], y[i], ax, ay, bx, by);
  let dirx = x[i] - centerClosest.x;
  let diry = y[i] - centerClosest.y;
  let dirLength = Math.hypot(dirx, diry);
  if (dirLength <= 1e-9) {
    dirx = -segy / segl;
    diry = segx / segl;
    dirLength = 1;
  }
  dirx /= dirLength;
  diry /= dirLength;

  const candidates: WallCandidate[] = [];
  forEachSymbolicWallSample(i, -dirx, -diry, x, y, a, b, superellipsePower, th, (px, py) => {
    const wallPoint = closestPointOnSegment(px, py, ax, ay, bx, by);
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
    const endpoint = openEndpointContact(wallPoint.t, segl, startFade, endFade);
    candidates.push({ nx, ny, overlap, px, py, feature: endpoint.feature, strength: endpoint.strength });
  });
  return mergeSymbolicWallCandidates(i, candidates, x, y);
}

function solveSymbolicPointContact(
  i: number,
  cx: number,
  cy: number,
  wallRadius: number,
  feature: number,
  strength: number,
  x: Float32Array,
  y: Float32Array,
  a: Float32Array,
  b: Float32Array,
  superellipsePower: Float32Array,
  th: Float32Array,
): WallContact | null {
  if (wallRadius <= 0) return null;

  let dirx = x[i] - cx;
  let diry = y[i] - cy;
  let dirLength = Math.hypot(dirx, diry);
  if (dirLength <= 1e-12) {
    dirx = 1;
    diry = 0;
    dirLength = 1;
  }
  dirx /= dirLength;
  diry /= dirLength;

  const candidates: WallCandidate[] = [];
  forEachSymbolicWallSample(i, -dirx, -diry, x, y, a, b, superellipsePower, th, (px, py) => {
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
  return mergeSymbolicWallCandidates(i, candidates, x, y);
}

function solveSymbolicCircleContact(
  i: number,
  cidx: number,
  x: Float32Array,
  y: Float32Array,
  a: Float32Array,
  b: Float32Array,
  superellipsePower: Float32Array,
  th: Float32Array,
  circleX: Float32Array,
  circleY: Float32Array,
  circleR: Float32Array,
  wallRadius: number,
): WallContact | null {
  const cx = circleX[cidx];
  const cy = circleY[cidx];
  const radius = circleR[cidx];
  const centerClosest = closestPointOnCircle(x[i], y[i], cx, cy, radius);
  const side = centerClosest.signedDistance >= 0 ? 1 : -1;
  const dirx = -centerClosest.ux * side;
  const diry = -centerClosest.uy * side;

  const candidates: WallCandidate[] = [];
  forEachSymbolicWallSample(i, dirx, diry, x, y, a, b, superellipsePower, th, (px, py) => {
    const closest = closestPointOnCircle(px, py, cx, cy, radius);
    const nx = closest.ux * side;
    const ny = closest.uy * side;
    const signedGap = closest.signedDistance * side;
    const overlap = Math.max(0, wallRadius) - signedGap;
    if (overlap <= 0) return;
    candidates.push({ nx, ny, overlap, px, py, feature: 0, strength: 1 });
  });
  return mergeSymbolicWallCandidates(i, candidates, x, y);
}

function mergeSymbolicWallCandidates(
  i: number,
  candidates: WallCandidate[],
  x: Float32Array,
  y: Float32Array,
): WallContact | null {
  if (candidates.length <= 0) return null;
  const active = activeWallCandidates(candidates);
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
      const moment = symbolicWallMomentArm(i, candidate, x, y);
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
  const coherent = sumW > 1e-12 && nl > 1e-12 && nl / sumW >= MANIFOLD_MIN_NORMAL_COHERENCE;
  const nnx = coherent ? nx / nl : best.nx;
  const nny = coherent ? ny / nl : best.ny;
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

function symbolicWallMomentArm(i: number, candidate: WallCandidate, x: Float32Array, y: Float32Array) {
  const rix = candidate.px - x[i];
  const riy = candidate.py - y[i];
  return Math.abs(rix * candidate.ny - riy * candidate.nx);
}

function solveBoundaryContactPolygon(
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
  superellipsePower: Float32Array,
  th: Float32Array,
): WallContact | null {
  const vertices = polygonCoreVerticesWorld(i, x, y, a, b, superellipsePower, th);
  const round = polygonRoundRadius(i, vertices.length, a, b);
  const candidates: WallCandidate[] = [];

  for (const vertex of vertices) {
    const q = closestPointOnSegment(vertex.x, vertex.y, ax, ay, bx, by);
    const signedDistance = (vertex.x - q.x) * nx + (vertex.y - q.y) * ny;
    const overlap = round - signedDistance;
    if (overlap <= 0) continue;
    candidates.push({
      nx,
      ny,
      overlap,
      px: vertex.x - nx * round,
      py: vertex.y - ny * round,
      feature: 0,
      strength: 1,
    });
  }

  for (let k = 0; k < vertices.length; k++) {
    const a0 = vertices[k];
    const a1 = vertices[(k + 1) % vertices.length];
    const q = closestPointsBetweenSegments(a0, a1, { x: ax, y: ay }, { x: bx, y: by });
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

  return mergeWallCandidateManifold(candidates);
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
  useSymbolicGradient = false,
): WallContact | null {
  if (shape[i] === PARTICLE_SHAPE_SPHERE || isCircularPolygon(i, shape, superellipsePower)) {
    return solveSegmentContactSphere(i, widx, ax, ay, bx, by, x, y, a, b, wallEndpointMask, wallEndpointScaleStart, wallEndpointScaleEnd, wallRadius);
  }
  return solveSegmentContactEllipse(
    i,
    widx,
    ax,
    ay,
    bx,
    by,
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
    wallRadius,
    useSymbolicGradient,
  );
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
  useSymbolicGradient = false,
): WallContact | null {
  const segx = bx - ax;
  const segy = by - ay;
  const segl = Math.hypot(segx, segy);
  const radius = Math.max(0, wallRadius);
  if (segl <= 1e-12) return solvePointContactSphere(i, ax, ay, radius, 1, x, y, a, b, 1);
  const startShared = (wallEndpointMask[widx] & ENDPOINT_SHARED_START) !== 0;
  const endShared = (wallEndpointMask[widx] & ENDPOINT_SHARED_END) !== 0;
  return solveCapsuleSegmentContactSphere(i, ax, ay, bx, by, radius, x, y, a, b, startShared, endShared);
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
  useSymbolicGradient = false,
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
  if (segl <= 1e-12) return solvePointContactEllipse(i, ax, ay, radius, 1, x, y, a, b, shape, superellipsePower, th, 1, useSymbolicGradient);
  const startShared = (wallEndpointMask[widx] & ENDPOINT_SHARED_START) !== 0;
  const endShared = (wallEndpointMask[widx] & ENDPOINT_SHARED_END) !== 0;
  if (shape[i] === PARTICLE_SHAPE_POLYGON) {
    return solveCapsuleSegmentContactPolygon(i, ax, ay, bx, by, radius, x, y, a, b, shape, superellipsePower, th, startShared, endShared);
  }
  return solveCapsuleSegmentContactEllipse(i, ax, ay, bx, by, radius, x, y, a, b, shape, superellipsePower, th, startShared, endShared, useSymbolicGradient);
}

function capsuleFeature(t: number, startShared: boolean, endShared: boolean) {
  if (t <= 1e-6) return startShared ? 0 : 1;
  if (t >= 1 - 1e-6) return endShared ? 0 : 2;
  return 0;
}

function solveCircleWallContact(
  i: number,
  cidx: number,
  x: Float32Array,
  y: Float32Array,
  a: Float32Array,
  b: Float32Array,
  shape: Uint8Array,
  superellipsePower: Float32Array,
  th: Float32Array,
  circleX: Float32Array,
  circleY: Float32Array,
  circleR: Float32Array,
  wallRadius: number,
  useSymbolicGradient = false,
): WallContact | null {
  if (shape[i] === PARTICLE_SHAPE_SPHERE || isCircularPolygon(i, shape, superellipsePower)) {
    return solveCircleWallContactSphere(i, cidx, x, y, a, b, circleX, circleY, circleR, wallRadius);
  }
  if (shape[i] === PARTICLE_SHAPE_POLYGON) {
    return solveCircleWallContactPolygon(i, cidx, x, y, a, b, superellipsePower, th, circleX, circleY, circleR, wallRadius);
  }
  return solveCircleWallContactEllipse(i, cidx, x, y, a, b, shape, superellipsePower, th, circleX, circleY, circleR, wallRadius, useSymbolicGradient);
}

function closestPointOnCircle(px: number, py: number, cx: number, cy: number, radius: number) {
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

function solveCircleWallContactSphere(
  i: number,
  cidx: number,
  x: Float32Array,
  y: Float32Array,
  a: Float32Array,
  b: Float32Array,
  circleX: Float32Array,
  circleY: Float32Array,
  circleR: Float32Array,
  wallRadius: number,
  useSymbolicGradient = false,
): WallContact | null {
  const c = closestPointOnCircle(x[i], y[i], circleX[cidx], circleY[cidx], circleR[cidx]);
  const side = c.signedDistance >= 0 ? 1 : -1;
  const distance = Math.abs(c.signedDistance);
  const radius = particleRadius(i, a, b);
  const overlap = radius + Math.max(0, wallRadius) - distance;
  if (overlap <= 0) return null;
  const nx = c.ux * side;
  const ny = c.uy * side;
  return { nx, ny, tx: -ny, ty: nx, overlap, px: x[i] - nx * radius, py: y[i] - ny * radius, feature: 0, strength: 1 };
}

function solveCircleWallContactEllipse(
  i: number,
  cidx: number,
  x: Float32Array,
  y: Float32Array,
  a: Float32Array,
  b: Float32Array,
  shape: Uint8Array,
  superellipsePower: Float32Array,
  th: Float32Array,
  circleX: Float32Array,
  circleY: Float32Array,
  circleR: Float32Array,
  wallRadius: number,
  useSymbolicGradient = false,
): WallContact | null {
  if (shape[i] === PARTICLE_SHAPE_KAN && useSymbolicGradient) {
    const sampled = solveSymbolicCircleContact(i, cidx, x, y, a, b, superellipsePower, th, circleX, circleY, circleR, wallRadius);
    if (sampled) return sampled;
  }

  const cx = circleX[cidx];
  const cy = circleY[cidx];
  const radius = circleR[cidx];
  const centerClosest = closestPointOnCircle(x[i], y[i], cx, cy, radius);
  const side = centerClosest.signedDistance >= 0 ? 1 : -1;
  let nx = centerClosest.ux * side;
  let ny = centerClosest.uy * side;
  let p: SupportPoint | null = null;
  let closest = centerClosest;
  for (let iter = 0; iter < 4; iter++) {
    p = supportPointWorld(i, -nx, -ny, x, y, a, b, shape, superellipsePower, th, useSymbolicGradient);
    closest = closestPointOnCircle(p.x, p.y, cx, cy, radius);
    nx = closest.ux * side;
    ny = closest.uy * side;
  }
  p = supportPointWorld(i, -nx, -ny, x, y, a, b, shape, superellipsePower, th, useSymbolicGradient);
  closest = closestPointOnCircle(p.x, p.y, cx, cy, radius);
  const signedGap = closest.signedDistance * side;
  const overlap = Math.max(0, wallRadius) - signedGap;
  if (overlap <= 0) return null;
  return { nx, ny, tx: -ny, ty: nx, overlap, px: p.x, py: p.y, feature: 0, strength: 1 };
}

function solveCircleWallContactPolygon(
  i: number,
  cidx: number,
  x: Float32Array,
  y: Float32Array,
  a: Float32Array,
  b: Float32Array,
  superellipsePower: Float32Array,
  th: Float32Array,
  circleX: Float32Array,
  circleY: Float32Array,
  circleR: Float32Array,
  wallRadius: number,
): WallContact | null {
  const cx = circleX[cidx];
  const cy = circleY[cidx];
  const circleRadius = circleR[cidx];
  const vertices = polygonCoreVerticesWorld(i, x, y, a, b, superellipsePower, th);
  const round = polygonRoundRadius(i, vertices.length, a, b);
  const totalRadius = round + Math.max(0, wallRadius);
  const candidates: WallCandidate[] = [];

  for (const vertex of vertices) {
    addPolygonCircleWallCandidate(candidates, vertex.x, vertex.y, cx, cy, circleRadius, round, totalRadius);
  }

  for (let k = 0; k < vertices.length; k++) {
    const a0 = vertices[k];
    const a1 = vertices[(k + 1) % vertices.length];
    const closest = closestPointOnSegment(cx, cy, a0.x, a0.y, a1.x, a1.y);
    addPolygonCircleWallCandidate(candidates, closest.x, closest.y, cx, cy, circleRadius, round, totalRadius);
  }

  return mergeWallCandidateManifold(candidates);
}

function solveCapsuleSegmentContactSphere(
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
  startShared: boolean,
  endShared: boolean,
): WallContact | null {
  const c = closestPointOnSegment(x[i], y[i], ax, ay, bx, by);
  let nx = x[i] - c.x;
  let ny = y[i] - c.y;
  let nl = Math.hypot(nx, ny);
  if (nl <= 1e-12) {
    const segx = bx - ax;
    const segy = by - ay;
    const segl = Math.hypot(segx, segy) || 1;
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
  return {
    nx,
    ny,
    tx: -ny,
    ty: nx,
    overlap,
    px: x[i] - nx * radius,
    py: y[i] - ny * radius,
    feature: capsuleFeature(c.t, startShared, endShared),
    strength: 1,
  };
}

function solveCapsuleSegmentContactEllipse(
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
  startShared: boolean,
  endShared: boolean,
  useSymbolicGradient = false,
): WallContact | null {
  let best = solveCoreSegmentContactEllipse(
    i,
    ax,
    ay,
    bx,
    by,
    wallRadius,
    x,
    y,
    a,
    b,
    shape,
    superellipsePower,
    th,
    startShared ? 0 : openEndpointFade(i, wallRadius, false, a, b),
    endShared ? 0 : openEndpointFade(i, wallRadius, false, a, b),
    useSymbolicGradient,
  );
  if (!startShared) {
    best = pickBetterWallContact(
      best,
      solvePointContactEllipse(i, ax, ay, wallRadius, 1, x, y, a, b, shape, superellipsePower, th, 1, useSymbolicGradient),
    );
  }
  if (!endShared) {
    best = pickBetterWallContact(
      best,
      solvePointContactEllipse(i, bx, by, wallRadius, 2, x, y, a, b, shape, superellipsePower, th, 1, useSymbolicGradient),
    );
  }
  return best;
}

function solveCapsuleSegmentContactPolygon(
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
  startShared: boolean,
  endShared: boolean,
): WallContact | null {
  const vertices = polygonCoreVerticesWorld(i, x, y, a, b, superellipsePower, th);
  const round = polygonRoundRadius(i, vertices.length, a, b);
  const totalRadius = round + wallRadius;
  const segLength = Math.hypot(bx - ax, by - ay);
  const startFade = startShared ? 0 : openEndpointFade(i, wallRadius, false, a, b);
  const endFade = endShared ? 0 : openEndpointFade(i, wallRadius, false, a, b);
  const candidates: WallCandidate[] = [];

  for (const vertex of vertices) {
    const q = closestPointOnSegment(vertex.x, vertex.y, ax, ay, bx, by);
    addPolygonWallCandidate(candidates, i, vertex.x, vertex.y, q.x, q.y, round, totalRadius, q.t, segLength, startFade, endFade, ax, ay, bx, by, x, y);
  }

  for (let k = 0; k < vertices.length; k++) {
    const p0 = vertices[k];
    const p1 = vertices[(k + 1) % vertices.length];
    const q = closestPointsBetweenSegments(p0, p1, { x: ax, y: ay }, { x: bx, y: by });
    const wallClosest = closestPointOnSegment(q.ax, q.ay, ax, ay, bx, by);
    addPolygonWallCandidate(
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
      x,
      y,
    );
  }

  let best = mergeWallCandidateManifold(candidates);
  if (!startShared) best = pickBetterWallContact(best, solvePointContactEllipse(i, ax, ay, wallRadius, 1, x, y, a, b, shape, superellipsePower, th, OPEN_ENDPOINT_POINT_STRENGTH));
  if (!endShared) best = pickBetterWallContact(best, solvePointContactEllipse(i, bx, by, wallRadius, 2, x, y, a, b, shape, superellipsePower, th, OPEN_ENDPOINT_POINT_STRENGTH));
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
  startFade: number,
  endFade: number,
): WallContact | null {
  const segx = bx - ax;
  const segy = by - ay;
  const segl = Math.hypot(segx, segy);
  if (segl <= 1e-12) return null;

  const c = closestPointOnSegment(x[i], y[i], ax, ay, bx, by);
  const endpoint = openEndpointContact(c.t, segl, startFade, endFade);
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
  return {
    nx,
    ny,
    tx: -ny,
    ty: nx,
    overlap,
    px: x[i] - nx * radius,
    py: y[i] - ny * radius,
    feature: endpoint.feature,
    strength: endpoint.strength,
  };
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
  startFade: number,
  endFade: number,
  useSymbolicGradient = false,
): WallContact | null {
  const segx = bx - ax;
  const segy = by - ay;
  const segl = Math.hypot(segx, segy);
  if (segl <= 1e-12) return null;

  if (shape[i] === PARTICLE_SHAPE_KAN && useSymbolicGradient) {
    const sampled = solveSymbolicSegmentContact(i, ax, ay, bx, by, wallRadius, x, y, a, b, superellipsePower, th, startFade, endFade);
    if (sampled) return sampled;
  }

  const c = closestPointOnSegment(x[i], y[i], ax, ay, bx, by);
  const endpoint = openEndpointContact(c.t, segl, startFade, endFade);
  let iterC = c;
  let iterEndpoint = endpoint;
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
    p = supportPointWorld(i, -nx, -ny, x, y, a, b, shape, superellipsePower, th, useSymbolicGradient);
    iterC = closestPointOnSegment(p.x, p.y, ax, ay, bx, by);
    iterEndpoint = openEndpointContact(iterC.t, segl, startFade, endFade);
    const gx = p.x - iterC.x;
    const gy = p.y - iterC.y;
    const gl = Math.hypot(gx, gy);
    if (gl > 1e-9) {
      nx = gx / gl;
      ny = gy / gl;
    }
  }

  p = supportPointWorld(i, -nx, -ny, x, y, a, b, shape, superellipsePower, th, useSymbolicGradient);
  iterC = closestPointOnSegment(p.x, p.y, ax, ay, bx, by);
  iterEndpoint = openEndpointContact(iterC.t, segl, startFade, endFade);
  const gap = (p.x - iterC.x) * nx + (p.y - iterC.y) * ny;
  const overlap = wallRadius - gap;
  if (overlap <= 0) return null;
  return { nx, ny, tx: -ny, ty: nx, overlap, px: p.x, py: p.y, feature: iterEndpoint.feature, strength: iterEndpoint.strength };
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
  strength = 1,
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
  return { nx, ny, tx: -ny, ty: nx, overlap, px: x[i] - nx * radius, py: y[i] - ny * radius, feature, strength };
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
  strength = 1,
  useSymbolicGradient = false,
): WallContact | null {
  if (wallRadius <= 0) return null;

  if (shape[i] === PARTICLE_SHAPE_KAN && useSymbolicGradient) {
    const sampled = solveSymbolicPointContact(i, cx, cy, wallRadius, feature, strength, x, y, a, b, superellipsePower, th);
    if (sampled) return sampled;
  }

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
    p = supportPointWorld(i, -nx, -ny, x, y, a, b, shape, superellipsePower, th, useSymbolicGradient);
    const gx = p.x - cx;
    const gy = p.y - cy;
    const gl = Math.hypot(gx, gy);
    if (gl > 1e-9) {
      nx = gx / gl;
      ny = gy / gl;
    }
  }

  p = supportPointWorld(i, -nx, -ny, x, y, a, b, shape, superellipsePower, th, useSymbolicGradient);
  const gap = Math.hypot(p.x - cx, p.y - cy);
  const overlap = wallRadius - gap;
  if (overlap <= 0) return null;
  return { nx, ny, tx: -ny, ty: nx, overlap, px: p.x, py: p.y, feature, strength };
}

function openEndpointFade(i: number, wallRadius: number, sharedEndpoint: boolean, a: Float32Array, b: Float32Array) {
  if (sharedEndpoint) return 0;
  return Math.max(OPEN_WALL_END_FADE_PX, particleRadius(i, a, b) * 0.45, wallRadius * 2);
}

function openEndpointContact(t: number, segLength: number, startFade: number, endFade: number) {
  const distanceToStart = t * segLength;
  const distanceToEnd = (1 - t) * segLength;
  if (startFade > 0 && distanceToStart < startFade) {
    return { feature: 1, strength: endpointStrength(distanceToStart, startFade) };
  }
  if (endFade > 0 && distanceToEnd < endFade) {
    return { feature: 2, strength: endpointStrength(distanceToEnd, endFade) };
  }
  return { feature: 0, strength: 1 };
}

function endpointStrength(distance: number, fade: number) {
  const t = Math.max(0, Math.min(1, distance / Math.max(1e-6, fade)));
  const eased = t * t * (3 - 2 * t);
  return MIN_OPEN_ENDPOINT_STRENGTH + (1 - MIN_OPEN_ENDPOINT_STRENGTH) * eased;
}

function contactStrength(contact: WallContact) {
  return Math.max(MIN_OPEN_ENDPOINT_STRENGTH, Math.min(1, contact.strength ?? 1));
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

function orientWallContact(contact: WallContact, prev: ContactState | undefined): WallContact {
  if (!prev || prev.nx === undefined || prev.ny === undefined) return contact;
  if (contact.nx * prev.nx + contact.ny * prev.ny >= 0) return contact;
  return { ...contact, nx: -contact.nx, ny: -contact.ny, tx: -contact.tx, ty: -contact.ty };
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
  let strength = 0;
  for (const c of contacts) {
    if (isBetterWallContact(c, best)) best = c;
    const w = Math.max(1e-6, c.overlap);
    sumW += w;
    nx += c.nx * w;
    ny += c.ny * w;
    px += c.px * w;
    py += c.py * w;
    overlap += c.overlap * w;
    strength += contactStrength(c) * w;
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
    feature: best.feature,
    strength: strength / sumW,
  };
}

function mergeWallCandidateManifold(candidates: WallCandidate[]): WallContact | null {
  if (candidates.length <= 0) return null;
  const active = activeWallCandidates(candidates);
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

function activeWallCandidates(candidates: WallCandidate[]) {
  let maxOverlap = 0;
  for (const candidate of candidates) maxOverlap = Math.max(maxOverlap, candidate.overlap);
  const band = Math.max(MANIFOLD_ACTIVE_ABSOLUTE_BAND, maxOverlap * MANIFOLD_ACTIVE_OVERLAP_FRACTION);
  return candidates.filter((candidate) => candidate.overlap >= maxOverlap - band);
}

function addPolygonWallCandidate(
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
  x: Float32Array,
  y: Float32Array,
) {
  let nx = px - wx;
  let ny = py - wy;
  let dist = Math.hypot(nx, ny);
  const primitiveDistance = dist;
  if (dist <= 1e-9) {
    const segx = bx - ax;
    const segy = by - ay;
    const segl = Math.hypot(segx, segy) || 1;
    nx = -segy / segl;
    ny = segx / segl;
    if ((x[i] - wx) * nx + (y[i] - wy) * ny < 0) {
      nx = -nx;
      ny = -ny;
    }
    dist = 1;
  } else {
    nx /= dist;
    ny /= dist;
  }

  const overlap = totalRadius - primitiveDistance;
  if (overlap <= 0) return;
  const endpoint = openEndpointContact(wallT, segLength, startFade, endFade);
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

function addPolygonCircleWallCandidate(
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

function closestPointsBetweenSegments(a0: PolygonVertex, a1: PolygonVertex, b0: PolygonVertex, b1: PolygonVertex) {
  const ax = a1.x - a0.x;
  const ay = a1.y - a0.y;
  const bx = b1.x - b0.x;
  const by = b1.y - b0.y;
  const al = Math.hypot(ax, ay);
  const bl = Math.hypot(bx, by);
  if (al <= 1e-12 || bl <= 1e-12) {
    const q = closestPointOnSegment(a0.x, a0.y, b0.x, b0.y, b1.x, b1.y);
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
      const q = closestPointOnSegment(pax, pay, b0.x, b0.y, b1.x, b1.y);
      return { ax: pax, ay: pay, bx: q.x, by: q.y };
    }
  }

  const candidates = [
    segmentPointCandidate(a0, b0, b1, true),
    segmentPointCandidate(a1, b0, b1, true),
    segmentPointCandidate(b0, a0, a1, false),
    segmentPointCandidate(b1, a0, a1, false),
  ];
  let best = candidates[0];
  for (const candidate of candidates) {
    if (candidate.d2 < best.d2) best = candidate;
  }
  return best;
}

function segmentPointCandidate(point: PolygonVertex, s0: PolygonVertex, s1: PolygonVertex, pointOnA: boolean) {
  const q = closestPointOnSegment(point.x, point.y, s0.x, s0.y, s1.x, s1.y);
  const d2 = (point.x - q.x) ** 2 + (point.y - q.y) ** 2;
  return pointOnA
    ? { ax: point.x, ay: point.y, bx: q.x, by: q.y, d2 }
    : { ax: q.x, ay: q.y, bx: point.x, by: point.y, d2 };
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

function polygonEdges(i: number, superellipsePower: Float32Array) {
  const value = superellipsePower[i];
  return Math.round(Math.min(64, Math.max(3, Number.isFinite(value) ? value : 6)));
}

function isCircularPolygon(i: number, shape: Uint8Array, superellipsePower: Float32Array) {
  return shape[i] === PARTICLE_SHAPE_POLYGON && polygonEdges(i, superellipsePower) >= POLYGON_CIRCULAR_CONTACT_EDGES;
}

function syncOrientationCache(enabled: boolean, th: Float32Array, n: number) {
  if (!enabled) {
    orientationCosCache = null;
    orientationSinCache = null;
    return;
  }
  if (!orientationCosCache || orientationCosCache.length < n) {
    orientationCosCache = new Float32Array(n);
    orientationSinCache = new Float32Array(n);
  }
  for (let i = 0; i < n; i++) {
    orientationCosCache[i] = Math.cos(th[i]);
    orientationSinCache![i] = Math.sin(th[i]);
  }
}

function orientationCos(i: number, th: Float32Array) {
  return orientationCosCache ? orientationCosCache[i] : Math.cos(th[i]);
}

function orientationSin(i: number, th: Float32Array) {
  return orientationSinCache ? orientationSinCache[i] : Math.sin(th[i]);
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
  useSymbolicGradient = false,
): SupportPoint {
  if (shape[i] === PARTICLE_SHAPE_POLYGON) return polygonSupportPointWorld(i, dirx, diry, x, y, a, b, th, polygonEdges(i, superellipsePower));

  const c = orientationCos(i, th);
  const s = orientationSin(i, th);
  const dlx = c * dirx + s * diry;
  const dly = -s * dirx + c * diry;
  if (shape[i] === PARTICLE_SHAPE_KAN) {
    const support = useSymbolicGradient
      ? kanBoundarySupportPointLocal(superellipsePower[i], dlx, dly, a[i], b[i])
      : kanSupportPointLocal(superellipsePower[i], dlx, dly, a[i], b[i]);
    const { lx, ly } = support;
    return { x: x[i] + c * lx - s * ly, y: y[i] + s * lx + c * ly, lx, ly };
  }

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

function symbolicRadialPointWorld(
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
  if (shape[i] !== PARTICLE_SHAPE_KAN) return supportPointWorld(i, dirx, diry, x, y, a, b, shape, superellipsePower, th);
  const c = orientationCos(i, th);
  const s = orientationSin(i, th);
  const dlx = c * dirx + s * diry;
  const dly = -s * dirx + c * diry;
  const angle = Math.atan2(a[i] * dly, b[i] * dlx);
  const p = kanPointLocal(superellipsePower[i], angle, a[i], b[i]);
  return { x: x[i] + c * p.lx - s * p.ly, y: y[i] + s * p.lx + c * p.ly, lx: p.lx, ly: p.ly };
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
  useSymbolicGradient = false,
) {
  if (shape[i] === PARTICLE_SHAPE_POLYGON) return polygonNormalWorld(i, lx, ly, a, b, superellipsePower, th);

  const c = orientationCos(i, th);
  const s = orientationSin(i, th);
  if (shape[i] === PARTICLE_SHAPE_KAN) {
    const local = useSymbolicGradient
      ? (() => {
          const implicit = kanImplicitLocal(superellipsePower[i], lx, ly, a[i], b[i]);
          return { x: implicit.nx, y: implicit.ny };
        })()
      : kanNormalLocal(superellipsePower[i], lx, ly, a[i], b[i]);
    const nx = c * local.x - s * local.y;
    const ny = s * local.x + c * local.y;
    const nl = Math.hypot(nx, ny);
    return { x: nx / Math.max(1e-12, nl), y: ny / Math.max(1e-12, nl) };
  }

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

function polygonSupportPointWorld(
  i: number,
  dirx: number,
  diry: number,
  x: Float32Array,
  y: Float32Array,
  a: Float32Array,
  b: Float32Array,
  th: Float32Array,
  sides: number,
): SupportPoint {
  const c = orientationCos(i, th);
  const s = orientationSin(i, th);
  const dlx = c * dirx + s * diry;
  const dly = -s * dirx + c * diry;
  const dl = Math.hypot(dlx, dly) || 1;
  const ux = dlx / dl;
  const uy = dly / dl;
  const round = polygonRoundRadius(i, sides, a, b);
  const coreA = Math.max(1e-6, a[i] - round);
  const coreB = Math.max(1e-6, b[i] - round);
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
  const vertexWeight = smoothstep(Math.max(0, Math.min(1, (bestDot - secondDot) / faceBand)));
  let lx = 0.5 * (bx + ax) + (bx - 0.5 * (bx + ax)) * vertexWeight;
  let ly = 0.5 * (by + ay) + (by - 0.5 * (by + ay)) * vertexWeight;
  lx += ux * round;
  ly += uy * round;
  return { x: x[i] + c * lx - s * ly, y: y[i] + s * lx + c * ly, lx, ly };
}

function polygonCoreVerticesWorld(
  i: number,
  x: Float32Array,
  y: Float32Array,
  a: Float32Array,
  b: Float32Array,
  superellipsePower: Float32Array,
  th: Float32Array,
): PolygonVertex[] {
  const local = polygonCoreVerticesLocal(i, a, b, superellipsePower);
  const c = orientationCos(i, th);
  const s = orientationSin(i, th);
  return local.map((vertex) => ({
    x: x[i] + c * vertex.x - s * vertex.y,
    y: y[i] + s * vertex.x + c * vertex.y,
  }));
}

function polygonCoreVerticesLocal(i: number, a: Float32Array, b: Float32Array, superellipsePower: Float32Array): PolygonVertex[] {
  const sides = polygonEdges(i, superellipsePower);
  const round = polygonRoundRadius(i, sides, a, b);
  const coreA = Math.max(1e-6, a[i] - round);
  const coreB = Math.max(1e-6, b[i] - round);
  const angleOffset = Math.PI / sides;
  const vertices: PolygonVertex[] = [];

  for (let k = 0; k < sides; k++) {
    const angle = angleOffset + (2 * Math.PI * k) / sides;
    const lx = coreA * Math.cos(angle);
    const ly = coreB * Math.sin(angle);
    vertices.push({ x: lx, y: ly });
  }

  return vertices;
}

function polygonRoundRadius(i: number, sides: number, a: Float32Array, b: Float32Array) {
  const radius = Math.min(a[i], b[i]);
  return Math.min(POLYGON_CONTACT_SKIN_MAX, Math.max(POLYGON_CONTACT_SKIN_MIN, radius * POLYGON_CONTACT_SKIN_FRACTION));
}

function smoothstep(value: number) {
  return value * value * (3 - 2 * value);
}

function polygonNormalWorld(i: number, lx: number, ly: number, a: Float32Array, b: Float32Array, superellipsePower: Float32Array, th: Float32Array) {
  const c = orientationCos(i, th);
  const s = orientationSin(i, th);
  const edgeCount = polygonEdges(i, superellipsePower);
  const round = polygonRoundRadius(i, edgeCount, a, b);
  const coreA = Math.max(1e-6, a[i] - round);
  const coreB = Math.max(1e-6, b[i] - round);
  const angleOffset = Math.PI / edgeCount;
  const sector = (2 * Math.PI) / edgeCount;
  let bestX = 0;
  let bestY = 0;
  let bestD2 = Number.POSITIVE_INFINITY;
  for (let k = 0; k < edgeCount; k++) {
    const a0 = angleOffset + k * sector;
    const a1 = angleOffset + ((k + 1) % edgeCount) * sector;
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
    nlx = lx / Math.max(1e-12, a[i]);
    nly = ly / Math.max(1e-12, b[i]);
    nll = Math.hypot(nlx, nly) || 1;
  }
  nlx /= nll;
  nly /= nll;
  const nx = c * nlx - s * nly;
  const ny = s * nlx + c * nly;
  const nl = Math.hypot(nx, ny) || 1;
  return { x: nx / nl, y: ny / nl };
}

function cross2(ax: number, ay: number, bx: number, by: number) {
  return ax * by - ay * bx;
}
