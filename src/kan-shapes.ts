const TWO_PI = Math.PI * 2;
const KAN_CONTACT_SAMPLES = 512;
const KAN_PROJECTION_ITERS = 3;

export type KanShapeId = 1 | 3 | 5;

// Equatorial Level-2D slices from KAN-particle-shape/SDF-DEM-LBM
// results/g_level2d_tables/G{1,3,5}_65x128_R10.npy. Each row is normalized
// by sqrt(mean(r^2)), so a unit table has the same area as a unit disk.
export const KAN_G1_RADII = [
  1.200743, 1.193630, 1.181362, 1.168713, 1.160169, 1.146306, 1.131223, 1.114087,
  1.097486, 1.083946, 1.064838, 1.048474, 1.033855, 1.015323, 0.999681, 0.986850,
  0.974180, 0.962117, 0.952767, 0.944670, 0.936851, 0.931067, 0.926266, 0.920832,
  0.916380, 0.912525, 0.909039, 0.906709, 0.905774, 0.905298, 0.905844, 0.907580,
  0.909152, 0.912912, 0.917166, 0.921286, 0.927587, 0.930639, 0.934916, 0.935926,
  0.937019, 0.940248, 0.942463, 0.944120, 0.943545, 0.941354, 0.940001, 0.940798,
  0.942143, 0.942951, 0.946040, 0.950311, 0.952932, 0.957859, 0.961859, 0.968204,
  0.975415, 0.983587, 0.993334, 1.000408, 1.012101, 1.023587, 1.034570, 1.042416,
  1.051017, 1.057080, 1.062434, 1.065237, 1.069842, 1.072250, 1.075109, 1.078242,
  1.077215, 1.078394, 1.077885, 1.078483, 1.077244, 1.070841, 1.055470, 1.045108,
  1.027655, 1.009351, 0.985938, 0.965633, 0.946801, 0.930307, 0.913962, 0.898627,
  0.885777, 0.873816, 0.863914, 0.856274, 0.850619, 0.846026, 0.842557, 0.840279,
  0.840032, 0.841099, 0.842445, 0.845151, 0.850168, 0.857322, 0.866703, 0.874235,
  0.883954, 0.896460, 0.911565, 0.925901, 0.941602, 0.959679, 0.977566, 0.997421,
  1.019425, 1.041093, 1.065660, 1.086315, 1.107891, 1.124595, 1.143481, 1.160750,
  1.174842, 1.184694, 1.195334, 1.203305, 1.208452, 1.211467, 1.210894, 1.205738,
] as const;

export const KAN_G3_RADII = [
  1.128244, 1.126550, 1.124333, 1.123962, 1.120659, 1.117603, 1.116272, 1.115836,
  1.114910, 1.111583, 1.107421, 1.094421, 1.080951, 1.065638, 1.052518, 1.033977,
  1.016762, 0.999152, 0.980661, 0.965125, 0.949925, 0.935587, 0.923578, 0.913325,
  0.904979, 0.898616, 0.891278, 0.884623, 0.882951, 0.882255, 0.881351, 0.879937,
  0.882332, 0.885363, 0.888168, 0.890786, 0.895584, 0.898743, 0.902351, 0.906945,
  0.912070, 0.914038, 0.917080, 0.921972, 0.929084, 0.938575, 0.949170, 0.961980,
  0.976927, 0.991400, 1.007452, 1.025690, 1.044908, 1.064741, 1.087077, 1.110112,
  1.135602, 1.161184, 1.185436, 1.203785, 1.224630, 1.243281, 1.261775, 1.277723,
  1.291108, 1.296659, 1.299633, 1.294818, 1.282267, 1.266916, 1.250403, 1.230937,
  1.202944, 1.173058, 1.134555, 1.096431, 1.054717, 1.015062, 0.974697, 0.938020,
  0.903313, 0.870035, 0.839933, 0.813282, 0.789907, 0.769499, 0.748250, 0.729361,
  0.714805, 0.702765, 0.693253, 0.684844, 0.677764, 0.673874, 0.672523, 0.672795,
  0.674708, 0.678271, 0.683528, 0.690544, 0.699074, 0.710274, 0.723469, 0.738976,
  0.757027, 0.777971, 0.802261, 0.826907, 0.853785, 0.881301, 0.911366, 0.944380,
  0.979116, 1.014008, 1.048619, 1.086665, 1.112095, 1.139697, 1.153410, 1.166667,
  1.170216, 1.169297, 1.162322, 1.156822, 1.148998, 1.141614, 1.136956, 1.132110,
] as const;

export const KAN_G5_RADII = [
  1.253874, 1.243014, 1.231029, 1.218031, 1.205591, 1.195122, 1.181499, 1.161176,
  1.138054, 1.101745, 1.065478, 1.031192, 0.998339, 0.968988, 0.943961, 0.923001,
  0.905356, 0.891822, 0.882052, 0.874216, 0.869950, 0.867977, 0.867462, 0.869262,
  0.873963, 0.880500, 0.889281, 0.897451, 0.906575, 0.917051, 0.922672, 0.931066,
  0.937780, 0.939903, 0.944166, 0.949470, 0.956091, 0.960287, 0.964762, 0.971046,
  0.978489, 0.988447, 1.001295, 1.016977, 1.034977, 1.053154, 1.070974, 1.086555,
  1.088797, 1.090663, 1.088344, 1.078575, 1.070416, 1.059286, 1.049879, 1.042930,
  1.038224, 1.036278, 1.037084, 1.040494, 1.045905, 1.053731, 1.062783, 1.073173,
  1.084550, 1.090559, 1.097365, 1.098199, 1.098764, 1.096746, 1.091848, 1.088211,
  1.081708, 1.070200, 1.056161, 1.041650, 1.023454, 1.007774, 0.994074, 0.983891,
  0.976684, 0.969867, 0.965005, 0.959978, 0.953772, 0.937433, 0.918948, 0.897613,
  0.879046, 0.861164, 0.845851, 0.832889, 0.821315, 0.811104, 0.802655, 0.794814,
  0.788663, 0.783865, 0.779253, 0.776447, 0.775522, 0.775785, 0.776407, 0.778866,
  0.783167, 0.788259, 0.796883, 0.808517, 0.822506, 0.837212, 0.853231, 0.871925,
  0.892018, 0.914868, 0.940680, 0.969525, 1.002428, 1.038890, 1.077470, 1.117163,
  1.162619, 1.205113, 1.237855, 1.260595, 1.278269, 1.284487, 1.277782, 1.265675,
] as const;

export const KAN_TABLE_SIZE = KAN_G1_RADII.length;
export const KAN_G1_RADII_F32 = new Float32Array(KAN_G1_RADII);
export const KAN_G3_RADII_F32 = new Float32Array(KAN_G3_RADII);
export const KAN_G5_RADII_F32 = new Float32Array(KAN_G5_RADII);

interface KanHullVertex {
  x: number;
  y: number;
}

interface KanFieldSample {
  radius: number;
  dr: number;
  x: number;
  y: number;
}

export interface KanImplicitLocal {
  value: number;
  gx: number;
  gy: number;
  nx: number;
  ny: number;
  tx: number;
  ty: number;
  boundaryX: number;
  boundaryY: number;
  angle: number;
  gradientLength: number;
}

export interface KanProjectionLocal extends KanImplicitLocal {
  x: number;
  y: number;
  distance: number;
}

const KAN_G1_HULL = buildKanHull(KAN_G1_RADII);
const KAN_G3_HULL = buildKanHull(KAN_G3_RADII);
const KAN_G5_HULL = buildKanHull(KAN_G5_RADII);
const KAN_G1_SUPPORT = buildKanSupportTable(KAN_G1_HULL);
const KAN_G3_SUPPORT = buildKanSupportTable(KAN_G3_HULL);
const KAN_G5_SUPPORT = buildKanSupportTable(KAN_G5_HULL);
const KAN_G1_NORMAL = buildKanNormalTable(KAN_G1_HULL);
const KAN_G3_NORMAL = buildKanNormalTable(KAN_G3_HULL);
const KAN_G5_NORMAL = buildKanNormalTable(KAN_G5_HULL);
const KAN_G1_FIELD = buildKanFieldTable(KAN_G1_RADII);
const KAN_G3_FIELD = buildKanFieldTable(KAN_G3_RADII);
const KAN_G5_FIELD = buildKanFieldTable(KAN_G5_RADII);
const KAN_G1_BOUNDARY_SUPPORT = buildKanBoundarySupportTable(KAN_G1_FIELD);
const KAN_G3_BOUNDARY_SUPPORT = buildKanBoundarySupportTable(KAN_G3_FIELD);
const KAN_G5_BOUNDARY_SUPPORT = buildKanBoundarySupportTable(KAN_G5_FIELD);

export function isKanParticleShape(shape: string) {
  return shape === 'kan-g1' || shape === 'kan-g3' || shape === 'kan-g5';
}

export function kanShapeParameter(shape: string) {
  if (shape === 'kan-g3') return 3;
  if (shape === 'kan-g5') return 5;
  return 1;
}

export function kanShapeIdFromParameter(value: number): KanShapeId {
  if (value >= 4) return 5;
  if (value >= 2) return 3;
  return 1;
}

export function kanRadiiFromParameter(value: number): readonly number[] {
  const id = kanShapeIdFromParameter(value);
  if (id === 3) return KAN_G3_RADII;
  if (id === 5) return KAN_G5_RADII;
  return KAN_G1_RADII;
}

function kanHullFromParameter(value: number): readonly KanHullVertex[] {
  const id = kanShapeIdFromParameter(value);
  if (id === 3) return KAN_G3_HULL;
  if (id === 5) return KAN_G5_HULL;
  return KAN_G1_HULL;
}

function kanSupportTableFromParameter(value: number) {
  const id = kanShapeIdFromParameter(value);
  if (id === 3) return KAN_G3_SUPPORT;
  if (id === 5) return KAN_G5_SUPPORT;
  return KAN_G1_SUPPORT;
}

function kanNormalTableFromParameter(value: number) {
  const id = kanShapeIdFromParameter(value);
  if (id === 3) return KAN_G3_NORMAL;
  if (id === 5) return KAN_G5_NORMAL;
  return KAN_G1_NORMAL;
}

function kanFieldTableFromParameter(value: number) {
  const id = kanShapeIdFromParameter(value);
  if (id === 3) return KAN_G3_FIELD;
  if (id === 5) return KAN_G5_FIELD;
  return KAN_G1_FIELD;
}

function kanBoundarySupportTableFromParameter(value: number) {
  const id = kanShapeIdFromParameter(value);
  if (id === 3) return KAN_G3_BOUNDARY_SUPPORT;
  if (id === 5) return KAN_G5_BOUNDARY_SUPPORT;
  return KAN_G1_BOUNDARY_SUPPORT;
}

export function kanRadiusAtAngle(value: number, angle: number) {
  const radii = kanRadiiFromParameter(value);
  const n = radii.length;
  const wrapped = ((angle % TWO_PI) + TWO_PI) % TWO_PI;
  const pos = (wrapped / TWO_PI) * n;
  const i0 = Math.floor(pos) % n;
  const i1 = (i0 + 1) % n;
  const frac = pos - Math.floor(pos);
  return radii[i0] * (1 - frac) + radii[i1] * frac;
}

export function kanPointLocal(value: number, angle: number, a: number, b: number) {
  const radius = kanRadiusAtAngle(value, angle);
  return {
    lx: a * radius * Math.cos(angle),
    ly: b * radius * Math.sin(angle),
  };
}

export function kanBoundarySupportPointLocal(value: number, dirx: number, diry: number, a: number, b: number) {
  const entry = sampleSupportTable(kanBoundarySupportTableFromParameter(value), Math.atan2(b * diry, a * dirx));
  return { lx: a * entry.x, ly: b * entry.y };
}

export function kanSupportPointLocal(value: number, dirx: number, diry: number, a: number, b: number) {
  const entry = sampleSupportTable(kanSupportTableFromParameter(value), Math.atan2(b * diry, a * dirx));
  return { lx: a * entry.x, ly: b * entry.y };
}

export function kanNormalLocal(value: number, lx: number, ly: number, a: number, b: number) {
  const angle = Math.atan2(ly / Math.max(1e-12, b), lx / Math.max(1e-12, a));
  const entry = sampleSupportTable(kanNormalTableFromParameter(value), angle);
  let bestNx = entry.x / Math.max(1e-12, a);
  let bestNy = entry.y / Math.max(1e-12, b);
  const gl = Math.hypot(bestNx, bestNy);
  if (!Number.isFinite(gl) || gl <= 1e-12) {
    const fallback = Math.hypot(lx, ly) || 1;
    return { x: lx / fallback, y: ly / fallback };
  }
  return { x: bestNx / gl, y: bestNy / gl };
}

export function kanImplicitLocal(value: number, lx: number, ly: number, a: number, b: number): KanImplicitLocal {
  const invA = 1 / Math.max(1e-12, a);
  const invB = 1 / Math.max(1e-12, b);
  const ux = lx * invA;
  const uy = ly * invB;
  let rho = Math.hypot(ux, uy);
  let angle = Math.atan2(uy, ux);
  if (rho <= 1e-12) {
    rho = 1e-12;
    angle = 0;
  }

  const field = sampleKanField(kanFieldTableFromParameter(value), angle);
  const cos = Math.cos(angle);
  const sin = Math.sin(angle);
  const invRho = 1 / Math.max(1e-12, rho);
  const invRho2 = invRho * invRho;
  const dThetaDx = -uy * invRho2;
  const dThetaDy = ux * invRho2;
  const dRhoDx = ux * invRho;
  const dRhoDy = uy * invRho;
  const gradUx = field.dr * dThetaDx - dRhoDx;
  const gradUy = field.dr * dThetaDy - dRhoDy;
  const gx = gradUx * invA;
  const gy = gradUy * invB;
  const gl = Math.hypot(gx, gy);
  let nx = cos;
  let ny = sin;
  if (Number.isFinite(gl) && gl > 1e-12) {
    nx = -gx / gl;
    ny = -gy / gl;
  }
  const nl = Math.hypot(nx, ny) || 1;
  nx /= nl;
  ny /= nl;
  return {
    value: field.radius - rho,
    gx,
    gy,
    nx,
    ny,
    tx: -ny,
    ty: nx,
    boundaryX: a * field.radius * cos,
    boundaryY: b * field.radius * sin,
    angle,
    gradientLength: Math.max(0, gl),
  };
}

export function kanProjectLocal(value: number, lx: number, ly: number, a: number, b: number): KanProjectionLocal {
  const radial = kanImplicitLocal(value, lx, ly, a, b);
  let qx = lx;
  let qy = ly;
  let sample = radial;
  for (let iter = 0; iter < KAN_PROJECTION_ITERS; iter++) {
    const g2 = sample.gx * sample.gx + sample.gy * sample.gy;
    if (!Number.isFinite(g2) || g2 <= 1e-18 || Math.abs(sample.value) <= 1e-5) break;
    const step = sample.value / g2;
    const nextX = qx - step * sample.gx;
    const nextY = qy - step * sample.gy;
    if (!Number.isFinite(nextX) || !Number.isFinite(nextY)) break;
    qx = nextX;
    qy = nextY;
    sample = kanImplicitLocal(value, qx, qy, a, b);
  }

  if (Math.abs(sample.value) > Math.abs(radial.value) || !Number.isFinite(qx) || !Number.isFinite(qy)) {
    qx = radial.boundaryX;
    qy = radial.boundaryY;
    sample = kanImplicitLocal(value, qx, qy, a, b);
  }
  return {
    ...sample,
    value: radial.value,
    x: qx,
    y: qy,
    distance: Math.hypot(lx - qx, ly - qy),
  };
}

function buildKanFieldTable(radii: readonly number[]) {
  const highRes = Array.from({ length: KAN_CONTACT_SAMPLES }, (_, index) => {
    const angle = (TWO_PI * index) / KAN_CONTACT_SAMPLES;
    return radiusFromTable(radii, angle);
  });
  const derivativeRadii = smoothCircularRadii(smoothCircularRadii(highRes));
  const dTheta = TWO_PI / KAN_CONTACT_SAMPLES;
  return highRes.map((radius, index) => {
    const prev = derivativeRadii[(index + KAN_CONTACT_SAMPLES - 1) % KAN_CONTACT_SAMPLES];
    const next = derivativeRadii[(index + 1) % KAN_CONTACT_SAMPLES];
    const angle = (TWO_PI * index) / KAN_CONTACT_SAMPLES;
    return {
      radius,
      dr: (next - prev) / (2 * dTheta),
      x: radius * Math.cos(angle),
      y: radius * Math.sin(angle),
    };
  });
}

function buildKanBoundarySupportTable(field: readonly KanFieldSample[]) {
  const table = Array.from({ length: KAN_CONTACT_SAMPLES }, (_, index) => {
    const angle = (TWO_PI * index) / KAN_CONTACT_SAMPLES;
    const dirx = Math.cos(angle);
    const diry = Math.sin(angle);
    let bestDot = -Infinity;
    let best = field[0];
    for (const sample of field) {
      const dot = sample.x * dirx + sample.y * diry;
      if (dot > bestDot) {
        bestDot = dot;
        best = sample;
      }
    }
    return { x: best.x, y: best.y };
  });
  return smoothPointTable(table);
}

function sampleKanField(table: readonly KanFieldSample[], angle: number) {
  const n = table.length;
  const wrapped = ((angle % TWO_PI) + TWO_PI) % TWO_PI;
  const pos = (wrapped / TWO_PI) * n;
  const i0 = Math.floor(pos) % n;
  const i1 = (i0 + 1) % n;
  const frac = pos - Math.floor(pos);
  return {
    radius: table[i0].radius * (1 - frac) + table[i1].radius * frac,
    dr: table[i0].dr * (1 - frac) + table[i1].dr * frac,
    x: table[i0].x * (1 - frac) + table[i1].x * frac,
    y: table[i0].y * (1 - frac) + table[i1].y * frac,
  };
}

function buildKanHull(radii: readonly number[]) {
  const smoothed = smoothCircularRadii(smoothCircularRadii(radii));
  const points = Array.from({ length: KAN_CONTACT_SAMPLES }, (_, index) => {
    const angle = (TWO_PI * index) / KAN_CONTACT_SAMPLES;
    const radius = radiusFromTable(smoothed, angle);
    return { x: radius * Math.cos(angle), y: radius * Math.sin(angle) };
  });
  points.sort((a, b) => (a.x === b.x ? a.y - b.y : a.x - b.x));

  const lower: KanHullVertex[] = [];
  for (const point of points) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], point) <= 0) lower.pop();
    lower.push(point);
  }

  const upper: KanHullVertex[] = [];
  for (let i = points.length - 1; i >= 0; i--) {
    const point = points[i];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], point) <= 0) upper.pop();
    upper.push(point);
  }

  const hull = lower.slice(0, -1).concat(upper.slice(0, -1));
  if (signedArea(hull) < 0) hull.reverse();
  return hull;
}

function buildKanSupportTable(hull: readonly KanHullVertex[]) {
  const table = Array.from({ length: KAN_CONTACT_SAMPLES }, (_, index) => {
    const angle = (TWO_PI * index) / KAN_CONTACT_SAMPLES;
    return supportFromHull(hull, Math.cos(angle), Math.sin(angle));
  });
  return smoothPointTable(table);
}

function buildKanNormalTable(hull: readonly KanHullVertex[]) {
  const table = Array.from({ length: KAN_CONTACT_SAMPLES }, (_, index) => {
    const angle = (TWO_PI * index) / KAN_CONTACT_SAMPLES;
    const point = { x: Math.cos(angle), y: Math.sin(angle) };
    return normalFromHull(hull, point.x, point.y);
  });
  return smoothNormalTable(table);
}

function supportFromHull(hull: readonly KanHullVertex[], dirx: number, diry: number) {
  let bestDot = -Infinity;
  let bestX = 1;
  let bestY = 0;
  for (const vertex of hull) {
    const dot = vertex.x * dirx + vertex.y * diry;
    if (dot > bestDot) {
      bestDot = dot;
      bestX = vertex.x;
      bestY = vertex.y;
    }
  }

  let wx = 0;
  let wy = 0;
  let weightSum = 0;
  const tolerance = 2e-4;
  for (const vertex of hull) {
    const gap = bestDot - (vertex.x * dirx + vertex.y * diry);
    if (gap <= tolerance) {
      const weight = 1 - gap / tolerance;
      wx += vertex.x * weight;
      wy += vertex.y * weight;
      weightSum += weight;
    }
  }
  if (weightSum > 1e-12) return { x: wx / weightSum, y: wy / weightSum };
  return { x: bestX, y: bestY };
}

function normalFromHull(hull: readonly KanHullVertex[], lx: number, ly: number) {
  let bestDistance = Infinity;
  let bestEdge = 0;
  let bestT = 0;
  for (let i = 0; i < hull.length; i++) {
    const p = hull[i];
    const q = hull[(i + 1) % hull.length];
    const ex = q.x - p.x;
    const ey = q.y - p.y;
    const len2 = Math.max(1e-12, ex * ex + ey * ey);
    const t = Math.min(1, Math.max(0, ((lx - p.x) * ex + (ly - p.y) * ey) / len2));
    const cx = p.x + t * ex;
    const cy = p.y + t * ey;
    const dx = lx - cx;
    const dy = ly - cy;
    const distance = dx * dx + dy * dy;
    if (distance < bestDistance) {
      bestDistance = distance;
      bestEdge = i;
      bestT = t;
    }
  }

  const current = edgeNormal(hull, bestEdge, 1, 1);
  const neighbor = bestT < 0.5
    ? edgeNormal(hull, bestEdge - 1, 1, 1)
    : edgeNormal(hull, bestEdge + 1, 1, 1);
  const blend = 0.35 * Math.abs(bestT - 0.5) * 2;
  let nx = current.x * (1 - blend) + neighbor.x * blend;
  let ny = current.y * (1 - blend) + neighbor.y * blend;
  if (nx * lx + ny * ly < 0) {
    nx = -nx;
    ny = -ny;
  }
  const nl = Math.hypot(nx, ny) || 1;
  return { x: nx / nl, y: ny / nl };
}

function sampleSupportTable(table: readonly KanHullVertex[], angle: number) {
  const n = table.length;
  const wrapped = ((angle % TWO_PI) + TWO_PI) % TWO_PI;
  const pos = (wrapped / TWO_PI) * n;
  const i0 = Math.floor(pos) % n;
  const i1 = (i0 + 1) % n;
  const frac = pos - Math.floor(pos);
  return {
    x: table[i0].x * (1 - frac) + table[i1].x * frac,
    y: table[i0].y * (1 - frac) + table[i1].y * frac,
  };
}

function smoothPointTable(table: readonly KanHullVertex[]) {
  const n = table.length;
  return table.map((point, index) => {
    const prev = table[(index + n - 1) % n];
    const next = table[(index + 1) % n];
    return {
      x: 0.2 * prev.x + 0.6 * point.x + 0.2 * next.x,
      y: 0.2 * prev.y + 0.6 * point.y + 0.2 * next.y,
    };
  });
}

function smoothNormalTable(table: readonly KanHullVertex[]) {
  const n = table.length;
  return table.map((point, index) => {
    const prev = table[(index + n - 1) % n];
    const next = table[(index + 1) % n];
    const x = 0.2 * prev.x + 0.6 * point.x + 0.2 * next.x;
    const y = 0.2 * prev.y + 0.6 * point.y + 0.2 * next.y;
    const len = Math.hypot(x, y) || 1;
    return { x: x / len, y: y / len };
  });
}

function smoothCircularRadii(radii: readonly number[]) {
  const n = radii.length;
  const result = new Array<number>(n);
  for (let i = 0; i < n; i++) {
    result[i] = (
      radii[(i + n - 2) % n] +
      2 * radii[(i + n - 1) % n] +
      4 * radii[i] +
      2 * radii[(i + 1) % n] +
      radii[(i + 2) % n]
    ) / 10;
  }
  return result;
}

function radiusFromTable(radii: readonly number[], angle: number) {
  const n = radii.length;
  const wrapped = ((angle % TWO_PI) + TWO_PI) % TWO_PI;
  const pos = (wrapped / TWO_PI) * n;
  const i0 = Math.floor(pos) % n;
  const i1 = (i0 + 1) % n;
  const frac = pos - Math.floor(pos);
  return radii[i0] * (1 - frac) + radii[i1] * frac;
}

function edgeNormal(points: readonly KanHullVertex[], edgeIndex: number, a: number, b: number) {
  const n = points.length;
  const p = points[((edgeIndex % n) + n) % n];
  const q = points[(((edgeIndex + 1) % n) + n) % n];
  const ex = a * (q.x - p.x);
  const ey = b * (q.y - p.y);
  const nx = ey;
  const ny = -ex;
  const len = Math.hypot(nx, ny) || 1;
  return { x: nx / len, y: ny / len };
}

function cross(a: KanHullVertex, b: KanHullVertex, c: KanHullVertex) {
  return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}

function signedArea(points: readonly KanHullVertex[]) {
  let area = 0;
  for (let i = 0; i < points.length; i++) {
    const p = points[i];
    const q = points[(i + 1) % points.length];
    area += p.x * q.y - q.x * p.y;
  }
  return 0.5 * area;
}
