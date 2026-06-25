import { kanNormalLocal, kanPointLocal } from './kan-shapes';

const PARTICLE_SHAPE_SPHERE = 0;
const PARTICLE_SHAPE_ELLIPSE = 1;
const PARTICLE_SHAPE_SUPERELLIPSE = 2;
const PARTICLE_SHAPE_POLYGON = 3;
const PARTICLE_SHAPE_KAN = 4;

export type ShapeModel = 'sphere' | 'ellipse' | 'superellipse' | 'polygon' | 'kan-radial' | 'sampled-sdf';

export interface LevelSetSample {
  distance: number;
  nx: number;
  ny: number;
}

export interface ShapeSDFInput {
  shape: number;
  a: number;
  b: number;
  theta: number;
  superellipsePower: number;
}

export interface NarrowBandSample {
  x: number;
  y: number;
  distance: number;
  nx: number;
  ny: number;
}

export function shapeModelFromCode(shape: number): ShapeModel {
  if (shape === PARTICLE_SHAPE_SPHERE) return 'sphere';
  if (shape === PARTICLE_SHAPE_SUPERELLIPSE) return 'superellipse';
  if (shape === PARTICLE_SHAPE_POLYGON) return 'polygon';
  if (shape === PARTICLE_SHAPE_KAN) return 'kan-radial';
  if (shape === PARTICLE_SHAPE_ELLIPSE) return 'ellipse';
  return 'sampled-sdf';
}

export function sampleShapeSDFLocal(shape: ShapeSDFInput, lx: number, ly: number): LevelSetSample {
  const a = Math.max(1e-6, shape.a);
  const b = Math.max(1e-6, shape.b);
  if (shape.shape === PARTICLE_SHAPE_SPHERE) {
    const r = Math.sqrt(a * b);
    const d = Math.hypot(lx, ly);
    const inv = d > 1e-12 ? 1 / d : 1;
    return { distance: d - r, nx: lx * inv, ny: ly * inv };
  }
  if (shape.shape === PARTICLE_SHAPE_KAN) {
    const angle = Math.atan2(ly / b, lx / a);
    const boundary = kanPointLocal(shape.superellipsePower, angle, a, b);
    const pointRadius = Math.hypot(lx, ly);
    const boundaryRadius = Math.hypot(boundary.lx, boundary.ly);
    const normal = kanNormalLocal(shape.superellipsePower, boundary.lx, boundary.ly, a, b);
    return { distance: pointRadius - boundaryRadius, nx: normal.x, ny: normal.y };
  }

  const power = shape.shape === PARTICLE_SHAPE_SUPERELLIPSE ? clamp(shape.superellipsePower, 1.1, 8) : 2;
  const sx = lx / a;
  const sy = ly / b;
  const q = Math.pow(Math.abs(sx), power) + Math.pow(Math.abs(sy), power);
  const norm = Math.pow(Math.max(1e-18, q), 1 / power);
  const scaleRadius = Math.hypot(a * sx, b * sy) / Math.max(1e-9, norm);
  const radialDistance = Math.hypot(lx, ly) - scaleRadius;

  let gx = (Math.sign(sx) * Math.pow(Math.abs(sx), power - 1)) / a;
  let gy = (Math.sign(sy) * Math.pow(Math.abs(sy), power - 1)) / b;
  const gl = Math.hypot(gx, gy);
  if (gl > 1e-12) {
    gx /= gl;
    gy /= gl;
  } else {
    const dl = Math.hypot(lx, ly) || 1;
    gx = lx / dl;
    gy = ly / dl;
  }

  return { distance: radialDistance, nx: gx, ny: gy };
}

export function sampleShapeSDFWorld(shape: ShapeSDFInput, cx: number, cy: number, wx: number, wy: number): LevelSetSample {
  const c = Math.cos(shape.theta);
  const s = Math.sin(shape.theta);
  const dx = wx - cx;
  const dy = wy - cy;
  const lx = c * dx + s * dy;
  const ly = -s * dx + c * dy;
  const local = sampleShapeSDFLocal(shape, lx, ly);
  return {
    distance: local.distance,
    nx: c * local.nx - s * local.ny,
    ny: s * local.nx + c * local.ny,
  };
}

export function projectPointToShapeBoundary(
  shape: ShapeSDFInput,
  cx: number,
  cy: number,
  wx: number,
  wy: number,
): { x: number; y: number; nx: number; ny: number; distance: number } {
  const sample = sampleShapeSDFWorld(shape, cx, cy, wx, wy);
  return {
    x: wx - sample.nx * sample.distance,
    y: wy - sample.ny * sample.distance,
    nx: sample.nx,
    ny: sample.ny,
    distance: sample.distance,
  };
}

export function buildAnalyticNarrowBand(shape: ShapeSDFInput, samples = 96, band = 2): NarrowBandSample[] {
  const result: NarrowBandSample[] = [];
  const a = Math.max(1e-6, shape.a);
  const b = Math.max(1e-6, shape.b);
  const power = shape.shape === PARTICLE_SHAPE_SUPERELLIPSE ? clamp(shape.superellipsePower, 1.1, 8) : 2;
  for (let i = 0; i < samples; i++) {
    const t = (i / samples) * Math.PI * 2;
    const ct = Math.cos(t);
    const st = Math.sin(t);
    const point = shape.shape === PARTICLE_SHAPE_KAN
      ? kanPointLocal(shape.superellipsePower, t, a, b)
      : {
          lx: a * Math.sign(ct) * Math.pow(Math.abs(ct), 2 / power),
          ly: b * Math.sign(st) * Math.pow(Math.abs(st), 2 / power),
        };
    const lx = point.lx;
    const ly = point.ly;
    const normal = sampleShapeSDFLocal(shape, lx, ly);
    result.push({ x: lx - normal.nx * band, y: ly - normal.ny * band, distance: -band, nx: normal.nx, ny: normal.ny });
    result.push({ x: lx, y: ly, distance: 0, nx: normal.nx, ny: normal.ny });
    result.push({ x: lx + normal.nx * band, y: ly + normal.ny * band, distance: band, nx: normal.nx, ny: normal.ny });
  }
  return result;
}

function clamp(value: number, min: number, max: number) {
  return Math.min(max, Math.max(min, Number.isFinite(value) ? value : min));
}
