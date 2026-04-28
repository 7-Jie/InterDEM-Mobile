import type { DEMSim } from './sim';

export type CFDView = 'none' | 'vof' | 'speed' | 'pressure' | 'solid' | 'vectors';

export interface CFDSettings {
  enabled: boolean;
  view: CFDView;
  opacity: number;
  gridSize: number;
  density: number;
  viscosity: number;
  drag: number;
  waterLevel: number;
  inletSpeed: number;
}

interface Sample {
  u: number;
  v: number;
  alpha: number;
}

export class CFDVOFSim {
  cols = 0;
  rows = 0;
  cell = 24;
  width = 1;
  height = 1;
  u = new Float32Array(0);
  v = new Float32Array(0);
  alpha = new Float32Array(0);
  pressure = new Float32Array(0);
  solid = new Float32Array(0);
  private nextU = new Float32Array(0);
  private nextV = new Float32Array(0);
  private nextAlpha = new Float32Array(0);
  private impulseU = new Float32Array(0);
  private impulseV = new Float32Array(0);
  private waterLevel = -1;

  resize(width: number, height: number, gridSize: number, waterLevel: number) {
    const nextCell = Math.max(8, Math.round(gridSize));
    const cols = Math.max(2, Math.ceil(width / nextCell));
    const rows = Math.max(2, Math.ceil(height / nextCell));
    if (cols === this.cols && rows === this.rows && nextCell === this.cell && width === this.width && height === this.height) {
      if (Math.abs(waterLevel - this.waterLevel) > 1e-6) this.resetVOF(waterLevel);
      return;
    }

    this.cols = cols;
    this.rows = rows;
    this.cell = nextCell;
    this.width = width;
    this.height = height;
    const count = cols * rows;
    this.u = new Float32Array(count);
    this.v = new Float32Array(count);
    this.alpha = new Float32Array(count);
    this.pressure = new Float32Array(count);
    this.solid = new Float32Array(count);
    this.nextU = new Float32Array(count);
    this.nextV = new Float32Array(count);
    this.nextAlpha = new Float32Array(count);
    this.impulseU = new Float32Array(count);
    this.impulseV = new Float32Array(count);
    this.resetVOF(waterLevel);
  }

  resetVOF(waterLevel: number) {
    this.waterLevel = waterLevel;
    const interfaceY = this.height * (1 - clamp01(waterLevel));
    for (let j = 0; j < this.rows; j++) {
      const y = (j + 0.5) * this.cell;
      const band = Math.max(1, this.cell);
      const fill = clamp01((y - interfaceY + band) / (2 * band));
      for (let i = 0; i < this.cols; i++) this.alpha[this.idx(i, j)] = fill;
    }
  }

  step(sim: DEMSim, settings: CFDSettings, dt: number) {
    if (!settings.enabled) return;
    this.resize(sim.width, sim.height, settings.gridSize, settings.waterLevel);
    const safeDt = Math.min(1 / 30, Math.max(1e-5, dt));
    this.depositSolid(sim);
    this.applyParticleDrag(sim, settings, safeDt);
    this.advanceFluid(settings, safeDt);
  }

  draw(ctx: CanvasRenderingContext2D, settings: CFDSettings) {
    if (!settings.enabled || settings.view === 'none' || this.cols <= 0 || this.rows <= 0) return;
    ctx.save();
    ctx.globalAlpha = clamp01(settings.opacity);
    if (settings.view === 'vectors') {
      this.drawVectors(ctx);
    } else {
      this.drawCells(ctx, settings.view);
    }
    ctx.restore();
  }

  stats() {
    let liquid = 0;
    let speed = 0;
    const count = Math.max(1, this.alpha.length);
    for (let i = 0; i < this.alpha.length; i++) {
      liquid += this.alpha[i];
      speed += Math.hypot(this.u[i], this.v[i]);
    }
    return {
      liquidFraction: liquid / count,
      meanSpeed: speed / count,
    };
  }

  private depositSolid(sim: DEMSim) {
    this.solid.fill(0);
    const cellArea = this.cell * this.cell;
    for (let p = 0; p < sim.n; p++) {
      const radius = Math.max(sim.a[p], sim.b[p]);
      const minI = clampInt(Math.floor((sim.x[p] - radius) / this.cell), 0, this.cols - 1);
      const maxI = clampInt(Math.floor((sim.x[p] + radius) / this.cell), 0, this.cols - 1);
      const minJ = clampInt(Math.floor((sim.y[p] - radius) / this.cell), 0, this.rows - 1);
      const maxJ = clampInt(Math.floor((sim.y[p] + radius) / this.cell), 0, this.rows - 1);
      const area = Math.PI * sim.a[p] * sim.b[p];
      const cells = Math.max(1, (maxI - minI + 1) * (maxJ - minJ + 1));
      const add = Math.min(0.85, area / Math.max(1e-6, cellArea * cells));
      for (let j = minJ; j <= maxJ; j++) {
        for (let i = minI; i <= maxI; i++) {
          const k = this.idx(i, j);
          this.solid[k] = Math.min(0.92, this.solid[k] + add);
        }
      }
    }
  }

  private applyParticleDrag(sim: DEMSim, settings: CFDSettings, dt: number) {
    this.impulseU.fill(0);
    this.impulseV.fill(0);
    const drag = Math.max(0, settings.drag);
    if (drag <= 0) return;

    for (let p = 0; p < sim.n; p++) {
      const sample = this.sample(sim.x[p], sim.y[p]);
      const liquid = sample.alpha;
      if (liquid <= 1e-4) continue;
      const relU = sample.u - sim.vx[p];
      const relV = sample.v - sim.vy[p];
      const area = Math.PI * sim.a[p] * sim.b[p];
      const coeff = Math.min(0.45, (drag * liquid * area * dt) / Math.max(1e-6, sim.m[p]));
      const dvx = relU * coeff;
      const dvy = relV * coeff;
      sim.vx[p] += dvx;
      sim.vy[p] += dvy;

      const i = clampInt(Math.floor(sim.x[p] / this.cell), 0, this.cols - 1);
      const j = clampInt(Math.floor(sim.y[p] / this.cell), 0, this.rows - 1);
      const k = this.idx(i, j);
      this.impulseU[k] -= dvx * sim.m[p] / Math.max(1e-6, settings.density * this.cell * this.cell);
      this.impulseV[k] -= dvy * sim.m[p] / Math.max(1e-6, settings.density * this.cell * this.cell);
    }
  }

  private advanceFluid(settings: CFDSettings, dt: number) {
    const visc = Math.max(0, settings.viscosity);
    const inlet = settings.inletSpeed;
    for (let j = 0; j < this.rows; j++) {
      for (let i = 0; i < this.cols; i++) {
        const k = this.idx(i, j);
        const solid = clamp01(this.solid[k]);
        const fluid = 1 - solid;
        const liquid = this.alpha[k];
        const lapU = this.laplacian(this.u, i, j);
        const lapV = this.laplacian(this.v, i, j);
        let u = this.u[k] + (visc * lapU + this.impulseU[k]) * dt;
        let v = this.v[k] + (visc * lapV + this.impulseV[k] + 0.12 * settings.density * liquid) * dt;
        u *= 1 / (1 + (0.25 + solid * 8) * dt);
        v *= 1 / (1 + (0.25 + solid * 8) * dt);
        if (i === 0 && inlet !== 0) u = inlet * liquid;
        this.nextU[k] = u * fluid;
        this.nextV[k] = v * fluid;
        this.pressure[k] = 0.5 * settings.density * (u * u + v * v) * liquid;
      }
    }

    for (let j = 0; j < this.rows; j++) {
      for (let i = 0; i < this.cols; i++) {
        const k = this.idx(i, j);
        const backX = (i + 0.5) * this.cell - this.nextU[k] * dt;
        const backY = (j + 0.5) * this.cell - this.nextV[k] * dt;
        const advected = this.sampleScalar(this.alpha, backX, backY);
        this.nextAlpha[k] = clamp01(advected);
      }
    }

    this.u.set(this.nextU);
    this.v.set(this.nextV);
    this.alpha.set(this.nextAlpha);
    this.enforceVOFBounds();
  }

  private enforceVOFBounds() {
    for (let i = 0; i < this.cols; i++) {
      this.alpha[this.idx(i, this.rows - 1)] = Math.max(this.alpha[this.idx(i, this.rows - 1)], 0.98);
    }
  }

  private drawCells(ctx: CanvasRenderingContext2D, view: Exclude<CFDView, 'none' | 'vectors'>) {
    let maxValue = 1;
    if (view === 'speed' || view === 'pressure') {
      maxValue = 1e-6;
      for (let k = 0; k < this.u.length; k++) {
        const value = view === 'speed' ? Math.hypot(this.u[k], this.v[k]) : this.pressure[k];
        maxValue = Math.max(maxValue, value);
      }
    }
    for (let j = 0; j < this.rows; j++) {
      for (let i = 0; i < this.cols; i++) {
        const k = this.idx(i, j);
        const value =
          view === 'vof'
            ? this.alpha[k]
            : view === 'solid'
              ? this.solid[k]
              : view === 'speed'
                ? Math.hypot(this.u[k], this.v[k]) / maxValue
                : this.pressure[k] / maxValue;
        ctx.fillStyle = colorRamp(clamp01(value), view);
        ctx.fillRect(i * this.cell, j * this.cell, this.cell + 1, this.cell + 1);
      }
    }
  }

  private drawVectors(ctx: CanvasRenderingContext2D) {
    ctx.strokeStyle = 'rgba(125, 229, 255, 0.86)';
    ctx.lineWidth = 1.25;
    const skip = Math.max(1, Math.ceil(22 / this.cell));
    for (let j = 0; j < this.rows; j += skip) {
      for (let i = 0; i < this.cols; i += skip) {
        const k = this.idx(i, j);
        if (this.alpha[k] < 0.05) continue;
        const x = (i + 0.5) * this.cell;
        const y = (j + 0.5) * this.cell;
        const scale = Math.min(16, 0.04 * Math.hypot(this.u[k], this.v[k]));
        const len = Math.hypot(this.u[k], this.v[k]);
        if (len < 1e-6) continue;
        const dx = (this.u[k] / len) * scale;
        const dy = (this.v[k] / len) * scale;
        ctx.beginPath();
        ctx.moveTo(x - dx * 0.5, y - dy * 0.5);
        ctx.lineTo(x + dx * 0.5, y + dy * 0.5);
        ctx.stroke();
      }
    }
  }

  private sample(x: number, y: number): Sample {
    return {
      u: this.sampleScalar(this.u, x, y),
      v: this.sampleScalar(this.v, x, y),
      alpha: this.sampleScalar(this.alpha, x, y),
    };
  }

  private sampleScalar(field: Float32Array, x: number, y: number) {
    const gx = clamp(x / this.cell - 0.5, 0, this.cols - 1);
    const gy = clamp(y / this.cell - 0.5, 0, this.rows - 1);
    const i0 = Math.floor(gx);
    const j0 = Math.floor(gy);
    const i1 = Math.min(this.cols - 1, i0 + 1);
    const j1 = Math.min(this.rows - 1, j0 + 1);
    const tx = gx - i0;
    const ty = gy - j0;
    const a = lerp(field[this.idx(i0, j0)], field[this.idx(i1, j0)], tx);
    const b = lerp(field[this.idx(i0, j1)], field[this.idx(i1, j1)], tx);
    return lerp(a, b, ty);
  }

  private laplacian(field: Float32Array, i: number, j: number) {
    const c = field[this.idx(i, j)];
    return (
      field[this.idx(Math.max(0, i - 1), j)] +
      field[this.idx(Math.min(this.cols - 1, i + 1), j)] +
      field[this.idx(i, Math.max(0, j - 1))] +
      field[this.idx(i, Math.min(this.rows - 1, j + 1))] -
      4 * c
    );
  }

  private idx(i: number, j: number) {
    return j * this.cols + i;
  }
}

function colorRamp(value: number, view: CFDView) {
  if (view === 'vof') {
    const a = 0.15 + 0.65 * value;
    return `rgba(${Math.round(35 + 35 * value)}, ${Math.round(90 + 80 * value)}, ${Math.round(155 + 90 * value)}, ${a})`;
  }
  if (view === 'solid') {
    return `rgba(255, ${Math.round(220 - 120 * value)}, 80, ${0.1 + 0.55 * value})`;
  }
  if (view === 'pressure') {
    return `rgba(${Math.round(30 + 220 * value)}, ${Math.round(70 + 60 * (1 - value))}, ${Math.round(180 - 120 * value)}, ${0.15 + 0.6 * value})`;
  }
  return `rgba(${Math.round(30 + 60 * value)}, ${Math.round(110 + 130 * value)}, ${Math.round(130 + 80 * (1 - value))}, ${0.12 + 0.58 * value})`;
}

function clamp01(value: number) {
  return Math.min(1, Math.max(0, Number.isFinite(value) ? value : 0));
}

function clamp(value: number, min: number, max: number) {
  return Math.min(max, Math.max(min, Number.isFinite(value) ? value : min));
}

function clampInt(value: number, min: number, max: number) {
  return Math.min(max, Math.max(min, value));
}

function lerp(a: number, b: number, t: number) {
  return a + (b - a) * t;
}
