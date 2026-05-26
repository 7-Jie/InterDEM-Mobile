import type { DEMSim } from './sim';
import type { CFDView } from './cfd';

export interface ResolvedCFDSettings {
  enabled: boolean;
  cellSize: number;
  density: number;
  viscosity: number;
  relaxationTime: number;
  couplingStrength: number;
  boundaryVelocityX?: number;
  boundaryVelocityY?: number;
}

export interface ResolvedCFDDiagnostics {
  meanFluidSpeed: number;
  immersedSolidFraction: number;
  momentumExchangeX: number;
  momentumExchangeY: number;
}

const CX = [0, 1, 0, -1, 0, 1, -1, -1, 1];
const CY = [0, 0, 1, 0, -1, 1, 1, -1, -1];
const W = [4 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 36, 1 / 36, 1 / 36, 1 / 36];

export class ResolvedLBM2DSim {
  cols = 0;
  rows = 0;
  cell = 16;
  density = new Float32Array(0);
  u = new Float32Array(0);
  v = new Float32Array(0);
  solid = new Float32Array(0);
  private f = new Float32Array(0);
  private nextF = new Float32Array(0);
  private lastDiagnostics: ResolvedCFDDiagnostics = {
    meanFluidSpeed: 0,
    immersedSolidFraction: 0,
    momentumExchangeX: 0,
    momentumExchangeY: 0,
  };

  resize(width: number, height: number, cellSize: number) {
    const nextCell = Math.max(6, Math.round(cellSize));
    const cols = Math.max(4, Math.ceil(width / nextCell));
    const rows = Math.max(4, Math.ceil(height / nextCell));
    if (cols === this.cols && rows === this.rows && nextCell === this.cell) return;
    this.cols = cols;
    this.rows = rows;
    this.cell = nextCell;
    const count = cols * rows;
    this.density = new Float32Array(count);
    this.u = new Float32Array(count);
    this.v = new Float32Array(count);
    this.solid = new Float32Array(count);
    this.f = new Float32Array(count * 9);
    this.nextF = new Float32Array(count * 9);
    this.density.fill(1);
    for (let k = 0; k < count; k++) {
      for (let q = 0; q < 9; q++) this.f[k * 9 + q] = W[q];
    }
  }

  reset(width: number, height: number, cellSize: number) {
    this.resize(width, height, cellSize);
    this.density.fill(1);
    this.u.fill(0);
    this.v.fill(0);
    this.solid.fill(0);
    this.f.fill(0);
    this.nextF.fill(0);
    for (let k = 0; k < this.density.length; k++) {
      for (let q = 0; q < 9; q++) this.f[k * 9 + q] = W[q];
    }
    this.lastDiagnostics = {
      meanFluidSpeed: 0,
      immersedSolidFraction: 0,
      momentumExchangeX: 0,
      momentumExchangeY: 0,
    };
  }

  step(sim: DEMSim, settings: ResolvedCFDSettings, dt: number) {
    if (!settings.enabled) return;
    this.resize(sim.width, sim.height, settings.cellSize);
    this.depositImmersedParticles(sim);
    this.applyVelocityBoundary(settings);
    const tau = Math.max(0.501, settings.relaxationTime || 0.5 + 3 * Math.max(0, settings.viscosity) * dt);
    const omega = 1 / tau;
    this.collideAndStream(omega);
    this.applyParticleMomentumExchange(sim, settings, dt);
    this.computeDiagnostics();
  }

  diagnostics(): ResolvedCFDDiagnostics {
    return this.lastDiagnostics;
  }

  draw(ctx: CanvasRenderingContext2D, view: CFDView, opacity: number) {
    if (view === 'none' || this.cols <= 0 || this.rows <= 0) return;
    ctx.save();
    ctx.globalAlpha = Math.min(1, Math.max(0, opacity));
    if (view === 'vectors') {
      this.drawVectors(ctx);
    } else {
      this.drawCells(ctx, view);
    }
    ctx.restore();
  }

  private collideAndStream(omega: number) {
    this.nextF.fill(0);
    for (let j = 0; j < this.rows; j++) {
      for (let i = 0; i < this.cols; i++) {
        const k = this.idx(i, j);
        let rho = 0;
        let ux = 0;
        let uy = 0;
        for (let q = 0; q < 9; q++) {
          const fq = this.f[k * 9 + q];
          rho += fq;
          ux += fq * CX[q];
          uy += fq * CY[q];
        }
        rho = Math.max(1e-6, rho);
        ux /= rho;
        uy /= rho;
        const solid = this.solid[k];
        ux *= 1 - solid;
        uy *= 1 - solid;
        this.density[k] = rho;
        this.u[k] = ux;
        this.v[k] = uy;

        for (let q = 0; q < 9; q++) {
          const cu = 3 * (CX[q] * ux + CY[q] * uy);
          const feq = W[q] * rho * (1 + cu + 0.5 * cu * cu - 1.5 * (ux * ux + uy * uy));
          const relaxed = this.f[k * 9 + q] + omega * (feq - this.f[k * 9 + q]);
          const ni = i + CX[q];
          const nj = j + CY[q];
          if (solid > 0.6 || ni < 0 || ni >= this.cols || nj < 0 || nj >= this.rows) {
            this.nextF[k * 9 + opposite(q)] += relaxed;
          } else {
            this.nextF[this.idx(ni, nj) * 9 + q] += relaxed;
          }
        }
      }
    }
    this.f.set(this.nextF);
  }

  private depositImmersedParticles(sim: DEMSim) {
    this.solid.fill(0);
    for (let p = 0; p < sim.n; p++) {
      const radius = Math.max(sim.a[p], sim.b[p]);
      const minI = clampInt(Math.floor((sim.x[p] - radius) / this.cell), 0, this.cols - 1);
      const maxI = clampInt(Math.floor((sim.x[p] + radius) / this.cell), 0, this.cols - 1);
      const minJ = clampInt(Math.floor((sim.y[p] - radius) / this.cell), 0, this.rows - 1);
      const maxJ = clampInt(Math.floor((sim.y[p] + radius) / this.cell), 0, this.rows - 1);
      for (let j = minJ; j <= maxJ; j++) {
        for (let i = minI; i <= maxI; i++) {
          const x = (i + 0.5) * this.cell;
          const y = (j + 0.5) * this.cell;
          const dx = (x - sim.x[p]) / Math.max(1e-6, sim.a[p]);
          const dy = (y - sim.y[p]) / Math.max(1e-6, sim.b[p]);
          const phi = dx * dx + dy * dy;
          if (phi <= 1) this.solid[this.idx(i, j)] = 1;
          else if (phi <= 1.35) this.solid[this.idx(i, j)] = Math.max(this.solid[this.idx(i, j)], 1.35 - phi);
        }
      }
    }
  }

  private applyVelocityBoundary(settings: ResolvedCFDSettings) {
    const ux = settings.boundaryVelocityX ?? 0;
    const uy = settings.boundaryVelocityY ?? 0;
    if (Math.abs(ux) + Math.abs(uy) <= 1e-12) return;
    const latticeUx = clamp(ux, -0.08, 0.08);
    const latticeUy = clamp(uy, -0.08, 0.08);
    for (let j = 0; j < this.rows; j++) {
      this.setEquilibriumCell(0, j, latticeUx, latticeUy);
      this.setEquilibriumCell(this.cols - 1, j, latticeUx, latticeUy);
    }
    for (let i = 0; i < this.cols; i++) {
      this.setEquilibriumCell(i, 0, latticeUx, latticeUy);
      this.setEquilibriumCell(i, this.rows - 1, latticeUx, latticeUy);
    }
  }

  private setEquilibriumCell(i: number, j: number, ux: number, uy: number) {
    const k = this.idx(i, j);
    const rho = Math.max(1e-6, this.density[k] || 1);
    this.u[k] = ux;
    this.v[k] = uy;
    for (let q = 0; q < 9; q++) {
      const cu = 3 * (CX[q] * ux + CY[q] * uy);
      this.f[k * 9 + q] = W[q] * rho * (1 + cu + 0.5 * cu * cu - 1.5 * (ux * ux + uy * uy));
    }
  }


  private applyParticleMomentumExchange(sim: DEMSim, settings: ResolvedCFDSettings, dt: number) {
    const strength = Math.max(0, settings.couplingStrength);
    let mx = 0;
    let my = 0;
    if (strength <= 0) {
      this.lastDiagnostics.momentumExchangeX = 0;
      this.lastDiagnostics.momentumExchangeY = 0;
      return;
    }
    for (let p = 0; p < sim.n; p++) {
      const k = this.idx(clampInt(Math.floor(sim.x[p] / this.cell), 0, this.cols - 1), clampInt(Math.floor(sim.y[p] / this.cell), 0, this.rows - 1));
      const relU = this.u[k] * this.cell / Math.max(1e-6, dt) - sim.vx[p];
      const relV = this.v[k] * this.cell / Math.max(1e-6, dt) - sim.vy[p];
      const area = Math.PI * sim.a[p] * sim.b[p];
      const coeff = Math.min(0.25, strength * area / Math.max(1e-6, sim.m[p]) * dt * 0.002);
      const dvx = relU * coeff;
      const dvy = relV * coeff;
      sim.vx[p] += dvx;
      sim.vy[p] += dvy;
      mx -= dvx * sim.m[p];
      my -= dvy * sim.m[p];
    }
    this.lastDiagnostics.momentumExchangeX = mx;
    this.lastDiagnostics.momentumExchangeY = my;
  }

  private computeDiagnostics() {
    let speed = 0;
    let solid = 0;
    const count = Math.max(1, this.u.length);
    for (let k = 0; k < this.u.length; k++) {
      speed += Math.hypot(this.u[k], this.v[k]);
      solid += this.solid[k];
    }
    this.lastDiagnostics.meanFluidSpeed = speed / count;
    this.lastDiagnostics.immersedSolidFraction = solid / count;
  }

  private drawCells(ctx: CanvasRenderingContext2D, view: Exclude<CFDView, 'none' | 'vectors'>) {
    let maxSpeed = 1e-6;
    let maxDensityDeviation = 1e-6;
    for (let k = 0; k < this.u.length; k++) {
      maxSpeed = Math.max(maxSpeed, Math.hypot(this.u[k], this.v[k]));
      maxDensityDeviation = Math.max(maxDensityDeviation, Math.abs(this.density[k] - 1));
    }
    for (let j = 0; j < this.rows; j++) {
      for (let i = 0; i < this.cols; i++) {
        const k = this.idx(i, j);
        const speed = Math.hypot(this.u[k], this.v[k]) / maxSpeed;
        const value =
          view === 'solid'
            ? this.solid[k]
            : view === 'pressure'
              ? 0.5 + 0.5 * ((this.density[k] - 1) / maxDensityDeviation)
              : speed;
        ctx.fillStyle = resolvedColorRamp(Math.min(1, Math.max(0, value)), view);
        ctx.fillRect(i * this.cell, j * this.cell, this.cell + 1, this.cell + 1);
      }
    }
  }

  private drawVectors(ctx: CanvasRenderingContext2D) {
    ctx.strokeStyle = 'rgba(45, 190, 190, 0.9)';
    ctx.lineWidth = 1.2;
    const skip = Math.max(1, Math.ceil(22 / this.cell));
    for (let j = 0; j < this.rows; j += skip) {
      for (let i = 0; i < this.cols; i += skip) {
        const k = this.idx(i, j);
        if (this.solid[k] > 0.75) continue;
        const len = Math.hypot(this.u[k], this.v[k]);
        if (len < 1e-8) continue;
        const x = (i + 0.5) * this.cell;
        const y = (j + 0.5) * this.cell;
        const scale = Math.min(16, Math.max(4, len * this.cell * 10));
        const dx = (this.u[k] / len) * scale;
        const dy = (this.v[k] / len) * scale;
        ctx.beginPath();
        ctx.moveTo(x - dx * 0.5, y - dy * 0.5);
        ctx.lineTo(x + dx * 0.5, y + dy * 0.5);
        ctx.stroke();
      }
    }
  }

  private idx(i: number, j: number) {
    return j * this.cols + i;
  }
}

function opposite(q: number) {
  return [0, 3, 4, 1, 2, 7, 8, 5, 6][q];
}

function clampInt(value: number, min: number, max: number) {
  return Math.min(max, Math.max(min, value));
}

function clamp(value: number, min: number, max: number) {
  return Math.min(max, Math.max(min, Number.isFinite(value) ? value : 0));
}

function resolvedColorRamp(value: number, view: Exclude<CFDView, 'none' | 'vectors'>) {
  if (view === 'solid') return `rgba(210, ${Math.round(150 - 70 * value)}, 55, ${0.12 + 0.58 * value})`;
  if (view === 'pressure') return `rgba(${Math.round(35 + 210 * value)}, ${Math.round(120 + 70 * (1 - value))}, ${Math.round(170 - 110 * value)}, 0.62)`;
  if (view === 'vof') return `rgba(${Math.round(45 + 70 * value)}, ${Math.round(130 + 80 * value)}, 190, ${0.18 + 0.48 * value})`;
  return `rgba(${Math.round(20 + 50 * value)}, ${Math.round(115 + 120 * value)}, ${Math.round(145 + 80 * (1 - value))}, ${0.18 + 0.58 * value})`;
}
