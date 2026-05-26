import type { DEMSim } from './sim';

export type CFDView = 'none' | 'vof' | 'speed' | 'pressure' | 'solid' | 'vectors';
export type HydraulicBoundaryType = 'no-slip' | 'velocity-inlet' | 'velocity-outlet' | 'pressure-inlet' | 'pressure-outlet';
export type DomainSide = 'left' | 'right' | 'top' | 'bottom';
export type CFDSolverMode = 'vof-projection' | 'darcy-porous' | 'lbm-relaxation' | 'resolved-lbm2d';
export type CFDDragLaw = 'linear' | 'schiller-naumann' | 'wen-yu' | 'di-felice';

export interface HydraulicBoundaryCondition {
  type: HydraulicBoundaryType;
  value: number;
  dirX: number;
  dirY: number;
  alpha: number;
}

export interface GeometryHydraulicBoundary extends HydraulicBoundaryCondition {
  group: number;
  segments: Array<{ x0: number; y0: number; x1: number; y1: number }>;
}

export interface CFDSettings {
  enabled: boolean;
  vofEnabled: boolean;
  view: CFDView;
  opacity: number;
  gridSize: number;
  density: number;
  viscosity: number;
  drag: number;
  buoyancy: boolean;
  waterLevel: number;
  surfaceTension: number;
  interfaceSharpness: number;
  solverMode: CFDSolverMode;
  dragLaw: CFDDragLaw;
  pressureIterations: number;
  couplingStrength: number;
  gravityX: number;
  gravityY: number;
  domainBoundaries: Record<DomainSide, HydraulicBoundaryCondition>;
  geometryBoundaries: GeometryHydraulicBoundary[];
}

interface Sample {
  u: number;
  v: number;
  alpha: number;
}

export interface CFDModel {
  step(sim: DEMSim, settings: CFDSettings, dt: number): void;
  stats(): CFDDiagnostics;
}

export interface CFDDiagnostics {
  liquidFraction: number;
  meanSpeed: number;
  meanVoidage: number;
  maxDivergence: number;
  momentumExchangeX: number;
  momentumExchangeY: number;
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
  private divergence = new Float32Array(0);
  private waterLevel = -1;
  private diagnostics: CFDDiagnostics = {
    liquidFraction: 0,
    meanSpeed: 0,
    meanVoidage: 1,
    maxDivergence: 0,
    momentumExchangeX: 0,
    momentumExchangeY: 0,
  };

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
    this.divergence = new Float32Array(count);
    this.resetVOF(waterLevel);
  }

  resetVOF(waterLevel: number) {
    this.waterLevel = waterLevel;
    const interfaceY = this.height * (1 - clamp01(waterLevel));
    for (let j = 0; j < this.rows; j++) {
      const y = (j + 0.5) * this.cell;
      const band = Math.max(1, this.cell * 0.35);
      const fill = smoothstep(clamp01((y - interfaceY + band) / (2 * band)));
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
    if (!settings.vofEnabled) this.alpha.fill(1);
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
    let solid = 0;
    const count = Math.max(1, this.alpha.length);
    for (let i = 0; i < this.alpha.length; i++) {
      liquid += this.alpha[i];
      speed += Math.hypot(this.u[i], this.v[i]);
      solid += this.solid[i] ?? 0;
    }
    this.diagnostics.liquidFraction = liquid / count;
    this.diagnostics.meanSpeed = speed / count;
    this.diagnostics.meanVoidage = 1 - solid / count;
    return {
      liquidFraction: liquid / count,
      meanSpeed: speed / count,
      meanVoidage: this.diagnostics.meanVoidage,
      maxDivergence: this.diagnostics.maxDivergence,
      momentumExchangeX: this.diagnostics.momentumExchangeX,
      momentumExchangeY: this.diagnostics.momentumExchangeY,
    };
  }

  sampleAt(x: number, y: number) {
    return this.sample(x, y);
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
    let exchangeX = 0;
    let exchangeY = 0;
    const drag = Math.max(0, settings.drag);
    const couplingStrength = Math.max(0, settings.couplingStrength);

    for (let p = 0; p < sim.n; p++) {
      const sample = this.sample(sim.x[p], sim.y[p]);
      const liquid = settings.vofEnabled ? sample.alpha : 1;
      if (liquid <= 1e-4) continue;
      const area = Math.PI * sim.a[p] * sim.b[p];
      let dvx = 0;
      let dvy = 0;

      if (drag > 0) {
        const relU = sample.u - sim.vx[p];
        const relV = sample.v - sim.vy[p];
        const relSpeed = Math.hypot(relU, relV);
        const hydraulicDiameter = 2 * Math.sqrt(Math.max(1e-6, sim.a[p] * sim.b[p]));
        const reynolds = (relSpeed * hydraulicDiameter) / Math.max(1e-6, settings.viscosity);
        const voidage = clamp(1 - this.sampleScalar(this.solid, sim.x[p], sim.y[p]), 0.08, 1);
        const cd = dragCoefficient(settings.dragLaw, reynolds, voidage);
        const empiricalForce = 0.5 * settings.density * cd * area * relSpeed * relSpeed;
        const mass = Math.max(1e-6, sim.m[p]);
        const empiricalCoeff = relSpeed > 1e-6 ? (empiricalForce * dt * couplingStrength) / (mass * relSpeed) : 0;
        const legacyCoeff = (drag * liquid * area * dt) / mass;
        const coeff = Math.min(0.65, settings.dragLaw === 'linear' ? legacyCoeff : empiricalCoeff);
        dvx += relU * coeff;
        dvy += relV * coeff;
      }

      if (settings.buoyancy) {
        const displacedMass = settings.density * area * liquid;
        dvx += (-displacedMass * settings.gravityX * dt) / Math.max(1e-6, sim.m[p]);
        dvy += (-displacedMass * settings.gravityY * dt) / Math.max(1e-6, sim.m[p]);
      }

      if (Math.abs(dvx) + Math.abs(dvy) <= 1e-12) continue;
      sim.vx[p] += dvx;
      sim.vy[p] += dvy;

      const i = clampInt(Math.floor(sim.x[p] / this.cell), 0, this.cols - 1);
      const j = clampInt(Math.floor(sim.y[p] / this.cell), 0, this.rows - 1);
      const k = this.idx(i, j);
      this.impulseU[k] -= dvx * sim.m[p] / Math.max(1e-6, settings.density * this.cell * this.cell);
      this.impulseV[k] -= dvy * sim.m[p] / Math.max(1e-6, settings.density * this.cell * this.cell);
      exchangeX -= dvx * sim.m[p];
      exchangeY -= dvy * sim.m[p];
    }
    this.diagnostics.momentumExchangeX = exchangeX;
    this.diagnostics.momentumExchangeY = exchangeY;
  }

  private advanceFluid(settings: CFDSettings, dt: number) {
    const visc = Math.max(0, settings.viscosity);
    const sigma = Math.max(0, settings.surfaceTension);
    const porousDamping = settings.solverMode === 'darcy-porous' ? 14 : settings.solverMode === 'lbm-relaxation' ? 2.2 : 8;
    const relaxation = settings.solverMode === 'lbm-relaxation' ? 0.82 : 1;

    for (let j = 0; j < this.rows; j++) {
      for (let i = 0; i < this.cols; i++) {
        const k = this.idx(i, j);
        const solid = clamp01(this.solid[k]);
        const fluid = 1 - solid;
        const x = (i + 0.5) * this.cell;
        const y = (j + 0.5) * this.cell;
        const backX = x - this.u[k] * dt;
        const backY = y - this.v[k] * dt;
        let u = this.sampleScalar(this.u, backX, backY);
        let v = this.sampleScalar(this.v, backX, backY);
        const liquid = settings.vofEnabled ? this.alpha[k] : 1;
        const lapU = this.laplacian(this.u, i, j);
        const lapV = this.laplacian(this.v, i, j);
        const tension = settings.vofEnabled ? this.surfaceTensionForce(i, j) : { x: 0, y: 0 };
        u += (visc * lapU + this.impulseU[k] + sigma * tension.x / Math.max(0.1, settings.density) + settings.gravityX * liquid) * dt;
        v += (visc * lapV + this.impulseV[k] + sigma * tension.y / Math.max(0.1, settings.density) + settings.gravityY * liquid) * dt;
        u *= 1 / (1 + (0.25 + solid * porousDamping) * dt);
        v *= 1 / (1 + (0.25 + solid * porousDamping) * dt);
        this.nextU[k] = (u * fluid) * relaxation + this.u[k] * (1 - relaxation);
        this.nextV[k] = (v * fluid) * relaxation + this.v[k] * (1 - relaxation);
      }
    }

    this.u.set(this.nextU);
    this.v.set(this.nextV);
    this.applyHydraulicBoundaries(settings, false);
    this.project(settings, dt);
    this.applyHydraulicBoundaries(settings, false);

    if (!settings.vofEnabled) {
      this.alpha.fill(1);
      return;
    }

    for (let j = 0; j < this.rows; j++) {
      for (let i = 0; i < this.cols; i++) {
        const k = this.idx(i, j);
        const x = (i + 0.5) * this.cell;
        const y = (j + 0.5) * this.cell;
        const backX = x - this.u[k] * dt;
        const backY = y - this.v[k] * dt;
        const advected = this.sampleScalar(this.alpha, backX, backY);
        this.nextAlpha[k] = clamp01(advected);
      }
    }

    this.alpha.set(this.nextAlpha);
    this.sharpenInterface(settings.interfaceSharpness);
    this.applyHydraulicBoundaries(settings, true);
  }

  private sharpenInterface(strength: number) {
    const amount = clamp(strength, 0, 1);
    if (amount <= 0) return;
    for (let pass = 0; pass < 2; pass++) {
      for (let k = 0; k < this.alpha.length; k++) {
        const a = this.alpha[k];
        this.alpha[k] = clamp01(a + (a - 0.5) * a * (1 - a) * 0.85 * amount);
      }
    }
  }

  private applyHydraulicBoundaries(settings: CFDSettings, vofOnly: boolean) {
    for (let j = 0; j < this.rows; j++) {
      this.applyBoundaryCell(0, j, settings.domainBoundaries.left, vofOnly);
      this.applyBoundaryCell(this.cols - 1, j, settings.domainBoundaries.right, vofOnly);
    }
    for (let i = 0; i < this.cols; i++) {
      this.applyBoundaryCell(i, 0, settings.domainBoundaries.top, vofOnly);
      this.applyBoundaryCell(i, this.rows - 1, settings.domainBoundaries.bottom, vofOnly);
    }

    for (const boundary of settings.geometryBoundaries) {
      for (const segment of boundary.segments) {
        const length = Math.hypot(segment.x1 - segment.x0, segment.y1 - segment.y0);
        const samples = Math.max(1, Math.ceil(length / Math.max(1, this.cell * 0.45)));
        for (let s = 0; s <= samples; s++) {
          const t = s / samples;
          const x = segment.x0 + (segment.x1 - segment.x0) * t;
          const y = segment.y0 + (segment.y1 - segment.y0) * t;
          const ci = clampInt(Math.floor(x / this.cell), 0, this.cols - 1);
          const cj = clampInt(Math.floor(y / this.cell), 0, this.rows - 1);
          this.applyBoundaryCell(ci, cj, boundary, vofOnly);
        }
      }
    }
  }

  private applyBoundaryCell(i: number, j: number, bc: HydraulicBoundaryCondition, vofOnly: boolean) {
    const k = this.idx(i, j);
    if (bc.type === 'velocity-inlet' || bc.type === 'pressure-inlet') {
      this.alpha[k] = clamp01(bc.alpha);
    } else if (bc.type === 'velocity-outlet' || bc.type === 'pressure-outlet') {
      this.alpha[k] = this.neighborAlpha(i, j);
    } else if (bc.type === 'no-slip') {
      this.alpha[k] = this.neighborAlpha(i, j);
    }

    if (vofOnly) return;

    if (bc.type === 'no-slip') {
      this.u[k] = 0;
      this.v[k] = 0;
      this.solid[k] = Math.max(this.solid[k], 0.95);
      return;
    }
    if (bc.type === 'velocity-inlet' || bc.type === 'velocity-outlet') {
      const len = Math.hypot(bc.dirX, bc.dirY) || 1;
      this.u[k] = (bc.dirX / len) * bc.value;
      this.v[k] = (bc.dirY / len) * bc.value;
      this.solid[k] = 0;
      return;
    }
    if (bc.type === 'pressure-inlet' || bc.type === 'pressure-outlet') {
      this.pressure[k] = bc.value;
      this.solid[k] = 0;
    }
  }

  private project(settings: CFDSettings, dt: number) {
    this.pressure.fill(0);
    const h = this.cell;
    for (let j = 1; j < this.rows - 1; j++) {
      for (let i = 1; i < this.cols - 1; i++) {
        const k = this.idx(i, j);
        if (this.solid[k] > 0.9) {
          this.divergence[k] = 0;
          continue;
        }
        this.divergence[k] =
          (this.u[this.idx(i + 1, j)] - this.u[this.idx(i - 1, j)] + this.v[this.idx(i, j + 1)] - this.v[this.idx(i, j - 1)]) /
          (2 * h);
      }
    }
    let maxDiv = 0;
    for (let k = 0; k < this.divergence.length; k++) maxDiv = Math.max(maxDiv, Math.abs(this.divergence[k]));
    this.diagnostics.maxDivergence = maxDiv;

    const rho = Math.max(0.1, settings.density);
    const scale = (rho * h * h) / Math.max(1e-6, dt);
    const iterations = clampInt(Math.round(settings.pressureIterations), 4, 96);
    for (let iter = 0; iter < iterations; iter++) {
      for (let j = 1; j < this.rows - 1; j++) {
        for (let i = 1; i < this.cols - 1; i++) {
          const k = this.idx(i, j);
          if (this.solid[k] > 0.9) continue;
          this.pressure[k] =
            (this.pressure[this.idx(i - 1, j)] +
              this.pressure[this.idx(i + 1, j)] +
              this.pressure[this.idx(i, j - 1)] +
              this.pressure[this.idx(i, j + 1)] -
              scale * this.divergence[k]) *
            0.25;
        }
      }
      for (let j = 0; j < this.rows; j++) {
        this.applyPressureBoundaryCell(0, j, settings.domainBoundaries.left);
        this.applyPressureBoundaryCell(this.cols - 1, j, settings.domainBoundaries.right);
      }
      for (let i = 0; i < this.cols; i++) {
        this.applyPressureBoundaryCell(i, 0, settings.domainBoundaries.top);
        this.applyPressureBoundaryCell(i, this.rows - 1, settings.domainBoundaries.bottom);
      }
    }

    const invRho = 1 / rho;
    for (let j = 1; j < this.rows - 1; j++) {
      for (let i = 1; i < this.cols - 1; i++) {
        const k = this.idx(i, j);
        if (this.solid[k] > 0.9) continue;
        this.u[k] -= ((this.pressure[this.idx(i + 1, j)] - this.pressure[this.idx(i - 1, j)]) * 0.5 * invRho * dt) / h;
        this.v[k] -= ((this.pressure[this.idx(i, j + 1)] - this.pressure[this.idx(i, j - 1)]) * 0.5 * invRho * dt) / h;
      }
    }
  }

  private surfaceTensionForce(i: number, j: number) {
    const gx = this.gradX(this.alpha, i, j);
    const gy = this.gradY(this.alpha, i, j);
    const gl = Math.hypot(gx, gy);
    if (gl < 1e-6) return { x: 0, y: 0 };
    const nx = gx / gl;
    const ny = gy / gl;
    const curvature = this.laplacian(this.alpha, i, j) / Math.max(1, this.cell);
    return { x: -curvature * nx * gl, y: -curvature * ny * gl };
  }

  private applyPressureBoundaryCell(i: number, j: number, bc: HydraulicBoundaryCondition) {
    const k = this.idx(i, j);
    if (bc.type === 'pressure-inlet' || bc.type === 'pressure-outlet') {
      this.pressure[k] = bc.value;
      return;
    }
    if (i === 0) this.pressure[k] = this.pressure[this.idx(1, j)];
    else if (i === this.cols - 1) this.pressure[k] = this.pressure[this.idx(this.cols - 2, j)];
    else if (j === 0) this.pressure[k] = this.pressure[this.idx(i, 1)];
    else if (j === this.rows - 1) this.pressure[k] = this.pressure[this.idx(i, this.rows - 2)];
  }

  private neighborAlpha(i: number, j: number) {
    if (i === 0) return this.alpha[this.idx(1, j)];
    if (i === this.cols - 1) return this.alpha[this.idx(this.cols - 2, j)];
    if (j === 0) return this.alpha[this.idx(i, 1)];
    if (j === this.rows - 1) return this.alpha[this.idx(i, this.rows - 2)];
    return this.alpha[this.idx(i, j)];
  }

  private drawCells(ctx: CanvasRenderingContext2D, view: Exclude<CFDView, 'none' | 'vectors'>) {
    let maxValue = 1;
    if (view === 'speed' || view === 'pressure') {
      maxValue = 1e-6;
      for (let k = 0; k < this.u.length; k++) {
        const value = view === 'speed' ? Math.hypot(this.u[k], this.v[k]) : Math.abs(this.pressure[k]);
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
                : 0.5 + 0.5 * (this.pressure[k] / maxValue);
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

  private gradX(field: Float32Array, i: number, j: number) {
    const left = field[this.idx(Math.max(0, i - 1), j)];
    const right = field[this.idx(Math.min(this.cols - 1, i + 1), j)];
    return (right - left) / Math.max(1, 2 * this.cell);
  }

  private gradY(field: Float32Array, i: number, j: number) {
    const top = field[this.idx(i, Math.max(0, j - 1))];
    const bottom = field[this.idx(i, Math.min(this.rows - 1, j + 1))];
    return (bottom - top) / Math.max(1, 2 * this.cell);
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

function smoothstep(value: number) {
  return value * value * (3 - 2 * value);
}

export function dragCoefficient(law: CFDDragLaw, reynolds: number, voidage: number) {
  if (law === 'linear') return 1;
  const rep = Math.max(1e-6, reynolds);
  const isolated = rep < 1000 ? (24 / rep) * (1 + 0.15 * rep ** 0.687) : 0.44;
  if (law === 'schiller-naumann') return isolated;
  if (law === 'wen-yu') return isolated * voidage ** -2.65;
  const chi = 3.7 - 0.65 * Math.exp(-0.5 * (1.5 - Math.log10(rep)) ** 2);
  return isolated * voidage ** -chi;
}

function clampInt(value: number, min: number, max: number) {
  return Math.min(max, Math.max(min, value));
}

function lerp(a: number, b: number, t: number) {
  return a + (b - a) * t;
}
