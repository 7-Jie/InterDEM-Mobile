import { DEMSim, PARTICLE_SHAPE_KAN, PARTICLE_SHAPE_POLYGON } from './sim';
import { estimateContactDiagnostics } from './contact-models';
import { WebGPUSimIntegrator } from './webgpu-sim';
import { WebGPUSphereForceSolver } from './webgpu-sphere-forces';

const DEFAULT_WORKER_CAP = 12;
const ABSOLUTE_WORKER_CAP = 128;
const POLYGON_CIRCULAR_CONTACT_EDGES = 20;
const POLYGON_CONTACT_ANGULAR_DAMPING = 0.04;
const POLYGON_ROLLING_RESISTANCE_SCALE = 0.12;
const SYMBOLIC_CONTACT_ANGULAR_DAMPING = 1.5;

export interface ParallelSimOptions {
  workerCount?: number;
  useWebGPU?: boolean;
}

interface WorkerResult {
  type: 'result';
  requestId: number;
  fx: Float32Array;
  fy: Float32Array;
  torque: Float32Array;
  rollingTorqueLimit: Float32Array;
  contactCount: number;
}

export class ParallelSimController {
  private workers: Worker[] = [];
  private requestId = 0;
  private inFlight: Promise<void> | null = null;
  private workerFailureReason: string | null = null;
  private sharedSnapshot: SharedSnapshotBuffers | null = null;
  private gpuIntegrator: WebGPUSimIntegrator | null = null;
  private gpuSphereForceSolver: WebGPUSphereForceSolver | null = null;
  private lastStepBackend = 'CPU';
  readonly usesSharedMemory: boolean;

  constructor(public readonly sim: DEMSim, private readonly options: ParallelSimOptions = {}) {
    const concurrency = typeof navigator !== 'undefined' ? navigator.hardwareConcurrency || 1 : 1;
    const requestedWorkers = options.workerCount ?? this.readRequestedWorkerCount();
    const workerCap = Math.min(
      ABSOLUTE_WORKER_CAP,
      requestedWorkers ?? DEFAULT_WORKER_CAP,
      Math.max(1, concurrency - 1),
    );
    const workerCount = Math.max(1, workerCap);
    this.usesSharedMemory = canUseSharedMemory();
    if (this.usesSharedMemory) {
      this.sharedSnapshot = new SharedSnapshotBuffers(this.sim.maxN, this.sim.wx0.length, this.sim.circleX.length);
    }
    if (options.useWebGPU) {
      this.gpuIntegrator = new WebGPUSimIntegrator();
      this.gpuSphereForceSolver = new WebGPUSphereForceSolver();
    }
    if (typeof Worker === 'undefined' || workerCount <= 1) return;
    try {
      for (let i = 0; i < workerCount; i++) {
        this.workers.push(new Worker(new URL('./physics-worker.ts', import.meta.url), { type: 'module' }));
      }
      console.info(
        `[ParallelSim] Using ${workerCount} workers (hardwareConcurrency=${concurrency}, sharedMemory=${this.usesSharedMemory}, webGPU=${!!this.gpuIntegrator})`,
      );
    } catch (error) {
      this.disableWorkers(error instanceof Error ? error.message : 'worker startup failed');
    }
  }

  get activeWorkerCount() {
    return this.workers.length;
  }

  get accelerationLabel() {
    if (this.lastStepBackend.startsWith('WebGPU sphere force')) return this.lastStepBackend;
    if (this.workers.length <= 0) return 'Single CPU';
    const memory = this.usesSharedMemory ? ', shared memory' : '';
    const gpu = this.gpuIntegrator ? `, ${this.lastStepBackend}` : '';
    return `${this.workers.length} CPU threads${memory}${gpu}`;
  }

  async step() {
    if (this.inFlight) return this.inFlight;
    this.inFlight = this.runStep();
    try {
      await this.inFlight;
    } finally {
      this.inFlight = null;
    }
  }

  dispose() {
    for (const worker of this.workers) worker.terminate();
    this.workers = [];
    this.gpuIntegrator?.dispose?.();
    this.gpuSphereForceSolver?.dispose();
  }

  private readRequestedWorkerCount() {
    if (typeof window === 'undefined') return null;
    const raw = new URLSearchParams(window.location.search).get('workers');
    if (!raw) return null;
    const parsed = Number(raw);
    if (!Number.isFinite(parsed)) return null;
    return Math.max(1, Math.floor(parsed));
  }

  private async runStep() {
    if (this.sim.n === 0) {
      this.sim.contactCount = 0;
      return;
    }

    if (this.gpuSphereForceSolver?.canSolve(this.sim)) {
      const usedGpu = await this.runGpuSphereForceStep();
      if (usedGpu) return;
    }

    if (this.workers.length === 0) {
      this.sim.step();
      return;
    }

    if (this.hasPolygonParticles()) {
      this.lastStepBackend = 'CPU polygon contacts';
      this.sim.step();
      return;
    }

    const substeps = this.effectiveSubsteps();
    const stepDt = this.sim.p.dt / substeps;
    let totalContacts = 0;

    for (let s = 0; s < substeps; s++) {
      const snapshot = this.makeSnapshot(substeps);
      const stepParticleCount = snapshot.n;
      let results: WorkerResult[];
      try {
        results = await Promise.all(
          this.workers.map((worker, index) => this.requestChunk(worker, index, this.workers.length, snapshot)),
        );
      } catch (error) {
        this.disableWorkers(error instanceof Error ? error.message : 'worker request failed');
        this.sim.step();
        return;
      }

      const fx = new Float32Array(stepParticleCount);
      const fy = new Float32Array(stepParticleCount);
      const torque = new Float32Array(stepParticleCount);
      const rollingTorqueLimit = new Float32Array(stepParticleCount);

      for (const result of results) {
        totalContacts += result.contactCount;
        for (let i = 0; i < stepParticleCount; i++) {
          fx[i] += result.fx[i];
          fy[i] += result.fy[i];
          torque[i] += result.torque[i];
          rollingTorqueLimit[i] += result.rollingTorqueLimit?.[i] ?? 0;
        }
      }

      this.sim.contactFx.fill(0, 0, stepParticleCount);
      this.sim.contactFy.fill(0, 0, stepParticleCount);
      for (let i = 0; i < stepParticleCount; i++) {
        this.sim.contactFx[i] = fx[i];
        this.sim.contactFy[i] = fy[i];
      }

      await this.integrate(stepParticleCount, fx, fy, torque, stepDt, rollingTorqueLimit);
    }

    this.sim.contactCount = totalContacts;
  }

  private async runGpuSphereForceStep() {
    if (!this.gpuSphereForceSolver) return false;
    const substeps = this.effectiveSubsteps();
    const stepDt = this.sim.p.dt / substeps;
    let totalContacts = 0;
    for (let s = 0; s < substeps; s++) {
      const result = await this.gpuSphereForceSolver.step(this.sim, stepDt, this.sim.n);
      if (!result.usedGpu) {
        if (s === 0) return false;
        this.lastStepBackend = 'WebGPU sphere force partial';
        this.sim.contactCount = totalContacts;
        this.sim.contactNetwork = [];
        return true;
      }
      totalContacts += result.contactCount;
    }
    this.sim.contactCount = totalContacts;
    this.sim.contactNetwork = [];
    this.lastStepBackend = this.gpuSphereForceSolver.statusLabel;
    return true;
  }

  private makeSnapshot(substeps = Math.max(1, Math.round(this.sim.p.substeps))) {
    const n = this.sim.n;
    const nWalls = this.sim.nWalls;
    const nCircleWalls = this.sim.nCircleWalls;
    if (this.sharedSnapshot) return this.sharedSnapshot.capture(this.sim, n, nWalls, nCircleWalls, substeps);
    return {
      n,
      maxN: this.sim.maxN,
      width: this.sim.width,
      height: this.sim.height,
      nWalls,
      nCircleWalls,
      params: { ...this.sim.p, substeps },
      wallRevision: this.sim.wallRevision,
      stateRevision: this.sim.stateRevision,
      x: this.sim.x.slice(0, n),
      y: this.sim.y.slice(0, n),
      vx: this.sim.vx.slice(0, n),
      vy: this.sim.vy.slice(0, n),
      a: this.sim.a.slice(0, n),
      b: this.sim.b.slice(0, n),
      shape: this.sim.shape.slice(0, n),
      superellipsePower: this.sim.superellipsePower.slice(0, n),
      th: this.sim.th.slice(0, n),
      w: this.sim.w.slice(0, n),
      m: this.sim.m.slice(0, n),
      I: this.sim.I.slice(0, n),
      wx0: this.sim.wx0.slice(0, nWalls),
      wy0: this.sim.wy0.slice(0, nWalls),
      wx1: this.sim.wx1.slice(0, nWalls),
      wy1: this.sim.wy1.slice(0, nWalls),
      wallGroup: this.sim.wallGroup.slice(0, nWalls),
      wallGhost: this.sim.wallGhost.slice(0, nWalls),
      wallEndpointMask: this.sim.wallEndpointMask.slice(0, nWalls),
      wallEndpointScaleStart: this.sim.wallEndpointScaleStart.slice(0, nWalls),
      wallEndpointScaleEnd: this.sim.wallEndpointScaleEnd.slice(0, nWalls),
      circleX: this.sim.circleX.slice(0, nCircleWalls),
      circleY: this.sim.circleY.slice(0, nCircleWalls),
      circleR: this.sim.circleR.slice(0, nCircleWalls),
      circleGroup: this.sim.circleGroup.slice(0, nCircleWalls),
      circleGhost: this.sim.circleGhost.slice(0, nCircleWalls),
    };
  }

  private effectiveSubsteps() {
    let minMass = Number.POSITIVE_INFINITY;
    let minRadius = Number.POSITIVE_INFINITY;
    let maxVelocity = 0;
    for (let i = 0; i < this.sim.n; i++) {
      minMass = Math.min(minMass, this.sim.m[i]);
      minRadius = Math.min(minRadius, Math.sqrt(Math.max(1e-6, this.sim.a[i] * this.sim.b[i])));
      maxVelocity = Math.max(maxVelocity, Math.hypot(this.sim.vx[i], this.sim.vy[i]));
    }
    if (!Number.isFinite(minMass) || !Number.isFinite(minRadius)) return Math.max(1, Math.round(this.sim.p.substeps));
    const diagnostics = estimateContactDiagnostics(this.sim.p, minMass, minRadius, this.sim.p.dt, this.sim.p.substeps);
    const travelLimit = Math.max(0.75, Math.min(minRadius * 0.2, Math.max(1, this.sim.p.wallRadius) + minRadius * 0.05));
    const velocitySubsteps = maxVelocity > 1e-6 ? Math.ceil((maxVelocity * this.sim.p.dt) / travelLimit) : 1;
    return Math.min(64, Math.max(1, Math.round(this.sim.p.substeps), diagnostics.recommendedSubsteps, velocitySubsteps));
  }

  private hasPolygonParticles() {
    for (let i = 0; i < this.sim.n; i++) {
      if (this.sim.shape[i] === PARTICLE_SHAPE_POLYGON) return true;
    }
    return false;
  }

  private requestChunk(worker: Worker, workerIndex: number, workerCount: number, snapshot: ReturnType<typeof this.makeSnapshot>) {
    return new Promise<WorkerResult>((resolve, reject) => {
      const requestId = ++this.requestId;
      const timeout = window.setTimeout(() => {
        cleanup();
        reject(new Error('worker response timeout'));
      }, 4000);
      const onMessage = (event: MessageEvent<WorkerResult>) => {
        if (event.data.type !== 'result' || event.data.requestId !== requestId) return;
        cleanup();
        resolve(event.data);
      };
      const onError = (error: ErrorEvent) => {
        cleanup();
        reject(error.error ?? new Error(error.message));
      };
      const cleanup = () => {
        window.clearTimeout(timeout);
        worker.removeEventListener('message', onMessage);
        worker.removeEventListener('error', onError);
      };

      worker.addEventListener('message', onMessage);
      worker.addEventListener('error', onError);
      worker.postMessage({
        type: 'compute',
        requestId,
        workerIndex,
        workerCount,
        ...snapshot,
      });
    });
  }

  private disableWorkers(reason: string) {
    if (this.workers.length === 0 && this.workerFailureReason) return;
    for (const worker of this.workers) worker.terminate();
    this.workers = [];
    this.workerFailureReason = reason;
    console.warn(`[ParallelSim] Falling back to single-thread mode: ${reason}`);
  }

  private async integrate(stepParticleCount: number, fx: Float32Array, fy: Float32Array, torque: Float32Array, stepDt: number, rollingTorqueLimit?: Float32Array) {
    if (rollingTorqueLimit) {
      for (let i = 0; i < stepParticleCount; i++) {
        if (this.sim.shape[i] !== PARTICLE_SHAPE_KAN) {
          const limit = isNonCircularPolygonShape(this.sim.shape[i], this.sim.superellipsePower[i])
            ? rollingTorqueLimit[i] * POLYGON_ROLLING_RESISTANCE_SCALE
            : rollingTorqueLimit[i];
          torque[i] = applyStaticRollingResistance(torque[i], limit);
        }
      }
    }
    if (this.gpuIntegrator) {
      const usedGpu = await this.gpuIntegrator.integrate(this.sim, fx, fy, torque, stepDt, stepParticleCount);
      if (usedGpu) {
        this.lastStepBackend = this.gpuIntegrator.statusLabel;
        return;
      }
      this.lastStepBackend = 'CPU integration';
    }
    this.integrateCPU(stepParticleCount, fx, fy, torque, stepDt, rollingTorqueLimit);
  }

  private integrateCPU(stepParticleCount: number, fx: Float32Array, fy: Float32Array, torque: Float32Array, stepDt: number, rollingTorqueLimit?: Float32Array) {
    this.lastStepBackend = 'CPU integration';
    const { x, y, vx, vy, ax, ay, w, th, m, I, a, b, shape } = this.sim;
    const damp = Math.max(0, this.sim.p.damp);
    const maxSpeed = Math.max(1, this.sim.p.maxSpeed);
    const globalDamp = Math.max(0, this.sim.p.damp);

    for (let i = 0; i < stepParticleCount; i++) {
      fx[i] += this.sim.p.gx * m[i];
      fy[i] += this.sim.p.gy * m[i];

      const axi = fx[i] / Math.max(1e-6, m[i]);
      const ayi = fy[i] / Math.max(1e-6, m[i]);
      const dampF = 1 / (1 + damp * stepDt);

      vx[i] = (vx[i] + (ax[i] + axi) * 0.5 * stepDt) * dampF;
      vy[i] = (vy[i] + (ay[i] + ayi) * 0.5 * stepDt) * dampF;
      ax[i] = axi;
      ay[i] = ayi;

      const vmag = Math.hypot(vx[i], vy[i]);
      if (vmag > maxSpeed) {
        const scale = maxSpeed / vmag;
        vx[i] *= scale;
        vy[i] *= scale;
      }

      const prevX = x[i];
      const prevY = y[i];
      x[i] += vx[i] * stepDt + 0.5 * ax[i] * stepDt * stepDt;
      y[i] += vy[i] * stepDt + 0.5 * ay[i] * stepDt * stepDt;

      const alph = torque[i] / Math.max(1e-6, I[i]);
      const polygonShape = isNonCircularPolygonShape(shape[i], this.sim.superellipsePower[i]);
      const rollingDamp = polygonShape ? this.sim.p.rollingDrag * POLYGON_ROLLING_RESISTANCE_SCALE : this.sim.p.rollingDrag;
      const polygonContactDamp =
        polygonShape && this.sim.contactFx[i] * this.sim.contactFx[i] + this.sim.contactFy[i] * this.sim.contactFy[i] > 1e-12
          ? POLYGON_CONTACT_ANGULAR_DAMPING
          : 0;
      const symbolicContactDamp =
        shape[i] === PARTICLE_SHAPE_KAN &&
        this.sim.contactFx[i] * this.sim.contactFx[i] + this.sim.contactFy[i] * this.sim.contactFy[i] > 1e-12
          ? SYMBOLIC_CONTACT_ANGULAR_DAMPING
          : 0;
      const wDamp = 1 / (1 + Math.max(0, globalDamp + rollingDamp + polygonContactDamp + symbolicContactDamp) * stepDt);
      w[i] = (w[i] + alph * stepDt) * wDamp;
      th[i] += w[i] * stepDt + 0.5 * alph * stepDt * stepDt;

      if (!Number.isFinite(x[i]) || !Number.isFinite(y[i])) {
        x[i] = this.sim.width * 0.5;
        y[i] = Math.max(a[i], b[i]);
        vx[i] = 0;
        vy[i] = 0;
        w[i] = 0;
      } else {
        this.sim.enforceSweptWallConstraints(i, prevX, prevY);
      }
    }
  }
}

function canUseSharedMemory() {
  return (
    typeof SharedArrayBuffer !== 'undefined' &&
    typeof crossOriginIsolated !== 'undefined' &&
    crossOriginIsolated === true
  );
}

function applyStaticRollingResistance(torque: number, limit: number) {
  if (!Number.isFinite(torque) || !Number.isFinite(limit) || limit <= 0) return torque;
  const magnitude = Math.abs(torque);
  if (magnitude <= limit) return 0;
  return torque - Math.sign(torque) * limit;
}

function isNonCircularPolygonShape(shape: number, edges: number) {
  return shape === PARTICLE_SHAPE_POLYGON && edges < POLYGON_CIRCULAR_CONTACT_EDGES;
}

class SharedSnapshotBuffers {
  readonly x: Float32Array;
  readonly y: Float32Array;
  readonly vx: Float32Array;
  readonly vy: Float32Array;
  readonly a: Float32Array;
  readonly b: Float32Array;
  readonly shape: Uint8Array;
  readonly superellipsePower: Float32Array;
  readonly th: Float32Array;
  readonly w: Float32Array;
  readonly m: Float32Array;
  readonly I: Float32Array;
  readonly wx0: Float32Array;
  readonly wy0: Float32Array;
  readonly wx1: Float32Array;
  readonly wy1: Float32Array;
  readonly wallGroup: Int32Array;
  readonly wallGhost: Uint8Array;
  readonly wallEndpointMask: Uint8Array;
  readonly wallEndpointScaleStart: Float32Array;
  readonly wallEndpointScaleEnd: Float32Array;
  readonly circleX: Float32Array;
  readonly circleY: Float32Array;
  readonly circleR: Float32Array;
  readonly circleGroup: Int32Array;
  readonly circleGhost: Uint8Array;

  constructor(maxN: number, maxWalls: number, maxCircleWalls: number) {
    this.x = sharedFloat32(maxN);
    this.y = sharedFloat32(maxN);
    this.vx = sharedFloat32(maxN);
    this.vy = sharedFloat32(maxN);
    this.a = sharedFloat32(maxN);
    this.b = sharedFloat32(maxN);
    this.shape = sharedUint8(maxN);
    this.superellipsePower = sharedFloat32(maxN);
    this.th = sharedFloat32(maxN);
    this.w = sharedFloat32(maxN);
    this.m = sharedFloat32(maxN);
    this.I = sharedFloat32(maxN);
    this.wx0 = sharedFloat32(maxWalls);
    this.wy0 = sharedFloat32(maxWalls);
    this.wx1 = sharedFloat32(maxWalls);
    this.wy1 = sharedFloat32(maxWalls);
    this.wallGroup = sharedInt32(maxWalls);
    this.wallGhost = sharedUint8(maxWalls);
    this.wallEndpointMask = sharedUint8(maxWalls);
    this.wallEndpointScaleStart = sharedFloat32(maxWalls);
    this.wallEndpointScaleEnd = sharedFloat32(maxWalls);
    this.circleX = sharedFloat32(maxCircleWalls);
    this.circleY = sharedFloat32(maxCircleWalls);
    this.circleR = sharedFloat32(maxCircleWalls);
    this.circleGroup = sharedInt32(maxCircleWalls);
    this.circleGhost = sharedUint8(maxCircleWalls);
  }

  capture(sim: DEMSim, n: number, nWalls: number, nCircleWalls: number, substeps: number) {
    this.x.set(sim.x.subarray(0, n));
    this.y.set(sim.y.subarray(0, n));
    this.vx.set(sim.vx.subarray(0, n));
    this.vy.set(sim.vy.subarray(0, n));
    this.a.set(sim.a.subarray(0, n));
    this.b.set(sim.b.subarray(0, n));
    this.shape.set(sim.shape.subarray(0, n));
    this.superellipsePower.set(sim.superellipsePower.subarray(0, n));
    this.th.set(sim.th.subarray(0, n));
    this.w.set(sim.w.subarray(0, n));
    this.m.set(sim.m.subarray(0, n));
    this.I.set(sim.I.subarray(0, n));
    this.wx0.set(sim.wx0.subarray(0, nWalls));
    this.wy0.set(sim.wy0.subarray(0, nWalls));
    this.wx1.set(sim.wx1.subarray(0, nWalls));
    this.wy1.set(sim.wy1.subarray(0, nWalls));
    this.wallGroup.set(sim.wallGroup.subarray(0, nWalls));
    this.wallGhost.set(sim.wallGhost.subarray(0, nWalls));
    this.wallEndpointMask.set(sim.wallEndpointMask.subarray(0, nWalls));
    this.wallEndpointScaleStart.set(sim.wallEndpointScaleStart.subarray(0, nWalls));
    this.wallEndpointScaleEnd.set(sim.wallEndpointScaleEnd.subarray(0, nWalls));
    this.circleX.set(sim.circleX.subarray(0, nCircleWalls));
    this.circleY.set(sim.circleY.subarray(0, nCircleWalls));
    this.circleR.set(sim.circleR.subarray(0, nCircleWalls));
    this.circleGroup.set(sim.circleGroup.subarray(0, nCircleWalls));
    this.circleGhost.set(sim.circleGhost.subarray(0, nCircleWalls));

    return {
      n,
      maxN: sim.maxN,
      width: sim.width,
      height: sim.height,
      nWalls,
      nCircleWalls,
      params: { ...sim.p, substeps },
      wallRevision: sim.wallRevision,
      stateRevision: sim.stateRevision,
      x: this.x.subarray(0, n),
      y: this.y.subarray(0, n),
      vx: this.vx.subarray(0, n),
      vy: this.vy.subarray(0, n),
      a: this.a.subarray(0, n),
      b: this.b.subarray(0, n),
      shape: this.shape.subarray(0, n),
      superellipsePower: this.superellipsePower.subarray(0, n),
      th: this.th.subarray(0, n),
      w: this.w.subarray(0, n),
      m: this.m.subarray(0, n),
      I: this.I.subarray(0, n),
      wx0: this.wx0.subarray(0, nWalls),
      wy0: this.wy0.subarray(0, nWalls),
      wx1: this.wx1.subarray(0, nWalls),
      wy1: this.wy1.subarray(0, nWalls),
      wallGroup: this.wallGroup.subarray(0, nWalls),
      wallGhost: this.wallGhost.subarray(0, nWalls),
      wallEndpointMask: this.wallEndpointMask.subarray(0, nWalls),
      wallEndpointScaleStart: this.wallEndpointScaleStart.subarray(0, nWalls),
      wallEndpointScaleEnd: this.wallEndpointScaleEnd.subarray(0, nWalls),
      circleX: this.circleX.subarray(0, nCircleWalls),
      circleY: this.circleY.subarray(0, nCircleWalls),
      circleR: this.circleR.subarray(0, nCircleWalls),
      circleGroup: this.circleGroup.subarray(0, nCircleWalls),
      circleGhost: this.circleGhost.subarray(0, nCircleWalls),
    };
  }
}

function sharedFloat32(length: number) {
  return new Float32Array(new SharedArrayBuffer(Math.max(1, length) * Float32Array.BYTES_PER_ELEMENT));
}

function sharedInt32(length: number) {
  return new Int32Array(new SharedArrayBuffer(Math.max(1, length) * Int32Array.BYTES_PER_ELEMENT));
}

function sharedUint8(length: number) {
  return new Uint8Array(new SharedArrayBuffer(Math.max(1, length) * Uint8Array.BYTES_PER_ELEMENT));
}
