import { DEMSim, PARTICLE_SHAPE_POLYGON } from './sim';
import { estimateContactDiagnostics } from './contact-models';

const DEFAULT_WORKER_CAP = 12;
const ABSOLUTE_WORKER_CAP = 128;
const POLYGON_CIRCULAR_CONTACT_EDGES = 20;

interface WorkerResult {
  type: 'result';
  requestId: number;
  fx: Float32Array;
  fy: Float32Array;
  torque: Float32Array;
  contactCount: number;
}

export class ParallelSimController {
  private workers: Worker[] = [];
  private requestId = 0;
  private inFlight: Promise<void> | null = null;
  private workerFailureReason: string | null = null;

  constructor(public readonly sim: DEMSim) {
    const concurrency = typeof navigator !== 'undefined' ? navigator.hardwareConcurrency || 1 : 1;
    const requestedWorkers = this.readRequestedWorkerCount();
    const workerCap = Math.min(
      ABSOLUTE_WORKER_CAP,
      requestedWorkers ?? DEFAULT_WORKER_CAP,
      Math.max(1, concurrency - 1),
    );
    const workerCount = Math.max(1, workerCap);
    if (typeof Worker === 'undefined' || workerCount <= 1) return;
    try {
      for (let i = 0; i < workerCount; i++) {
        this.workers.push(new Worker(new URL('./physics-worker.ts', import.meta.url), { type: 'module' }));
      }
      console.info(`[ParallelSim] Using ${workerCount} workers (hardwareConcurrency=${concurrency})`);
    } catch (error) {
      this.disableWorkers(error instanceof Error ? error.message : 'worker startup failed');
    }
  }

  get activeWorkerCount() {
    return this.workers.length;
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
    if (this.workers.length === 0) {
      this.sim.step();
      return;
    }

    if (this.sim.n === 0) {
      this.sim.contactCount = 0;
      return;
    }

    if (this.hasPolygonParticles()) {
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

      for (const result of results) {
        totalContacts += result.contactCount;
        for (let i = 0; i < stepParticleCount; i++) {
          fx[i] += result.fx[i];
          fy[i] += result.fy[i];
          torque[i] += result.torque[i];
        }
      }

      this.sim.contactFx.fill(0, 0, stepParticleCount);
      this.sim.contactFy.fill(0, 0, stepParticleCount);
      for (let i = 0; i < stepParticleCount; i++) {
        this.sim.contactFx[i] = fx[i];
        this.sim.contactFy[i] = fy[i];
      }

      this.integrate(stepParticleCount, fx, fy, torque, stepDt);
    }

    this.sim.contactCount = totalContacts;
  }

  private makeSnapshot(substeps = Math.max(1, Math.round(this.sim.p.substeps))) {
    const n = this.sim.n;
    const nWalls = this.sim.nWalls;
    const nCircleWalls = this.sim.nCircleWalls;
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

  private integrate(stepParticleCount: number, fx: Float32Array, fy: Float32Array, torque: Float32Array, stepDt: number) {
    const { x, y, vx, vy, ax, ay, w, th, m, I, a, b, shape } = this.sim;
    const damp = Math.max(0, this.sim.p.damp);
    const maxSpeed = Math.max(1, this.sim.p.maxSpeed);
    const wDampBase = Math.max(0, this.sim.p.damp + this.sim.p.rollingDrag);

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

      x[i] += vx[i] * stepDt + 0.5 * ax[i] * stepDt * stepDt;
      y[i] += vy[i] * stepDt + 0.5 * ay[i] * stepDt * stepDt;

      const alph = torque[i] / Math.max(1e-6, I[i]);
      const polygonContactDamp =
        shape[i] === PARTICLE_SHAPE_POLYGON &&
        this.sim.superellipsePower[i] < POLYGON_CIRCULAR_CONTACT_EDGES &&
        this.sim.contactFx[i] * this.sim.contactFx[i] + this.sim.contactFy[i] * this.sim.contactFy[i] > 1e-12
          ? 6
          : 0;
      const wDamp = 1 / (1 + (wDampBase + polygonContactDamp) * stepDt);
      w[i] = (w[i] + alph * stepDt) * wDamp;
      th[i] += w[i] * stepDt + 0.5 * alph * stepDt * stepDt;

      if (!Number.isFinite(x[i]) || !Number.isFinite(y[i])) {
        x[i] = this.sim.width * 0.5;
        y[i] = Math.max(a[i], b[i]);
        vx[i] = 0;
        vy[i] = 0;
        w[i] = 0;
      }
    }
  }
}
