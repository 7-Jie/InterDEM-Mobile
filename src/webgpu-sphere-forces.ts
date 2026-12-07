import { PARTICLE_SHAPE_SPHERE, type DEMSim } from './sim';

type GPUDeviceLike = any;
type GPUBufferLike = any;
type GPUComputePipelineLike = any;
type GPUBindGroupLike = any;

const PARTICLE_STRIDE = 12;
const WALL_STRIDE = 8;
const CIRCLE_STRIDE = 4;
const FORCE_STRIDE = 4;
const PARAM_STRIDE = 32;

const GPUBufferUsageFlags = {
  MAP_READ: 0x0001,
  COPY_SRC: 0x0004,
  COPY_DST: 0x0008,
  STORAGE: 0x0080,
  UNIFORM: 0x0040,
};

const GPUMapModeFlags = {
  READ: 0x0001,
};

export class WebGPUSphereForceSolver {
  private adapter: any = null;
  private device: GPUDeviceLike | null = null;
  private pipeline: GPUComputePipelineLike | null = null;
  private bindGroup: GPUBindGroupLike | null = null;
  private particleBuffer: GPUBufferLike | null = null;
  private wallBuffer: GPUBufferLike | null = null;
  private circleBuffer: GPUBufferLike | null = null;
  private forceBuffer: GPUBufferLike | null = null;
  private countBuffer: GPUBufferLike | null = null;
  private paramBuffer: GPUBufferLike | null = null;
  private particleReadback: GPUBufferLike | null = null;
  private forceReadback: GPUBufferLike | null = null;
  private countReadback: GPUBufferLike | null = null;
  private particleCapacity = 0;
  private wallCapacity = 0;
  private circleCapacity = 0;
  private initializing: Promise<boolean> | null = null;
  private unavailableReason = '';
  private warned = false;

  get supported() {
    return typeof navigator !== 'undefined' && !!(navigator as any).gpu;
  }

  get ready() {
    return !!this.device && !!this.pipeline;
  }

  get statusLabel() {
    if (this.ready) return 'WebGPU sphere force solve';
    if (!this.supported) return 'WebGPU unavailable';
    if (this.unavailableReason) return `WebGPU unavailable: ${this.unavailableReason}`;
    return 'WebGPU initializing';
  }

  canSolve(sim: DEMSim) {
    if (sim.n <= 0) return false;
    if (Math.abs(sim.p.mu) > 1e-9 || Math.abs(sim.p.muw) > 1e-9) return false;
    for (let i = 0; i < sim.n; i++) {
      if (sim.shape[i] !== PARTICLE_SHAPE_SPHERE) return false;
    }
    return true;
  }

  async step(sim: DEMSim, stepDt: number, particleCount: number) {
    if (particleCount <= 0 || !this.canSolve(sim)) return { usedGpu: false, contactCount: 0 };
    const initialized = await this.ensureReady(particleCount, sim.nWalls, sim.nCircleWalls);
    if (!initialized || !this.device || !this.pipeline) return { usedGpu: false, contactCount: 0 };

    try {
      this.ensureBuffers(particleCount, sim.nWalls, sim.nCircleWalls);
      const particles = this.packParticles(sim, particleCount);
      const walls = this.packWalls(sim);
      const circles = this.packCircles(sim);
      const params = this.packParams(sim, stepDt, particleCount);

      this.device.queue.writeBuffer(this.particleBuffer, 0, particles);
      this.device.queue.writeBuffer(this.wallBuffer, 0, walls);
      this.device.queue.writeBuffer(this.circleBuffer, 0, circles);
      this.device.queue.writeBuffer(this.paramBuffer, 0, params);

      const encoder = this.device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(this.pipeline);
      pass.setBindGroup(0, this.bindGroup);
      pass.dispatchWorkgroups(Math.ceil(particleCount / 128));
      pass.end();
      encoder.copyBufferToBuffer(this.particleBuffer, 0, this.particleReadback, 0, particleCount * PARTICLE_STRIDE * 4);
      encoder.copyBufferToBuffer(this.forceBuffer, 0, this.forceReadback, 0, particleCount * FORCE_STRIDE * 4);
      encoder.copyBufferToBuffer(this.countBuffer, 0, this.countReadback, 0, particleCount * 4);
      this.device.queue.submit([encoder.finish()]);

      await this.particleReadback.mapAsync(GPUMapModeFlags.READ);
      await this.forceReadback.mapAsync(GPUMapModeFlags.READ);
      await this.countReadback.mapAsync(GPUMapModeFlags.READ);
      const particleMapped = this.particleReadback.getMappedRange(0, particleCount * PARTICLE_STRIDE * 4);
      const forceMapped = this.forceReadback.getMappedRange(0, particleCount * FORCE_STRIDE * 4);
      const countMapped = this.countReadback.getMappedRange(0, particleCount * 4);
      this.unpackParticles(sim, new Float32Array(particleMapped), particleCount);
      this.unpackForces(sim, new Float32Array(forceMapped), particleCount);
      const contactCount = this.unpackContactCount(new Uint32Array(countMapped), particleCount);
      this.particleReadback.unmap();
      this.forceReadback.unmap();
      this.countReadback.unmap();
      return { usedGpu: true, contactCount };
    } catch (error) {
      this.disable(error instanceof Error ? error.message : 'sphere force solve failed');
      return { usedGpu: false, contactCount: 0 };
    }
  }

  dispose() {
    this.destroyBuffers();
    this.device = null;
    this.pipeline = null;
    this.bindGroup = null;
    this.initializing = null;
  }

  private async ensureReady(particleCapacity: number, wallCapacity: number, circleCapacity: number) {
    if (this.ready) {
      this.ensureBuffers(particleCapacity, wallCapacity, circleCapacity);
      return true;
    }
    if (!this.supported) {
      this.unavailableReason = 'navigator.gpu is missing';
      return false;
    }
    if (!this.initializing) this.initializing = this.initialize(particleCapacity, wallCapacity, circleCapacity);
    return this.initializing;
  }

  private async initialize(particleCapacity: number, wallCapacity: number, circleCapacity: number) {
    try {
      this.adapter = await (navigator as any).gpu.requestAdapter({ powerPreference: 'high-performance' });
      if (!this.adapter) {
        this.unavailableReason = 'no adapter';
        return false;
      }
      this.device = await this.adapter.requestDevice();
      this.device.lost?.then((info: any) => {
        this.disable(info?.message || 'device lost');
      });
      const module = this.device.createShaderModule({ code: WGSL });
      this.pipeline = this.device.createComputePipeline({
        layout: 'auto',
        compute: { module, entryPoint: 'main' },
      });
      this.ensureBuffers(particleCapacity, wallCapacity, circleCapacity);
      return true;
    } catch (error) {
      this.disable(error instanceof Error ? error.message : 'initialization failed');
      return false;
    }
  }

  private ensureBuffers(particleCapacity: number, wallCapacity: number, circleCapacity: number) {
    if (!this.device || !this.pipeline) return;
    const nextParticleCapacity = nextCapacity(particleCapacity);
    const nextWallCapacity = nextCapacity(Math.max(1, wallCapacity));
    const nextCircleCapacity = nextCapacity(Math.max(1, circleCapacity));
    if (
      this.particleCapacity >= nextParticleCapacity &&
      this.wallCapacity >= nextWallCapacity &&
      this.circleCapacity >= nextCircleCapacity &&
      this.particleBuffer &&
      this.wallBuffer &&
      this.circleBuffer &&
      this.forceBuffer &&
      this.countBuffer &&
      this.paramBuffer &&
      this.particleReadback &&
      this.forceReadback &&
      this.countReadback
    ) {
      return;
    }

    this.destroyBuffers();
    this.particleCapacity = nextParticleCapacity;
    this.wallCapacity = nextWallCapacity;
    this.circleCapacity = nextCircleCapacity;
    const particleBytes = this.particleCapacity * PARTICLE_STRIDE * 4;
    const wallBytes = this.wallCapacity * WALL_STRIDE * 4;
    const circleBytes = this.circleCapacity * CIRCLE_STRIDE * 4;
    const forceBytes = this.particleCapacity * FORCE_STRIDE * 4;
    const countBytes = this.particleCapacity * 4;
    this.particleBuffer = this.device.createBuffer({
      size: particleBytes,
      usage: GPUBufferUsageFlags.STORAGE | GPUBufferUsageFlags.COPY_DST | GPUBufferUsageFlags.COPY_SRC,
    });
    this.wallBuffer = this.device.createBuffer({
      size: wallBytes,
      usage: GPUBufferUsageFlags.STORAGE | GPUBufferUsageFlags.COPY_DST,
    });
    this.circleBuffer = this.device.createBuffer({
      size: circleBytes,
      usage: GPUBufferUsageFlags.STORAGE | GPUBufferUsageFlags.COPY_DST,
    });
    this.forceBuffer = this.device.createBuffer({
      size: forceBytes,
      usage: GPUBufferUsageFlags.STORAGE | GPUBufferUsageFlags.COPY_SRC,
    });
    this.countBuffer = this.device.createBuffer({
      size: countBytes,
      usage: GPUBufferUsageFlags.STORAGE | GPUBufferUsageFlags.COPY_SRC,
    });
    this.paramBuffer = this.device.createBuffer({
      size: PARAM_STRIDE * 4,
      usage: GPUBufferUsageFlags.UNIFORM | GPUBufferUsageFlags.COPY_DST,
    });
    this.particleReadback = this.device.createBuffer({
      size: particleBytes,
      usage: GPUBufferUsageFlags.MAP_READ | GPUBufferUsageFlags.COPY_DST,
    });
    this.forceReadback = this.device.createBuffer({
      size: forceBytes,
      usage: GPUBufferUsageFlags.MAP_READ | GPUBufferUsageFlags.COPY_DST,
    });
    this.countReadback = this.device.createBuffer({
      size: countBytes,
      usage: GPUBufferUsageFlags.MAP_READ | GPUBufferUsageFlags.COPY_DST,
    });
    this.bindGroup = this.device.createBindGroup({
      layout: this.pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.particleBuffer } },
        { binding: 1, resource: { buffer: this.wallBuffer } },
        { binding: 2, resource: { buffer: this.circleBuffer } },
        { binding: 3, resource: { buffer: this.forceBuffer } },
        { binding: 4, resource: { buffer: this.countBuffer } },
        { binding: 5, resource: { buffer: this.paramBuffer } },
      ],
    });
  }

  private packParticles(sim: DEMSim, particleCount: number) {
    const particles = new Float32Array(particleCount * PARTICLE_STRIDE);
    for (let i = 0; i < particleCount; i++) {
      const o = i * PARTICLE_STRIDE;
      particles[o] = sim.x[i];
      particles[o + 1] = sim.y[i];
      particles[o + 2] = sim.vx[i];
      particles[o + 3] = sim.vy[i];
      particles[o + 4] = sim.ax[i];
      particles[o + 5] = sim.ay[i];
      particles[o + 6] = sim.w[i];
      particles[o + 7] = sim.th[i];
      particles[o + 8] = sim.m[i];
      particles[o + 9] = sim.I[i];
      particles[o + 10] = sim.a[i];
      particles[o + 11] = sim.b[i];
    }
    return particles;
  }

  private packWalls(sim: DEMSim) {
    const walls = new Float32Array(Math.max(1, sim.nWalls) * WALL_STRIDE);
    for (let i = 0; i < sim.nWalls; i++) {
      const o = i * WALL_STRIDE;
      walls[o] = sim.wx0[i];
      walls[o + 1] = sim.wy0[i];
      walls[o + 2] = sim.wx1[i];
      walls[o + 3] = sim.wy1[i];
      walls[o + 4] = sim.wallGhost[i];
    }
    return walls;
  }

  private packCircles(sim: DEMSim) {
    const circles = new Float32Array(Math.max(1, sim.nCircleWalls) * CIRCLE_STRIDE);
    for (let i = 0; i < sim.nCircleWalls; i++) {
      const o = i * CIRCLE_STRIDE;
      circles[o] = sim.circleX[i];
      circles[o + 1] = sim.circleY[i];
      circles[o + 2] = sim.circleR[i];
      circles[o + 3] = sim.circleGhost[i];
    }
    return circles;
  }

  private packParams(sim: DEMSim, stepDt: number, particleCount: number) {
    const params = new Float32Array(PARAM_STRIDE);
    params[0] = particleCount;
    params[1] = sim.nWalls;
    params[2] = sim.nCircleWalls;
    params[3] = sim.p.gx;
    params[4] = sim.p.gy;
    params[5] = Math.max(0, sim.p.damp);
    params[6] = Math.max(0, sim.p.damp + sim.p.rollingDrag);
    params[7] = Math.max(1, sim.p.maxSpeed);
    params[8] = stepDt;
    params[9] = sim.width;
    params[10] = sim.height;
    params[11] = Math.max(1, sim.p.kn);
    params[12] = Math.max(1, sim.p.knw);
    params[13] = clamp(sim.p.e, 1e-4, 0.999);
    params[14] = clamp(sim.p.ew, 1e-4, 0.999);
    params[15] = sim.p.contactModel === 'linear' ? 0 : sim.p.contactModel === 'hertz-mindlin-jkr' ? 2 : 1;
    params[16] = Math.max(0, sim.p.jkrSurfaceEnergy);
    params[17] = Math.max(0, sim.p.wallRadius);
    return params;
  }

  private unpackParticles(sim: DEMSim, particles: Float32Array, particleCount: number) {
    for (let i = 0; i < particleCount; i++) {
      const o = i * PARTICLE_STRIDE;
      const x = particles[o];
      const y = particles[o + 1];
      if (!Number.isFinite(x) || !Number.isFinite(y)) {
        sim.x[i] = sim.width * 0.5;
        sim.y[i] = Math.max(sim.a[i], sim.b[i]);
        sim.vx[i] = 0;
        sim.vy[i] = 0;
        sim.w[i] = 0;
        continue;
      }
      const prevX = sim.x[i];
      const prevY = sim.y[i];
      sim.x[i] = x;
      sim.y[i] = y;
      sim.vx[i] = particles[o + 2];
      sim.vy[i] = particles[o + 3];
      sim.ax[i] = particles[o + 4];
      sim.ay[i] = particles[o + 5];
      sim.w[i] = particles[o + 6];
      sim.th[i] = particles[o + 7];
      sim.enforceSweptWallConstraints(i, prevX, prevY);
    }
  }

  private unpackForces(sim: DEMSim, forces: Float32Array, particleCount: number) {
    sim.contactFx.fill(0, 0, particleCount);
    sim.contactFy.fill(0, 0, particleCount);
    for (let i = 0; i < particleCount; i++) {
      const o = i * FORCE_STRIDE;
      sim.contactFx[i] = forces[o];
      sim.contactFy[i] = forces[o + 1];
    }
  }

  private unpackContactCount(counts: Uint32Array, particleCount: number) {
    let particleSides = 0;
    let wallContacts = 0;
    for (let i = 0; i < particleCount; i++) {
      const encoded = counts[i];
      particleSides += encoded & 0xffff;
      wallContacts += encoded >>> 16;
    }
    return Math.round(particleSides / 2 + wallContacts);
  }

  private disable(reason: string) {
    this.unavailableReason = reason;
    if (!this.warned) {
      console.warn(`[WebGPU] Falling back from sphere force solve: ${reason}`);
      this.warned = true;
    }
    this.destroyBuffers();
    this.device = null;
    this.pipeline = null;
    this.bindGroup = null;
    this.initializing = null;
  }

  private destroyBuffers() {
    for (const buffer of [
      this.particleBuffer,
      this.wallBuffer,
      this.circleBuffer,
      this.forceBuffer,
      this.countBuffer,
      this.paramBuffer,
      this.particleReadback,
      this.forceReadback,
      this.countReadback,
    ]) {
      try {
        buffer?.destroy?.();
      } catch {
        // Ignore browser-specific destroy failures during fallback.
      }
    }
    this.particleBuffer = null;
    this.wallBuffer = null;
    this.circleBuffer = null;
    this.forceBuffer = null;
    this.countBuffer = null;
    this.paramBuffer = null;
    this.particleReadback = null;
    this.forceReadback = null;
    this.countReadback = null;
    this.bindGroup = null;
    this.particleCapacity = 0;
    this.wallCapacity = 0;
    this.circleCapacity = 0;
  }
}

function nextCapacity(n: number) {
  let cap = 256;
  while (cap < n) cap *= 2;
  return cap;
}

function clamp(value: number, min: number, max: number) {
  if (!Number.isFinite(value)) return min;
  return Math.min(max, Math.max(min, value));
}

const WGSL = `
struct Particle {
  x: f32,
  y: f32,
  vx: f32,
  vy: f32,
  ax: f32,
  ay: f32,
  w: f32,
  th: f32,
  m: f32,
  inertia: f32,
  a: f32,
  b: f32,
};

struct Wall {
  x0: f32,
  y0: f32,
  x1: f32,
  y1: f32,
  ghost: f32,
  pad0: f32,
  pad1: f32,
  pad2: f32,
};

struct CircleWall {
  x: f32,
  y: f32,
  r: f32,
  ghost: f32,
};

struct Force {
  fx: f32,
  fy: f32,
  torque: f32,
  pad: f32,
};

struct Params {
  count: f32,
  wallCount: f32,
  circleCount: f32,
  gx: f32,
  gy: f32,
  damp: f32,
  angularDamp: f32,
  maxSpeed: f32,
  dt: f32,
  width: f32,
  height: f32,
  kn: f32,
  knw: f32,
  e: f32,
  ew: f32,
  contactModel: f32,
  surfaceEnergy: f32,
  wallRadius: f32,
  pad0: f32,
  pad1: f32,
  pad2: f32,
  pad3: f32,
  pad4: f32,
  pad5: f32,
  pad6: f32,
  pad7: f32,
  pad8: f32,
  pad9: f32,
  pad10: f32,
  pad11: f32,
  pad12: f32,
  pad13: f32,
};

@group(0) @binding(0) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(1) var<storage, read> walls: array<Wall>;
@group(0) @binding(2) var<storage, read> circles: array<CircleWall>;
@group(0) @binding(3) var<storage, read_write> forces: array<Force>;
@group(0) @binding(4) var<storage, read_write> contactCounts: array<u32>;
@group(0) @binding(5) var<uniform> params: Params;

fn radiusOf(p: Particle) -> f32 {
  return sqrt(max(1e-6, p.a * p.b));
}

fn dampingC(mEff: f32, k: f32, restitution: f32) -> f32 {
  let e = clamp(restitution, 1e-4, 0.999);
  let loge = log(e);
  let z = -loge / sqrt(9.869604401 + loge * loge);
  return 2.0 * z * sqrt(k * max(1e-6, mEff));
}

fn effectiveRadius(raIn: f32, rbIn: f32) -> f32 {
  let ra = max(1e-6, raIn);
  if (rbIn < 0.0) {
    return ra;
  }
  let rb = max(1e-6, rbIn);
  return (ra * rb) / max(1e-6, ra + rb);
}

fn normalForce(kn: f32, overlap: f32, ra: f32, rb: f32, mEff: f32, restitution: f32, vn: f32, dt: f32, model: f32, surfaceEnergy: f32) -> f32 {
  let delta = max(1e-9, overlap);
  let reff = effectiveRadius(ra, rb);
  var fnElastic = kn * delta;
  var stiffness = kn;
  var adhesion = 0.0;
  if (model > 0.5) {
    let root = sqrt(max(1e-9, reff * delta));
    stiffness = max(1.0, 1.5 * kn * root);
    if (model > 1.5) {
      adhesion = max(0.0, 1.5 * 3.141592654 * max(0.0, surfaceEnergy) * reff);
    }
    fnElastic = kn * sqrt(max(1e-9, reff)) * delta * sqrt(delta) - adhesion;
  }
  let responseTime = max(dt, 3.141592654 * sqrt(max(1e-6, mEff) / max(1.0, stiffness)));
  let bias = min(
    max(0.0, overlap) * 0.12 / max(1e-9, responseTime),
    max(1.0, min(ra, max(1e-6, rb))) * 0.35 / max(1e-9, responseTime),
  );
  let biasedVn = vn - bias;
  let fnDamp = select(0.0, -dampingC(mEff, stiffness, restitution) * biasedVn, biasedVn < 0.0);
  if (adhesion > 0.0) {
    return max(-adhesion, fnElastic + fnDamp);
  }
  return max(0.0, fnElastic + fnDamp);
}

fn addParticleContact(i: u32, j: u32, pi: Particle, forceIn: vec2<f32>, countIn: u32) -> vec4<f32> {
  let pj = particles[j];
  var dx = pj.x - pi.x;
  var dy = pj.y - pi.y;
  var dist = sqrt(dx * dx + dy * dy);
  if (dist <= 1e-12) {
    dx = 1.0;
    dy = 0.0;
    dist = 1.0;
  }
  let nx = dx / dist;
  let ny = dy / dist;
  let ri = radiusOf(pi);
  let rj = radiusOf(pj);
  let overlap = ri + rj - dist;
  if (overlap <= 0.0) {
    return vec4<f32>(forceIn.x, forceIn.y, f32(countIn), 0.0);
  }
  let dvx = pj.vx - pi.vx;
  let dvy = pj.vy - pi.vy;
  let vn = dvx * nx + dvy * ny;
  let meff = (pi.m * pj.m) / max(1e-6, pi.m + pj.m);
  let fn = normalForce(params.kn, overlap, ri, rj, meff, params.e, vn, params.dt, params.contactModel, params.surfaceEnergy);
  return vec4<f32>(forceIn.x - fn * nx, forceIn.y - fn * ny, f32(countIn + 1u), 0.0);
}

fn addWallNormal(pi: Particle, nx: f32, ny: f32, overlap: f32, forceIn: vec2<f32>, countIn: u32) -> vec4<f32> {
  if (overlap <= 0.0) {
    return vec4<f32>(forceIn.x, forceIn.y, f32(countIn), 0.0);
  }
  let ri = radiusOf(pi);
  let vn = pi.vx * nx + pi.vy * ny;
  let fn = normalForce(params.knw, overlap, ri, -1.0, pi.m, params.ew, vn, params.dt, params.contactModel, params.surfaceEnergy);
  return vec4<f32>(forceIn.x + fn * nx, forceIn.y + fn * ny, f32(countIn + 1u), 0.0);
}

fn addSegmentWall(wall: Wall, pi: Particle, forceIn: vec2<f32>, countIn: u32) -> vec4<f32> {
  if (wall.ghost > 0.5) {
    return vec4<f32>(forceIn.x, forceIn.y, f32(countIn), 0.0);
  }
  let sx = wall.x1 - wall.x0;
  let sy = wall.y1 - wall.y0;
  let len2 = sx * sx + sy * sy;
  var t = 0.0;
  if (len2 > 1e-12) {
    t = clamp(((pi.x - wall.x0) * sx + (pi.y - wall.y0) * sy) / len2, 0.0, 1.0);
  }
  let cx = wall.x0 + t * sx;
  let cy = wall.y0 + t * sy;
  var nx = pi.x - cx;
  var ny = pi.y - cy;
  var dist = sqrt(nx * nx + ny * ny);
  if (dist <= 1e-12) {
    let len = sqrt(max(1e-12, len2));
    nx = -sy / len;
    ny = sx / len;
    dist = 0.0;
  } else {
    nx = nx / dist;
    ny = ny / dist;
  }
  let overlap = radiusOf(pi) + params.wallRadius - dist;
  return addWallNormal(pi, nx, ny, overlap, forceIn, countIn);
}

fn addCircleWall(circle: CircleWall, pi: Particle, forceIn: vec2<f32>, countIn: u32) -> vec4<f32> {
  if (circle.ghost > 0.5) {
    return vec4<f32>(forceIn.x, forceIn.y, f32(countIn), 0.0);
  }
  var dx = pi.x - circle.x;
  var dy = pi.y - circle.y;
  var d = sqrt(dx * dx + dy * dy);
  if (d <= 1e-12) {
    dx = 1.0;
    dy = 0.0;
    d = 1.0;
  }
  let ux = dx / d;
  let uy = dy / d;
  let signedDistance = d - circle.r;
  let side = select(-1.0, 1.0, signedDistance >= 0.0);
  let overlap = radiusOf(pi) + params.wallRadius - abs(signedDistance);
  return addWallNormal(pi, ux * side, uy * side, overlap, forceIn, countIn);
}

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (f32(i) >= params.count) {
    return;
  }

  var p = particles[i];
  var force = vec2<f32>(0.0, 0.0);
  var particleContactSides: u32 = 0u;
  var wallContacts: u32 = 0u;

  var j: u32 = 0u;
  loop {
    if (f32(j) >= params.count) {
      break;
    }
    if (j != i) {
      let result = addParticleContact(i, j, p, force, particleContactSides);
      force = result.xy;
      particleContactSides = u32(result.z);
    }
    j = j + 1u;
  }

  var widx: u32 = 0u;
  loop {
    if (f32(widx) >= params.wallCount) {
      break;
    }
    let result = addSegmentWall(walls[widx], p, force, wallContacts);
    force = result.xy;
    wallContacts = u32(result.z);
    widx = widx + 1u;
  }

  var cidx: u32 = 0u;
  loop {
    if (f32(cidx) >= params.circleCount) {
      break;
    }
    let result = addCircleWall(circles[cidx], p, force, wallContacts);
    force = result.xy;
    wallContacts = u32(result.z);
    cidx = cidx + 1u;
  }

  let ri = radiusOf(p);
  let top = addWallNormal(p, 0.0, 1.0, ri - p.y, force, wallContacts);
  force = top.xy;
  wallContacts = u32(top.z);
  let right = addWallNormal(p, -1.0, 0.0, ri - (params.width - p.x), force, wallContacts);
  force = right.xy;
  wallContacts = u32(right.z);
  let bottom = addWallNormal(p, 0.0, -1.0, ri - (params.height - p.y), force, wallContacts);
  force = bottom.xy;
  wallContacts = u32(bottom.z);
  let left = addWallNormal(p, 1.0, 0.0, ri - p.x, force, wallContacts);
  force = left.xy;
  wallContacts = u32(left.z);

  forces[i] = Force(force.x, force.y, 0.0, 0.0);
  contactCounts[i] = min(particleContactSides, 65535u) | (min(wallContacts, 65535u) << 16u);

  let fx = force.x + params.gx * p.m;
  let fy = force.y + params.gy * p.m;
  let nextAx = fx / max(1e-6, p.m);
  let nextAy = fy / max(1e-6, p.m);
  let dampF = 1.0 / (1.0 + params.damp * params.dt);

  var vx = (p.vx + (p.ax + nextAx) * 0.5 * params.dt) * dampF;
  var vy = (p.vy + (p.ay + nextAy) * 0.5 * params.dt) * dampF;
  let speed = sqrt(vx * vx + vy * vy);
  if (speed > params.maxSpeed) {
    let scale = params.maxSpeed / speed;
    vx = vx * scale;
    vy = vy * scale;
  }

  p.x = p.x + vx * params.dt + 0.5 * nextAx * params.dt * params.dt;
  p.y = p.y + vy * params.dt + 0.5 * nextAy * params.dt * params.dt;
  p.vx = vx;
  p.vy = vy;
  p.ax = nextAx;
  p.ay = nextAy;

  let wDamp = 1.0 / (1.0 + params.angularDamp * params.dt);
  p.w = p.w * wDamp;
  p.th = p.th + p.w * params.dt;

  particles[i] = p;
}
`;
