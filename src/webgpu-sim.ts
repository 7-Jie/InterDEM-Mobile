import type { DEMSim } from './sim';

type GPUDeviceLike = any;
type GPUBufferLike = any;
type GPUComputePipelineLike = any;
type GPUBindGroupLike = any;

const STATE_STRIDE = 12;
const FORCE_STRIDE = 4;
const PARAM_STRIDE = 16;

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

export class WebGPUSimIntegrator {
  private adapter: any = null;
  private device: GPUDeviceLike | null = null;
  private pipeline: GPUComputePipelineLike | null = null;
  private bindGroup: GPUBindGroupLike | null = null;
  private stateBuffer: GPUBufferLike | null = null;
  private forceBuffer: GPUBufferLike | null = null;
  private paramBuffer: GPUBufferLike | null = null;
  private readbackBuffer: GPUBufferLike | null = null;
  private stateCapacity = 0;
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
    if (this.ready) return 'WebGPU integration';
    if (!this.supported) return 'WebGPU unavailable';
    if (this.unavailableReason) return `WebGPU unavailable: ${this.unavailableReason}`;
    return 'WebGPU initializing';
  }

  async integrate(
    sim: DEMSim,
    fx: Float32Array,
    fy: Float32Array,
    torque: Float32Array,
    stepDt: number,
    particleCount: number,
  ) {
    if (particleCount <= 0) return false;
    const initialized = await this.ensureReady(particleCount);
    if (!initialized || !this.device || !this.pipeline) return false;

    try {
      this.ensureBuffers(particleCount);
      const state = this.packState(sim, particleCount);
      const forces = this.packForces(fx, fy, torque, particleCount);
      const params = this.packParams(sim, stepDt, particleCount);

      this.device.queue.writeBuffer(this.stateBuffer, 0, state);
      this.device.queue.writeBuffer(this.forceBuffer, 0, forces);
      this.device.queue.writeBuffer(this.paramBuffer, 0, params);

      const encoder = this.device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(this.pipeline);
      pass.setBindGroup(0, this.bindGroup);
      pass.dispatchWorkgroups(Math.ceil(particleCount / 128));
      pass.end();
      encoder.copyBufferToBuffer(this.stateBuffer, 0, this.readbackBuffer, 0, particleCount * STATE_STRIDE * 4);
      this.device.queue.submit([encoder.finish()]);

      await this.readbackBuffer.mapAsync(GPUMapModeFlags.READ);
      const mapped = this.readbackBuffer.getMappedRange(0, particleCount * STATE_STRIDE * 4);
      this.unpackState(sim, new Float32Array(mapped), particleCount);
      this.readbackBuffer.unmap();
      return true;
    } catch (error) {
      this.disable(error instanceof Error ? error.message : 'compute failed');
      return false;
    }
  }

  private async ensureReady(capacity: number) {
    if (this.ready) {
      this.ensureBuffers(capacity);
      return true;
    }
    if (!this.supported) {
      this.unavailableReason = 'navigator.gpu is missing';
      return false;
    }
    if (!this.initializing) this.initializing = this.initialize(capacity);
    return this.initializing;
  }

  private async initialize(capacity: number) {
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
      this.ensureBuffers(capacity);
      return true;
    } catch (error) {
      this.disable(error instanceof Error ? error.message : 'initialization failed');
      return false;
    }
  }

  private ensureBuffers(capacity: number) {
    if (!this.device || !this.pipeline) return;
    if (this.stateCapacity >= capacity && this.stateBuffer && this.forceBuffer && this.paramBuffer && this.readbackBuffer) return;

    this.destroyBuffers();
    this.stateCapacity = nextCapacity(capacity);
    const stateBytes = this.stateCapacity * STATE_STRIDE * 4;
    const forceBytes = this.stateCapacity * FORCE_STRIDE * 4;
    this.stateBuffer = this.device.createBuffer({
      size: stateBytes,
      usage: GPUBufferUsageFlags.STORAGE | GPUBufferUsageFlags.COPY_DST | GPUBufferUsageFlags.COPY_SRC,
    });
    this.forceBuffer = this.device.createBuffer({
      size: forceBytes,
      usage: GPUBufferUsageFlags.STORAGE | GPUBufferUsageFlags.COPY_DST,
    });
    this.paramBuffer = this.device.createBuffer({
      size: PARAM_STRIDE * 4,
      usage: GPUBufferUsageFlags.UNIFORM | GPUBufferUsageFlags.COPY_DST,
    });
    this.readbackBuffer = this.device.createBuffer({
      size: stateBytes,
      usage: GPUBufferUsageFlags.MAP_READ | GPUBufferUsageFlags.COPY_DST,
    });
    this.bindGroup = this.device.createBindGroup({
      layout: this.pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.stateBuffer } },
        { binding: 1, resource: { buffer: this.forceBuffer } },
        { binding: 2, resource: { buffer: this.paramBuffer } },
      ],
    });
  }

  private packState(sim: DEMSim, particleCount: number) {
    const state = new Float32Array(particleCount * STATE_STRIDE);
    for (let i = 0; i < particleCount; i++) {
      const o = i * STATE_STRIDE;
      state[o] = sim.x[i];
      state[o + 1] = sim.y[i];
      state[o + 2] = sim.vx[i];
      state[o + 3] = sim.vy[i];
      state[o + 4] = sim.ax[i];
      state[o + 5] = sim.ay[i];
      state[o + 6] = sim.w[i];
      state[o + 7] = sim.th[i];
      state[o + 8] = sim.m[i];
      state[o + 9] = sim.I[i];
      state[o + 10] = sim.a[i];
      state[o + 11] = sim.b[i];
    }
    return state;
  }

  private packForces(fx: Float32Array, fy: Float32Array, torque: Float32Array, particleCount: number) {
    const forces = new Float32Array(particleCount * FORCE_STRIDE);
    for (let i = 0; i < particleCount; i++) {
      const o = i * FORCE_STRIDE;
      forces[o] = fx[i];
      forces[o + 1] = fy[i];
      forces[o + 2] = torque[i];
    }
    return forces;
  }

  private packParams(sim: DEMSim, stepDt: number, particleCount: number) {
    const params = new Float32Array(PARAM_STRIDE);
    params[0] = particleCount;
    params[1] = sim.p.gx;
    params[2] = sim.p.gy;
    params[3] = Math.max(0, sim.p.damp);
    params[4] = Math.max(0, sim.p.damp + sim.p.rollingDrag);
    params[5] = Math.max(1, sim.p.maxSpeed);
    params[6] = stepDt;
    params[7] = sim.width;
    params[8] = sim.height;
    return params;
  }

  private unpackState(sim: DEMSim, state: Float32Array, particleCount: number) {
    for (let i = 0; i < particleCount; i++) {
      const o = i * STATE_STRIDE;
      const x = state[o];
      const y = state[o + 1];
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
      sim.vx[i] = state[o + 2];
      sim.vy[i] = state[o + 3];
      sim.ax[i] = state[o + 4];
      sim.ay[i] = state[o + 5];
      sim.w[i] = state[o + 6];
      sim.th[i] = state[o + 7];
      sim.enforceSweptWallConstraints(i, prevX, prevY);
    }
  }

  private disable(reason: string) {
    this.unavailableReason = reason;
    if (!this.warned) {
      console.warn(`[WebGPU] Falling back to CPU integration: ${reason}`);
      this.warned = true;
    }
    this.destroyBuffers();
    this.device = null;
    this.pipeline = null;
    this.bindGroup = null;
    this.initializing = null;
  }

  dispose() {
    this.destroyBuffers();
    this.device = null;
    this.pipeline = null;
    this.bindGroup = null;
    this.initializing = null;
  }

  private destroyBuffers() {
    for (const buffer of [this.stateBuffer, this.forceBuffer, this.paramBuffer, this.readbackBuffer]) {
      try {
        buffer?.destroy?.();
      } catch {
        // Ignore browser-specific destroy failures during fallback.
      }
    }
    this.stateBuffer = null;
    this.forceBuffer = null;
    this.paramBuffer = null;
    this.readbackBuffer = null;
    this.bindGroup = null;
    this.stateCapacity = 0;
  }
}

function nextCapacity(n: number) {
  let cap = 256;
  while (cap < n) cap *= 2;
  return cap;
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

struct Force {
  fx: f32,
  fy: f32,
  torque: f32,
  pad: f32,
};

struct Params {
  count: f32,
  gx: f32,
  gy: f32,
  damp: f32,
  angularDamp: f32,
  maxSpeed: f32,
  dt: f32,
  width: f32,
  height: f32,
  pad0: f32,
  pad1: f32,
  pad2: f32,
  pad3: f32,
  pad4: f32,
  pad5: f32,
  pad6: f32,
};

@group(0) @binding(0) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(1) var<storage, read> forces: array<Force>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (f32(i) >= params.count) {
    return;
  }

  var p = particles[i];
  let f = forces[i];
  let dt = params.dt;
  let mass = max(1e-6, p.m);
  let inertia = max(1e-6, p.inertia);
  let fx = f.fx + params.gx * p.m;
  let fy = f.fy + params.gy * p.m;
  let nextAx = fx / mass;
  let nextAy = fy / mass;
  let dampF = 1.0 / (1.0 + params.damp * dt);

  var vx = (p.vx + (p.ax + nextAx) * 0.5 * dt) * dampF;
  var vy = (p.vy + (p.ay + nextAy) * 0.5 * dt) * dampF;
  let speed = sqrt(vx * vx + vy * vy);
  if (speed > params.maxSpeed) {
    let scale = params.maxSpeed / speed;
    vx *= scale;
    vy *= scale;
  }

  p.x = p.x + vx * dt + 0.5 * nextAx * dt * dt;
  p.y = p.y + vy * dt + 0.5 * nextAy * dt * dt;
  p.vx = vx;
  p.vy = vy;
  p.ax = nextAx;
  p.ay = nextAy;

  let angularAcceleration = f.torque / inertia;
  let wDamp = 1.0 / (1.0 + params.angularDamp * dt);
  p.w = (p.w + angularAcceleration * dt) * wDamp;
  p.th = p.th + p.w * dt + 0.5 * angularAcceleration * dt * dt;

  particles[i] = p;
}
`;
