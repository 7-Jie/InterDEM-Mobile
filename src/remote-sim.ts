import { DEMSim } from './sim';

interface RemoteStepRequest {
  type: 'step';
  requestId: number;
  protocol: 'interdem-remote-v1';
  snapshot: unknown;
}

interface RemoteStepResponse {
  type: 'result' | 'state';
  requestId: number;
  n?: number;
  contactCount?: number;
  x?: number[];
  y?: number[];
  vx?: number[];
  vy?: number[];
  ax?: number[];
  ay?: number[];
  contactFx?: number[];
  contactFy?: number[];
  th?: number[];
  w?: number[];
  remoteWorkerCount?: number;
}

export interface RemoteComputeStatus {
  enabled: boolean;
  connected: boolean;
  label: string;
  message: string;
  endpoint: string;
  roundTripMs: number | null;
  remoteWorkerCount: number | null;
}

export interface LocalSimRunner {
  step(): Promise<void>;
}

export class RemoteSimController {
  private socket: WebSocket | null = null;
  private requestId = 0;
  private inFlight: Promise<void> | null = null;
  private enabled = false;
  private endpoint = '';
  private message = 'Remote compute is off. Local browser physics is active.';
  private roundTripMs: number | null = null;
  private snapshotParticleCount = 0;
  private remoteWorkerCount: number | null = null;
  private pollTimer: number | null = null;

  constructor(private readonly sim: DEMSim) {}

  get status(): RemoteComputeStatus {
    const connected = this.socket?.readyState === WebSocket.OPEN;
    return {
      enabled: this.enabled,
      connected,
      endpoint: this.endpoint,
      roundTripMs: this.roundTripMs,
      remoteWorkerCount: this.remoteWorkerCount,
      label: connected ? 'Remote' : this.enabled ? 'Local fallback' : 'Local',
      message: this.message,
    };
  }

  async connect(rawEndpoint: string) {
    const endpoint = normalizeEndpoint(rawEndpoint);
    if (!endpoint) {
      this.enabled = false;
      this.disconnect('Enter a WebSocket endpoint, or leave it blank to use this app server.');
      return;
    }

    this.disconnect();
    this.enabled = true;
    this.endpoint = endpoint;
    this.message = `Connecting to ${endpoint}...`;

    await new Promise<void>((resolve, reject) => {
      let socket: WebSocket;
      try {
        socket = new WebSocket(endpoint);
      } catch (error) {
        reject(error);
        return;
      }

      const timeout = window.setTimeout(() => {
        cleanup();
        socket.close();
        reject(new Error('connection timeout'));
      }, 4000);

      const cleanup = () => {
        window.clearTimeout(timeout);
        socket.removeEventListener('open', onOpen);
        socket.removeEventListener('error', onError);
      };

      const onOpen = () => {
        cleanup();
        this.socket = socket;
        this.message = `Connected to ${endpoint}. Remote physics will run the next steps.`;
        this.startPolling();
        socket.addEventListener('close', () => {
          if (this.socket === socket) {
            this.socket = null;
            if (this.enabled) this.message = 'Remote connection closed. Local fallback is active.';
            this.stopPolling();
          }
        });
        socket.addEventListener('error', () => {
          if (this.enabled) this.message = 'Remote connection error. Local fallback is active.';
        });
        resolve();
      };

      const onError = () => {
        cleanup();
        reject(new Error('connection failed'));
      };

      socket.addEventListener('open', onOpen);
      socket.addEventListener('error', onError);
    }).catch((error) => {
      this.socket = null;
      this.message = `Could not connect: ${error instanceof Error ? error.message : 'unknown error'}. Local fallback is active.`;
    });
  }

  disconnect(message = 'Remote compute is off. Local browser physics is active.') {
    this.enabled = false;
    this.inFlight = null;
    this.roundTripMs = null;
    this.remoteWorkerCount = null;
    this.stopPolling();
    if (this.socket) {
      this.socket.close();
      this.socket = null;
    }
    this.message = message;
  }

  private startPolling() {
    this.stopPolling();
    if (!this.socket) return;
    this.pollTimer = window.setInterval(() => {
      if (!this.socket || this.socket.readyState !== WebSocket.OPEN) return;
      const id = ++this.requestId;
      const msg = { type: 'info', requestId: id };
      const onMessage = (event: MessageEvent) => {
        let data: unknown;
        try { data = typeof event.data === 'string' ? JSON.parse(event.data) : event.data; } catch { return; }
        if (!data || typeof data !== 'object') return;
        const candidate = data as Partial<RemoteStepResponse>;
        if ((candidate.type === 'result' || candidate.type === 'state') && Number.isInteger(candidate.requestId) && candidate.requestId === id) {
          if (Number.isInteger(candidate.remoteWorkerCount)) this.remoteWorkerCount = candidate.remoteWorkerCount ?? null;
        }
      };
      this.socket.addEventListener('message', onMessage, { once: true });
      try { this.socket.send(JSON.stringify(msg)); } catch {}
    }, 2000);
  }

  private stopPolling() {
    if (this.pollTimer !== null) {
      window.clearInterval(this.pollTimer);
      this.pollTimer = null;
    }
  }

  async step(localRunner: LocalSimRunner) {
    if (!this.enabled || this.socket?.readyState !== WebSocket.OPEN) {
      await localRunner.step();
      return;
    }

    if (this.inFlight) return this.inFlight;
    this.inFlight = this.remoteStep(localRunner);
    try {
      await this.inFlight;
    } finally {
      this.inFlight = null;
    }
  }

  private async remoteStep(localRunner: LocalSimRunner) {
    const socket = this.socket;
    if (!socket || socket.readyState !== WebSocket.OPEN) {
      await localRunner.step();
      return;
    }

    const requestId = ++this.requestId;
    const started = performance.now();
    try {
      this.snapshotParticleCount = this.sim.n;
      const response = await this.requestStep(socket, {
        type: 'step',
        protocol: 'interdem-remote-v1',
        requestId,
        snapshot: this.makeSnapshot(),
      });
      this.applyRemoteState(response);
      this.roundTripMs = performance.now() - started;
      this.message = `Remote step OK from ${this.endpoint} (${this.roundTripMs.toFixed(0)} ms).`;
    } catch (error) {
      this.roundTripMs = null;
      this.message = `Remote step failed: ${error instanceof Error ? error.message : 'unknown error'}. Local fallback is active.`;
      await localRunner.step();
    }
  }

  private requestStep(socket: WebSocket, request: RemoteStepRequest) {
    return new Promise<RemoteStepResponse>((resolve, reject) => {
      const timeout = window.setTimeout(() => {
        cleanup();
        reject(new Error('remote response timeout'));
      }, 2500);

      const cleanup = () => {
        window.clearTimeout(timeout);
        socket.removeEventListener('message', onMessage);
        socket.removeEventListener('error', onError);
        socket.removeEventListener('close', onClose);
      };

      const onMessage = (event: MessageEvent) => {
        let data: unknown;
        try {
          data = typeof event.data === 'string' ? JSON.parse(event.data) : event.data;
        } catch {
          return;
        }
        if (!isRemoteStepResponse(data) || data.requestId !== request.requestId) return;
        cleanup();
        resolve(data);
      };

      const onError = () => {
        cleanup();
        reject(new Error('remote socket error'));
      };

      const onClose = () => {
        cleanup();
        reject(new Error('remote socket closed'));
      };

      socket.addEventListener('message', onMessage);
      socket.addEventListener('error', onError);
      socket.addEventListener('close', onClose);
      socket.send(JSON.stringify(request));
    });
  }

  private makeSnapshot() {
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
      params: { ...this.sim.p },
      wallRevision: this.sim.wallRevision,
      stateRevision: this.sim.stateRevision,
      x: toArray(this.sim.x, n),
      y: toArray(this.sim.y, n),
      vx: toArray(this.sim.vx, n),
      vy: toArray(this.sim.vy, n),
      ax: toArray(this.sim.ax, n),
      ay: toArray(this.sim.ay, n),
      a: toArray(this.sim.a, n),
      b: toArray(this.sim.b, n),
      shape: toArray(this.sim.shape, n),
      superellipsePower: toArray(this.sim.superellipsePower, n),
      th: toArray(this.sim.th, n),
      w: toArray(this.sim.w, n),
      m: toArray(this.sim.m, n),
      I: toArray(this.sim.I, n),
      wx0: toArray(this.sim.wx0, nWalls),
      wy0: toArray(this.sim.wy0, nWalls),
      wx1: toArray(this.sim.wx1, nWalls),
      wy1: toArray(this.sim.wy1, nWalls),
      wallGroup: toArray(this.sim.wallGroup, nWalls),
      wallGhost: toArray(this.sim.wallGhost, nWalls),
      wallEndpointMask: toArray(this.sim.wallEndpointMask, nWalls),
      wallEndpointScaleStart: toArray(this.sim.wallEndpointScaleStart, nWalls),
      wallEndpointScaleEnd: toArray(this.sim.wallEndpointScaleEnd, nWalls),
      circleX: toArray(this.sim.circleX, nCircleWalls),
      circleY: toArray(this.sim.circleY, nCircleWalls),
      circleR: toArray(this.sim.circleR, nCircleWalls),
      circleGroup: toArray(this.sim.circleGroup, nCircleWalls),
      circleGhost: toArray(this.sim.circleGhost, nCircleWalls),
    };
  }

  private applyRemoteState(response: RemoteStepResponse) {
    const remoteN = response.n ?? this.sim.n;
    const locallyAddedCount = this.sim.n - this.snapshotParticleCount;
    const finalN = remoteN + locallyAddedCount;

    if (!Number.isInteger(finalN) || finalN < 0 || finalN > this.sim.maxN) {
      throw new Error('invalid particle count');
    }

    // Only update positions for particles that came from the remote step
    // Locally-added particles keep their current state
    if (!Number.isInteger(remoteN) || remoteN < 0 || remoteN > this.sim.maxN) {
      throw new Error('invalid remote particle count');
    }

    copyRemoteArray(response.x, this.sim.x, remoteN, 'x');
    copyRemoteArray(response.y, this.sim.y, remoteN, 'y');
    copyRemoteArray(response.vx, this.sim.vx, remoteN, 'vx');
    copyRemoteArray(response.vy, this.sim.vy, remoteN, 'vy');
    if (response.ax) copyRemoteArray(response.ax, this.sim.ax, remoteN, 'ax');
    if (response.ay) copyRemoteArray(response.ay, this.sim.ay, remoteN, 'ay');
    if (response.contactFx) copyRemoteArray(response.contactFx, this.sim.contactFx, remoteN, 'contactFx');
    if (response.contactFy) copyRemoteArray(response.contactFy, this.sim.contactFy, remoteN, 'contactFy');
    copyRemoteArray(response.th, this.sim.th, remoteN, 'th');
    copyRemoteArray(response.w, this.sim.w, remoteN, 'w');

    // Preserve locally-added particles by maintaining the higher count
    this.sim.n = finalN;

    if (Number.isFinite(response.contactCount)) {
      this.sim.contactCount = Math.max(0, Math.round(response.contactCount ?? 0));
    }
    const remoteWorkerCount = response.remoteWorkerCount;
    if (typeof remoteWorkerCount === 'number' && Number.isInteger(remoteWorkerCount) && remoteWorkerCount > 0) {
      this.remoteWorkerCount = remoteWorkerCount;
    }
    this.sim.stateRevision++;
  }
}

function normalizeEndpoint(raw: string) {
  const trimmed = raw.trim();
  if (!trimmed && typeof window !== 'undefined') {
    const scheme = window.location.protocol === 'https:' ? 'wss' : 'ws';
    return `${scheme}://${window.location.host}/compute`;
  }
  if (!trimmed) return '';
  const endpoint = /^wss?:\/\//i.test(trimmed)
    ? trimmed
    : /^https?:\/\//i.test(trimmed)
      ? trimmed.replace(/^http/i, 'ws')
      : `ws://${trimmed}`;
  try {
    const url = new URL(endpoint);
    if (url.pathname === '/' || url.pathname === '') url.pathname = '/compute';
    return url.toString();
  } catch {
    return endpoint;
  }
}

function toArray(source: ArrayLike<number>, length: number) {
  return Array.from({ length }, (_, i) => source[i]);
}

function copyRemoteArray(source: number[] | undefined, target: Float32Array, length: number, name: string) {
  if (!Array.isArray(source) || source.length < length) throw new Error(`missing ${name} array`);
  for (let i = 0; i < length; i++) {
    const value = Number(source[i]);
    if (!Number.isFinite(value)) throw new Error(`invalid ${name} value`);
    target[i] = value;
  }
}

function isRemoteStepResponse(data: unknown): data is RemoteStepResponse {
  if (!data || typeof data !== 'object') return false;
  const candidate = data as Partial<RemoteStepResponse>;
  return (candidate.type === 'result' || candidate.type === 'state') && Number.isInteger(candidate.requestId);
}
