#!/usr/bin/env node
import { parentPort, workerData } from 'node:worker_threads';
import os from 'node:os';
import path from 'node:path';

const simBundleUrl = workerData?.simBundleUrl;
if (!simBundleUrl) throw new Error('Missing simBundleUrl in workerData');

let DEMSimCtor;
async function init() {
  const mod = await import(simBundleUrl);
  DEMSimCtor = mod.D;
}

function safeCount(value, max) {
  const next = Math.floor(Number(value));
  if (!Number.isFinite(next) || next < 0 || next > max) throw new Error('invalid array count');
  return next;
}

function copyInto(source, target, length, name, required = true) {
  if (!Array.isArray(source)) {
    if (required) throw new Error(`missing ${name} array`);
    return;
  }
  if (source.length < length) throw new Error(`short ${name} array`);
  for (let i = 0; i < length; i++) {
    const value = Number(source[i]);
    if (!Number.isFinite(value)) throw new Error(`invalid ${name} value`);
    target[i] = value;
  }
}

function toArray(source, length) {
  return Array.from({ length }, (_, i) => source[i]);
}

parentPort.on('message', async (msg) => {
  const { id, request } = msg;
  try {
    if (!DEMSimCtor) await init();
    if (!request || request.type !== 'step' || !request.snapshot) throw new Error('expected step request');
    const snapshot = request.snapshot;
    const n = safeCount(snapshot.n, snapshot.maxN || 10000);
    const nWalls = safeCount(snapshot.nWalls || 0, 200000);
    const nCircleWalls = safeCount(snapshot.nCircleWalls || 0, 200000);
    const params = { ...defaultParams(), ...(snapshot.params || {}) };
    const sim = new DEMSimCtor(Math.max(Number(snapshot.maxN) || n || 1, n, 1), Number(snapshot.width) || 1, Number(snapshot.height) || 1, params);

    sim.n = n;
    copyInto(snapshot.x, sim.x, n, 'x');
    copyInto(snapshot.y, sim.y, n, 'y');
    copyInto(snapshot.vx, sim.vx, n, 'vx');
    copyInto(snapshot.vy, sim.vy, n, 'vy');
    copyInto(snapshot.ax, sim.ax, n, 'ax', false);
    copyInto(snapshot.ay, sim.ay, n, 'ay', false);
    copyInto(snapshot.a, sim.a, n, 'a');
    copyInto(snapshot.b, sim.b, n, 'b');
    copyInto(snapshot.shape, sim.shape, n, 'shape');
    copyInto(snapshot.superellipsePower, sim.superellipsePower, n, 'superellipsePower', false);
    copyInto(snapshot.th, sim.th, n, 'th');
    copyInto(snapshot.w, sim.w, n, 'w');
    copyInto(snapshot.m, sim.m, n, 'm');
    copyInto(snapshot.I, sim.I, n, 'I');

    while (sim.wx0.length < nWalls) {
      sim.nWalls = sim.wx0.length;
      sim.ensureWallCapacity();
    }
    sim.nWalls = nWalls;
    copyInto(snapshot.wx0, sim.wx0, nWalls, 'wx0', false);
    copyInto(snapshot.wy0, sim.wy0, nWalls, 'wy0', false);
    copyInto(snapshot.wx1, sim.wx1, nWalls, 'wx1', false);
    copyInto(snapshot.wy1, sim.wy1, nWalls, 'wy1', false);
    copyInto(snapshot.wallGroup, sim.wallGroup, nWalls, 'wallGroup', false);
    copyInto(snapshot.wallGhost, sim.wallGhost, nWalls, 'wallGhost', false);
    copyInto(snapshot.wallEndpointMask, sim.wallEndpointMask, nWalls, 'wallEndpointMask', false);
    copyInto(snapshot.wallEndpointScaleStart, sim.wallEndpointScaleStart, nWalls, 'wallEndpointScaleStart', false);
    copyInto(snapshot.wallEndpointScaleEnd, sim.wallEndpointScaleEnd, nWalls, 'wallEndpointScaleEnd', false);
    while (sim.circleX.length < nCircleWalls) {
      sim.nCircleWalls = sim.circleX.length;
      sim.ensureCircleWallCapacity();
    }
    sim.nCircleWalls = nCircleWalls;
    copyInto(snapshot.circleX, sim.circleX, nCircleWalls, 'circleX', false);
    copyInto(snapshot.circleY, sim.circleY, nCircleWalls, 'circleY', false);
    copyInto(snapshot.circleR, sim.circleR, nCircleWalls, 'circleR', false);
    copyInto(snapshot.circleGroup, sim.circleGroup, nCircleWalls, 'circleGroup', false);
    copyInto(snapshot.circleGhost, sim.circleGhost, nCircleWalls, 'circleGhost', false);

    sim.step();

    const response = {
      type: 'result',
      requestId: request.requestId,
      n: sim.n,
      contactCount: sim.contactCount,
      x: toArray(sim.x, sim.n),
      y: toArray(sim.y, sim.n),
      vx: toArray(sim.vx, sim.n),
      vy: toArray(sim.vy, sim.n),
      ax: toArray(sim.ax, sim.n),
      ay: toArray(sim.ay, sim.n),
      contactFx: toArray(sim.contactFx, sim.n),
      contactFy: toArray(sim.contactFy, sim.n),
      th: toArray(sim.th, sim.n),
      w: toArray(sim.w, sim.n),
      remoteWorkerCount: os.cpus().length,
    };

    parentPort.postMessage({ id, response });
  } catch (err) {
    parentPort.postMessage({ id, error: err instanceof Error ? err.message : String(err) });
  }
});

function defaultParams() {
  return {
    particleShape: 'sphere',
    contactModel: 'hertz-mindlin',
    particleDensity: 2.5,
    superellipsePower: 4,
    polygonEdges: 6,
    kn: 1e7,
    kt: 8e6,
    jkrSurfaceEnergy: 0,
    e: 0.7,
    knw: 2e7,
    ktw: 8e6,
    ew: 0.7,
    mu: 0.3,
    muw: 0.35,
    g: 1500,
    gx: 0,
    gy: 1500,
    damp: 0.45,
    dt: 1 / 240,
    substeps: 4,
    cell: 36,
    rollingDrag: 0.12,
    maxSpeed: 2200,
    wallRadius: 2,
    useOrientationCache: true,
  };
}
