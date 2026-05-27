#!/usr/bin/env node
import crypto from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { Worker } from 'node:worker_threads';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, '..');
const distDir = path.join(rootDir, 'dist');
const host = process.env.HOST || '0.0.0.0';
const port = Number(process.env.PORT || 8787);

async function findSimBundleUrl() {
  const assetsDir = path.join(distDir, 'assets');
  let files;
  try {
    files = fs.readdirSync(assetsDir);
  } catch {
    throw new Error('Missing dist/assets. Run `npm run build` before starting the remote compute server.');
  }

  const simBundle = files
    .filter((file) => /^sim-.*\.js$/.test(file))
    .map((file) => ({ file, mtime: fs.statSync(path.join(assetsDir, file)).mtimeMs }))
    .sort((a, b) => b.mtime - a.mtime)[0]?.file;

  if (!simBundle) throw new Error('Could not find built sim bundle. Run `npm run build` first.');
  return pathToFileURL(path.join(assetsDir, simBundle)).href;
}

// Locate the built sim bundle and create a worker pool to perform remote steps
const simBundleUrl = await findSimBundleUrl();
const cpuCount = Math.max(1, os.cpus().length || 1);
const WORKER_COUNT = Math.max(1, Math.min(cpuCount, Number(process.env.WORKER_COUNT || cpuCount)));
const workers = [];
let nextWorker = 0;
const pending = new Map();
let taskId = 0;

for (let i = 0; i < WORKER_COUNT; i++) {
  const w = new Worker(path.join(__dirname, 'remote-worker.mjs'), { workerData: { simBundleUrl } });
  w.on('message', (msg) => {
    if (!msg || typeof msg !== 'object') return;
    const { id, response, error } = msg;
    const entry = pending.get(id);
    if (!entry) return;
    pending.delete(id);
    if (error) entry.reject(new Error(error)); else entry.resolve(response);
  });
  w.on('error', (err) => console.error('[remote-worker] worker error:', err));
  w.on('exit', (code) => console.info(`[remote-worker] exit code ${code}`));
  workers.push(w);
}

const server = http.createServer((request, response) => {
  serveStatic(request, response);
});

// Global error handlers to avoid process exit on unexpected socket errors
process.on('uncaughtException', (err) => {
  console.error('[uncaughtException]', err && err.stack ? err.stack : err);
});
process.on('unhandledRejection', (reason) => {
  console.error('[unhandledRejection]', reason);
});

server.on('clientError', (err, sock) => {
  try { sock.end('HTTP/1.1 400 Bad Request\r\n\r\n'); } catch (e) {}
});

server.on('upgrade', (request, socket) => {
  if (request.url && !request.url.startsWith('/compute')) {
    socket.destroy();
    return;
  }

  const key = request.headers['sec-websocket-key'];
  if (typeof key !== 'string') {
    socket.destroy();
    return;
  }

  const accept = crypto
    .createHash('sha1')
    .update(`${key}258EAFA5-E914-47DA-95CA-C5AB0DC85B11`)
    .digest('base64');

  socket.write(
    [
      'HTTP/1.1 101 Switching Protocols',
      'Upgrade: websocket',
      'Connection: Upgrade',
      `Sec-WebSocket-Accept: ${accept}`,
      '',
      '',
    ].join('\r\n'),
  );

  // Avoid crashing on malformed sockets; handle errors per-socket
  socket.on('error', (err) => {
    console.warn('[socket] error:', err && err.message);
    try { socket.destroy(); } catch {}
  });
  socket.on('close', () => {});

  let buffer = Buffer.alloc(0);
  socket.on('data', async (chunk) => {
    try {
      buffer = Buffer.concat([buffer, chunk]);
      while (true) {
        const frame = readFrame(buffer);
        if (!frame) break;
        buffer = buffer.subarray(frame.bytesRead);
        if (frame.opcode === 8) {
          try { socket.end(); } catch {}
          break;
        }
        if (frame.opcode !== 1) continue;
        let requestObj;
        try {
          requestObj = JSON.parse(frame.payload.toString('utf8'));
        } catch (error) {
          try {
            socket.write(writeFrame(JSON.stringify({ type: 'error', requestId: 0, message: 'invalid json' })));
          } catch {}
          continue;
        }

        // Lightweight info request handled directly by server
        if (requestObj && requestObj.type === 'info') {
          try {
            socket.write(writeFrame(JSON.stringify({ type: 'state', requestId: requestObj.requestId || 0, remoteWorkerCount: os.cpus().length })));
          } catch {}
          continue;
        }

        // Dispatch the request to a worker thread
        try {
          const id = ++taskId;
          const worker = workers[nextWorker];
          nextWorker = (nextWorker + 1) % workers.length;
          const promise = new Promise((resolve, reject) => {
            const timeout = setTimeout(() => {
              pending.delete(id);
              reject(new Error('worker timeout'));
            }, 10000);
            pending.set(id, { resolve: (res) => { clearTimeout(timeout); resolve(res); }, reject: (err) => { clearTimeout(timeout); reject(err); } });
          });
          worker.postMessage({ id, request: requestObj });
          const response = await promise;
          try { socket.write(writeFrame(JSON.stringify(response))); } catch (err) { /* socket may be closed */ }
        } catch (err) {
          try { socket.write(writeFrame(JSON.stringify({ type: 'error', requestId: 0, message: err instanceof Error ? err.message : 'worker error' }))); } catch {}
        }
      }
    } catch (err) {
      console.warn('[socket data handler] error:', err && err.message);
      try { socket.destroy(); } catch {}
    }
  });
});

server.listen(port, host, () => {
  console.log(`InterDEM remote DEM server listening on http://${host}:${port}/InterDEM-Mobile/`);
  for (const address of localAddresses()) {
    console.log(`Open app:    http://${address}:${port}/InterDEM-Mobile/`);
    console.log(`Compute URL: ws://${address}:${port}/compute`);
  }
});

async function importLatestSimBundle() {
  const assetsDir = path.join(distDir, 'assets');
  let files;
  try {
    files = fs.readdirSync(assetsDir);
  } catch {
    throw new Error('Missing dist/assets. Run `npm run build` before starting the remote compute server.');
  }

  const simBundle = files
    .filter((file) => /^sim-.*\.js$/.test(file))
    .map((file) => ({ file, mtime: fs.statSync(path.join(assetsDir, file)).mtimeMs }))
    .sort((a, b) => b.mtime - a.mtime)[0]?.file;

  if (!simBundle) throw new Error('Could not find built sim bundle. Run `npm run build` first.');
  return import(pathToFileURL(path.join(assetsDir, simBundle)).href);
}

function stepRemoteDem(request) {
  if (!request || request.type !== 'step' || !request.snapshot) throw new Error('expected step request');
  const snapshot = request.snapshot;
  const n = safeCount(snapshot.n, snapshot.maxN || 10000);
  const nWalls = safeCount(snapshot.nWalls || 0, 200000);
  const nCircleWalls = safeCount(snapshot.nCircleWalls || 0, 200000);
  const params = { ...defaultParams(), ...snapshot.params };
  const sim = new DEMSim(Math.max(Number(snapshot.maxN) || n || 1, n, 1), Number(snapshot.width) || 1, Number(snapshot.height) || 1, params);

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

  return {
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
}

function serveStatic(request, response) {
  const rawUrl = new URL(request.url || '/', `http://${request.headers.host || 'localhost'}`);
  let pathname = decodeURIComponent(rawUrl.pathname);
  if (pathname === '/') {
    response.writeHead(302, { Location: '/InterDEM-Mobile/' });
    response.end();
    return;
  }
  if (pathname === '/compute') {
    response.writeHead(426, { 'content-type': 'text/plain; charset=utf-8' });
    response.end('Use a WebSocket client for /compute.\n');
    return;
  }
  if (pathname.startsWith('/InterDEM-Mobile/')) pathname = pathname.slice('/InterDEM-Mobile/'.length);
  const relative = pathname || 'index.html';
  const candidate = path.normalize(path.join(distDir, relative));
  if (!candidate.startsWith(distDir)) {
    response.writeHead(403);
    response.end();
    return;
  }
  const file = fs.existsSync(candidate) && fs.statSync(candidate).isFile() ? candidate : path.join(distDir, 'index.html');
  response.writeHead(200, { 'content-type': contentType(file) });
  fs.createReadStream(file).pipe(response);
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

function localAddresses() {
  const addresses = [];
  for (const entries of Object.values(os.networkInterfaces())) {
    for (const entry of entries || []) {
      if (entry.family === 'IPv4' && !entry.internal) addresses.push(entry.address);
    }
  }
  return addresses;
}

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

function contentType(file) {
  if (file.endsWith('.html')) return 'text/html; charset=utf-8';
  if (file.endsWith('.js')) return 'text/javascript; charset=utf-8';
  if (file.endsWith('.css')) return 'text/css; charset=utf-8';
  if (file.endsWith('.json')) return 'application/json; charset=utf-8';
  if (file.endsWith('.svg')) return 'image/svg+xml';
  return 'application/octet-stream';
}

function readFrame(buffer) {
  if (buffer.length < 2) return null;
  const byte0 = buffer[0];
  const byte1 = buffer[1];
  const opcode = byte0 & 0x0f;
  const masked = (byte1 & 0x80) !== 0;
  let length = byte1 & 0x7f;
  let offset = 2;

  if (length === 126) {
    if (buffer.length < offset + 2) return null;
    length = buffer.readUInt16BE(offset);
    offset += 2;
  } else if (length === 127) {
    if (buffer.length < offset + 8) return null;
    const high = buffer.readUInt32BE(offset);
    const low = buffer.readUInt32BE(offset + 4);
    length = high * 2 ** 32 + low;
    offset += 8;
  }

  const maskLength = masked ? 4 : 0;
  if (buffer.length < offset + maskLength + length) return null;
  const mask = masked ? buffer.subarray(offset, offset + 4) : null;
  offset += maskLength;

  const payload = Buffer.from(buffer.subarray(offset, offset + length));
  if (mask) {
    for (let i = 0; i < payload.length; i++) payload[i] ^= mask[i % 4];
  }

  return {
    opcode,
    payload,
    bytesRead: offset + length,
  };
}

function writeFrame(text) {
  const payload = Buffer.from(text, 'utf8');
  let header;
  if (payload.length < 126) {
    header = Buffer.from([0x81, payload.length]);
  } else if (payload.length < 65536) {
    header = Buffer.alloc(4);
    header[0] = 0x81;
    header[1] = 126;
    header.writeUInt16BE(payload.length, 2);
  } else {
    header = Buffer.alloc(10);
    header[0] = 0x81;
    header[1] = 127;
    header.writeUInt32BE(0, 2);
    header.writeUInt32BE(payload.length, 6);
  }
  return Buffer.concat([header, payload]);
}
