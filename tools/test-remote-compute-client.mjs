#!/usr/bin/env node
import crypto from 'node:crypto';
import net from 'node:net';

const endpoint = new URL(process.argv[2] || 'ws://127.0.0.1:8787/compute');
if (endpoint.protocol !== 'ws:') {
  console.error('This dependency-free test client supports ws:// endpoints only.');
  process.exit(1);
}

const port = Number(endpoint.port || 80);
const host = endpoint.hostname;
const path = `${endpoint.pathname || '/'}${endpoint.search || ''}`;
const key = crypto.randomBytes(16).toString('base64');
const socket = net.createConnection({ host, port });
let buffer = Buffer.alloc(0);
let upgraded = false;

socket.on('connect', () => {
  socket.write(
    [
      `GET ${path} HTTP/1.1`,
      `Host: ${host}:${port}`,
      'Upgrade: websocket',
      'Connection: Upgrade',
      `Sec-WebSocket-Key: ${key}`,
      'Sec-WebSocket-Version: 13',
      '',
      '',
    ].join('\r\n'),
  );
});

socket.on('data', (chunk) => {
  buffer = Buffer.concat([buffer, chunk]);
  if (!upgraded) {
    const headerEnd = buffer.indexOf('\r\n\r\n');
    if (headerEnd < 0) return;
    const headers = buffer.subarray(0, headerEnd).toString('utf8');
    if (!headers.startsWith('HTTP/1.1 101')) {
      console.error(headers);
      socket.end();
      process.exitCode = 1;
      return;
    }
    upgraded = true;
    buffer = buffer.subarray(headerEnd + 4);
    socket.write(writeClientFrame(JSON.stringify(makeStepRequest())));
  }

  const frame = readServerFrame(buffer);
  if (!frame) return;
  console.log(JSON.stringify(JSON.parse(frame.payload.toString('utf8')), null, 2));
  socket.destroy();
  process.exit(0);
});

socket.on('error', (error) => {
  console.error(`Could not connect to ${endpoint.href}: ${error.message}`);
  process.exitCode = 1;
});

function makeStepRequest() {
  return {
    type: 'step',
    protocol: 'interdem-remote-v1',
    requestId: 1,
    snapshot: {
      n: 1,
      maxN: 10000,
      width: 1200,
      height: 800,
      nWalls: 0,
      params: {
          particleShape: 'sphere',
          contactModel: 'hertz-mindlin',
          particleDensity: 2.5,
          superellipsePower: 4,
        gx: 0,
        gy: 1500,
        dt: 1 / 240,
        substeps: 4,
        maxSpeed: 2200,
      },
      x: [100],
      y: [100],
      vx: [0],
      vy: [0],
      ax: [0],
      ay: [0],
      a: [20],
      b: [20],
      shape: [0],
      superellipsePower: [4],
      th: [0],
      w: [0],
      m: [1256],
      I: [251200],
      wx0: [],
      wy0: [],
      wx1: [],
      wy1: [],
      wallGroup: [],
      wallGhost: [],
      wallEndpointMask: [],
      wallEndpointScaleStart: [],
      wallEndpointScaleEnd: [],
    },
  };
}

function writeClientFrame(text) {
  const payload = Buffer.from(text, 'utf8');
  const mask = crypto.randomBytes(4);
  let header;
  if (payload.length < 126) {
    header = Buffer.from([0x81, 0x80 | payload.length]);
  } else if (payload.length < 65536) {
    header = Buffer.alloc(4);
    header[0] = 0x81;
    header[1] = 0x80 | 126;
    header.writeUInt16BE(payload.length, 2);
  } else {
    header = Buffer.alloc(10);
    header[0] = 0x81;
    header[1] = 0x80 | 127;
    header.writeUInt32BE(0, 2);
    header.writeUInt32BE(payload.length, 6);
  }

  const masked = Buffer.from(payload);
  for (let i = 0; i < masked.length; i++) masked[i] ^= mask[i % 4];
  return Buffer.concat([header, mask, masked]);
}

function readServerFrame(input) {
  if (input.length < 2) return null;
  const opcode = input[0] & 0x0f;
  let length = input[1] & 0x7f;
  let offset = 2;

  if (opcode !== 1) return null;
  if (length === 126) {
    if (input.length < offset + 2) return null;
    length = input.readUInt16BE(offset);
    offset += 2;
  } else if (length === 127) {
    if (input.length < offset + 8) return null;
    const high = input.readUInt32BE(offset);
    const low = input.readUInt32BE(offset + 4);
    length = high * 2 ** 32 + low;
    offset += 8;
  }

  if (input.length < offset + length) return null;
  return { payload: input.subarray(offset, offset + length) };
}
