#!/usr/bin/env node
import crypto from 'node:crypto';
import http from 'node:http';

const host = process.env.HOST || '0.0.0.0';
const port = Number(process.env.PORT || 8787);

const server = http.createServer();

server.on('upgrade', (request, socket) => {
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

  let buffer = Buffer.alloc(0);
  socket.on('data', (chunk) => {
    buffer = Buffer.concat([buffer, chunk]);
    while (true) {
      const frame = readFrame(buffer);
      if (!frame) break;
      buffer = buffer.subarray(frame.bytesRead);
      if (frame.opcode === 8) {
        socket.end();
        break;
      }
      if (frame.opcode !== 1) continue;
      try {
        const request = JSON.parse(frame.payload.toString('utf8'));
        socket.write(writeFrame(JSON.stringify(step(request))));
      } catch (error) {
        socket.write(
          writeFrame(
            JSON.stringify({
              type: 'error',
              message: error instanceof Error ? error.message : 'invalid request',
            }),
          ),
        );
      }
    }
  });
});

server.listen(port, host, () => {
  console.log(`InterDEM test remote compute server listening on ws://${host}:${port}`);
});

function step(request) {
  if (!request || request.type !== 'step' || !request.snapshot) throw new Error('expected step request');
  const snapshot = request.snapshot;
  const n = Math.max(0, Math.floor(snapshot.n || 0));
  const params = snapshot.params || {};
  const dt = Number(params.dt || 1 / 240);
  const gx = Number(params.gx || 0);
  const gy = Number(params.gy || 0);
  const maxSpeed = Math.max(1, Number(params.maxSpeed || 2200));

  const x = toNumericArray(snapshot.x, n);
  const y = toNumericArray(snapshot.y, n);
  const vx = toNumericArray(snapshot.vx, n);
  const vy = toNumericArray(snapshot.vy, n);
  const ax = new Array(n);
  const ay = new Array(n);
  const th = toNumericArray(snapshot.th, n);
  const w = toNumericArray(snapshot.w, n);

  for (let i = 0; i < n; i++) {
    ax[i] = gx;
    ay[i] = gy;
    vx[i] += gx * dt;
    vy[i] += gy * dt;
    const speed = Math.hypot(vx[i], vy[i]);
    if (speed > maxSpeed) {
      const scale = maxSpeed / speed;
      vx[i] *= scale;
      vy[i] *= scale;
    }
    x[i] += vx[i] * dt;
    y[i] += vy[i] * dt;
    th[i] += w[i] * dt;
  }

  return {
    type: 'result',
    requestId: request.requestId,
    n,
    contactCount: 0,
    x,
    y,
    vx,
    vy,
    ax,
    ay,
    th,
    w,
  };
}

function toNumericArray(value, length) {
  const source = Array.isArray(value) ? value : [];
  return Array.from({ length }, (_, i) => {
    const next = Number(source[i]);
    return Number.isFinite(next) ? next : 0;
  });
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
