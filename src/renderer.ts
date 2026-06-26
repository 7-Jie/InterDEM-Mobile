import { PARTICLE_SHAPE_KAN, PARTICLE_SHAPE_POLYGON, PARTICLE_SHAPE_SPHERE, PARTICLE_SHAPE_SUPERELLIPSE, clampPolygonEdges, type ParticleShape } from './sim';
import { KAN_G1_RADII_F32, KAN_G3_RADII_F32, KAN_G5_RADII_F32, kanPointLocal, kanShapeIdFromParameter } from './kan-shapes';
import { VS, FS } from './shaders';

const POLYGON_CONTACT_SKIN_FRACTION = 0.008;
const POLYGON_CONTACT_SKIN_MIN = 0.12;
const POLYGON_CONTACT_SKIN_MAX = 0.3;

interface RenderStyle {
  filled?: boolean;
  fill?: string;
  stroke?: string;
  strokeW?: number;
  particleShape?: ParticleShape;
  superellipsePower?: number;
  hiddenParticles?: Uint8Array;
}

export class Renderer {
  gl: WebGL2RenderingContext | null;
  ctx2d: CanvasRenderingContext2D | null;
  prog: WebGLProgram | null;
  vao: WebGLVertexArrayObject | null;
  uRes: WebGLUniformLocation | null;
  uFill: WebGLUniformLocation | null;
  uStroke: WebGLUniformLocation | null;
  uScale: WebGLUniformLocation | null;
  vbuf: WebGLBuffer | null;
  ibuf: WebGLBuffer | null;
  bPos: WebGLBuffer | null;
  bAB: WebGLBuffer | null;
  bRot: WebGLBuffer | null;
  bShape: WebGLBuffer | null;
  bPower: WebGLBuffer | null;

  verts: number;
  segs: number;

  constructor(canvas: HTMLCanvasElement) {
    const gl = canvas.getContext('webgl2');
    const ctx2d = gl ? null : canvas.getContext('2d');
    if (!gl && !ctx2d) throw new Error('Rendering unavailable');
    if (!gl && ctx2d) {
      console.warn('[Renderer] WebGL2 unavailable, using Canvas2D fallback');
    }

    this.gl = gl;
    this.ctx2d = ctx2d;
    this.vao = null;
    this.prog = null;
    this.uRes = null;
    this.uFill = null;
    this.uStroke = null;
    this.uScale = null;
    this.vbuf = null;
    this.ibuf = null;
    this.bPos = null;
    this.bAB = null;
    this.bRot = null;
    this.bShape = null;
    this.bPower = null;
    this.verts = 0;
    this.segs = 0;

    if (!gl) return;

    this.prog = this.mkProg(VS, FS);

    this.uRes = gl.getUniformLocation(this.prog, 'uRes');
    this.uFill = gl.getUniformLocation(this.prog, 'uFill');
    this.uStroke = gl.getUniformLocation(this.prog, 'uStroke');
    this.uScale = gl.getUniformLocation(this.prog, 'uScale');
    gl.useProgram(this.prog);
    gl.uniform1fv(gl.getUniformLocation(this.prog, 'uKanG1[0]'), KAN_G1_RADII_F32);
    gl.uniform1fv(gl.getUniformLocation(this.prog, 'uKanG3[0]'), KAN_G3_RADII_F32);
    gl.uniform1fv(gl.getUniformLocation(this.prog, 'uKanG5[0]'), KAN_G5_RADII_F32);
    const segs = 500;
    this.segs = segs;
    const vs: number[] = [0, 0];
    for (let k = 0; k <= segs; k++) {
      const ang = (2 * Math.PI * k) / segs;
      vs.push(Math.cos(ang), Math.sin(ang));
    }

    const idx: number[] = [];
    for (let k = 1; k <= segs; k++) idx.push(0, k, k + 1);
    this.verts = idx.length;

    this.vao = gl.createVertexArray();
    gl.bindVertexArray(this.vao);
    this.vbuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.vbuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(vs), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

    this.ibuf = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.ibuf);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(idx), gl.STATIC_DRAW);

    this.bPos = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.bPos);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 0, 0);
    gl.vertexAttribDivisor(1, 1);

    this.bAB = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.bAB);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 2, gl.FLOAT, false, 0, 0);
    gl.vertexAttribDivisor(2, 1);
    this.bRot = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.bRot);
    gl.enableVertexAttribArray(3);
    gl.vertexAttribPointer(3, 2, gl.FLOAT, false, 0, 0);
    gl.vertexAttribDivisor(3, 1);
    this.bShape = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.bShape);
    gl.enableVertexAttribArray(4);
    gl.vertexAttribPointer(4, 1, gl.FLOAT, false, 0, 0);
    gl.vertexAttribDivisor(4, 1);
    this.bPower = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.bPower);
    gl.enableVertexAttribArray(5);
    gl.vertexAttribPointer(5, 1, gl.FLOAT, false, 0, 0);
    gl.vertexAttribDivisor(5, 1);
    gl.bindVertexArray(null);
  }

  get backendLabel() {
    return this.gl ? 'GPU WebGL2 render' : 'Canvas2D render';
  }

  private mkProg(vsSrc: string, fsSrc: string) {
    const gl = this.gl!;
    const vs = gl.createShader(gl.VERTEX_SHADER)!;
    gl.shaderSource(vs, vsSrc);
    gl.compileShader(vs);
    if (!gl.getShaderParameter(vs, gl.COMPILE_STATUS)) {
      throw new Error(gl.getShaderInfoLog(vs) ?? 'vs compile error');
    }

    const fs = gl.createShader(gl.FRAGMENT_SHADER)!;
    gl.shaderSource(fs, fsSrc);
    gl.compileShader(fs);
    if (!gl.getShaderParameter(fs, gl.COMPILE_STATUS)) {
      throw new Error(gl.getShaderInfoLog(fs) ?? 'fs compile error');
    }

    const p = gl.createProgram()!;
    gl.attachShader(p, vs);
    gl.attachShader(p, fs);
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
      throw new Error(gl.getProgramInfoLog(p) ?? 'link error');
    }
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    return p;
  }

  draw(
    w: number,
    h: number,
    x: Float32Array,
    y: Float32Array,
    a: Float32Array,
    b: Float32Array,
    th: Float32Array,
    shape: Uint8Array,
    superellipsePower: Float32Array,
    n: number,
    style?: RenderStyle,
  ) {
    const dpr = window.devicePixelRatio || 1;
    const widthPx = Math.floor(w * dpr);
    const heightPx = Math.floor(h * dpr);

    if (this.gl) {
      this.drawWebGL(widthPx, heightPx, x, y, a, b, th, shape, superellipsePower, n, style);
      return;
    }

    this.drawCanvas2D(widthPx, heightPx, x, y, a, b, th, shape, superellipsePower, n, style);
  }

  private drawWebGL(
    widthPx: number,
    heightPx: number,
    x: Float32Array,
    y: Float32Array,
    a: Float32Array,
    b: Float32Array,
    th: Float32Array,
    shape: Uint8Array,
    superellipsePower: Float32Array,
    n: number,
    style?: RenderStyle,
  ) {
    const gl = this.gl!;
    if (gl.canvas.width !== widthPx || gl.canvas.height !== heightPx) {
      gl.canvas.width = widthPx;
      gl.canvas.height = heightPx;
    }
    gl.viewport(0, 0, gl.canvas.width, gl.canvas.height);
    gl.clearColor(0.05, 0.07, 0.09, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);

    gl.useProgram(this.prog);
    gl.uniform2f(this.uRes, gl.canvas.width, gl.canvas.height);

    const filled = style?.filled ?? true;
    const fillCol = hexToRGBAf(style?.fill ?? '#6aa84f');
    const strokeCol = hexToRGBAf(style?.stroke ?? '#2e7d32');
    const strokeW = style?.strokeW ?? 1;

    gl.uniform4f(this.uFill, fillCol[0], fillCol[1], fillCol[2], fillCol[3]);
    gl.uniform4f(this.uStroke, strokeCol[0], strokeCol[1], strokeCol[2], strokeCol[3]);

    gl.bindVertexArray(this.vao);

    const hidden = style?.hiddenParticles;
    let visibleN = 0;
    if (hidden) {
      for (let i = 0; i < n; i++) {
        if (hidden[i] === 0) visibleN++;
      }
    } else {
      visibleN = n;
    }

    const pos = new Float32Array(visibleN * 2);
    const ab = new Float32Array(visibleN * 2);
    const rot = new Float32Array(visibleN * 2);
    const shapeF = new Float32Array(visibleN);
    const power = new Float32Array(visibleN);
    let write = 0;
    for (let i = 0; i < n; i++) {
      if (hidden?.[i]) continue;
      const radius = Math.sqrt(Math.max(1e-6, a[i] * b[i]));
      const useSphere = shape[i] === PARTICLE_SHAPE_SPHERE;
      pos[2 * write] = x[i];
      pos[2 * write + 1] = y[i];
      ab[2 * write] = useSphere ? radius : a[i];
      ab[2 * write + 1] = useSphere ? radius : b[i];
      rot[2 * write] = Math.cos(th[i]);
      rot[2 * write + 1] = Math.sin(th[i]);
      shapeF[write] = shape[i];
      power[write] = shape[i] === PARTICLE_SHAPE_POLYGON
        ? clampPolygonEdges(superellipsePower[i] || 6)
        : shape[i] === PARTICLE_SHAPE_KAN
          ? kanShapeIdFromParameter(superellipsePower[i])
          : clampSuperellipsePower(superellipsePower[i] || 4);
      write++;
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, this.bPos);
    gl.bufferData(gl.ARRAY_BUFFER, pos, gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.bAB);
    gl.bufferData(gl.ARRAY_BUFFER, ab, gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.bRot);
    gl.bufferData(gl.ARRAY_BUFFER, rot, gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.bShape);
    gl.bufferData(gl.ARRAY_BUFFER, shapeF, gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.bPower);
    gl.bufferData(gl.ARRAY_BUFFER, power, gl.DYNAMIC_DRAW);

    if (strokeW > 0) {
      const abStroke = new Float32Array(visibleN * 2);
      for (let i = 0; i < visibleN; i++) {
        abStroke[2 * i] = ab[2 * i] + strokeW;
        abStroke[2 * i + 1] = ab[2 * i + 1] + strokeW;
      }
      gl.uniform4f(this.uFill, strokeCol[0], strokeCol[1], strokeCol[2], strokeCol[3]);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.bAB);
      gl.bufferData(gl.ARRAY_BUFFER, abStroke, gl.DYNAMIC_DRAW);
      gl.drawElementsInstanced(gl.TRIANGLES, this.verts, gl.UNSIGNED_SHORT, 0, visibleN);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.bAB);
      gl.bufferData(gl.ARRAY_BUFFER, ab, gl.DYNAMIC_DRAW);
    }

    if (filled) {
      gl.uniform4f(this.uFill, fillCol[0], fillCol[1], fillCol[2], fillCol[3]);
      gl.drawElementsInstanced(gl.TRIANGLES, this.verts, gl.UNSIGNED_SHORT, 0, visibleN);
    }

    gl.bindVertexArray(null);
  }

  private drawCanvas2D(
    widthPx: number,
    heightPx: number,
    x: Float32Array,
    y: Float32Array,
    a: Float32Array,
    b: Float32Array,
    th: Float32Array,
    shape: Uint8Array,
    superellipsePower: Float32Array,
    n: number,
    style?: RenderStyle,
  ) {
    const ctx = this.ctx2d!;
    const canvas = ctx.canvas;
    if (canvas.width !== widthPx || canvas.height !== heightPx) {
      canvas.width = widthPx;
      canvas.height = heightPx;
    }

    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = '#0d1217';
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    const filled = style?.filled ?? true;
    const fill = style?.fill ?? '#6aa84f';
    const stroke = style?.stroke ?? '#2e7d32';
    const strokeW = style?.strokeW ?? 1;
    const hidden = style?.hiddenParticles;

    if (strokeW > 0) {
      ctx.fillStyle = stroke;
      for (let i = 0; i < n; i++) {
        if (hidden?.[i]) continue;
        fillParticlePath(ctx, x[i], y[i], a[i], b[i], th[i], shape[i], superellipsePower[i], strokeW);
      }
    }

    if (filled) {
      ctx.fillStyle = fill;
      for (let i = 0; i < n; i++) {
        if (hidden?.[i]) continue;
        fillParticlePath(ctx, x[i], y[i], a[i], b[i], th[i], shape[i], superellipsePower[i], 0);
      }
    }
  }
}

function fillParticlePath(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  a: number,
  b: number,
  th: number,
  shape: number,
  power: number,
  inflate: number,
) {
  const radius = Math.sqrt(Math.max(1e-6, a * b));
  const useSphere = shape === PARTICLE_SHAPE_SPHERE;
  const rx = (useSphere ? radius : a) + inflate;
  const ry = (useSphere ? radius : b) + inflate;
  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(th);
  ctx.beginPath();
  if (shape === PARTICLE_SHAPE_POLYGON) drawRoundedPolygonPath(ctx, rx, ry, clampPolygonEdges(power || 6));
  else if (shape === PARTICLE_SHAPE_KAN) drawKanPath(ctx, rx, ry, power || 1);
  else if (shape === PARTICLE_SHAPE_SUPERELLIPSE) drawSuperellipsePath(ctx, rx, ry, clampSuperellipsePower(power || 4));
  else ctx.ellipse(0, 0, rx, ry, 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}

function drawRoundedPolygonPath(ctx: CanvasRenderingContext2D, a: number, b: number, sides: number) {
  const segments = Math.max(96, sides * 24);
  for (let k = 0; k <= segments; k++) {
    const t = (2 * Math.PI * k) / segments;
    const p = roundedPolygonBoundaryPoint(a, b, sides, Math.cos(t), Math.sin(t));
    const px = p.x;
    const py = p.y;
    if (k === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.closePath();
}

function roundedPolygonBoundaryPoint(a: number, b: number, sides: number, dirx: number, diry: number) {
  const dl = Math.hypot(dirx, diry) || 1;
  const ux = dirx / dl;
  const uy = diry / dl;
  const round = polygonContactRoundRadius(a, b);
  const coreA = Math.max(1e-6, a - round);
  const coreB = Math.max(1e-6, b - round);
  const angleOffset = Math.PI / sides;
  const sector = (2 * Math.PI) / sides;
  let bestIndex = 0;
  let bestDot = -Number.MAX_VALUE;
  for (let k = 0; k < sides; k++) {
    const angle = angleOffset + k * sector;
    const dot = coreA * Math.cos(angle) * ux + coreB * Math.sin(angle) * uy;
    if (dot > bestDot) {
      bestDot = dot;
      bestIndex = k;
    }
  }

  const prevIndex = (bestIndex + sides - 1) % sides;
  const nextIndex = (bestIndex + 1) % sides;
  const bestAngle = angleOffset + bestIndex * sector;
  const prevAngle = angleOffset + prevIndex * sector;
  const nextAngle = angleOffset + nextIndex * sector;
  const bx = coreA * Math.cos(bestAngle);
  const by = coreB * Math.sin(bestAngle);
  const pvx = coreA * Math.cos(prevAngle);
  const pvy = coreB * Math.sin(prevAngle);
  const nvx = coreA * Math.cos(nextAngle);
  const nvy = coreB * Math.sin(nextAngle);
  const prevDot = pvx * ux + pvy * uy;
  const nextDot = nvx * ux + nvy * uy;
  const usePrev = prevDot > nextDot;
  const ax = usePrev ? pvx : nvx;
  const ay = usePrev ? pvy : nvy;
  const secondDot = usePrev ? prevDot : nextDot;
  const faceBand = Math.max(0.15, round * 0.65, Math.min(coreA, coreB) * 0.025);
  const vertexWeight = smoothstep(Math.max(0, Math.min(1, (bestDot - secondDot) / faceBand)));
  let x = 0.5 * (bx + ax) + (bx - 0.5 * (bx + ax)) * vertexWeight;
  let y = 0.5 * (by + ay) + (by - 0.5 * (by + ay)) * vertexWeight;
  x += ux * round;
  y += uy * round;
  return { x, y };
}

function polygonContactRoundRadius(a: number, b: number) {
  const radius = Math.min(a, b);
  return Math.min(POLYGON_CONTACT_SKIN_MAX, Math.max(POLYGON_CONTACT_SKIN_MIN, radius * POLYGON_CONTACT_SKIN_FRACTION));
}

function smoothstep(value: number) {
  return value * value * (3 - 2 * value);
}

function drawSuperellipsePath(ctx: CanvasRenderingContext2D, a: number, b: number, power: number) {
  const segments = 160;
  for (let k = 0; k <= segments; k++) {
    const t = (2 * Math.PI * k) / segments;
    const ct = Math.cos(t);
    const st = Math.sin(t);
    const px = a * Math.sign(ct) * Math.pow(Math.abs(ct), 2 / power);
    const py = b * Math.sign(st) * Math.pow(Math.abs(st), 2 / power);
    if (k === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.closePath();
}

function drawKanPath(ctx: CanvasRenderingContext2D, a: number, b: number, power: number) {
  const segments = 160;
  for (let k = 0; k <= segments; k++) {
    const t = (2 * Math.PI * k) / segments;
    const p = kanPointLocal(power, t, a, b);
    if (k === 0) ctx.moveTo(p.lx, p.ly);
    else ctx.lineTo(p.lx, p.ly);
  }
  ctx.closePath();
}

function clampSuperellipsePower(value: number) {
  return Math.min(8, Math.max(1.1, value));
}

function hexToRGBAf(hex: string, alpha = 1) {
  const r = parseInt(hex.slice(1, 3), 16) / 255;
  const g = parseInt(hex.slice(3, 5), 16) / 255;
  const b = parseInt(hex.slice(5, 7), 16) / 255;
  return [r, g, b, alpha] as const;
}
