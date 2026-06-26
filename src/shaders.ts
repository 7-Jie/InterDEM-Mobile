// src/shaders.ts
export const VS = `#version 300 es
layout(location=0) in vec2 aUnit; // unit circle verts
layout(location=1) in vec2 iPos; // per-instance position
layout(location=2) in vec2 iAB; // per-instance semi-axes (a,b)
layout(location=3) in vec2 iRot; // (cosθ, sinθ)
layout(location=4) in float iShape; // 0 sphere, 1 ellipse, 2 superellipse, 3 polygon, 4 KAN radial
layout(location=5) in float iPower; // superellipse power, polygon edge count, or KAN id
uniform vec2 uRes; // canvas size in px
uniform float uScale; // px→N world scale
const int KAN_TABLE_SIZE = 128;
const float TWO_PI = 6.28318530718;
const float POLYGON_CONTACT_SKIN_FRACTION = 0.008;
const float POLYGON_CONTACT_SKIN_MIN = 0.12;
const float POLYGON_CONTACT_SKIN_MAX = 0.3;
uniform float uKanG1[KAN_TABLE_SIZE];
uniform float uKanG3[KAN_TABLE_SIZE];
uniform float uKanG5[KAN_TABLE_SIZE];

float kanTableValue(int id, int idx) {
  if (id == 3) return uKanG3[idx];
  if (id == 5) return uKanG5[idx];
  return uKanG1[idx];
}

float kanRadius(float idf, float ang) {
  int id = int(floor(idf + 0.5));
  float wrapped = mod(ang + TWO_PI, TWO_PI);
  float pos = wrapped / TWO_PI * float(KAN_TABLE_SIZE);
  int i0 = int(floor(pos));
  int i1 = (i0 + 1) % KAN_TABLE_SIZE;
  float frac = pos - floor(pos);
  return mix(kanTableValue(id, i0), kanTableValue(id, i1), frac);
}

vec2 roundedPolygonBoundary(vec2 dir, vec2 ab, float sectorsF) {
  int sectors = int(clamp(floor(sectorsF + 0.5), 3.0, 64.0));
  vec2 n = normalize(dir);
  float round = clamp(min(ab.x, ab.y) * POLYGON_CONTACT_SKIN_FRACTION, POLYGON_CONTACT_SKIN_MIN, POLYGON_CONTACT_SKIN_MAX);
  vec2 core = max(ab - vec2(round), vec2(1.0e-6));
  float angleOffset = 3.14159265359 / float(sectors);
  float sector = TWO_PI / float(sectors);
  int bestIndex = 0;
  float bestDot = -1.0e20;
  for (int k = 0; k < 64; k++) {
    if (k >= sectors) break;
    float angle = angleOffset + float(k) * sector;
    vec2 v = vec2(core.x * cos(angle), core.y * sin(angle));
    float d = dot(v, n);
    if (d > bestDot) {
      bestDot = d;
      bestIndex = k;
    }
  }

  int prevIndex = bestIndex - 1;
  if (prevIndex < 0) prevIndex = sectors - 1;
  int nextIndex = bestIndex + 1;
  if (nextIndex >= sectors) nextIndex = 0;
  float bestAngle = angleOffset + float(bestIndex) * sector;
  float prevAngle = angleOffset + float(prevIndex) * sector;
  float nextAngle = angleOffset + float(nextIndex) * sector;
  vec2 best = vec2(core.x * cos(bestAngle), core.y * sin(bestAngle));
  vec2 prev = vec2(core.x * cos(prevAngle), core.y * sin(prevAngle));
  vec2 next = vec2(core.x * cos(nextAngle), core.y * sin(nextAngle));
  float prevDot = dot(prev, n);
  float nextDot = dot(next, n);
  vec2 adjacent = prevDot > nextDot ? prev : next;
  float secondDot = max(prevDot, nextDot);
  float faceBand = max(0.15, max(round * 0.65, min(core.x, core.y) * 0.025));
  float vertexWeight = smoothstep(0.0, 1.0, clamp((bestDot - secondDot) / faceBand, 0.0, 1.0));
  vec2 midpoint = 0.5 * (best + adjacent);
  return mix(midpoint, best, vertexWeight) + n * round;
}

void main(){
vec2 unit = aUnit;
if (iShape > 1.5 && iShape < 2.5 && dot(aUnit, aUnit) > 0.0) {
  float pwr = clamp(iPower, 1.1, 8.0);
  unit = sign(aUnit) * pow(abs(aUnit), vec2(2.0 / pwr));
}
if (iShape > 2.5 && iShape < 3.5 && dot(aUnit, aUnit) > 0.0) {
  unit = roundedPolygonBoundary(aUnit, iAB, iPower) / iAB;
}
if (iShape > 3.5 && dot(aUnit, aUnit) > 0.0) {
  float ang = atan(aUnit.y, aUnit.x);
  unit *= kanRadius(iPower, ang);
}
vec2 p = unit * iAB; // scale unit outline into the selected shape
// rotate by θ
vec2 r = vec2(
p.x * iRot.x - p.y * iRot.y,
p.x * iRot.y + p.y * iRot.x
);
vec2 world = iPos + r; // translate
// NDC
vec2 ndc = (world / uRes)*2.0 - 1.0; // positions already in pixels
ndc.y = -ndc.y; // flip Y for WebGL
gl_Position = vec4(ndc, 0.0, 1.0);
}
`;


export const FS = `#version 300 es
precision mediump float;
out vec4 o;
uniform vec4 uFill;
uniform vec4 uStroke;
void main(){
// Simple solid fill; stroke drawn by second pass if wanted
o = uFill;
}
`;
