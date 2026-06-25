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

void main(){
vec2 unit = aUnit;
if (iShape > 1.5 && iShape < 2.5 && dot(aUnit, aUnit) > 0.0) {
  float pwr = clamp(iPower, 1.1, 8.0);
  unit = sign(aUnit) * pow(abs(aUnit), vec2(2.0 / pwr));
}
if (iShape > 2.5 && iShape < 3.5 && dot(aUnit, aUnit) > 0.0) {
  float sectors = clamp(floor(iPower + 0.5), 3.0, 64.0);
  float ang = atan(aUnit.y, aUnit.x);
  float stepAng = TWO_PI / sectors;
  float snapped = floor((ang + 0.5 * stepAng) / stepAng) * stepAng + 0.5 * stepAng;
  unit = vec2(cos(snapped), sin(snapped));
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
