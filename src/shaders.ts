// src/shaders.ts
export const VS = `#version 300 es
layout(location=0) in vec2 aUnit; // unit circle verts
layout(location=1) in vec2 iPos; // per-instance position
layout(location=2) in vec2 iAB; // per-instance semi-axes (a,b)
layout(location=3) in vec2 iRot; // (cosθ, sinθ)
uniform vec2 uRes; // canvas size in px
uniform float uScale; // px→N world scale


void main(){
vec2 p = aUnit * iAB; // scale unit circle into ellipse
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
