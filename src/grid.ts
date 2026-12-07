// src/grid.ts — simple uniform grid broad phase
export interface Grid {
w: number; h: number; // canvas size (px)
cell: number; // cell size (px)
cols: number; rows: number;
head: Int32Array; // head index per cell (linked list)
next: Int32Array; // next index per particle
}


export function makeGrid(w:number, h:number, cell:number, maxN:number): Grid {
const cols = Math.ceil(w/cell), rows = Math.ceil(h/cell);
return { w, h, cell, cols, rows, head: new Int32Array(cols*rows).fill(-1), next: new Int32Array(maxN).fill(-1) };
}


export function rebuild(grid: Grid, x: Float32Array, y: Float32Array, n:number){
grid.head.fill(-1); grid.next.fill(-1);
const { cols, rows, cell } = grid;
for(let i=0;i<n;i++){
const cx = Math.max(0, Math.min(cols-1, (x[i]/cell)|0));
const cy = Math.max(0, Math.min(rows-1, (y[i]/cell)|0));
const h = cy*cols + cx;
grid.next[i] = grid.head[h];
grid.head[h] = i;
}
}

export function forEachNeighborOf(grid: Grid, x: number, y: number, range: number, visit: (index: number) => void) {
  const { cell, cols, rows, head, next } = grid;
  const cx = Math.max(0, Math.min(cols - 1, Math.floor(x / cell)));
  const cy = Math.max(0, Math.min(rows - 1, Math.floor(y / cell)));
  for (let row = Math.max(0, cy - range); row <= Math.min(rows - 1, cy + range); row++) {
    for (let col = Math.max(0, cx - range); col <= Math.min(cols - 1, cx + range); col++) {
      for (let i = head[row * cols + col]; i !== -1; i = next[i]) visit(i);
    }
  }
}


export function forEachNeighborPair(grid: Grid, x:Float32Array, y:Float32Array, cb:(i:number,j:number)=>void, range = 1){
const { cols, rows, head, next } = grid;
const r = Math.max(1, Math.min(Math.max(cols, rows), Math.ceil(range)));
for(let cy=0; cy<rows; cy++){
for(let cx=0; cx<cols; cx++){
for(let oy=-r; oy<=r; oy++){
for(let ox=-r; ox<=r; ox++){
const nx = cx+ox, ny = cy+oy;
if(nx<0||ny<0||nx>=cols||ny>=rows) continue;
let a = head[cy*cols+cx];
while(a!==-1){
let b = head[ny*cols+nx];
while(b!==-1){
if (a<b) cb(a,b);
b = next[b];
}
a = next[a];
}
}
}
}
}
}
