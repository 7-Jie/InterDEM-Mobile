import assert from 'node:assert/strict';
import { build } from 'vite';

const bundle = await build({
  configFile: false,
  logLevel: 'error',
  build: { ssr: 'src/sim.ts', write: false },
});
const { DEMSim } = await import(`data:text/javascript;base64,${Buffer.from(bundle.output[0].code).toString('base64')}`);

function simulation(particleShape = 'sphere', maxParticles = 8) {
  return new DEMSim(maxParticles, 500, 500, {
    particleShape, contactModel: 'linear', contactAlgorithm: 'symbolic-gradient',
    particleDensity: 2.5, superellipsePower: 4, polygonEdges: 6,
    kn: 1e5, kt: 1e5, knw: 1e5, ktw: 1e5, jkrSurfaceEnergy: 0,
    e: 0.7, ew: 0.7, mu: 0.3, muw: 0.35, g: 0, gx: 0, gy: 0, damp: 0,
    dt: 0.1, substeps: 1, cell: 36, rollingDrag: 0, maxSpeed: 5000,
    wallRadius: 2, useOrientationCache: true,
  });
}

for (const shape of ['sphere', 'ellipse', 'superellipse', 'polygon', 'kan-g1']) {
  const sim = simulation(shape);
  sim.addWallWithGroup(100, 50, 100, 200, 1);
  sim.add(150, 100, 6, 4);
  sim.setParticleOrientation(0, 0);
  sim.add(150, 250, 6, 4);
  sim.moveWallGroup(1, 100, 0);
  assert.ok(sim.x[0] >= 206, `${shape} crossed a translating wall`);
  assert.equal(sim.x[1], 150, 'the extension of a finite wall should not move particles');
}

{
  const sim = simulation();
  sim.addCircleWallWithGroup(100, 100, 30, 1);
  sim.add(100, 100, 5, 5);
  sim.add(180, 100, 5, 5);
  sim.moveWallGroup(1, 160, 0);
  assert.ok(Math.hypot(sim.x[0] - 260, sim.y[0] - 100) <= 23, 'a moving circular wall lost an interior particle');
  assert.ok(sim.x[1] >= 297, 'a circular wall swept completely through an exterior particle');
}

{
  const sim = simulation();
  sim.addWallWithGroup(100, 100, 200, 100, 1);
  sim.add(150, 150, 5, 5);
  sim.rotateWallGroup(1, Math.PI / 2, 100, 100);
  assert.ok(sim.x[0] < 100 && sim.y[0] > 100, `a rotating wall crossed a particle at (${sim.x[0]}, ${sim.y[0]})`);
}

{
  const sim = simulation();
  sim.addWallWithGroup(100, 50, 100, 200, 1);
  sim.add(130, 100, 5, 5);
  sim.setWallEndpoints(0, 200, 50, 100, 200);
  assert.ok(sim.x[0] > 165, 'a repositioned wall endpoint let a particle cross');
}

{
  const sim = simulation();
  sim.addWallWithGroup(100, 50, 100, 200, 1);
  sim.setWallGroupGhost(1, true);
  sim.add(150, 100, 5, 5);
  sim.moveWallGroup(1, 100, 0);
  assert.equal(sim.x[0], 150, 'ghost walls should remain passable');
}

{
  const sim = simulation();
  sim.addWallWithGroup(100, 50, 100, 200, 1);
  sim.addWallWithGroup(190, 50, 190, 200, 2);
  sim.add(125, 100, 5, 5);
  sim.moveWallGroup(1, 120, 0);
  assert.ok(sim.x[0] < 190, 'a moving wall pushed a particle through a second solid wall');
}

{
  const sim = simulation();
  sim.addWallWithGroup(250, 50, 250, 200, 1);
  sim.add(246, 100, 0.25, 0.25);
  sim.vx[0] = 5000;
  sim.step();
  assert.ok(sim.x[0] < 250, 'a fast sphere crossed a stationary wall during the solver step');
}

for (const shape of ['sphere', 'ellipse', 'polygon']) {
  const sim = simulation(shape);
  sim.p.dt = 1 / 240;
  sim.p.damp = 2;
  sim.addWallWithGroup(100, 50, 100, 200, 1);
  sim.addWallWithGroup(175, 50, 175, 200, 2);
  for (let i = 0; i < 5; i++) {
    sim.add(118 + i * 12, 120, 5, 5);
    sim.setParticleOrientation(i, 0);
  }
  sim.dragWallGroup(1, 37, 0);
  assert.ok(Math.abs(sim.wx0[0] - 137) < 0.001, 'a drag should reach the cursor through a pile');
  assert.ok(sim.x[0] > 137 && sim.x[1] > 137, 'the wall should push into the pile without pausing the drag');
  assert.ok(sim.x[2] > 142, 'pressure should reach neighboring particles before the wall reaches them');
  for (let step = 0; step < 20; step++) {
    sim.dragWallGroup(1, 1, 0);
    sim.step();
    assert.ok(Math.abs(sim.wx0[0] - (138 + step)) < 0.001, 'the wall should keep following the cursor under load');
    for (let i = 0; i < sim.n; i++) {
      assert.ok(sim.x[i] > sim.wx0[0] && sim.x[i] < 175, `${shape} escaped between the walls at step ${step}`);
    }
  }
  sim.dragWallGroup(1, -30, 0);
  assert.ok(Math.abs(sim.wx0[0] - 127) < 0.001, 'the wall should follow the cursor when retreating');
}

{
  const sim = simulation();
  sim.addCircleWallWithGroup(100, 100, 30, 1);
  sim.add(180, 100, 5, 5);
  sim.dragWallGroup(1, 160, 0);
  assert.ok(Math.abs(sim.circleX[0] - 260) < 0.001, 'a dragged circle should follow the cursor');
  assert.ok(sim.x[0] >= 290, 'a dragged circle should push an exterior particle ahead of it');
  sim.setWallGroupGhost(1, true);
  const x = sim.x[0];
  sim.dragWallGroup(1, 160, 0);
  assert.equal(sim.x[0], x, 'a dragged ghost wall should stay passable');
}

{
  const sim = simulation('ellipse', 150);
  sim.addWallWithGroup(40, 380, 460, 380, 2);
  sim.addWallWithGroup(40, 180, 460, 180, 1);
  for (let row = 0; row < 5; row++) {
    for (let col = 0; col < 30; col++) {
      sim.add(70 + 12 * col + 2 * (row % 2), 316 + 12 * row, 5, 5);
      sim.setParticleOrientation(sim.n - 1, (row + col) * 0.13);
    }
  }
  sim.dragWallGroup(1, 0, 150);
  assert.ok(Math.abs(sim.wy0[1] - 330) < 0.001, 'a fast drag should reach its target against a dense pile');
  for (let i = 0; i < sim.n; i++) {
    assert.ok(sim.y[i] > sim.wy0[1] && sim.y[i] < 380, `dense pile particle ${i} crossed a wall`);
  }
}

console.log('Wall sweeps, fast particles, and sustained mouse compression checks passed.');
