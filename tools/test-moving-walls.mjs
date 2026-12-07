import assert from 'node:assert/strict';
import { build } from 'vite';

const bundle = await build({
  configFile: false,
  logLevel: 'error',
  build: { ssr: 'src/sim.ts', write: false },
});
const { DEMSim } = await import(`data:text/javascript;base64,${Buffer.from(bundle.output[0].code).toString('base64')}`);

function simulation(particleShape = 'sphere') {
  return new DEMSim(8, 500, 500, {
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
  const applied = sim.dragWallGroup(1, 120, 0);
  assert.ok(applied > 0 && applied < 1, 'a large pointer jump should stop on reaching the pile');
  const firstStop = sim.wx0[0];
  for (let step = 0; step < 240; step++) {
    sim.dragWallGroup(1, 120, 0);
    sim.step();
    for (let i = 0; i < sim.n; i++) {
      assert.ok(sim.x[i] > sim.wx0[0] && sim.x[i] < 175, `${shape} escaped between the walls at step ${step}`);
    }
  }
  assert.ok(sim.wx0[0] > firstStop + 0.1, 'the wall should advance as the pile compresses');
  assert.equal(sim.dragWallGroup(1, -30, 0), 1, 'a blocked wall should be able to retreat');
}

{
  const sim = simulation();
  sim.addCircleWallWithGroup(100, 100, 30, 1);
  sim.add(180, 100, 5, 5);
  assert.ok(sim.dragWallGroup(1, 160, 0) < 0.3, 'a dragged circle should stop at an exterior particle');
  sim.setWallGroupGhost(1, true);
  assert.equal(sim.dragWallGroup(1, 160, 0), 1, 'a dragged ghost wall should stay passable');
}

console.log('Wall sweeps, fast particles, and sustained mouse compression checks passed.');
