import assert from 'node:assert/strict';
import { build } from 'vite';

async function loadModule(entry) {
  const result = await build({ configFile: false, logLevel: 'error', build: { ssr: entry, write: false } });
  return import(`data:text/javascript;base64,${Buffer.from(result.output[0].code).toString('base64')}`);
}

const { forceChainLine } = await loadModule('src/force-chain-geometry.ts');
const { DEMSim } = await loadModule('src/sim.ts');

function assertLineDirection(line, nx, ny) {
  assert.ok(line, 'an active contact should have a visible line');
  const dx = line.bx - line.ax;
  const dy = line.by - line.ay;
  assert.ok(Math.abs(dx * ny - dy * nx) < 1e-8, 'the line turned away from its contact axis');
}

const edge = { ax: 0, ay: 0, by: 0, cx: 20, cy: 3, nx: Math.SQRT1_2, ny: Math.SQRT1_2 };
for (const bx of [19.99, 20, 20.01]) {
  const wall = forceChainLine({ ...edge, bx, kind: 'wall' }, 1);
  assertLineDirection(wall, edge.nx, edge.ny);
  assert.ok(Math.abs((wall.ay + wall.by) * 0.5 - edge.cy) < 1e-8, 'the wall vector should stay on its contact point');

  const pair = forceChainLine({ ...edge, bx, kind: 'particle' }, 1);
  assertLineDirection(pair, 1, 0);
  assert.equal(pair.ay, 0, 'the particle link should stay on the axis between the centers');
}

const params = {
  particleShape: 'sphere', contactModel: 'linear', contactAlgorithm: 'symbolic-gradient',
  particleDensity: 2.5, superellipsePower: 4, polygonEdges: 6,
  kn: 1e5, kt: 1e5, knw: 1e5, ktw: 1e5, jkrSurfaceEnergy: 0,
  e: 0.7, ew: 0.7, mu: 0.3, muw: 0.35, g: 0, gx: 0, gy: 0, damp: 0,
  dt: 0.1, substeps: 1, cell: 36, rollingDrag: 0, maxSpeed: 5000,
  wallRadius: 2, useOrientationCache: true,
};

{
  const sim = new DEMSim(1, 500, 500, { ...params });
  sim.addWallWithGroup(250, 50, 250, 200, 1);
  sim.add(200, 100, 5, 5);
  sim.vx[0] = 600;
  assert.equal(sim.sampleContactNetwork().length, 0, 'an upcoming collision should not appear before contact');
  assert.equal(sim.x[0], 200, 'sampling should not advance particle positions');
  assert.equal(sim.vx[0], 600, 'sampling should not change particle velocity');
  sim.step();
  assert.ok(sim.contactNetwork.length > 0, 'the running solver should still register the collision');
}

{
  const sim = new DEMSim(1, 500, 500, { ...params, particleShape: 'ellipse' });
  sim.addWallWithGroup(50, 250, 250, 50, 1);
  sim.add(160, 160, 24, 8);
  for (const angle of [0.3, 0.6, 0.9, 1.2]) {
    sim.setParticleOrientation(0, angle);
    const [contact] = sim.sampleContactNetwork();
    assert.equal(contact.kind, 'wall');
    assertLineDirection(forceChainLine(contact, 1), Math.SQRT1_2, Math.SQRT1_2);
    assert.deepEqual(sim.sampleContactNetwork(), [contact], 'sampling the same pose should reproduce the contact');
  }
}

console.log('Contact axes stay stable across length limits, and the overlay samples current contacts.');
