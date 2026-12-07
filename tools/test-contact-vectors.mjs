import assert from 'node:assert/strict';
import { build } from 'vite';

async function loadModule(entry) {
  const result = await build({ configFile: false, logLevel: 'error', build: { ssr: entry, write: false } });
  return import(`data:text/javascript;base64,${Buffer.from(result.output[0].code).toString('base64')}`);
}

const { forceChainLine, updateForceChainDisplayEdges } = await loadModule('src/force-chain-geometry.ts');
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
  assert.equal(pair.ax, edge.ax, 'a short particle link should start at its particle center');
  assert.equal(pair.bx, bx, 'a short particle link should end at its neighbor center');
}

assert.equal(forceChainLine({ ...edge, bx: 0.2, kind: 'particle' }, 1), null,
  'subpixel center distances should not become visible internal marks');

const params = {
  particleShape: 'sphere', contactModel: 'linear', contactAlgorithm: 'symbolic-gradient',
  particleDensity: 2.5, superellipsePower: 4, polygonEdges: 6,
  kn: 1e5, kt: 1e5, knw: 1e5, ktw: 1e5, jkrSurfaceEnergy: 0,
  e: 0.7, ew: 0.7, mu: 0.3, muw: 0.35, g: 0, gx: 0, gy: 0, damp: 0,
  dt: 0.1, substeps: 1, cell: 36, rollingDrag: 0, maxSpeed: 5000,
  wallRadius: 2, useOrientationCache: true,
};

{
  const angle = Math.PI / 4;
  let response;
  const worker = { postMessage(result) { response = result; } };
  globalThis.self = worker;
  try {
    await loadModule('src/physics-worker.ts');
    for (const contactAlgorithm of ['auto', 'symbolic-gradient']) {
      const sim = new DEMSim(2, 500, 500, { ...params, particleShape: 'ellipse', contactAlgorithm });
      for (let i = 0; i < 2; i++) {
        sim.add(100, 100, 24, 8);
        sim.setParticleOrientation(i, angle);
      }
      let requestId = 0;
      const moveAndSample = (u, v, expected) => {
        sim.x[1] = 100 + (u - v) * Math.SQRT1_2;
        sim.y[1] = 100 + (u + v) * Math.SQRT1_2;
        const edges = sim.sampleContactNetwork();
        assert.equal(edges.length, expected, `unexpected CPU contacts at (${u}, ${v})`);
        worker.onmessage({ data: { ...sim, type: 'compute', params: sim.p, requestId: ++requestId, workerIndex: 0, workerCount: 1 } });
        assert.equal(response.contactCount, expected, `unexpected worker contacts at (${u}, ${v})`);
        return edges;
      };
      // Identical parallel ellipses stop overlapping when (u/48)² + (v/16)² exceeds one.
      const loaded = moveAndSample(20, 12, 1);
      const previous = updateForceChainDisplayEdges(new Map(), loaded);
      const moved = updateForceChainDisplayEdges(previous, moveAndSample(21, 12, 1));
      assert.equal([...moved.values()][0].bx, sim.x[1], 'existing links must track current centers');
      const separated = moveAndSample(20, 18, 0);
      assert.equal(updateForceChainDisplayEdges(moved, separated).size, 0, 'ended contacts must disappear immediately');
      moveAndSample(47, 6, 0);
    }
  } finally {
    delete globalThis.self;
  }
}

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
  const wallTangents = [];
  for (const angle of [0.3, 0.6, 0.9, 1.2]) {
    sim.setParticleOrientation(0, angle);
    const [contact] = sim.sampleContactNetwork();
    assert.equal(contact.kind, 'wall');
    const line = forceChainLine(contact, 1);
    assertLineDirection(line, Math.SQRT1_2, Math.SQRT1_2);
    wallTangents.push(((line.ax + line.bx) - (line.ay + line.by)) * 0.5);
    assert.deepEqual(sim.sampleContactNetwork(), [contact], 'sampling the same pose should reproduce the contact');
  }
  assert.ok(Math.max(...wallTangents) - Math.min(...wallTangents) < 1e-8,
    `rotating an ellipse in place shifted its marker along the wall: ${wallTangents}`);
  sim.x[0] += 6;
  sim.y[0] -= 6;
  const moved = forceChainLine(sim.sampleContactNetwork()[0], 1);
  assert.ok(Math.abs((moved.ax + moved.bx - moved.ay - moved.by) * 0.5 - wallTangents[0] - 12) < 1e-8,
    'the marker should still move with the particle along the wall');
}

{
  const sim = new DEMSim(12, 500, 500, { ...params, particleShape: 'ellipse' });
  sim.addWallWithGroup(40, 320, 320, 40, 1);
  sim.addWallWithGroup(100, 380, 380, 100, 2);
  for (let i = 0; i < 12; i++) {
    const x = 145 + 22 * (i % 6);
    sim.add(x, (i < 6 ? 378 : 410) - x, 17, 12);
    sim.setParticleOrientation(i, 0.17 * i);
  }
  sim.dragWallGroup(2, -38, -38);
  const contacts = sim.sampleContactNetwork().filter((contact) => contact.kind === 'wall');
  assert.ok(contacts.length >= 6, 'the compressed pile should have active wall contacts');
  for (const contact of contacts) {
    assert.ok(contact.wallAnchor, 'contacts away from the wall ends should use a wall anchor');
    const plane = contact.wallAnchor.x + contact.wallAnchor.y;
    assert.ok(Math.min(Math.abs(plane - 360), Math.abs(plane - 404)) < 1e-3,
      'the marker should lie on the current wall, including after a drag');
    const line = forceChainLine(contact, 1);
    assertLineDirection(line, Math.SQRT1_2, Math.SQRT1_2);
    const tangent = (line.ax + line.bx - line.ay - line.by) * 0.5;
    assert.ok(Math.abs(tangent - (sim.x[contact.ia] - sim.y[contact.ia])) < 1e-8,
      'compression must not offset a marker along the wall');
  }
}

{
  const sim = new DEMSim(1, 500, 500, { ...params });
  sim.addWallWithGroup(100, 100, 300, 100, 1);
  sim.add(96, 100, 6, 6);
  const [tip] = sim.sampleContactNetwork();
  assert.equal(tip.wallAnchor, undefined, 'an endpoint contact should retain its radial direction');
  assertLineDirection(forceChainLine(tip, 1), 1, 0);
}

{
  const sim = new DEMSim(1, 500, 500, { ...params, particleShape: 'ellipse' });
  sim.addCircleWallWithGroup(200, 200, 50, 1);
  sim.add(255, 200, 12, 7);
  sim.setParticleOrientation(0, 0.6);
  const [contact] = sim.sampleContactNetwork();
  assert.deepEqual(contact.wallAnchor, { x: 250, y: 200, nx: 1, ny: 0 });
  assertLineDirection(forceChainLine(contact, 1), 1, 0);
}

console.log('Live contact markers, ellipse separation on CPU and workers, and wall alignment checks passed.');
