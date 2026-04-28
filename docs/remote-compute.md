# Remote Compute Protocol

InterDEM Mobile can send simulation steps to a remote compute service over WebSocket while keeping rendering and interaction in the browser.

The browser cannot directly consume an arbitrary HPC allocation or desktop CPU by address alone. The remote machine must run a WebSocket service that accepts the protocol below, advances the DEM state, and returns the updated particle arrays.

## Browser Setup

1. Open the app.
2. Open `Status`.
3. Enter a WebSocket endpoint such as `ws://192.168.1.50:8787`.
4. Click `Connect Remote`.

If the endpoint is unavailable, closes, times out, or sends invalid data, the browser automatically falls back to the local solver.

For HTTPS deployments, use `wss://` because browsers usually block plain `ws://` from secure pages.

## Local Connection Test

This repository includes a small dependency-free test server. It is meant to verify the WebSocket path only; it does not implement the full DEM contact model.

Start the test server on the laptop or workstation:

```bash
npm run remote:test-server
```

In another terminal, verify the protocol response:

```bash
npm run remote:test-client -- ws://127.0.0.1:8787
```

Then open the app and enter:

```text
ws://127.0.0.1:8787
```

For an iPhone or another device on the same network, replace `127.0.0.1` with the laptop IP address, for example:

```text
ws://192.168.1.50:8787
```

The test server advances particles with gravity only. A production remote solver should replace it with the real DEM step implementation.

## iPhone and Laptop Setup

The easiest same-network setup is:

1. On the laptop, run the InterDEM web app over HTTP:

   ```bash
   npm run dev -- --host 0.0.0.0
   ```

2. On the laptop, run the remote compute service:

   ```bash
   npm run remote:test-server
   ```

3. Find the laptop IP address:

   ```bash
   hostname -I
   ```

4. On the iPhone, open the app from the laptop, for example:

   ```text
   http://192.168.1.50:5173/InterDEM-Mobile/
   ```

5. In `Status > Remote Compute`, enter:

   ```text
   ws://192.168.1.50:8787
   ```

If you open the hosted GitHub Pages app on the iPhone, the page is served over HTTPS. In that case, iOS Safari normally requires the compute endpoint to be `wss://...`, not `ws://...`. For GitHub Pages plus laptop compute, expose the laptop compute service through a TLS reverse proxy or tunnel that provides a valid `wss://` address.

## Step Request

The browser sends JSON:

```json
{
  "type": "step",
  "protocol": "interdem-remote-v1",
  "requestId": 1,
  "snapshot": {
    "n": 2,
    "width": 1280,
    "height": 720,
    "params": {
      "particleShape": "sphere",
      "superellipsePower": 4,
      "dt": 0.004166666666666667,
      "substeps": 4
    },
    "x": [100, 140],
    "y": [80, 90],
    "vx": [0, 0],
    "vy": [0, 0],
    "a": [20, 20],
    "b": [20, 16],
    "shape": [0, 1],
    "superellipsePower": [4, 4],
    "th": [0, 0.4],
    "w": [0, 0],
    "m": [1256.6, 1005.3],
    "I": [251327, 205887],
    "nWalls": 0
  }
}
```

The real request includes the full current particle arrays, wall arrays, wall endpoint metadata, contact parameters, gravity, time step, and canvas size.

Particle shape codes are:

```text
0 sphere
1 ellipse
2 superellipse
```

## Step Response

The remote service replies with JSON:

```json
{
  "type": "result",
  "requestId": 1,
  "n": 2,
  "contactCount": 0,
  "x": [100, 140],
  "y": [86.2, 96.2],
  "vx": [0, 0],
  "vy": [37.5, 37.5],
  "ax": [0, 0],
  "ay": [1500, 1500],
  "th": [0, 0.4],
  "w": [0, 0]
}
```

Required response arrays are `x`, `y`, `vx`, `vy`, `th`, and `w`. Optional arrays are `ax` and `ay`. The response `requestId` must match the request.

## Implementation Notes

- The remote solver should treat each request as authoritative. User interactions can move particles and walls locally between steps.
- Returning a result quickly matters more than peak throughput for interactive use.
- JSON is intentionally simple for the first version. A binary protocol can be added later for larger particle counts.
