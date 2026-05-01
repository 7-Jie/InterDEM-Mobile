# InterDEM-Mobile

**InterDEM-Mobile** is a touch-first discrete element method (DEM) particle simulator for phones, tablets, and laptops. It supports local physics computation in the browser and remote parallel computation on external devices via WebSocket.

## Features

- **Touch-friendly UI** optimized for mobile and tablet use
- **DEM particle simulation** with Hertz-Mindlin and linear spring contact models
- **Geometric walls and dynamic boundaries** for domain building
- **Particle factories and sinks** for steady inflow-outflow tests
- **Device tilt support** for gravity control via phone sensors
- **CFD-DEM coupling** with free-surface VOF modeling (unresolved)
- **Remote compute** with parallel physics stepping on external devices
- **Real-time particle spawning** while remote compute is active
- **Multi-core physics acceleration** using worker thread pools

## Live Demo

https://7-jie.github.io/InterDEM-Mobile/

## Getting Started

### Browser-Only (Local Compute)

Simply open the [live demo](https://7-jie.github.io/InterDEM-Mobile/) in any modern web browser.

### With Remote Compute

For faster physics on large simulations, run a compute server locally and connect from your mobile/laptop:

1. **Set up the server** (see [REMOTE_SETUP.md](./REMOTE_SETUP.md) for detailed instructions)
2. **Connect from your device** to the server's IP and port 8787
3. Physics runs on the server; visualization on your device

**[→ Remote Compute Setup Guide](./REMOTE_SETUP.md)** — Step-by-step instructions for any device.

## Development

### Install Dependencies

```bash
npm install
```

### Development Server

Start a local dev server with hot reload:

```bash
npm run dev
```

Open http://localhost:5173/InterDEM-Mobile/ in your browser.

### Build for Production

```bash
npm run build
```

Outputs to `dist/` directory.

### Remote Compute Server

For local remote compute testing:

```bash
npm run build
npm run remote:server
```

Server listens on http://127.0.0.1:8787/InterDEM-Mobile/

Test with:
```bash
npm run remote:test-client
```

## Deployment

This project is deployed to GitHub Pages. To deploy:

1. **Commit changes**:
   ```bash
   git add .
   git commit -m "your message"
   git push origin main
   ```

2. **GitHub Actions** automatically builds and deploys to `gh-pages` branch

For manual deployment or detailed steps, see [DEPLOYMENT_GUIDE.md](./DEPLOYMENT_GUIDE.md).

## Project Structure

```
InterDEM-Mobile/
├── src/
│   ├── main.ts              # App entry point
│   ├── sim.ts               # Core DEM physics (WASM wrapper)
│   ├── grid.ts              # Spatial hashing for collisions
│   ├── renderer.ts          # WebGL rendering
│   ├── shaders.ts           # Shader code
│   ├── ui.ts                # UI components and controls
│   ├── remote-sim.ts        # Remote compute client
│   ├── parallel-sim.ts      # Browser worker thread pool
│   ├── cfd.ts               # CFD-DEM VOF module
│   ├── physics-worker.ts    # Browser physics worker
│   └── style.css            # Styling
├── tools/
│   ├── remote-compute-server.mjs   # Remote server (Node.js)
│   ├── remote-worker.mjs           # Server worker thread script
│   └── test-remote-compute-client.mjs
├── dist/                    # Built output (generated)
├── docs/
│   └── remote-compute.md    # Remote protocol documentation
├── REMOTE_SETUP.md          # Remote connection setup guide
├── DEPLOYMENT_GUIDE.md      # Deployment and GitHub push guide
└── package.json             # Dependencies and scripts
```

## Manual & Documentation

- **[Manual (Interactive)](https://7-jie.github.io/InterDEM-Mobile/manual.html)** — Feature guide and UI walkthrough
- **[REMOTE_SETUP.md](./REMOTE_SETUP.md)** — How to configure remote compute on new devices
- **[DEPLOYMENT_GUIDE.md](./DEPLOYMENT_GUIDE.md)** — How to push to GitHub and deploy
- **[docs/remote-compute.md](./docs/remote-compute.md)** — WebSocket protocol reference

## Technologies

- **TypeScript** — Language
- **Vite** — Build tool
- **WebGL** — Rendering
- **Web Workers** — Parallel physics in browser
- **Node.js** — Remote compute server
- **Worker Threads** — Server-side parallelism

## Remote Compute Architecture

```
┌─────────────────────────────┐
│  Client (Phone/Laptop)      │
│  - Visualization (WebGL)    │
│  - UI & Interaction         │
│  - Particle spawning        │
│  - Request serialization    │
└──────────────┬──────────────┘
               │ WebSocket (step request)
               │ 
               ├─────────────────────────────┐
               │                             │
┌──────────────▼──────────────┐  ┌──────────▼──────────────┐
│  Remote Server (Node.js)    │  │  Server Worker Threads  │
│  - WebSocket upgrade        │  │  - DEM physics (C++)    │
│  - Request dispatch         │  │  - Parallel stepping    │
│  - Response serialization   │  │  - State update         │
└──────────────┬──────────────┘  └──────────┬──────────────┘
               │                             │
               └─────────────────────────────┘
                   WebSocket (result response)
```

## Performance Notes

- **Particle spawning**: Real-time during remote compute (as of v0.0.1+)
- **CPU count display**: Updates every 2 seconds via health check polling
- **Worker pool**: Uses all available CPU cores by default; configure with `WORKER_COUNT` env var
- **Latency**: Network round-trip adds 50–100+ ms per step on typical home networks

## Known Limitations

1. **HTTPS deployments**: Browser blocks plain `ws://` from secure pages; use `wss://` or a TLS proxy
2. **Client isolation**: Some enterprise/university Wi-Fi blocks peer-to-peer; use hotspot or VPN
3. **CFD resolution**: Unresolved VOF coupling; fully resolved CFD-DEM can be added later
4. **Page refresh**: Abrupt disconnects during remote compute may cause transient socket errors (server recovers)

## Contributing

Issues and pull requests welcome! Please report bugs or feature requests on [GitHub Issues](https://github.com/7-Jie/InterDEM-Mobile/issues).

## License

(Specify your license here, e.g., MIT, GPL, etc.)

## References

- **Original InterDEM**: [Interactive visualization](https://github.com/7-Jie/InterDEM)
- **Manual**: https://7-jie.github.io/InterDEM-Mobile/manual.html
- **Remote Compute Guide**: [REMOTE_SETUP.md](./REMOTE_SETUP.md)

---

**Last updated**: May 2026  
**Version**: v0.0.1+ (remote compute enabled)
