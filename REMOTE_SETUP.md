# Remote Compute Setup Guide

This guide explains how to set up InterDEM-Mobile for remote physics computation on a local network or over the internet.

## What is Remote Compute?

Remote compute offloads the expensive DEM (Discrete Element Method) physics calculations to a separate device, allowing you to:
- Run the interactive visualization and controls on a mobile device or laptop
- Perform heavy physics computations on a more powerful machine
- Use multiple CPU cores on the remote device for parallel physics stepping
- Reduce latency on your visualization device by separating UI from computation

## Requirements

- **Visualization device (client)**: Web browser (Chrome, Firefox, Safari, Edge)
- **Compute device (server)**: Windows, macOS, Linux, or WSL with Node.js 18+
- **Network**: Both devices must be on the same Wi-Fi network or connected via a tunnel (hotspot, VPN, etc.)

## Quick Start (Same Local Network)

### Step 1: Set Up the Compute Server

On the machine where you want to run physics calculations:

1. **Install Node.js** from https://nodejs.org/ (v18 or newer)
2. **Clone or download the InterDEM-Mobile repository**:
   ```bash
   git clone https://github.com/7-Jie/InterDEM-Mobile.git
   cd InterDEM-Mobile
   ```
3. **Install dependencies**:
   ```bash
   npm install
   ```
4. **Build the project**:
   ```bash
   npm run build
   ```
5. **Start the remote compute server**:
   ```bash
   npm run remote:server
   ```

The server will print output like:
```
InterDEM remote DEM server listening on http://0.0.0.0:8787/InterDEM-Mobile/
Open app:    http://192.168.1.50:8787/InterDEM-Mobile/
Compute URL: ws://192.168.1.50:8787/compute
```

**Note the IP address shown** (e.g., `192.168.1.50`) — you'll use this on the client device.

### Step 2: Connect from the Client Device

On your mobile device, tablet, or laptop:

1. **Open a web browser** and navigate to:
   ```
   http://<SERVER_IP>:8787/InterDEM-Mobile/
   ```
   Replace `<SERVER_IP>` with the IP address from the server output above.

2. **Once the app loads**, click the **Status** panel on the left side.

3. **Scroll to "Remote Compute"** section.

4. **Leave the address field blank** (the app will auto-detect the server) and click **Connect Remote**.

5. **Verify connection**: You should see:
   - **CPUs**: Remote CPU count with "(remote)" label
   - **Compute**: "Remote"

### Step 3: Use Remote Compute

- **Physics runs on the server device** while you interact and visualize on the client.
- **Add particles, walls, and animations** normally — they sync in real time.
- **Performance**: Larger simulations benefit from the server's parallel processing.

## Troubleshooting

### Client Cannot Reach Server

**Symptom**: Browser shows "cannot reach" or connection timeout.

**Causes & Solutions**:
- **Different networks**: Ensure both devices are on the same Wi-Fi.
- **Firewall blocking port 8787**:
  - On Windows: Check Windows Defender Firewall settings; ensure incoming traffic on port 8787 is allowed for Node.js.
  - On macOS/Linux: Run `sudo lsof -i :8787` to check if the server is listening.
- **Wrong IP address**: Double-check the server's printed IP address. Run `ipconfig` (Windows) or `ifconfig` (macOS/Linux) to verify.

### Server Crashes When Client Refreshes

**Symptom**: Server terminal shows an error like `Error: read ECONNRESET`.

**Solution**: This is normal for abrupt disconnects. The server is designed to recover. It will continue listening for new connections. If the server process exits, restart it:
```bash
npm run remote:server
```

### Remote Compute Shows Incorrect CPU Count

**Symptom**: The "Remote CPUs" display shows your laptop's count instead of the server's.

**Solution**: 
- Wait 2–3 seconds after connecting — the client polls the server for CPU info every 2 seconds.
- Check that your connection is stable (Status → Remote Compute should show "Connected").
- Disconnect and reconnect if needed.

### Slow or Laggy Simulation

**Causes**:
- **Network latency**: Each physics step requires a round trip. On slow networks (>100 ms latency), you may see lag.
- **Large particle counts**: More particles = larger serialization overhead.
- **Server overload**: If the server is busy, physics will take longer.

**Solutions**:
- Use a local network (Wi-Fi hotspot) instead of internet if possible.
- Reduce particle count or simulation complexity for testing.
- Try local mode first to establish baseline performance, then compare with remote.

## Advanced Setup

### Hotspot (No Existing Wi-Fi)

If you don't have a shared Wi-Fi network:

1. **Enable mobile hotspot** on one device (e.g., iPhone, Android phone, or laptop):
   - iPhone: Settings → Personal Hotspot → Enable
   - Windows: Settings → Network & internet → Mobile hotspot → Enable
   - macOS: System Preferences → Sharing → Internet Sharing

2. **Connect the other device** to this hotspot.

3. **Find the hotspot host IP**:
   - On Windows (hotspot host): `ipconfig` → Look for the IPv4 address under the hotspot network adapter.
   - On mobile (hotspot host): IP is usually `192.168.1.1` or similar; check device settings.
   - On client: Open browser and try `http://192.168.1.1:8787/InterDEM-Mobile/` (adjust IP as needed).

### Port Forwarding / VPN

For internet-based remote compute:

1. **Set up a secure tunnel**:
   - Port forward port 8787 from your home router to the server device (router settings).
   - OR use a VPN service to connect both devices to a private network.
   - OR deploy to a cloud server with a public IP.

2. **Use the forwarded/public address**:
   ```
   http://<YOUR_PUBLIC_IP>:8787/InterDEM-Mobile/
   ```

3. **For HTTPS deployments** (GitHub Pages), use `wss://` instead of `ws://`:
   ```
   wss://<YOUR_DOMAIN>:8787/compute
   ```

### Multiple Compute Servers

You can run multiple server instances on different devices:

1. Start a server on **Device A**: `npm run remote:server` (port 8787)
2. Start a server on **Device B**: `PORT=8788 npm run remote:server` (port 8788)
3. From the client, connect to either:
   - Device A: `http://<IP_A>:8787/InterDEM-Mobile/`
   - Device B: `http://<IP_B>:8788/InterDEM-Mobile/`

### Custom Worker Count

By default, the server uses all available CPU cores. To limit it:

```bash
WORKER_COUNT=4 npm run remote:server
```

This starts the server with 4 worker threads instead of all cores.

## Performance Notes

- **Local vs. Remote**: For small simulations (<500 particles), local computation is usually faster due to network overhead.
- **Parallel physics**: The remote server uses a worker thread pool matching your CPU core count, so larger simulations benefit significantly.
- **Particle spawning**: You can now spawn particles in real time while connected to remote compute (as of v0.0.1+).

## API Reference (For Developers)

### WebSocket Endpoint

**URL**: `ws://<SERVER>:8787/compute` or `wss://<SERVER>:8787/compute` (HTTPS)

### Request Format (step)

```json
{
  "type": "step",
  "protocol": "interdem-remote-v1",
  "requestId": 1,
  "snapshot": {
    "n": 10,
    "maxN": 10000,
    "width": 800,
    "height": 600,
    "nWalls": 4,
    "params": { /* physics parameters */ },
    "x": [ /* particle x positions */ ],
    "y": [ /* particle y positions */ ],
    /* ... other arrays ... */
  }
}
```

### Response Format (result)

```json
{
  "type": "result",
  "requestId": 1,
  "n": 10,
  "contactCount": 3,
  "x": [ /* updated positions */ ],
  "y": [ /* updated positions */ ],
  "vx": [ /* velocities */ ],
  "vy": [ /* velocities */ ],
  "th": [ /* angles */ ],
  "w": [ /* angular velocities */ ],
  "remoteWorkerCount": 8
}
```

### Info Request (lightweight)

To quickly fetch remote CPU count without running a physics step:

```json
{
  "type": "info",
  "requestId": 2
}
```

**Response**:
```json
{
  "type": "state",
  "requestId": 2,
  "remoteWorkerCount": 8
}
```

## Support & Feedback

- **Issues**: Report bugs or feature requests on [GitHub Issues](https://github.com/7-Jie/InterDEM-Mobile/issues).
- **Documentation**: See [manual.html](https://7-jie.github.io/InterDEM-Mobile/manual.html) for UI and feature guides.

---

**Last updated**: May 2026  
**Version**: v0.0.1+ (remote compute enabled)
