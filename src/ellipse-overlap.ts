// Perram and Wertheim's contact function, restricted to two dimensions.
// https://doi.org/10.1016/0021-9991(85)90171-8
export function ellipsesAreSeparated(
  dx: number, dy: number,
  a0: number, b0: number, c0: number, s0: number,
  a1: number, b1: number, c1: number, s1: number,
) {
  const distanceSquared = dx * dx + dy * dy;
  const outer = Math.max(a0, b0) + Math.max(a1, b1);
  if (distanceSquared > outer * outer) return true;
  const inner = Math.min(a0, b0) + Math.min(a1, b1);
  if (distanceSquared <= inner * inner) return false;

  // Each shape matrix is R diag(a², b²) Rᵀ.
  const major0 = a0 * a0 - b0 * b0;
  const major1 = a1 * a1 - b1 * b1;
  const xx0 = b0 * b0 + major0 * c0 * c0;
  const xy0 = major0 * c0 * s0;
  const yy0 = b0 * b0 + major0 * s0 * s0;
  const dxx = b1 * b1 + major1 * c1 * c1 - xx0;
  const dxy = major1 * c1 * s1 - xy0;
  const dyy = b1 * b1 + major1 * s1 * s1 - yy0;

  let low = 0;
  let high = 1;
  for (let iter = 0; iter < 24; iter++) {
    const t = (low + high) * 0.5;
    const xx = xx0 + t * dxx;
    const xy = xy0 + t * dxy;
    const yy = yy0 + t * dyy;
    const det = xx * yy - xy * xy;
    if (det <= 0) return false;
    const ux = (yy * dx - xy * dy) / det;
    const uy = (xx * dy - xy * dx) / det;
    const q = dx * ux + dy * uy;
    const weight = t * (1 - t);
    if (weight * q > 1 + 1e-9) return true;

    // The function is concave. The derivative brackets its maximum without
    // relying on a single projection along the line joining the centers.
    const slope = (1 - 2 * t) * q - weight * (dxx * ux * ux + 2 * dxy * ux * uy + dyy * uy * uy);
    if (Math.abs(slope) < 1e-10) break;
    if (slope > 0) low = t;
    else high = t;
  }
  return false;
}
