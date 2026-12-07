import type { ContactNetworkEdge } from './sim';

type ContactLine = Pick<ContactNetworkEdge, 'kind' | 'ax' | 'ay' | 'bx' | 'by' | 'cx' | 'cy' | 'nx' | 'ny' | 'wallAnchor'>;

export function updateForceChainDisplayEdges(previous: ReadonlyMap<string, ContactNetworkEdge>, contacts: readonly ContactNetworkEdge[]) {
  const current = new Map<string, ContactNetworkEdge>();
  for (const contact of contacts) {
    const last = previous.get(contact.id);
    // Smooth strength only. A contact that ends, or moves with its particles,
    // must not leave an old line behind in the new frame.
    current.set(contact.id, last ? {
      ...contact,
      force: last.force * 0.55 + contact.force * 0.45,
      normalForce: last.normalForce * 0.55 + contact.normalForce * 0.45,
      tangentialForce: last.tangentialForce * 0.55 + contact.tangentialForce * 0.45,
    } : contact);
  }
  return current;
}

export function forceChainLine(edge: ContactLine, dpr: number, visualScale = 1) {
  const wallAnchor = edge.kind === 'wall' ? edge.wallAnchor : undefined;
  const dx = (wallAnchor?.x ?? edge.bx) - edge.ax;
  const dy = (wallAnchor?.y ?? edge.by) - edge.ay;
  const distance = Math.hypot(dx, dy);
  const hasCenterAxis = edge.kind === 'particle';
  if (hasCenterAxis && (!Number.isFinite(distance) || distance < dpr * visualScale)) return null;
  const minLength = hasCenterAxis ? 0 : 20 * dpr * visualScale;
  const maxLength = visualScale < 1 ? 84 * dpr * visualScale : Infinity;
  const length = Number.isFinite(distance) ? Math.max(minLength, Math.min(distance, maxLength)) : minLength;

  // A length clamp should never change the direction of a link. Wall contacts
  // use the contact normal even when the contact point is off the center axis.
  if (hasCenterAxis && length === distance) return { ax: edge.ax, ay: edge.ay, bx: edge.bx, by: edge.by };

  const cx = hasCenterAxis ? (edge.ax + edge.bx) * 0.5 : (wallAnchor?.x ?? edge.cx);
  const cy = hasCenterAxis ? (edge.ay + edge.by) * 0.5 : (wallAnchor?.y ?? edge.cy);
  const ux = hasCenterAxis ? dx : (wallAnchor?.nx ?? edge.nx);
  const uy = hasCenterAxis ? dy : (wallAnchor?.ny ?? edge.ny);
  const axisLength = Math.hypot(ux, uy);
  if (!Number.isFinite(cx) || !Number.isFinite(cy) || !Number.isFinite(axisLength) || axisLength <= 1e-6) return null;
  const scale = 0.5 * length / axisLength;
  return { ax: cx - ux * scale, ay: cy - uy * scale, bx: cx + ux * scale, by: cy + uy * scale };
}
