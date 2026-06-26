# Symbolic Contact Algorithm

This note frames the intended contact algorithm for Symbolic G1/G3/G5 particles. It is separate from the contact model:

- Contact model: force law, such as linear, Hertz-Mindlin, or Hertz-Mindlin JKR.
- Contact algorithm: geometric procedure for contact point, normal, penetration, tangent, projection, and torque arm.

## Current State

The app stores G1/G3/G5 as 2D radial tables sampled from CT-derived symbolic shape data. The support-manifold path remains available as a robust comparison algorithm. The `Symbolic gradient projection` path now builds a positive-inside implicit radial field from the imported Level-2D cross-section:

```text
F_k(x, y) = r_k(theta) - rho
rho = sqrt((x / a)^2 + (y / b)^2)
theta = atan2(y / b, x / a)
```

It precomputes dense radial samples and angular derivatives, then uses the implicit value and gradient for contact projection, normal direction, tangential direction, penetration, and torque arms.

The DEM panel exposes:

- `Auto adaptive`: default robust routing.
- `Support manifold`: explicit support-function/manifold search.
- `Symbolic gradient projection`: implicit radial-field projection for G1/G3/G5, using the symbolic cross-section tables.

## Symbolic Gradient Path

For each G1/G3/G5 particle:

1. Start from the smooth 3D symbolic equation learned from CT geometry, then use its 2D simulation cross-section.
2. Define an implicit 2D equation:

   ```text
   F_k(x, y) = 0
   ```

   where `k` is G1, G3, or G5. Follow the KAN-SDF convention:
   `F_k > 0` inside the particle, `F_k = 0` on the surface, and
   `F_k < 0` outside.

3. Precompute dense tables for the 2D equation:

   - boundary points,
   - signed equation value with the positive-inside convention,
   - gradient `grad F = (dF/dx, dF/dy)`,
   - outward normal `n_out = -normalize(grad F)` for the positive-inside
     convention,
   - tangent `t = (-n_out.y, n_out.x)`,
   - support point for each direction,
   - closest/projection point for each boundary neighborhood,
   - curvature or local smoothness if needed for stable Hertz-Mindlin stiffness.

4. During contact:

   - find the intruding node or support point on particle A,
   - transform it into particle B local coordinates,
   - project it onto `F_B(x, y) = 0`,
   - compute penetration from the positive-inside implicit value or projected distance,
   - compute the correctly oriented normal from the symbolic gradient at the
     projected point,
   - compute tangent from that normal,
   - use the selected contact model only after this geometric information is known.

## Force And Torque Placement

For particle-particle contact:

- Apply the contact force at the intruding node on particle A.
- Apply the equal and opposite force at the projected surface point on particle B when available.
- Compute torque from the actual force application points:

  ```text
  T_A = r_A x F
  T_B = r_B x (-F)
  ```

This avoids the unphysical behavior that appears when a force is applied at a centerline or averaged point unrelated to the real local surface geometry.

For wall and boundary contact:

- Project the symbolic boundary point onto the wall or wall endpoint geometry.
- Use the symbolic gradient when the particle surface controls the normal.
- Use wall normal when the wall geometry controls the constraint.
- Apply torque from the particle contact point, not from the particle center.

## Numerical Requirements

- The tables must be smooth and periodic.
- Gradients should be filtered enough to avoid frame-to-frame normal jumps, but not so much that sharp-but-real geometry is erased.
- Contact history should be keyed by pair and contact feature/normal compatibility.
- Switching between contact algorithms must invalidate contact history.
- The broad phase can remain conservative with `max(a, b)` or the existing symbolic broad radius.
