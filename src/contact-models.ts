import type { ContactModel, Params } from './sim';

export interface Material {
  density: number;
  youngModulus: number;
  poissonRatio: number;
  restitution: number;
  friction: number;
  rollingResistance: number;
}

export interface ContactLaw {
  model: ContactModel;
  normalStiffness: number;
  tangentialStiffness: number;
  restitution: number;
  friction: number;
  surfaceEnergy: number;
}

export interface ContactState {
  tx: number;
  ty: number;
  feature: number;
  nx?: number;
  ny?: number;
}

export interface ContactStiffness {
  fnElastic: number;
  kn: number;
  kt: number;
  adhesion: number;
}

export interface NormalContactForce {
  fn: number;
  frictionNormal: number;
}

export interface TangentialContactResult {
  force: number;
  state: ContactState;
  slipped: boolean;
}

export interface TangentialContactOptions {
  effectiveMass?: number;
  staticVelocityThreshold?: number;
}

export interface ContactDiagnostics {
  contactTime: number;
  rayleighTime: number;
  recommendedSubsteps: number;
  stiffnessRatio: number;
}

export function materialFromParams(params: Params): Material {
  return {
    density: Math.max(0.01, params.particleDensity),
    youngModulus: Math.max(1, params.kn),
    poissonRatio: 0.25,
    restitution: clamp(params.e, 1e-4, 0.999),
    friction: Math.max(0, params.mu),
    rollingResistance: Math.max(0, params.rollingDrag),
  };
}

export function particleContactLaw(params: Params): ContactLaw {
  return {
    model: params.contactModel,
    normalStiffness: Math.max(1, params.kn),
    tangentialStiffness: Math.max(1, params.kt),
    restitution: clamp(params.e, 1e-4, 0.999),
    friction: Math.max(0, params.mu),
    surfaceEnergy: Math.max(0, params.jkrSurfaceEnergy),
  };
}

export function wallContactLaw(params: Params): ContactLaw {
  return {
    model: params.contactModel,
    normalStiffness: Math.max(1, params.knw),
    tangentialStiffness: Math.max(1, params.ktw),
    restitution: clamp(params.ew, 1e-4, 0.999),
    friction: Math.max(0, params.muw),
    surfaceEnergy: Math.max(0, params.jkrSurfaceEnergy),
  };
}

export function contactStiffnessFor(
  params: Pick<Params, 'contactModel' | 'jkrSurfaceEnergy'>,
  kn: number,
  kt: number,
  overlap: number,
  radiusA: number,
  radiusB: number,
): ContactStiffness {
  if (params.contactModel === 'linear') {
    return { fnElastic: kn * overlap, kn, kt, adhesion: 0 };
  }
  const delta = Math.max(1e-9, overlap);
  const reff = effectiveRadius(radiusA, radiusB);
  const root = Math.sqrt(Math.max(1e-9, reff * delta));
  const normalK = Math.max(1, 1.5 * kn * root);
  const tangentialK = Math.max(1, kt * Math.max(root, 0.15));
  const adhesion =
    params.contactModel === 'hertz-mindlin-jkr'
      ? Math.max(0, 1.5 * Math.PI * Math.max(0, params.jkrSurfaceEnergy) * reff)
      : 0;
  return {
    fnElastic: kn * Math.sqrt(Math.max(1e-9, reff)) * delta * Math.sqrt(delta) - adhesion,
    kn: normalK,
    kt: tangentialK,
    adhesion,
  };
}

export function normalContactForce(contact: Pick<ContactStiffness, 'fnElastic' | 'adhesion'>, fnDamp: number): NormalContactForce {
  if (contact.adhesion > 0) {
    const fn = Math.max(-contact.adhesion, contact.fnElastic + fnDamp);
    return { fn, frictionNormal: Math.max(0, fn + contact.adhesion) };
  }
  const fn = Math.max(0, contact.fnElastic + fnDamp);
  return { fn, frictionNormal: fn };
}

export function dampingC(mEff: number, k: number, restitution: number) {
  const e = clamp(restitution, 1e-4, 0.999);
  const loge = Math.log(e);
  const z = -loge / Math.sqrt(Math.PI * Math.PI + loge * loge);
  return 2 * z * Math.sqrt(k * Math.max(1e-6, mEff));
}

export function tangentialDamping(mEff: number, k: number, restitution: number) {
  return 0.5 * dampingC(mEff, k, restitution);
}

export function resolveTangentialContact(
  prev: ContactState | undefined,
  feature: number,
  tx: number,
  ty: number,
  vt: number,
  dt: number,
  kt: number,
  ct: number,
  limit: number,
  options: TangentialContactOptions = {},
): TangentialContactResult {
  let tangentialDisp = 0;
  const prevMag = prev ? Math.hypot(prev.tx, prev.ty) : 0;
  const tangentAligned = prev ? prevMag <= 1e-12 || Math.abs((prev.tx * tx + prev.ty * ty) / prevMag) >= 0.5 : false;
  const featureCompatible = prev ? prev.feature === feature || prev.feature === 0 || feature === 0 : false;
  const historyCompatible = Boolean(prev && tangentAligned && featureCompatible);
  if (historyCompatible && prev) {
    tangentialDisp = prev.tx * tx + prev.ty * ty;
  }
  tangentialDisp += vt * dt;

  let force = -kt * tangentialDisp - ct * vt;
  let slipped = false;
  const effectiveMass = Math.max(0, options.effectiveMass ?? 0);
  const staticVelocityThreshold = Math.max(0, options.staticVelocityThreshold ?? 0);
  if (
    historyCompatible &&
    limit > 0 &&
    kt > 0 &&
    dt > 0 &&
    effectiveMass > 0 &&
    Math.abs(vt) <= staticVelocityThreshold
  ) {
    const elasticForce = -kt * tangentialDisp;
    const staticForce = elasticForce - (effectiveMass * vt) / dt;
    if (Math.abs(staticForce) <= limit) {
      force = staticForce;
    }
  }

  if (Math.abs(force) > limit) {
    force = Math.sign(force) * limit;
    tangentialDisp = kt > 0 ? (-force - ct * vt) / kt : 0;
    slipped = true;
  }

  return {
    force,
    state: { tx: tx * tangentialDisp, ty: ty * tangentialDisp, feature },
    slipped,
  };
}

export function effectiveRadius(radiusA: number, radiusB: number) {
  const ra = Math.max(1e-6, radiusA);
  if (!Number.isFinite(radiusB)) return ra;
  const rb = Math.max(1e-6, radiusB);
  return (ra * rb) / Math.max(1e-6, ra + rb);
}

export function estimateContactDiagnostics(
  params: Params,
  minMass: number,
  minRadius: number,
  dt: number,
  substeps: number,
): ContactDiagnostics {
  const mass = Math.max(1e-6, minMass);
  const radius = Math.max(1e-6, minRadius);
  const stiffness = Math.max(params.kn, params.knw, 1);
  const contactTime = Math.PI * Math.sqrt(mass / stiffness);
  const shearWaveSpeed = Math.sqrt(stiffness / mass) * radius;
  const rayleighTime = radius / Math.max(1e-6, shearWaveSpeed);
  const stableDt = 0.15 * Math.min(contactTime, rayleighTime);
  const recommendedSubsteps = Math.max(1, Math.ceil(dt / Math.max(1e-7, stableDt)));
  return {
    contactTime,
    rayleighTime,
    recommendedSubsteps,
    stiffnessRatio: recommendedSubsteps / Math.max(1, Math.round(substeps)),
  };
}

function clamp(value: number, min: number, max: number) {
  return Math.min(max, Math.max(min, Number.isFinite(value) ? value : min));
}
