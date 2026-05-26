export type ValidationCaseId = 'simple-shear-spheres' | 'hopper-discharge-spheres' | 'single-sphere-settling';

export interface ValidationMetric {
  id: string;
  label: string;
  target: string;
  tolerance: string;
}

export interface ValidationCaseMetadata {
  id: ValidationCaseId;
  title: string;
  preset: string;
  shape: 'sphere';
  benchmarkFamily: string;
  metrics: ValidationMetric[];
}

export interface ValidationResultSummary {
  caseId: ValidationCaseId;
  elapsed: number;
  metrics: Record<string, number>;
  notes: string[];
}

export const VALIDATION_CASES: ValidationCaseMetadata[] = [
  {
    id: 'simple-shear-spheres',
    title: 'Sphere simple shear',
    preset: 'shear-test',
    shape: 'sphere',
    benchmarkFamily: 'constant-normal-load DEM simple/direct shear',
    metrics: [
      { id: 'stress-ratio', label: 'tau / sigma_n', target: 'steady critical-state band', tolerance: 'qualitative trend in v1' },
      { id: 'dilation', label: 'specimen height change', target: 'contractive then dilative response', tolerance: 'trend check' },
      { id: 'energy-decay', label: 'kinetic energy during settle', target: 'monotone decay before shear', tolerance: '< 5% late-stage oscillation' },
    ],
  },
  {
    id: 'hopper-discharge-spheres',
    title: 'Sphere hopper discharge',
    preset: 'hopper-discharge',
    shape: 'sphere',
    benchmarkFamily: 'Beverloo-style 2D hopper discharge',
    metrics: [
      { id: 'mass-flow-rate', label: 'particle count discharge rate', target: 'near-linear drawdown after gate opening', tolerance: 'trend check' },
      { id: 'arching-risk', label: 'outlet clog/contact persistence', target: 'decreases with wider outlet', tolerance: 'monotonic trend' },
      { id: 'mean-contact-count', label: 'mean contact count', target: 'stable dense-flow range', tolerance: 'no explosive growth' },
    ],
  },
  {
    id: 'single-sphere-settling',
    title: 'Single sphere settling',
    preset: 'settling-water',
    shape: 'sphere',
    benchmarkFamily: 'Stokes / Schiller-Naumann terminal settling',
    metrics: [
      { id: 'terminal-speed-error', label: 'terminal velocity error', target: '0 against Schiller-Naumann balance', tolerance: '< 10% after transient' },
      { id: 'particle-reynolds', label: 'particle Reynolds number', target: 'consistent with selected drag law', tolerance: 'reported' },
      { id: 'drag-balance', label: 'drag versus submerged weight', target: 'force balance at terminal speed', tolerance: '< 10% after transient' },
    ],
  },
];

export function summarizeValidation(
  caseId: ValidationCaseId,
  elapsed: number,
  metrics: Record<string, number>,
): ValidationResultSummary {
  const notes: string[] = [];
  if (caseId === 'single-sphere-settling') {
    const error = Math.abs(metrics['terminal-speed-error'] ?? 0);
    const reference = Math.max(1e-6, Math.abs(metrics['reference-terminal-speed'] ?? 0));
    notes.push(error / reference < 0.1 ? 'Terminal velocity is inside the v1 acceptance band.' : 'Terminal velocity has not converged to the reference band yet.');
  }
  if (caseId === 'simple-shear-spheres' && (metrics['kinetic-energy'] ?? 0) > 1e8) {
    notes.push('Kinetic energy is high; reduce dt, increase substeps, or lower stiffness.');
  }
  if (caseId === 'hopper-discharge-spheres' && (metrics['total-contacts'] ?? 0) <= 0) {
    notes.push('No active contacts are detected; check fill density or outlet timing.');
  }
  return { caseId, elapsed, metrics, notes };
}
