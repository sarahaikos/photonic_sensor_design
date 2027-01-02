import { useEffect, useRef, useState, type PointerEvent, type ReactNode } from "react";
import { Chip3D } from "./Chip3D";

type RingConfig = "all-pass" | "add-drop";
type Polarization = "TE" | "TM";
type BoardView = "top" | "section" | "iso";
type DeviceType = "ring" | "waveguide" | "coupler" | "detector" | "heater";

type Platform = {
  wavelength_nm: number;
  width_nm: number;
  height_nm: number;
  n_clad: number;
  polarization: Polarization;
};

type RingDevice = {
  id: string;
  type: "ring";
  x: number;
  y: number;
  radius_um: number;
  config: RingConfig;
};

type WaveguideDevice = {
  id: string;
  type: "waveguide";
  x: number;
  y: number;
  length_um: number;
};

type CouplerDevice = {
  id: string;
  type: "coupler";
  x: number;
  y: number;
  gap_nm: number;
  length_um: number;
};

type DetectorDevice = {
  id: string;
  type: "detector";
  x: number;
  y: number;
  optical_power_uw: number;
  responsivity_a_per_w: number;
  dark_current_na: number;
  bandwidth_mhz: number;
  load_ohm: number;
};

type HeaterDevice = {
  id: string;
  type: "heater";
  x: number;
  y: number;
  power_mw: number;
  width_um: number;
  length_um: number;
};

type PlacedDevice = RingDevice | WaveguideDevice | CouplerDevice | DetectorDevice | HeaterDevice;

type FieldMap = {
  x_nm?: number[];
  y_nm?: number[];
  x_um?: number[];
  z_um?: number[];
  intensity: number[][];
  quantity: string;
  colormap?: "jet" | "density";
  layout?: "strip";
  core?: { x0: number; y0: number; width: number; height: number };
  guides?: { x0: number; y0: number; width: number; height: number }[];
  polygons?: { x: number; y: number }[][];
};

type SParams = {
  s11: number;
  s21: number;
  s31: number;
  s41: number;
  s11_db: number;
  s21_db: number;
  s31_db: number;
  s41_db: number;
  t_through: number;
  t_drop: number;
  t_through_db: number;
  t_drop_db: number | null;
};

type Extracted = {
  resonance_nm?: number;
  fwhm_nm?: number;
  q_loaded?: number;
  q_intrinsic?: number | null;
  q_coupling?: number;
  extinction_db?: number;
  insertion_loss_db?: number;
  t_through?: number;
  t_drop?: number | null;
  t_drop_db?: number | null;
  t_through_db?: number;
  kappa?: number;
  self_coupling_t?: number;
  fsr_nm?: number;
  beat_length_um?: number | null;
  imbalance_db?: number;
};

type CouplerResult = {
  kappa: number;
  through: number;
  cross: number;
  beat_length_um: number | null;
  t_through?: number;
  t_drop?: number;
  t_through_db?: number;
  t_drop_db?: number | null;
  s_parameters?: SParams;
  extracted?: Extracted;
  length_um?: number[];
  through_vs_length?: number[];
  cross_vs_length?: number[];
  wavelength_nm?: number[];
  through_vs_wavelength?: number[];
  cross_vs_wavelength?: number[];
  field?: FieldMap;
};

type ThermalCorners = {
  source: string;
  dn_eff_dt: number;
  dlambda_dt_nm_per_k: number;
  t_ref_c: number;
  corners_k: number[];
  points: {
    delta_t_k: number;
    n_eff: number;
    kappa: number;
    resonance_nm: number;
    shift_nm: number;
    t_through: number;
    t_drop: number | null;
    abs_dkappa: number;
    abs_dlambda_nm: number;
  }[];
  worst_kappa: { delta_t_k: number; kappa: number; abs_dkappa: number } | null;
  worst_lambda: { delta_t_k: number; shift_nm: number; abs_dlambda_nm: number } | null;
  heater?: {
    source: string;
    layout: { x0: number; y0: number; width: number; height: number; power_mw: number }[];
    power_mw: number;
    dt_max_k: number;
    dt_ring_k: number;
    dt_coupler_k: number;
    field: FieldMap;
    note: string;
    points: {
      scale: number;
      power_mw: number;
      dt_ring_k: number;
      dt_coupler_k: number;
      n_eff: number;
      kappa: number;
      resonance_nm: number;
      shift_nm: number;
      t_through: number | null;
      t_drop: number | null;
      abs_dkappa: number;
      abs_dlambda_nm: number;
    }[];
    worst_kappa: { power_mw: number; kappa: number; abs_dkappa: number };
    worst_lambda: { power_mw: number; shift_nm: number; abs_dlambda_nm: number };
  } | null;
  note: string;
};

type ModeResult = {
  n_eff: number;
  n_g: number;
  dn_eff_dn: number;
  dn_eff_dt?: number;
  loss_db_per_cm: number;
  gamma_core: number;
  gamma_clad: number;
  t_through?: number;
  s_parameters?: SParams;
  field?: FieldMap;
};

type SpectrumData = {
  wavelength_nm: number[];
  through: number[];
  drop?: number[];
  t_through?: number[];
  t_drop?: number[];
  s21_db?: number[];
  s31_db?: number[];
};

type RingResult = {
  resonance_nm: number;
  mode_order: number;
  fsr_nm: number;
  q: number;
  q_intrinsic?: number | null;
  q_coupling?: number;
  fwhm_nm: number;
  finesse: number;
  coupling_regime: string;
  extinction_db: number;
  t_through?: number;
  t_drop?: number | null;
  t_through_db?: number;
  t_drop_db?: number | null;
  s_parameters?: SParams;
  extracted?: Extracted;
  sensitivity_nm_per_riu: number;
  lod_riu: number | null;
  spectrum: SpectrumData;
};

type CircuitResult = {
  mode: ModeResult;
  s_parameters: SParams;
  t_through: number;
  t_drop: number | null;
  t_through_db: number;
  t_drop_db: number | null;
  kappa: number | null;
  wg_loss_db: number;
  device_count: number;
  resonance_nm?: number;
  fsr_nm?: number;
  q?: number;
  q_intrinsic?: number | null;
  q_coupling?: number;
  fwhm_nm?: number;
  coupling_regime?: string;
  sensitivity_nm_per_riu?: number;
  lod_riu?: number | null;
  extinction_db?: number;
  extracted?: Extracted | null;
  spectrum?: SpectrumData | null;
  detectors?: (DetectorResult & { port: string; optical_power_uw: number })[];
  radius_for_laser_um?: number | null;
  analyte_sweep?: AnalyteSweep | null;
  thermal_corners?: ThermalCorners | null;
  critical?: CriticalCoupling | null;
  theory?: TheoryReport | null;
  fdtd?: FdtdReport | null;
};

type FdtdReport = {
  geometry: { primitives: { kind: string; role?: string; material?: string }[]; gdsii: string; background: string };
  mesh: { kind: string; dx_nm: number; nx: number; ny: number; cells: number; conformal: boolean; subpixel: string; n_core_2d?: number };
  materials: { catalog: { name: string; n: number; model: string }[]; dispersion: string; complex_media: { anisotropic: boolean; nonlinear: boolean; gain: boolean } };
  boundaries: { absorbing: string; npml: number; symmetry_x: string | null; periodic: boolean; bloch: boolean; domain_reduction: string };
  sources: { mode_solver: string; injection: string; dipole: boolean; tfsf: boolean; polarization: string };
  engine: { scheme: string; courant: number; parallel: string; dimension: string };
  monitors: { dft: boolean; poynting: boolean; mode_overlap: boolean; far_field: { method: string; enabled: boolean }; ports: string[] };
  mode?: { n_eff?: number | null; method?: string; field?: FieldMap; error?: string } | null;
  run?: {
    steps?: number;
    t_through?: number;
    t_drop?: number | null;
    kappa?: number | null;
    overlap_through?: number;
    field?: FieldMap;
    engine?: string;
    error?: string;
  } | null;
};

type TopologyDrc = {
  mfs_nm: number;
  min_gap_nm: number;
  min_feature_nm: number;
  min_gap_meas_nm: number;
  mfs_ok: boolean;
  gap_ok: boolean;
  fill: number;
};

type TopologyResult = {
  error?: string;
  filter: string;
  projection: string;
  fabrication: string;
  vectorizer: string;
  dx_nm: number;
  beta: number;
  etas?: { dilated: number; intermediate: number; eroded: number };
  filter_radius_nm: number;
  steps: number;
  kappa_target: number | null;
  t_through: number | null;
  t_drop: number | null;
  kappa: number | null;
  grayscale: number;
  drc: TopologyDrc;
  brushes?: {
    method: string;
    reference: string;
    circular_radius_nm: number;
    notched_side_nm: number;
    notch_nm: number;
    enforced_feature_nm: number;
    width: number;
    gap: number;
    notch: number;
    total: number;
  };
  history: {
    step: number;
    objective: number;
    t_drop: number;
    beta: number;
    worst?: "dilated" | "intermediate" | "eroded";
    thermal?: "off" | "hot";
    drift?: number;
    shift_nm?: number;
    dt_ring_k?: number;
    gradient?: "optical" | "optical+heat";
    t_drop_dilated?: number;
    t_drop_intermediate?: number;
    t_drop_eroded?: number;
    t_drop_off?: number;
    t_drop_hot?: number;
    brush?: number;
    brush_width?: number;
    brush_gap?: number;
    brush_notch?: number;
    brush_weight?: number;
    worst_case?: number;
    fabrication?: number;
    fabrication_weight?: number;
    process_corners?: {
      name: string;
      optical: number;
      fabrication: number;
      invalid: boolean;
      offset_um: number;
    }[];
  }[];
  robust?: {
    dilated?: { t_through: number; t_drop: number };
    intermediate?: { t_through: number; t_drop: number };
    eroded?: { t_through: number; t_drop: number };
    worst?: "dilated" | "intermediate" | "eroded";
    t_drop_worst?: number;
  } | null;
  polygons: { x: number; y: number }[][];
  polygon_count: number;
  gds_b64: string;
  gds_bytes: number;
  field: FieldMap;
  field_dilated?: FieldMap;
  field_eroded?: FieldMap;
  field_ez?: FieldMap;
  eta_curve?: EtaCurve | null;
  thermo_optic?: boolean;
  fabrication_aware?: boolean;
  objective?: number | null;
  worst_case?: number | null;
  mfs_penalty?: number | null;
  process_corners?: {
    name: string;
    optical: number;
    fabrication: number;
    invalid: boolean;
    offset_um: number;
  }[] | null;
  thermal?: {
    source: string;
    power_mw: number;
    dt_max_k: number;
    dt_ring_k?: number | null;
    shift_nm?: number | null;
    t_drop_off: number | null;
    t_drop_hot: number | null;
    abs_dkappa: number | null;
    kappa_target: number;
    note: string;
  } | null;
  field_t?: FieldMap | null;
};

type EtaCurve = {
  points: { eta: number; t_through: number; t_drop: number; abs_dkappa: number }[];
  worst_eta: number | null;
  worst_abs_dkappa: number | null;
  spread: number;
};

type TopologySweepRow = {
  mfs_nm: number;
  filter_radius_nm: number;
  mode: "robust" | "intermediate";
  t_drop: number | null;
  worst?: "dilated" | "intermediate" | "eroded" | null;
  t_drop_worst?: number | null;
  worst_abs_dkappa: number | null;
  dilated?: { t_through: number; t_drop: number } | null;
  intermediate?: { t_through: number; t_drop: number } | null;
  eroded?: { t_through: number; t_drop: number } | null;
};

type TopologySweep = {
  kind: string;
  kappa_target: number;
  steps: number;
  mfs_nm: number[];
  modes: string[];
  rows: TopologySweepRow[];
  eta_curve?: EtaCurve | null;
  note: string;
  error?: string;
};

type InverseLoop = "ring" | "coupler";
type InverseConfig = "all-pass" | "add-drop" | "both";
type InverseCornerName = "eroded" | "nominal" | "dilated";

type InverseRealization = {
  optical: number;
  fabrication: number;
  invalid: boolean;
  passed?: boolean;
  gap_nm: number | null;
  width_nm: number;
  kappa: number | null;
  radius_um?: number | null;
  inner_radius_um?: number | null;
  q?: number | null;
  sensitivity_nm_per_riu?: number | null;
  fom?: number | null;
};

type InverseLayoutCorner = {
  width_nm: number;
  gap_nm: number | null;
  radius_um: number | null;
  inner_radius_um: number | null;
  length_um: number | null;
  invalid: boolean;
};

type InverseLayout = {
  config: string | null;
  width_nm: number;
  height_nm: number;
  wavelength_nm: number;
  corners: Partial<Record<InverseCornerName, InverseLayoutCorner>>;
};

type InverseYieldCorner = {
  name: InverseCornerName | string;
  passed: boolean;
  invalid: boolean;
  fabrication: number;
  width_nm: number;
  gap_nm: number | null;
  radius_um: number | null;
  inner_radius_um: number | null;
};

type InverseYield = {
  yield_fraction: number;
  n: number;
  n_pass: number;
  n_invalid: number;
  corner_pass: number;
  corner_n: number;
  corners: InverseYieldCorner[];
  offset_scale_um: number;
  dilation_radius_um: number;
  erosion_radius_um: number;
};

type InverseDeviceParam = {
  node_id: string | null;
  key: string | null;
  value: number;
  initial: number;
  frozen: boolean;
};

type InverseGraphDevice = {
  id?: string;
  type: string;
  gap_nm?: number;
  length_um?: number;
  radius_um?: number;
  config?: RingConfig;
};

type InverseResult = {
  selected: string;
  loss: number;
  initial_loss: number;
  metrics: {
    error?: string | null;
    kappa?: number | null;
    gap_nm?: number | null;
    coupler_length_um?: number | null;
    q?: number | null;
    sensitivity_nm_per_riu?: number | null;
    extinction_db?: number | null;
    fom?: number | null;
    resonance_nm?: number | null;
    kappa_critical?: number | null;
  };
  parameters: { device: InverseDeviceParam[] };
  graph: { name: string; devices: InverseGraphDevice[] };
  candidates?: { history?: number[]; selected?: boolean }[];
  history?: number[];
  fabrication_aware: boolean;
  worst_case?: number | null;
  fabrication?: number | null;
  realizations?: Partial<Record<InverseCornerName, InverseRealization>> | null;
  layout?: InverseLayout | null;
  yield?: InverseYield | null;
  loop?: string;
};

type InverseSettings = {
  loop: InverseLoop;
  config: InverseConfig;
  steps: number;
  fabricationAware: boolean;
  dilationUm: number;
  erosionUm: number;
  fabricationWeight: number;
};

type CriticalCoupling = {
  kappa: number;
  a: number;
  t: number;
  gap_nm: number | null;
  length_um: number;
  preferred: "gap" | "length";
  reachable: boolean;
};

type TheoryCheck = {
  id: string;
  name: string;
  formula: string;
  model: number | null;
  theory: number | null;
  unit: string;
  rel_error: number | null;
  ok: boolean | null;
  tol: number;
  note?: string;
};

type TheoryReport = {
  source: string;
  checks: TheoryCheck[];
  summary: { ok: number; fail: number; na: number };
  note: string;
};

type AnalyteSweep = {
  n_clad: number[];
  resonance_nm: number[];
  shift_nm: number[];
  t_through: number[];
  t_drop: number[] | null;
  sensitivity_nm_per_riu: number;
  n_design: number;
};

type DetectorResult = {
  photocurrent_ua: number;
  noise_current_na: number;
  snr_db: number;
  nep_pw_per_sqrt_hz: number | null;
  min_detectable_uw: number | null;
  quantum_efficiency: number;
};

const platformDefaults: Platform = {
  wavelength_nm: 1550,
  width_nm: 450,
  height_nm: 220,
  n_clad: 1.33,
  polarization: "TE",
};

const library: { type: DeviceType; label: string }[] = [
  { type: "waveguide", label: "Waveguide" },
  { type: "coupler", label: "Coupler" },
  { type: "ring", label: "Ring resonator" },
  { type: "detector", label: "Detector" },
  { type: "heater", label: "Heater" },
];


function DeviceIcon({ type }: { type: DeviceType }) {
  return (
    <span className="lib-icon" aria-hidden="true">
      {type === "waveguide" ? (
        <svg viewBox="0 0 16 16">
          <line x1="1" y1="8" x2="15" y2="8" />
        </svg>
      ) : null}
      {type === "coupler" ? (
        <svg viewBox="0 0 16 16">
          <line x1="2" y1="6" x2="14" y2="6" />
          <line x1="2" y1="10" x2="14" y2="10" />
        </svg>
      ) : null}
      {type === "ring" ? (
        <svg viewBox="0 0 16 16">
          <circle cx="8" cy="8" r="4.5" />
        </svg>
      ) : null}
      {type === "detector" ? (
        <svg viewBox="0 0 16 16">
          <polygon points="3,3 13,8 3,13" />
          <line x1="13" y1="4" x2="13" y2="12" />
        </svg>
      ) : null}
      {type === "heater" ? (
        <svg viewBox="0 0 16 16">
          <rect x="3" y="5" width="10" height="6" rx="1" />
        </svg>
      ) : null}
    </span>
  );
}

let nextId = 1;
function uid(prefix: string) {
  nextId += 1;
  return `${prefix}-${nextId}`;
}

function waveguides(devices: PlacedDevice[]) {
  return devices.filter((d): d is WaveguideDevice => d.type === "waveguide");
}

function nearestBus(x: number, y: number, buses: WaveguideDevice[]) {
  if (!buses.length) return null;
  return buses.reduce((best, b) => {
    const dBest = (best.x - x) ** 2 + (best.y - y) ** 2;
    const dB = (b.x - x) ** 2 + (b.y - y) ** 2;
    return dB < dBest ? b : best;
  });
}

const CHIP_W = 520;
const CHIP_H = 340;
const BUS_X = 260;
const THROUGH_Y = 210;

function wgHalf(lengthUm: number) {
  return Math.max(50, Math.min(150, lengthUm * 0.7)) / 2;
}

function ringPx(radiusUm: number) {
  return Math.max(18, Math.min(34, radiusUm * 2.2));
}

function clampChip(x: number, y: number) {
  return {
    x: Math.min(CHIP_W - 24, Math.max(24, x)),
    y: Math.min(CHIP_H - 24, Math.max(24, y)),
  };
}

function arrange(devices: PlacedDevice[]): PlacedDevice[] {
  if (!devices.length) return devices;
  const rings = devices.filter((d): d is RingDevice => d.type === "ring");
  const buses = waveguides(devices);
  const couplers = devices.filter((d): d is CouplerDevice => d.type === "coupler");
  const dets = devices.filter((d): d is DetectorDevice => d.type === "detector");
  const heaters = devices.filter((d): d is HeaterDevice => d.type === "heater");
  const addDrop = rings.some((r) => r.config === "add-drop");
  const pos = new Map<string, { x: number; y: number }>();

  buses.forEach((b, i) => {
    pos.set(b.id, clampChip(BUS_X, THROUGH_Y + (i === 0 ? 0 : 70 * i)));
  });

  rings.forEach((r, i) => {
    const ty = buses[0] ? pos.get(buses[0].id)!.y : THROUGH_Y;
    pos.set(r.id, clampChip(250 + i * 96, ty - ringPx(r.radius_um) - 10));
  });

  const ad = rings.find((r) => r.config === "add-drop");
  if (ad && buses[1]) {
    const rp = pos.get(ad.id)!;
    pos.set(buses[1].id, clampChip(BUS_X, rp.y - ringPx(ad.radius_um) - 10));
  }

  const throughCouplers = addDrop ? [couplers[0], ...couplers.slice(2)] : couplers;
  throughCouplers.forEach((c, i) => {
    if (!c) return;
    const ring = rings[i] ?? rings[0];
    const x = ring ? pos.get(ring.id)!.x : 250;
    const y = buses[0] ? pos.get(buses[0].id)!.y : THROUGH_Y;
    pos.set(c.id, clampChip(x, y));
  });
  if (addDrop && couplers[1] && buses[1]) {
    const ring = rings[0];
    pos.set(
      couplers[1].id,
      clampChip(ring ? pos.get(ring.id)!.x : 250, pos.get(buses[1].id)!.y)
    );
  }

  dets.forEach((d, i) => {
    const bus = buses[Math.min(i, Math.max(0, buses.length - 1))];
    if (!bus) {
      pos.set(d.id, clampChip(430, THROUGH_Y));
      return;
    }
    const bp = pos.get(bus.id)!;
    pos.set(d.id, clampChip(bp.x + wgHalf(bus.length_um) + 18, bp.y));
  });

  heaters.forEach((h, i) => {
    const ring = rings[0];
    if (ring) {
      const rp = pos.get(ring.id)!;
      const r = ringPx(ring.radius_um);
      const ang = i === 0 ? -Math.PI / 2 : Math.PI / 2;
      pos.set(h.id, clampChip(rp.x + r * Math.cos(ang), rp.y + r * Math.sin(ang)));
      return;
    }
    const bus = buses[0];
    const bp = bus ? pos.get(bus.id)! : { x: BUS_X, y: THROUGH_Y };
    pos.set(h.id, clampChip(bp.x, bp.y - 12));
  });

  return devices.map((d) => {
    const p = pos.get(d.id);
    return p ? ({ ...d, ...p } as PlacedDevice) : d;
  });
}

function withPrereqs(existing: PlacedDevice[], type: DeviceType) {
  const next = [...existing];
  if (
    (type === "ring" || type === "coupler" || type === "detector" || type === "heater") &&
    !waveguides(next).length
  ) {
    next.push(createDevice("waveguide", next));
  }
  if (type === "ring" && !next.some((d) => d.type === "coupler")) {
    next.push(createDevice("coupler", next));
  }
  return next;
}

function waveguideRole(wg: WaveguideDevice, devices: PlacedDevice[]) {
  const buses = waveguides(devices);
  const ring = devices.find((d): d is RingDevice => d.type === "ring" && d.config === "add-drop");
  if (ring && buses.length >= 2) {
    if (wg.y < ring.y) return { caption: "drop", left: "add", right: "drop" };
    return { caption: "through", left: "in", right: "through" };
  }
  if (buses.length > 1) {
    const n = buses.findIndex((b) => b.id === wg.id) + 1;
    return { caption: `waveguide ${n}`, left: "in", right: "out" };
  }
  return { caption: "waveguide", left: "in", right: "out" };
}

function place(type: DeviceType, existing: PlacedDevice[]) {
  const buses = waveguides(existing);
  const ring = existing.find((d): d is RingDevice => d.type === "ring");
  const bus = ring ? nearestBus(ring.x, ring.y, buses) : buses[0];
  if (type === "waveguide") {
    if (!buses.length) return { x: BUS_X, y: THROUGH_Y };
    return { x: BUS_X, y: THROUGH_Y + 70 * buses.length };
  }
  if (type === "coupler") return { x: bus?.x ?? 250, y: bus?.y ?? THROUGH_Y };
  if (type === "ring") {
    return { x: bus?.x ?? 250, y: (bus?.y ?? THROUGH_Y) - 76 };
  }
  if (type === "heater") {
    if (ring) {
      const r = ringPx(ring.radius_um);
      return { x: ring.x, y: ring.y - r };
    }
    return { x: bus?.x ?? BUS_X, y: (bus?.y ?? THROUGH_Y) - 12 };
  }
  return { x: (bus?.x ?? BUS_X) + 170, y: bus?.y ?? THROUGH_Y };
}

function starterDevices(): PlacedDevice[] {
  const next: PlacedDevice[] = [];
  next.push(createDevice("waveguide", next));
  next.push(createDevice("coupler", next));
  next.push(createDevice("ring", next));
  next.push(createDevice("detector", next));
  return arrange(next);
}

function ensureAddDropParts(devices: PlacedDevice[]): PlacedDevice[] {
  let next = devices;
  if (waveguides(next).length < 2) next = [...next, createDevice("waveguide", next)];
  if (next.filter((d) => d.type === "coupler").length < 2) {
    next = [...next, createDevice("coupler", next)];
  }
  if (next.filter((d) => d.type === "detector").length < 2) {
    next = [...next, createDevice("detector", next)];
  }
  return next;
}

function nearestRing(x: number, y: number, devices: PlacedDevice[]) {
  const rings = devices.filter((d): d is RingDevice => d.type === "ring");
  if (!rings.length) return null;
  return rings.reduce((best, r) => {
    const dBest = (best.x - x) ** 2 + (best.y - y) ** 2;
    const dR = (r.x - x) ** 2 + (r.y - y) ** 2;
    return dR < dBest ? r : best;
  });
}

function heaterMark(d: HeaterDevice, devices: PlacedDevice[]) {
  // Arc follows the ring so the gold outline sits on the Si, not a floating box.
  const ring = nearestRing(d.x, d.y, devices);
  if (ring) {
    const r = ringPx(ring.radius_um);
    const mid = Math.atan2(d.y - ring.y, d.x - ring.x);
    const half = Math.min(2.35, Math.max(1.7, d.length_um / Math.max(ring.radius_um, 8)));
    const a0 = mid - half;
    const a1 = mid + half;
    const large = half > Math.PI / 2 ? 1 : 0;
    const x0 = ring.x + r * Math.cos(a0);
    const y0 = ring.y + r * Math.sin(a0);
    const x1 = ring.x + r * Math.cos(a1);
    const y1 = ring.y + r * Math.sin(a1);
    return {
      kind: "arc" as const,
      path: `M ${x0} ${y0} A ${r} ${r} 0 ${large} 1 ${x1} ${y1}`,
      labelX: ring.x + (r + 13) * Math.cos(mid),
      labelY: ring.y + (r + 13) * Math.sin(mid),
    };
  }
  const half = Math.max(18, Math.min(40, d.length_um * 0.7));
  return {
    kind: "bar" as const,
    x: d.x - half,
    y: d.y - 3,
    w: half * 2,
    h: 6,
    labelX: d.x,
    labelY: d.y + 16,
  };
}

function snapPos(
  x: number,
  y: number,
  type: DeviceType,
  others: PlacedDevice[],
  gridOn: boolean
) {
  if (gridOn) {
    x = Math.round(x / 8) * 8;
    y = Math.round(y / 8) * 8;
  }
  const buses = waveguides(others);
  if (type === "waveguide") {
    let aligned = x;
    let bestDx = 16;
    for (const bus of buses) {
      const dx = Math.abs(x - bus.x);
      if (dx < bestDx) {
        bestDx = dx;
        aligned = bus.x;
      }
    }
    let yy = y;
    for (const bus of buses) {
      if (Math.abs(yy - bus.y) < 40) yy = yy >= bus.y ? bus.y + 48 : bus.y - 48;
    }
    return { x: aligned, y: yy };
  }
  if (type === "heater") {
    const ring = others.find((d): d is RingDevice => d.type === "ring");
    if (ring) {
      const r = ringPx(ring.radius_um);
      const ang = Math.atan2(y - ring.y, x - ring.x);
      return { x: ring.x + r * Math.cos(ang), y: ring.y + r * Math.sin(ang) };
    }
    const bus = buses[0];
    return { x, y: bus ? bus.y - 12 : y };
  }
  if (type === "coupler" || type === "detector") {
    let best: WaveguideDevice | null = null;
    let bestDy = 20;
    for (const bus of buses) {
      const dy = Math.abs(y - bus.y);
      if (dy < bestDy) {
        bestDy = dy;
        best = bus;
      }
    }
    return { x, y: best ? best.y : y };
  }
  let dock: number | null = null;
  let best = 20;
  for (const bus of buses) {
    for (const yDock of [bus.y - 76, bus.y + 76]) {
      const dy = Math.abs(y - yDock);
      if (dy < best) {
        best = dy;
        dock = yDock;
      }
    }
  }
  return { x, y: dock ?? y };
}

function createDevice(type: DeviceType, existing: PlacedDevice[]): PlacedDevice {
  const p = place(type, existing);
  if (type === "waveguide") return { id: uid("wg"), type, ...p, length_um: 180 };
  if (type === "coupler") return { id: uid("cpl"), type, ...p, gap_nm: 200, length_um: 12 };
  if (type === "ring") return { id: uid("ring"), type, ...p, radius_um: 10, config: "all-pass" };
  if (type === "heater") {
    return { id: uid("ht"), type, ...p, power_mw: 10, width_um: 2, length_um: 40 };
  }
  return {
    id: uid("pd"),
    type: "detector",
    ...p,
    optical_power_uw: 10,
    responsivity_a_per_w: 0.9,
    dark_current_na: 5,
    bandwidth_mhz: 100,
    load_ohm: 50,
  };
}

function labelOf(d: PlacedDevice) {
  if (d.type === "waveguide") return "Waveguide";
  if (d.type === "coupler") return "Coupler";
  if (d.type === "ring") return "Ring";
  if (d.type === "heater") return "Heater";
  return "Detector";
}

function fmt(value: number | null | undefined, digits = 3) {
  if (value == null || Number.isNaN(value)) return "—";
  if (Math.abs(value) >= 1e6 || (value !== 0 && Math.abs(value) < 1e-3)) {
    return value.toExponential(2);
  }
  return Number(value).toFixed(digits);
}

export default function App() {
  const [platform, setPlatform] = useState<Platform>(platformDefaults);
  const [devices, setDevices] = useState<PlacedDevice[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [mode, setMode] = useState<ModeResult | null>(null);
  const [circuit, setCircuit] = useState<CircuitResult | null>(null);
  const [error, setError] = useState("");
  const [solveStatus, setSolveStatus] = useState<"solving" | "ready" | "error">("solving");
  const [grid, setGrid] = useState(true);
  const [view, setView] = useState<BoardView>("top");
  const [isoMounted, setIsoMounted] = useState(false);
  const [libraryOpen, setLibraryOpen] = useState(true);
  const [propertiesOpen, setPropertiesOpen] = useState(true);
  const [resultsOpen, setResultsOpen] = useState(true);
  const [resultsWidth, setResultsWidth] = useState(400);
  const [fdtdRun, setFdtdRun] = useState<FdtdReport | null>(null);
  const [fdtdBusy, setFdtdBusy] = useState(false);
  const [topologyRun, setTopologyRun] = useState<TopologyResult | null>(null);
  const [topologyBusy, setTopologyBusy] = useState(false);
  const [topologySweep, setTopologySweep] = useState<TopologySweep | null>(null);
  const [topologySweepBusy, setTopologySweepBusy] = useState(false);
  const [inverseRun, setInverseRun] = useState<InverseResult | null>(null);
  const [inverseBusy, setInverseBusy] = useState(false);
  const [inverseSettings, setInverseSettings] = useState<InverseSettings>({
    loop: "ring",
    config: "all-pass",
    steps: 12,
    fabricationAware: true,
    dilationUm: 0.02,
    erosionUm: 0.02,
    fabricationWeight: 0.25,
  });

  const selected = devices.find((d) => d.id === selectedId) ?? null;

  useEffect(() => {
    if (view === "iso") setIsoMounted(true);
  }, [view]);

  function setPlatformField<K extends keyof Platform>(name: K, value: Platform[K]) {
    setPlatform((prev) => ({ ...prev, [name]: value }));
  }

  function addDevice(type: DeviceType) {
    const built = withPrereqs(devices, type);
    const device = createDevice(type, built);
    setDevices(arrange([...built, device]));
    setSelectedId(device.id);
    setView("top");
  }

  function placeSensor() {
    const next = starterDevices();
    setDevices(next);
    setSelectedId(next.find((d) => d.type === "ring")?.id ?? next[0].id);
    setView("top");
  }

  function clearCircuit() {
    setDevices([]);
    setSelectedId(null);
  }

  function removeSelected() {
    if (!selectedId) return;
    setDevices((prev) => arrange(prev.filter((d) => d.id !== selectedId)));
    setSelectedId(null);
  }

  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      if (e.key !== "Backspace" && e.key !== "Delete") return;
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
      e.preventDefault();
      removeSelected();
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [selectedId]);

  function patchDevice(id: string, patch: Partial<PlacedDevice>) {
    setDevices((prev) => {
      const next = prev.map((d) => (d.id === id ? ({ ...d, ...patch } as PlacedDevice) : d));
      if (patch.x != null || patch.y != null) return next;
      return arrange(next);
    });
  }

  function patchSelected(patch: Partial<PlacedDevice>) {
    if (!selectedId) return;
    patchDevice(selectedId, patch);
  }

  function tuneRingToLaser() {
    const r = circuit?.radius_for_laser_um;
    if (r == null) return;
    const ring =
      selected?.type === "ring" ? selected : devices.find((d) => d.type === "ring");
    if (!ring) return;
    patchDevice(ring.id, { radius_um: Math.round(r * 1e4) / 1e4 });
  }

  function setCriticalCoupling() {
    const c = circuit?.critical;
    if (!c) return;
    const patch =
      c.preferred === "gap" && c.gap_nm != null
        ? { gap_nm: Math.round(c.gap_nm * 10) / 10 }
        : { length_um: Math.round(c.length_um * 100) / 100 };
    setDevices((prev) =>
      arrange(prev.map((d) => (d.type === "coupler" ? { ...d, ...patch } : d)))
    );
  }

  async function runTopology(thermoOptic = true) {
    setTopologyBusy(true);
    try {
      const pin = devices.find((d): d is DetectorDevice => d.type === "detector");
      const res = await fetch("/api/topology", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          ...platform,
          devices,
          input_power_uw: pin?.optical_power_uw ?? 10,
          kappa_target: circuit?.critical?.kappa ?? circuit?.kappa ?? undefined,
          thermo_optic: thermoOptic,
        }),
      });
      if (!res.ok) {
        setError("Topology run failed.");
        return;
      }
      setTopologyRun((await res.json()) as TopologyResult);
    } catch {
      setError("Could not reach the Python backend. Start it on port 8000.");
    } finally {
      setTopologyBusy(false);
    }
  }

  async function runTopologySweep() {
    setTopologySweepBusy(true);
    try {
      const pin = devices.find((d): d is DetectorDevice => d.type === "detector");
      const res = await fetch("/api/topology/sweep", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          ...platform,
          devices,
          input_power_uw: pin?.optical_power_uw ?? 10,
          steps: 4,
          kappa_target: circuit?.critical?.kappa ?? circuit?.kappa ?? undefined,
        }),
      });
      if (!res.ok) {
        setError("Robustness sweep failed.");
        return;
      }
      setTopologySweep((await res.json()) as TopologySweep);
    } catch {
      setError("Could not reach the Python backend. Start it on port 8000.");
    } finally {
      setTopologySweepBusy(false);
    }
  }

  function patchInverse<K extends keyof InverseSettings>(name: K, value: InverseSettings[K]) {
    setInverseSettings((prev) => ({ ...prev, [name]: value }));
  }

  async function runInverse() {
    setInverseBusy(true);
    try {
      const ring = devices.find((d): d is RingDevice => d.type === "ring");
      const path = inverseSettings.loop === "ring" ? "/api/inverse/ring" : "/api/inverse";
      const body: Record<string, unknown> = {
        ...platform,
        config: inverseSettings.config,
        steps: inverseSettings.steps,
        step_size: inverseSettings.loop === "ring" ? 0.01 : 0.03,
        fabrication_aware: inverseSettings.fabricationAware,
        dilation_radius_um: inverseSettings.dilationUm,
        erosion_radius_um: inverseSettings.erosionUm,
        fabrication_weight: inverseSettings.fabricationWeight,
      };
      if (ring) {
        body.devices = devices;
      }
      if (circuit?.critical?.kappa != null) {
        body.kappa_target = circuit.critical.kappa;
      }
      const res = await fetch(path, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (!res.ok) {
        const detail = await res.json().catch(() => null);
        const message =
          detail && typeof detail.detail === "string"
            ? detail.detail
            : "Inverse design failed.";
        setError(message);
        return;
      }
      setInverseRun((await res.json()) as InverseResult);
      setError("");
    } catch {
      setError("Could not reach the Python backend. Start it on port 8000.");
    } finally {
      setInverseBusy(false);
    }
  }

  function applyInverseDesign() {
    const designed = inverseRun?.graph?.devices;
    if (!designed?.length) return;
    setDevices((prev) => {
      let next = prev.length ? prev.map((d) => ({ ...d })) : starterDevices();
      const designedRing = designed.find((d) => d.type === "ring");
      if (designedRing?.config === "all-pass" || designedRing?.config === "add-drop") {
        next = next.map((d) =>
          d.type === "ring" ? { ...d, config: designedRing.config as RingConfig } : d
        );
      }
      if (designedRing?.config === "add-drop") {
        next = ensureAddDropParts(next);
      }
      const used = new Set<string>();
      for (const spec of designed) {
        const match = next.find((d) => d.type === spec.type && !used.has(d.id));
        if (!match) continue;
        used.add(match.id);
        if (match.type === "coupler") {
          if (spec.gap_nm != null) match.gap_nm = Math.round(spec.gap_nm * 10) / 10;
          if (spec.length_um != null) match.length_um = Math.round(spec.length_um * 100) / 100;
        } else if (match.type === "ring") {
          if (spec.radius_um != null) match.radius_um = Math.round(spec.radius_um * 1e4) / 1e4;
          if (spec.config === "all-pass" || spec.config === "add-drop") {
            match.config = spec.config;
          }
        } else if (match.type === "waveguide" && spec.length_um != null) {
          match.length_um = Math.round(spec.length_um * 100) / 100;
        }
      }
      return arrange(next);
    });
    setView("top");
  }

  async function runFdtd() {
    setFdtdBusy(true);
    try {
      const pin = devices.find((d): d is DetectorDevice => d.type === "detector");
      const res = await fetch("/api/fdtd", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          ...platform,
          devices,
          input_power_uw: pin?.optical_power_uw ?? 10,
        }),
      });
      if (!res.ok) {
        setError("2D FDTD run failed.");
        return;
      }
      setFdtdRun((await res.json()) as FdtdReport);
    } catch {
      setError("Could not reach the Python backend. Start it on port 8000.");
    } finally {
      setFdtdBusy(false);
    }
  }

  function applyRingConfig(config: RingConfig) {
    if (!selected || selected.type !== "ring") return;
    const ringId = selected.id;
    setDevices((prev) => {
      let next = prev.map((d) =>
        d.id === ringId && d.type === "ring" ? { ...d, config } : d
      );
      if (config === "add-drop") {
        next = ensureAddDropParts(next);
      }
      return arrange(next);
    });
  }

  // Whole design — not the clicked part
  useEffect(() => {
    const controller = new AbortController();
    const timer = window.setTimeout(async () => {
      setSolveStatus("solving");
      try {
        const pin = devices.find((d): d is DetectorDevice => d.type === "detector");
        const res = await fetch("/api/circuit", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            ...platform,
            devices,
            input_power_uw: pin?.optical_power_uw ?? 10,
          }),
          signal: controller.signal,
        });
        if (!res.ok) {
          setMode(null);
          setCircuit(null);
          setError("No guided mode for this cross-section.");
          setSolveStatus("error");
          return;
        }
        const data = (await res.json()) as CircuitResult;
        setCircuit(data);
        setMode(data.mode);
        setError("");
        setSolveStatus("ready");
        setFdtdRun(null);
        setTopologyRun(null);
      } catch (err) {
        if (err instanceof DOMException && err.name === "AbortError") return;
        setError("Could not reach the Python backend. Start it on port 8000.");
        setSolveStatus("error");
      }
    }, 120);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [devices, platform]);

  const leftOpen = libraryOpen || propertiesOpen;

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <svg className="logo" viewBox="0 0 32 32" aria-hidden="true">
            <rect className="logo-bg" x="0" y="0" width="32" height="32" rx="8" />
            <g className="logo-mark">
              <line x1="4" y1="16" x2="28" y2="16" />
              <circle cx="16" cy="16" r="6.5" />
            </g>
          </svg>
          <div className="brand-text">
            <h1>Photonic sensor</h1>
            <p>SOI compact models</p>
          </div>
        </div>
        <div className="globals">
          <p className={`solve-status ${solveStatus}`} role="status">
            {solveStatus === "solving"
              ? "Solving…"
              : solveStatus === "ready"
                ? "Up to date"
                : error.includes("Could not reach")
                  ? "Backend unreachable"
                  : error.includes("No guided mode")
                    ? "No guided mode"
                    : error || "Error"}
          </p>
          <label className="global-field">
            λ (nm)
            <input
              type="number"
              value={platform.wavelength_nm}
              onChange={(e) => setPlatformField("wavelength_nm", Number(e.target.value))}
            />
          </label>
          {circuit?.radius_for_laser_um != null || circuit?.critical ? (
            <div className="toolbar-actions">
              {circuit?.radius_for_laser_um != null ? (
                <button type="button" onClick={tuneRingToLaser}>
                  Tune ring to λ
                </button>
              ) : null}
              {circuit?.critical ? (
                <button type="button" onClick={setCriticalCoupling}>
                  Set critical κ
                </button>
              ) : null}
            </div>
          ) : null}
          <div className="view-toggle">
            <button
              type="button"
              className={view === "top" ? "active" : ""}
              onClick={() => setView("top")}
            >
              Circuit
            </button>
            <button
              type="button"
              className={view === "section" ? "active" : ""}
              onClick={() => setView("section")}
            >
              Cross-section
            </button>
            <button
              type="button"
              className={view === "iso" ? "active" : ""}
              onClick={() => setView("iso")}
            >
              3D
            </button>
          </div>
          <label className="switch">
            <input
              type="checkbox"
              checked={grid}
              onChange={(e) => setGrid(e.target.checked)}
            />
            <span className="switch-ui" />
            Grid
          </label>
        </div>
      </header>

      <div className="workspace">
        <div className={`left-stack ${leftOpen ? "open" : "closed"}`}>
          <Bar
            side="left"
            title="Library"
            open={libraryOpen}
            stacked
            onToggle={() => setLibraryOpen((v) => !v)}
          >
            <p className="bar-section">Start</p>
            <div className="library-list">
              {devices.length === 0 ? (
                <button type="button" className="primary" onClick={placeSensor}>
                  Place a ring sensor
                </button>
              ) : (
                <button type="button" onClick={clearCircuit}>
                  Clear chip
                </button>
              )}
            </div>
            <p className="bar-section">Add a part</p>
            <div className="library-list">
              {library.map((item) => (
                <button
                  key={item.type}
                  type="button"
                  className="lib-item"
                  onClick={() => addDevice(item.type)}
                >
                  <DeviceIcon type={item.type} />
                  {item.label}
                </button>
              ))}
            </div>
            <p className="muted">
              Parts are placed automatically. Drag only if you want to nudge them.
            </p>
          </Bar>

          <Bar
            side="left"
            title="Properties"
            open={propertiesOpen}
            stacked
            grow
            onToggle={() => setPropertiesOpen((v) => !v)}
          >
            <div className="prop-block">
              <p className="bar-section">Platform</p>
              <Field
                label="Width (nm)"
                value={platform.width_nm}
                onChange={(v) => setPlatformField("width_nm", v)}
                step="10"
                min={250}
                max={800}
              />
              <Field
                label="Height (nm)"
                value={platform.height_nm}
                onChange={(v) => setPlatformField("height_nm", v)}
                step="10"
                min={150}
                max={340}
              />
              <label>
                Cladding
                <select
                  value={platform.n_clad}
                  onChange={(e) => setPlatformField("n_clad", Number(e.target.value))}
                >
                  <option value={1}>Air (1.00)</option>
                  <option value={1.33}>Water (1.33)</option>
                  <option value={1.444}>Oxide (1.444)</option>
                </select>
              </label>
              <label>
                Polarization
                <select
                  value={platform.polarization}
                  onChange={(e) =>
                    setPlatformField("polarization", e.target.value as Polarization)
                  }
                >
                  <option value="TE">TE</option>
                  <option value="TM">TM</option>
                </select>
              </label>
              {mode ? (
                <>
                  <div className="metrics">
                    <Metric label="n_eff" value={fmt(mode.n_eff)} />
                    <Metric label="n_g" value={fmt(mode.n_g)} />
                  </div>
                  <p className="muted">FDTD-fitted 220 nm SOI compact model.</p>
                </>
              ) : null}
              {error ? <p className="error">{error}</p> : null}
            </div>

            {selected ? (
              <div className="prop-block">
                <p className="bar-section">{labelOf(selected)}</p>
                {selected.type === "waveguide" ? (
                  <>
                    <p className="muted">
                      {waveguideRole(selected, devices).caption === "drop"
                        ? "Drop bus — opposite the through waveguide."
                        : waveguideRole(selected, devices).caption === "through"
                          ? "Through bus — the input waveguide."
                          : waveguides(devices).length > 1
                            ? "Each waveguide is its own bus. Couplers and detectors snap to the nearest one."
                            : "The bus waveguide. Add a second one for an add-drop ring."}
                    </p>
                    <Field
                      label="Length (μm)"
                      value={selected.length_um}
                      onChange={(v) => patchSelected({ length_um: v })}
                      step="1"
                      min={1}
                      max={5000}
                    />
                  </>
                ) : null}
                {selected.type === "coupler" ? (
                  <>
                    <Field
                      label="Gap (nm)"
                      value={selected.gap_nm}
                      onChange={(v) => patchSelected({ gap_nm: v })}
                      step="10"
                      min={50}
                      max={500}
                    />
                    <Field
                      label="Coupling length (μm)"
                      value={selected.length_um}
                      onChange={(v) => patchSelected({ length_um: v })}
                      step="0.5"
                      min={1}
                      max={200}
                    />
                    {circuit?.critical ? (
                      <>
                        <p className="muted">
                          Critical κ is {fmt(circuit.critical.kappa, 4)} (a ={" "}
                          {fmt(circuit.critical.a, 4)}).
                          {circuit.critical.preferred === "gap" && circuit.critical.gap_nm != null
                            ? ` Gap ${fmt(circuit.critical.gap_nm, 0)} nm at this length.`
                            : ` Length ${fmt(circuit.critical.length_um, 2)} μm at this gap.`}
                        </p>
                        <button type="button" onClick={setCriticalCoupling}>
                          Set critical κ
                        </button>
                      </>
                    ) : null}
                  </>
                ) : null}
                {selected.type === "ring" ? (
                  <>
                    <p className="muted">
                      Add-drop uses two waveguides: through below the ring, drop above it.
                    </p>
                    <label>
                      Configuration
                      <select
                        value={selected.config}
                        onChange={(e) => applyRingConfig(e.target.value as RingConfig)}
                      >
                        <option value="all-pass">All-pass</option>
                        <option value="add-drop">Add-drop</option>
                      </select>
                    </label>
                    <Field
                      label="Radius (μm)"
                      value={selected.radius_um}
                      onChange={(v) => patchSelected({ radius_um: v })}
                      step="0.1"
                      min={1}
                      max={80}
                    />
                    {circuit?.radius_for_laser_um != null ? (
                      <p className="muted">
                        Radius for {platform.wavelength_nm} nm is{" "}
                        {fmt(circuit.radius_for_laser_um, 4)} μm.
                        {circuit.resonance_nm != null
                          ? ` Current λ0 is ${fmt(circuit.resonance_nm, 4)} nm.`
                          : ""}
                      </p>
                    ) : null}
                    <button type="button" onClick={tuneRingToLaser}>
                      Tune ring to λ
                    </button>
                    {circuit?.critical ? (
                      <button type="button" onClick={setCriticalCoupling}>
                        Set critical κ
                      </button>
                    ) : null}
                  </>
                ) : null}
                {selected.type === "heater" ? (
                  <>
                    <p className="muted">
                      TiN-style resistor. Power dumps into a 2D BOX-sink heat solve;
                      ring and coupler can see different ΔT.
                    </p>
                    <Field
                      label="Power (mW)"
                      value={selected.power_mw}
                      onChange={(v) => patchSelected({ power_mw: v })}
                      step="1"
                      min={0}
                      max={80}
                    />
                    <Field
                      label="Width (μm)"
                      value={selected.width_um}
                      onChange={(v) => patchSelected({ width_um: v })}
                      step="0.2"
                      min={0.4}
                      max={8}
                    />
                    <Field
                      label="Length (μm)"
                      value={selected.length_um}
                      onChange={(v) => patchSelected({ length_um: v })}
                      step="1"
                      min={2}
                      max={120}
                    />
                  </>
                ) : null}
                {selected.type === "detector" ? (
                  <>
                    <Field
                      label="Optical power (μW)"
                      value={selected.optical_power_uw}
                      onChange={(v) => patchSelected({ optical_power_uw: v })}
                      step="0.1"
                      min={0.001}
                    />
                    <Field
                      label="Responsivity (A/W)"
                      value={selected.responsivity_a_per_w}
                      onChange={(v) => patchSelected({ responsivity_a_per_w: v })}
                      step="0.05"
                      min={0.05}
                      max={1.2}
                    />
                    <Field
                      label="Dark current (nA)"
                      value={selected.dark_current_na}
                      onChange={(v) => patchSelected({ dark_current_na: v })}
                      step="0.5"
                      min={0}
                    />
                    <Field
                      label="Bandwidth (MHz)"
                      value={selected.bandwidth_mhz}
                      onChange={(v) => patchSelected({ bandwidth_mhz: v })}
                      step="1"
                      min={0.1}
                    />
                    <Field
                      label="Load (Ω)"
                      value={selected.load_ohm}
                      onChange={(v) => patchSelected({ load_ohm: v })}
                      step="1"
                      min={1}
                    />
                  </>
                ) : null}
                <button type="button" className="danger" onClick={removeSelected}>
                  Remove from circuit
                </button>
              </div>
            ) : (
              <p className="muted">Click a part on the chip to edit it here.</p>
            )}
          </Bar>
        </div>

        <main className={`board ${grid ? "grid" : ""}`}>
          {view === "section" ? (
            <CrossSection
              widthNm={platform.width_nm}
              heightNm={platform.height_nm}
              nClad={platform.n_clad}
              field={mode?.field}
              onWidthChange={(v) => setPlatformField("width_nm", v)}
              onHeightChange={(v) => setPlatformField("height_nm", v)}
            />
          ) : null}
          {view === "top" ? (
            <CircuitBoard
              devices={devices}
              selectedId={selectedId}
              grid={grid}
              onSelect={setSelectedId}
              onPatch={patchDevice}
              onPlaceSensor={placeSensor}
            />
          ) : null}
          {isoMounted ? (
            <div
              className={view === "iso" ? "board-pane" : "board-pane is-dormant"}
              aria-hidden={view !== "iso"}
            >
              <Chip3D
                devices={devices}
                selectedId={selectedId}
                widthNm={platform.width_nm}
                heightNm={platform.height_nm}
                nClad={platform.n_clad}
                active={view === "iso"}
                onSelect={setSelectedId}
                onPlaceSensor={placeSensor}
              />
            </div>
          ) : null}
        </main>

        <Bar
          side="right"
          title="Results"
          open={resultsOpen}
          onToggle={() => setResultsOpen((v) => !v)}
          width={resultsWidth}
          onResize={setResultsWidth}
        >
          {!circuit && solveStatus === "solving" ? (
            <p className="muted">Solving the circuit…</p>
          ) : null}
          {!circuit && solveStatus === "error" ? <p className="error">{error}</p> : null}
          {circuit && circuit.device_count === 0 ? (
            <p className="muted">Place a ring sensor to get S-parameters and T_drop.</p>
          ) : null}
          {circuit && circuit.device_count > 0 ? (
            <>
              <p className="bar-section">At laser λ</p>
              <div className="metrics">
                <Metric
                  label="λ0"
                  value={
                    circuit.resonance_nm != null ? `${fmt(circuit.resonance_nm, 4)} nm` : "—"
                  }
                />
                <Metric label="Q" value={circuit.q != null ? fmt(circuit.q, 0) : "—"} />
                <Metric label="T_through" value={fmt(circuit.t_through, 4)} />
                <Metric label="T_drop" value={fmt(circuit.t_drop, 4)} />
                <Metric
                  label="κ"
                  value={circuit.kappa != null ? fmt(circuit.kappa, 3) : "—"}
                />
              </div>
              {circuit.spectrum?.wavelength_nm?.length ? (
                <SpectrumPanel circuit={circuit} laserNm={platform.wavelength_nm} />
              ) : null}
              <ResultFold title="Design" defaultOpen>
                <div className="metrics">
                  <Metric label="Devices" value={circuit.device_count} />
                  <Metric label="WG loss" value={`${fmt(circuit.wg_loss_db, 3)} dB`} />
                  {circuit.critical ? (
                    <Metric label="κ_crit" value={fmt(circuit.critical.kappa, 4)} />
                  ) : null}
                  <Metric
                    label="Sensitivity"
                    value={
                      circuit.sensitivity_nm_per_riu != null
                        ? `${fmt(circuit.sensitivity_nm_per_riu, 1)} nm/RIU`
                        : "—"
                    }
                  />
                  {circuit.resonance_nm != null ? (
                    <Metric
                      label="λ0 − λ"
                      value={`${fmt(circuit.resonance_nm - platform.wavelength_nm, 4)} nm`}
                    />
                  ) : null}
                  {circuit.fsr_nm != null ? (
                    <Metric label="FSR" value={`${fmt(circuit.fsr_nm)} nm`} />
                  ) : null}
                  {circuit.coupling_regime ? (
                    <Metric label="Coupling" value={circuit.coupling_regime} />
                  ) : null}
                </div>
              </ResultFold>
              {circuit.theory?.checks?.length ? (
                <ResultFold title="Theory" defaultOpen>
                  <TheoryPanel report={circuit.theory} />
                </ResultFold>
              ) : null}
              <SParamTable s={circuit.s_parameters} />
              {circuit.extracted ? (
                <ResultFold title="Extracted parameters">
                  <div className="metrics">
                    <Metric
                      label="λ0"
                      value={`${fmt(circuit.extracted.resonance_nm, 4)} nm`}
                    />
                    <Metric
                      label="FWHM"
                      value={`${fmt(circuit.extracted.fwhm_nm, 4)} nm`}
                    />
                    <Metric label="Q_loaded" value={fmt(circuit.extracted.q_loaded, 0)} />
                    <Metric label="Q_i" value={fmt(circuit.extracted.q_intrinsic, 0)} />
                    <Metric label="Q_c" value={fmt(circuit.extracted.q_coupling, 0)} />
                    <Metric
                      label="ER"
                      value={`${fmt(circuit.extracted.extinction_db, 1)} dB`}
                    />
                  </div>
                </ResultFold>
              ) : null}
              {circuit.analyte_sweep?.n_clad?.length ? (
                <ResultFold title="Analyte sweep">
                  <div className="metrics">
                    <Metric
                      label="dλ/dn"
                      value={`${fmt(circuit.analyte_sweep.sensitivity_nm_per_riu, 1)} nm/RIU`}
                    />
                  </div>
                  <LinePlot
                    title="Resonance vs cladding"
                    xLabel="n_clad"
                    yLabel="Δλ (nm)"
                    x={circuit.analyte_sweep.n_clad}
                    series={[
                      {
                        name: "λ0 − λ0(design)",
                        y: circuit.analyte_sweep.shift_nm,
                        kind: "through",
                      },
                    ]}
                    markX={circuit.analyte_sweep.n_design}
                    xDigits={3}
                    yAuto
                  />
                  <LinePlot
                    title="T at laser λ"
                    xLabel="n_clad"
                    yLabel="T"
                    x={circuit.analyte_sweep.n_clad}
                    series={[
                      {
                        name: "T_through (λ)",
                        y: circuit.analyte_sweep.t_through,
                        kind: "through",
                      },
                      ...(circuit.analyte_sweep.t_drop
                        ? [
                            {
                              name: "T_drop (λ)",
                              y: circuit.analyte_sweep.t_drop,
                              kind: "drop" as const,
                            },
                          ]
                        : []),
                    ]}
                    markX={circuit.analyte_sweep.n_design}
                    xDigits={3}
                  />
                </ResultFold>
              ) : null}
              {circuit.thermal_corners?.points?.length || circuit.thermal_corners?.heater ? (
                <ResultFold title="Thermal corners" defaultOpen>
                  <div className="metrics">
                    <Metric
                      label="dn_eff/dT"
                      value={`${fmt(circuit.thermal_corners.dn_eff_dt * 1e4, 2)}×10⁻⁴ /K`}
                    />
                    <Metric
                      label="dλ/dT"
                      value={`${fmt(circuit.thermal_corners.dlambda_dt_nm_per_k, 3)} nm/K`}
                    />
                    {circuit.thermal_corners.worst_lambda ? (
                      <Metric
                        label="Worst |Δλ|"
                        value={`${fmt(circuit.thermal_corners.worst_lambda.abs_dlambda_nm, 3)} nm @ ${fmt(circuit.thermal_corners.worst_lambda.delta_t_k, 0)} K`}
                      />
                    ) : null}
                    {circuit.thermal_corners.worst_kappa ? (
                      <Metric
                        label="Worst |Δκ|"
                        value={`${fmt(circuit.thermal_corners.worst_kappa.abs_dkappa, 3)} @ ${fmt(circuit.thermal_corners.worst_kappa.delta_t_k, 0)} K`}
                      />
                    ) : null}
                  </div>
                  {circuit.thermal_corners.points.length ? (
                    <>
                      <LinePlot
                        title="Resonance vs ΔT"
                        xLabel="ΔT (K)"
                        yLabel="Δλ (nm)"
                        x={circuit.thermal_corners.points.map((p) => p.delta_t_k)}
                        series={[
                          {
                            name: "λ0 − λ0(20 °C)",
                            y: circuit.thermal_corners.points.map((p) => p.shift_nm),
                            kind: "through",
                          },
                        ]}
                        markX={0}
                        xDigits={0}
                        yAuto
                        note={circuit.thermal_corners.note}
                        noteLabel="Thermal"
                      />
                      <LinePlot
                        title="Coupler κ vs ΔT"
                        xLabel="ΔT (K)"
                        yLabel="κ"
                        x={circuit.thermal_corners.points.map((p) => p.delta_t_k)}
                        series={[
                          {
                            name: "κ(ΔT)",
                            y: circuit.thermal_corners.points.map((p) => p.kappa),
                            kind: "drop",
                          },
                        ]}
                        markX={0}
                        xDigits={0}
                        yAuto
                        note={
                          circuit.thermal_corners.worst_kappa
                            ? `Worst |Δκ| is ${fmt(circuit.thermal_corners.worst_kappa.abs_dkappa, 3)} at ΔT = ${fmt(circuit.thermal_corners.worst_kappa.delta_t_k, 0)} K (κ = ${fmt(circuit.thermal_corners.worst_kappa.kappa, 3)}). Same idea as dilated/eroded: score the worst corner, not only 20 °C.`
                            : circuit.thermal_corners.note
                        }
                        noteLabel="κ corners"
                      />
                    </>
                  ) : null}
                  {circuit.thermal_corners.heater ? (
                    <>
                      <div className="metrics">
                        <Metric
                          label="P_heater"
                          value={`${fmt(circuit.thermal_corners.heater.power_mw, 1)} mW`}
                        />
                        <Metric
                          label="ΔT max"
                          value={`${fmt(circuit.thermal_corners.heater.dt_max_k, 1)} K`}
                        />
                        <Metric
                          label="ΔT ring"
                          value={`${fmt(circuit.thermal_corners.heater.dt_ring_k, 1)} K`}
                        />
                        <Metric
                          label="ΔT coupler"
                          value={`${fmt(circuit.thermal_corners.heater.dt_coupler_k, 1)} K`}
                        />
                      </div>
                      {circuit.thermal_corners.heater.field ? (
                        <Heatmap
                          title="Heater ΔT"
                          xLabel="y (μm)"
                          yLabel="x (μm)"
                          field={circuit.thermal_corners.heater.field}
                          note={`${circuit.thermal_corners.heater.note} Color is ΔT / ${fmt(circuit.thermal_corners.heater.dt_max_k, 1)} K.`}
                          noteLabel="Heat"
                        />
                      ) : null}
                      <LinePlot
                        title="Resonance vs heater power"
                        xLabel="P (mW)"
                        yLabel="Δλ (nm)"
                        x={circuit.thermal_corners.heater.points.map((p) => p.power_mw)}
                        series={[
                          {
                            name: "λ0 − λ0(off)",
                            y: circuit.thermal_corners.heater.points.map((p) => p.shift_nm),
                            kind: "through",
                          },
                        ]}
                        xDigits={1}
                        yAuto
                        note={`At ${fmt(circuit.thermal_corners.heater.power_mw, 1)} mW the ring sees ${fmt(circuit.thermal_corners.heater.dt_ring_k, 1)} K and the coupler ${fmt(circuit.thermal_corners.heater.dt_coupler_k, 1)} K. Worst |Δλ| is ${fmt(circuit.thermal_corners.heater.worst_lambda.abs_dlambda_nm, 3)} nm.`}
                        noteLabel="Heater λ"
                      />
                      <LinePlot
                        title="Coupler κ vs heater power"
                        xLabel="P (mW)"
                        yLabel="κ"
                        x={circuit.thermal_corners.heater.points.map((p) => p.power_mw)}
                        series={[
                          {
                            name: "κ(P)",
                            y: circuit.thermal_corners.heater.points.map((p) => p.kappa),
                            kind: "drop",
                          },
                        ]}
                        xDigits={1}
                        yAuto
                        note={`Worst |Δκ| is ${fmt(circuit.thermal_corners.heater.worst_kappa.abs_dkappa, 3)} at ${fmt(circuit.thermal_corners.heater.worst_kappa.power_mw, 1)} mW.`}
                        noteLabel="Heater κ"
                      />
                    </>
                  ) : null}
                </ResultFold>
              ) : null}
              {circuit.detectors?.length ? (
                <ResultFold title="Detectors" defaultOpen>
                  {circuit.detectors.map((d, i) => (
                    <div className="metrics" key={`${d.port}-${i}`}>
                      <Metric label="Port" value={d.port} />
                      <Metric label="P_opt" value={`${fmt(d.optical_power_uw, 3)} μW`} />
                      <Metric label="Photocurrent" value={`${fmt(d.photocurrent_ua, 3)} μA`} />
                      <Metric label="Noise" value={`${fmt(d.noise_current_na, 3)} nA`} />
                      <Metric label="SNR" value={`${fmt(d.snr_db, 1)} dB`} />
                      <Metric
                        label="NEP"
                        value={
                          d.nep_pw_per_sqrt_hz == null
                            ? "—"
                            : `${fmt(d.nep_pw_per_sqrt_hz, 3)} pW/√Hz`
                        }
                      />
                    </div>
                  ))}
                </ResultFold>
              ) : null}
              {circuit.mode.field ? (
                <ResultFold title="Mode field">
                  <Heatmap
                    title="Mode field monitor  |E|²"
                    xLabel="x (nm)"
                    yLabel="y (nm)"
                    field={circuit.mode.field}
                  />
                </ResultFold>
              ) : null}
              {circuit.fdtd ? (
                <ResultFold title="FDTD">
                  <FdtdPanel
                    report={fdtdRun ?? circuit.fdtd}
                    compactNeff={circuit.mode.n_eff}
                    busy={fdtdBusy}
                    onRun={runFdtd}
                  />
                </ResultFold>
              ) : null}
              <ResultFold title="Inverse design" defaultOpen>
                <InversePanel
                  report={inverseRun}
                  busy={inverseBusy}
                  settings={inverseSettings}
                  onSettings={patchInverse}
                  onRun={runInverse}
                  onApply={applyInverseDesign}
                />
              </ResultFold>
              <ResultFold title="Topology">
                <TopologyPanel
                  report={topologyRun}
                  busy={topologyBusy}
                  onRun={runTopology}
                  onOpticalRun={() => runTopology(false)}
                  sweep={topologySweep}
                  sweepBusy={topologySweepBusy}
                  onSweep={runTopologySweep}
                />
              </ResultFold>
            </>
          ) : null}
        </Bar>
      </div>
    </div>
  );
}

function CircuitBoard({
  devices,
  selectedId,
  grid,
  onSelect,
  onPatch,
  onPlaceSensor,
}: {
  devices: PlacedDevice[];
  selectedId: string | null;
  grid: boolean;
  onSelect: (id: string | null) => void;
  onPatch: (id: string, patch: Partial<PlacedDevice>) => void;
  onPlaceSensor: () => void;
}) {
  const svgRef = useRef<SVGSVGElement>(null);
  const drag = useRef<{ id: string; type: DeviceType; dx: number; dy: number } | null>(null);
  const [dragging, setDragging] = useState(false);

  function localPoint(e: PointerEvent<SVGElement>) {
    if (!svgRef.current) return null;
    return toSvgPoint(e, svgRef.current);
  }

  function move(e: PointerEvent<SVGElement>) {
    if (!drag.current) return;
    const p = localPoint(e);
    if (!p) return;
    const rawX = Math.min(CHIP_W - 24, Math.max(24, p.x - drag.current.dx));
    const rawY = Math.min(CHIP_H - 24, Math.max(24, p.y - drag.current.dy));
    const others = devices.filter((d) => d.id !== drag.current!.id);
    const snapped = snapPos(rawX, rawY, drag.current.type, others, grid);
    onPatch(drag.current.id, snapped);
  }

  function endDrag() {
    drag.current = null;
    setDragging(false);
  }

  if (devices.length === 0) {
    return (
      <div className="empty-board">
        <div className="empty-mark">
          <svg viewBox="0 0 88 56" aria-hidden="true">
            <line x1="6" y1="40" x2="82" y2="40" />
            <circle cx="44" cy="24" r="14" />
          </svg>
        </div>
        <p>Empty chip</p>
        <p className="muted">Add a part and it will sit in a typical sensor layout.</p>
        <button type="button" className="primary" onClick={onPlaceSensor}>
          Place a ring sensor
        </button>
      </div>
    );
  }

  return (
    <div className="board-stage">
      <svg
        ref={svgRef}
        className={`circuit-svg ${dragging ? "dragging" : ""}`}
        viewBox={`0 0 ${CHIP_W} ${CHIP_H}`}
        preserveAspectRatio="xMidYMid meet"
        onPointerDown={() => onSelect(null)}
        onPointerMove={move}
        onPointerUp={endDrag}
        onPointerCancel={endDrag}
      >
        <rect className="chip" x={16} y={16} width={CHIP_W - 32} height={CHIP_H - 32} rx={10} />
        <text x={28} y={36}>
          chip
        </text>

        {devices.map((d) => {
          const selected = selectedId === d.id;
          const role = d.type === "waveguide" ? waveguideRole(d, devices) : null;
          const wgHalfLen = d.type === "waveguide" ? wgHalf(d.length_um) : 0;
          const cplHalf = d.type === "coupler" ? Math.max(28, Math.min(50, d.length_um * 3)) : 36;
          const cplGap = d.type === "coupler" ? Math.max(8, Math.min(16, d.gap_nm * 0.04)) : 12;
          const r = d.type === "ring" ? ringPx(d.radius_um) : 22;
          const ringNear = d.type === "coupler" ? nearestRing(d.x, d.y, devices) : null;
          const gapDir = ringNear && ringNear.y > d.y ? cplGap : -cplGap;

          return (
            <g
              key={d.id}
              className={`seg ${selected ? "selected" : ""}`}
              onPointerDown={(e) => {
                e.stopPropagation();
                onSelect(d.id);
                const p = localPoint(e);
                if (!p) return;
                drag.current = { id: d.id, type: d.type, dx: p.x - d.x, dy: p.y - d.y };
                setDragging(true);
                e.currentTarget.setPointerCapture(e.pointerId);
              }}
            >
              {d.type === "waveguide" ? (
                <>
                  {selected ? (
                    <rect
                      className="halo"
                      x={d.x - wgHalfLen - 8}
                      y={d.y - 14}
                      width={wgHalfLen * 2 + 16}
                      height={28}
                      rx={4}
                    />
                  ) : null}
                  <line className="hit" x1={d.x - wgHalfLen} y1={d.y} x2={d.x + wgHalfLen} y2={d.y} />
                  <line className="bus" x1={d.x - wgHalfLen} y1={d.y} x2={d.x + wgHalfLen} y2={d.y} />
                  <text className="io" x={d.x - wgHalfLen} y={d.y - 10} textAnchor="start">
                    {role?.left}
                  </text>
                  <text className="io" x={d.x + wgHalfLen} y={d.y - 10} textAnchor="end">
                    {role?.right}
                  </text>
                  <text className="caption" x={d.x} y={d.y + 20} textAnchor="middle">
                    {role?.caption}
                  </text>
                </>
              ) : null}

              {d.type === "coupler" ? (
                <>
                  {selected ? (
                    <rect
                      className="halo"
                      x={d.x - cplHalf - 8}
                      y={d.y + Math.min(0, gapDir) - 14}
                      width={cplHalf * 2 + 16}
                      height={Math.abs(gapDir) + 28}
                      rx={4}
                    />
                  ) : null}
                  <rect
                    className="hit-fill"
                    x={d.x - cplHalf - 6}
                    y={d.y + Math.min(0, gapDir) - 10}
                    width={cplHalf * 2 + 12}
                    height={Math.abs(gapDir) + 20}
                  />
                  <line
                    className="device-line"
                    x1={d.x - cplHalf}
                    y1={d.y}
                    x2={d.x + cplHalf}
                    y2={d.y}
                  />
                  <line
                    className="device-line"
                    x1={d.x - cplHalf}
                    y1={d.y + gapDir}
                    x2={d.x + cplHalf}
                    y2={d.y + gapDir}
                  />
                  <text className="caption" x={d.x} y={d.y + 20} textAnchor="middle">
                    coupler
                  </text>
                </>
              ) : null}

              {d.type === "ring" ? (
                <>
                  {selected ? <circle className="halo" cx={d.x} cy={d.y} r={r + 8} /> : null}
                  <circle className="hit-fill" cx={d.x} cy={d.y} r={r + 10} />
                  <circle className="device-line" cx={d.x} cy={d.y} r={r} />
                  <text className="caption" x={d.x} y={d.y + r + 16} textAnchor="middle">
                    ring
                  </text>
                </>
              ) : null}

              {d.type === "heater" ? (
                <>
                  {(() => {
                    const mark = heaterMark(d, devices);
                    return mark.kind === "arc" ? (
                      <>
                        {selected ? <path className="halo" d={mark.path} /> : null}
                        <path className="heater-hit" d={mark.path} />
                        <path className="heater" d={mark.path} />
                        <text className="caption" x={mark.labelX} y={mark.labelY} textAnchor="middle">
                          heater
                        </text>
                      </>
                    ) : (
                      <>
                        {selected ? (
                          <rect
                            className="halo"
                            x={mark.x - 6}
                            y={mark.y - 6}
                            width={mark.w + 12}
                            height={mark.h + 12}
                            rx={4}
                          />
                        ) : null}
                        <rect className="hit-fill" x={mark.x} y={mark.y} width={mark.w} height={mark.h} />
                        <rect className="heater" x={mark.x} y={mark.y} width={mark.w} height={mark.h} rx={2} />
                        <text className="caption" x={mark.labelX} y={mark.labelY} textAnchor="middle">
                          heater
                        </text>
                      </>
                    );
                  })()}
                </>
              ) : null}

              {d.type === "detector" ? (
                <>
                  {selected ? (
                    <rect className="halo" x={d.x - 18} y={d.y - 18} width={40} height={36} rx={4} />
                  ) : null}
                  <rect className="hit-fill" x={d.x - 16} y={d.y - 16} width={36} height={32} />
                  <polygon
                    className="detector"
                    points={`${d.x - 12},${d.y - 12} ${d.x + 14},${d.y} ${d.x - 12},${d.y + 12}`}
                  />
                  <line
                    className="device-line"
                    x1={d.x + 14}
                    y1={d.y - 10}
                    x2={d.x + 14}
                    y2={d.y + 10}
                  />
                  <text className="caption" x={d.x} y={d.y + 28} textAnchor="middle">
                    detector
                  </text>
                </>
              ) : null}
            </g>
          );
        })}
      </svg>
      <p className="board-hint">Parts sit in a typical layout. Drag only to tweak.</p>
    </div>
  );
}

function CrossSection({
  widthNm,
  heightNm,
  nClad,
  field,
  onWidthChange,
  onHeightChange,
}: {
  widthNm: number;
  heightNm: number;
  nClad: number;
  field?: FieldMap;
  onWidthChange: (widthNm: number) => void;
  onHeightChange: (heightNm: number) => void;
}) {
  const svgRef = useRef<SVGSVGElement>(null);
  const drag = useRef<"width" | "height" | null>(null);
  const w = Math.max(80, widthNm * 0.4);
  const h = Math.max(24, heightNm * 0.4);
  const clad = nClad === 1 ? "air" : nClad > 1.4 ? "oxide" : "water";

  function apply(e: PointerEvent<SVGElement>, mode: "width" | "height") {
    const svg = svgRef.current;
    if (!svg) return;
    const p = toSvgPoint(e, svg);
    if (!p) return;
    if (mode === "width") {
      onWidthChange(Math.min(800, Math.max(250, Math.round((Math.abs(p.x) * 2) / 0.4 / 10) * 10)));
    } else {
      onHeightChange(Math.min(340, Math.max(150, Math.round(Math.abs(p.y) / 0.4 / 10) * 10)));
    }
  }

  return (
    <svg
      ref={svgRef}
      className="schematic section"
      viewBox="-220 -160 440 280"
      aria-label="Waveguide cross-section"
    >
      <rect className="clad" x={-200} y={-150} width={400} height={150} />
      {field?.x_nm && field.y_nm ? (
        <image
          href={fieldToDataUrl(field)}
          x={field.x_nm[0] * 0.4}
          y={-(field.y_nm[field.y_nm.length - 1] ?? 0) * 0.4}
          width={(field.x_nm[field.x_nm.length - 1] - field.x_nm[0]) * 0.4}
          height={(field.y_nm[field.y_nm.length - 1] - field.y_nm[0]) * 0.4}
          preserveAspectRatio="none"
          opacity={0.95}
          pointerEvents="none"
        />
      ) : null}
      <rect className={`core ${field ? "field-on" : ""}`} x={-w / 2} y={-h} width={w} height={h} />
      <rect className="box" x={-200} y={0} width={400} height={36} />
      <text x={0} y={-h - 16} textAnchor="middle">
        {clad} n = {nClad}
      </text>
      <text x={0} y={h / -2 + 4} textAnchor="middle">
        Si {widthNm} × {heightNm} nm
      </text>
      <text x={0} y={24} textAnchor="middle">
        BOX
      </text>
      <rect
        className="handle-box"
        x={w / 2 - 6}
        y={-h / 2 - 6}
        width={12}
        height={12}
        onPointerDown={(e) => {
          drag.current = "width";
          e.currentTarget.setPointerCapture(e.pointerId);
          apply(e, "width");
        }}
        onPointerMove={(e) => {
          if (drag.current !== "width" || !e.currentTarget.hasPointerCapture(e.pointerId)) return;
          apply(e, "width");
        }}
        onPointerUp={() => {
          drag.current = null;
        }}
      />
      <rect
        className="handle-box"
        x={-6}
        y={-h - 6}
        width={12}
        height={12}
        onPointerDown={(e) => {
          drag.current = "height";
          e.currentTarget.setPointerCapture(e.pointerId);
          apply(e, "height");
        }}
        onPointerMove={(e) => {
          if (drag.current !== "height" || !e.currentTarget.hasPointerCapture(e.pointerId)) return;
          apply(e, "height");
        }}
        onPointerUp={() => {
          drag.current = null;
        }}
      />
    </svg>
  );
}

function Bar({
  side,
  title,
  open,
  onToggle,
  children,
  stacked = false,
  grow = false,
  width,
  onResize,
}: {
  side: "left" | "right";
  title: string;
  open: boolean;
  onToggle: () => void;
  children: ReactNode;
  stacked?: boolean;
  grow?: boolean;
  width?: number;
  onResize?: (width: number) => void;
}) {
  const drag = useRef<{ x: number; width: number } | null>(null);
  const resizable = side === "right" && onResize != null && width != null;

  function clampWidth(next: number) {
    const max = Math.max(400, Math.round(window.innerWidth * 0.72));
    return Math.min(max, Math.max(320, Math.round(next)));
  }

  function onResizeDown(e: PointerEvent<HTMLDivElement>) {
    if (!resizable || width == null) return;
    drag.current = { x: e.clientX, width };
    e.currentTarget.setPointerCapture(e.pointerId);
    document.body.classList.add("resizing-pane");
  }

  function onResizeMove(e: PointerEvent<HTMLDivElement>) {
    if (!drag.current || !onResize) return;
    onResize(clampWidth(drag.current.width - (e.clientX - drag.current.x)));
  }

  function onResizeEnd() {
    drag.current = null;
    document.body.classList.remove("resizing-pane");
  }

  function onResizeDoubleClick() {
    if (!onResize || width == null) return;
    const wide = clampWidth(Math.round(window.innerWidth * 0.55));
    onResize(width > 480 ? 400 : wide);
  }

  return (
    <aside
      className={`bar ${side} ${open ? "open" : "closed"} ${stacked ? "stacked" : ""} ${grow ? "grow" : ""}`}
      style={resizable && open ? { width, flex: `0 0 ${width}px` } : undefined}
    >
      {resizable && open ? (
        <div
          className="bar-resize"
          role="separator"
          aria-orientation="vertical"
          aria-label="Resize results"
          title="Drag to resize. Double-click to extend."
          onPointerDown={onResizeDown}
          onPointerMove={onResizeMove}
          onPointerUp={onResizeEnd}
          onPointerCancel={onResizeEnd}
          onDoubleClick={onResizeDoubleClick}
        />
      ) : null}
      <button type="button" className="bar-toggle" onClick={onToggle} aria-expanded={open}>
        <span>{title}</span>
        <span className={`bar-chevron ${open ? "open" : ""}`} aria-hidden="true">
          <svg viewBox="0 0 16 16" width="16" height="16">
            <path
              d="M6 3.5 11 8 6 12.5"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.6"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          </svg>
        </span>
      </button>
      {open ? <div className="bar-body">{children}</div> : null}
    </aside>
  );
}

function SpectrumPanel({ circuit, laserNm }: { circuit: CircuitResult; laserNm: number }) {
  const [unit, setUnit] = useState<"db" | "lin">("db");
  const spec = circuit.spectrum;
  if (!spec?.wavelength_nm?.length || !spec.through?.length) return null;
  const extracted = circuit.extracted;
  const lam0 = extracted?.resonance_nm ?? circuit.resonance_nm;
  const fwhm = extracted?.fwhm_nm ?? circuit.fwhm_nm;
  const er = extracted?.extinction_db ?? circuit.extinction_db;
  const fsr = extracted?.fsr_nm ?? circuit.fsr_nm;
  const drop = spec.t_drop ?? spec.drop;
  const throughLin = spec.t_through ?? spec.through;
  const useDb = unit === "db";
  const throughY =
    useDb && spec.s21_db?.length === spec.wavelength_nm.length ? spec.s21_db : throughLin;
  const dropY =
    drop && useDb && spec.s31_db?.length === spec.wavelength_nm.length ? spec.s31_db : drop;
  const marks: PlotMark[] = [{ x: laserNm, label: "λ", kind: "laser" }];
  if (lam0 != null) marks.push({ x: lam0, label: "λ0", kind: "res" });
  if (lam0 != null && fwhm != null && fwhm > 0) {
    marks.push({ x: lam0 - fwhm / 2, label: "−½", kind: "fwhm" });
    marks.push({ x: lam0 + fwhm / 2, label: "+½", kind: "fwhm" });
  }
  const detune =
    lam0 != null ? ` Laser is ${fmt(laserNm - lam0, 3)} nm from λ₀.` : "";
  const note = `Through and drop are optical power vs wavelength from the compact-model ring (or coupler) sweep.${
    fsr != null ? ` FSR is ${fmt(fsr, 3)} nm.` : ""
  }${fwhm != null ? ` FWHM is ${fmt(fwhm, 4)} nm.` : ""}${
    er != null ? ` Extinction is ${fmt(er, 1)} dB.` : ""
  }${detune} Dashed guides mark the laser, resonance, and half-maximum points used for Q_loaded.`;

  return (
    <ResultFold title="Spectrum" defaultOpen>
      <div className="spectrum-toolbar">
        <div className="view-toggle" role="group" aria-label="Spectrum units">
          <button
            type="button"
            className={useDb ? "active" : ""}
            onClick={() => setUnit("db")}
          >
            dB
          </button>
          <button
            type="button"
            className={!useDb ? "active" : ""}
            onClick={() => setUnit("lin")}
          >
            Linear
          </button>
        </div>
      </div>
      <div className="metrics">
        <Metric label="λ0" value={lam0 != null ? `${fmt(lam0, 4)} nm` : "—"} />
        <Metric label="FWHM" value={fwhm != null ? `${fmt(fwhm, 4)} nm` : "—"} />
        <Metric label="ER" value={er != null ? `${fmt(er, 1)} dB` : "—"} />
        <Metric label="FSR" value={fsr != null ? `${fmt(fsr, 3)} nm` : "—"} />
      </div>
      <LinePlot
        title={useDb ? "Transmission" : "Transmission (linear)"}
        xLabel="Wavelength (nm)"
        yLabel={useDb ? "T (dB)" : "T"}
        x={spec.wavelength_nm}
        series={[
          {
            name: useDb ? "T_through (dB)" : "T_through",
            y: throughY,
            kind: "through",
          },
          ...(dropY
            ? [
                {
                  name: useDb ? "T_drop (dB)" : "T_drop",
                  y: dropY,
                  kind: "drop" as const,
                },
              ]
            : []),
        ]}
        db={useDb && throughY === throughLin}
        yAuto={useDb && throughY !== throughLin}
        marks={marks}
        note={note}
        noteLabel="Spectrum"
      />
    </ResultFold>
  );
}

function ResultFold({
  title,
  defaultOpen = false,
  children,
}: {
  title: string;
  defaultOpen?: boolean;
  children: ReactNode;
}) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <div className="result-fold">
      <button
        type="button"
        className="result-fold-toggle"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
      >
        <span>{title}</span>
        <span className={`bar-chevron ${open ? "open" : ""}`} aria-hidden="true">
          <svg viewBox="0 0 16 16" width="16" height="16">
            <path
              d="M6 3.5 11 8 6 12.5"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.6"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          </svg>
        </span>
      </button>
      {open ? <div className="result-fold-body">{children}</div> : null}
    </div>
  );
}

function Field({
  label,
  value,
  onChange,
  step = "any",
  min,
  max,
}: {
  label: string;
  value: number;
  onChange: (value: number) => void;
  step?: string;
  min?: number;
  max?: number;
}) {
  return (
    <label>
      {label}
      <input
        type="number"
        value={value}
        step={step}
        min={min}
        max={max}
        onChange={(e) => onChange(Number(e.target.value))}
      />
    </label>
  );
}

const INVERSE_CORNERS: InverseCornerName[] = ["eroded", "nominal", "dilated"];

function inverseHistory(report: InverseResult): number[] {
  if (report.history?.length) return report.history;
  const selected = report.candidates?.find((candidate) => candidate.selected);
  return selected?.history ?? [];
}

function InverseCornerLayout({
  name,
  corner,
}: {
  name: InverseCornerName;
  corner: InverseLayoutCorner;
}) {
  const widthUm = Math.max(corner.width_nm, 1) * 1e-3;
  const radius = Math.max(corner.radius_um ?? 10, 0.2);
  const innerUm = Math.max(0.04, corner.inner_radius_um ?? radius - 0.5 * widthUm);
  const outerUm = innerUm + widthUm;
  const gapUm = Math.max(corner.gap_nm ?? 0, 0) * 1e-3;
  const vbW = 220;
  const vbH = 148;
  const pad = 14;
  const outerPx = 46;
  const widthPx = Math.max(6, (widthUm / outerUm) * outerPx * 2.4);
  const innerPx = Math.max(8, outerPx - widthPx);
  const gapPx = Math.max(5, (gapUm / outerUm) * outerPx * 3.2);
  const cx = vbW / 2;
  const cy = pad + outerPx;
  const busY = cy + outerPx + gapPx;
  const busW = vbW - 2 * pad;
  const interact = Math.min(outerPx * 1.4, busW * 0.55);
  return (
    <figure className={`inverse-corner ${corner.invalid ? "fail" : ""}`}>
      <svg viewBox={`0 0 ${vbW} ${vbH}`} aria-label={`${name} sensor layout`}>
        <rect className="inverse-clad" x={0} y={0} width={vbW} height={vbH} rx={8} />
        <circle className="inverse-si" cx={cx} cy={cy} r={outerPx} />
        <circle className="inverse-hole" cx={cx} cy={cy} r={innerPx} />
        <rect
          className="inverse-couple"
          x={cx - interact / 2}
          y={cy + outerPx}
          width={interact}
          height={gapPx}
        />
        <rect className="inverse-si" x={cx - busW / 2} y={busY} width={busW} height={widthPx} rx={1} />
        <text x={10} y={vbH - 10}>
          {name}
        </text>
      </svg>
      <figcaption>
        w {fmt(corner.width_nm, 0)} nm · gap {fmt(corner.gap_nm, 0)} nm
        {corner.invalid ? " · invalid" : ""}
      </figcaption>
    </figure>
  );
}

function InversePanel({
  report,
  busy,
  settings,
  onSettings,
  onRun,
  onApply,
}: {
  report: InverseResult | null;
  busy: boolean;
  settings: InverseSettings;
  onSettings: <K extends keyof InverseSettings>(name: K, value: InverseSettings[K]) => void;
  onRun: () => void;
  onApply: () => void;
}) {
  const history = report ? inverseHistory(report) : [];
  const yieldReport = report?.yield ?? null;
  const yieldPct = yieldReport ? 100 * yieldReport.yield_fraction : null;
  return (
    <>
      <p className="muted">
        Dual-level tuner on POST /api/inverse. Fabrication-aware runs score eroded,
        nominal, and dilated copies, then add the foundry MFS penalty. Yield is the
        fraction of sidewall-offset samples that stay valid and legal.
      </p>
      <div className="inverse-controls">
        <label>
          Loop
          <select
            value={settings.loop}
            onChange={(e) => onSettings("loop", e.target.value as InverseLoop)}
          >
            <option value="ring">Ring radius + couplers</option>
            <option value="coupler">Coupler gap + length</option>
          </select>
        </label>
        <label>
          Architecture
          <select
            value={settings.config}
            onChange={(e) => onSettings("config", e.target.value as InverseConfig)}
          >
            <option value="all-pass">All-pass</option>
            <option value="add-drop">Add-drop</option>
            <option value="both">Both, keep the lower loss</option>
          </select>
        </label>
        <Field
          label="Steps"
          value={settings.steps}
          onChange={(v) => onSettings("steps", Math.max(1, Math.min(30, Math.round(v))))}
          step="1"
          min={1}
          max={30}
        />
        <label className="switch">
          <input
            type="checkbox"
            checked={settings.fabricationAware}
            onChange={(e) => onSettings("fabricationAware", e.target.checked)}
          />
          <span className="switch-ui" />
          Fabrication-aware
        </label>
        <Field
          label="Dilation (μm)"
          value={settings.dilationUm}
          onChange={(v) => onSettings("dilationUm", Math.max(0, v))}
          step="0.005"
          min={0}
        />
        <Field
          label="Erosion (μm)"
          value={settings.erosionUm}
          onChange={(v) => onSettings("erosionUm", Math.max(0, v))}
          step="0.005"
          min={0}
        />
        <Field
          label="Fabrication weight"
          value={settings.fabricationWeight}
          onChange={(v) => onSettings("fabricationWeight", Math.max(0, v))}
          step="0.05"
          min={0}
        />
      </div>
      <div className="spectrum-toolbar" style={{ justifyContent: "flex-start", gap: 8 }}>
        <button type="button" onClick={onRun} disabled={busy}>
          {busy ? "Running inverse…" : "Run inverse design"}
        </button>
        {report ? (
          <button type="button" onClick={onApply} disabled={busy}>
            Apply to chip
          </button>
        ) : null}
      </div>
      {report ? (
        <>
          <div className="metrics">
            <Metric label="Selected" value={report.selected} />
            <Metric
              label="Loss"
              value={`${fmt(report.initial_loss, 3)} → ${fmt(report.loss, 3)}`}
            />
            <Metric
              label="Worst optical"
              value={report.worst_case != null ? fmt(report.worst_case, 3) : "—"}
            />
            <Metric
              label="MFS penalty"
              value={report.fabrication != null ? fmt(report.fabrication, 3) : "—"}
            />
            <Metric
              label="κ"
              value={report.metrics.kappa != null ? fmt(report.metrics.kappa, 3) : "—"}
            />
            <Metric
              label="Q"
              value={report.metrics.q != null ? fmt(report.metrics.q, 0) : "—"}
            />
            <Metric
              label="FOM"
              value={report.metrics.fom != null ? fmt(report.metrics.fom, 1) : "—"}
            />
            <Metric
              label="Yield"
              value={yieldPct != null ? `${fmt(yieldPct, 0)}%` : "—"}
            />
          </div>
          {report.layout ? (
            <div className="plot-block">
              <p className="bar-section">Fabricated layouts</p>
              <div className="inverse-layouts">
                {INVERSE_CORNERS.map((name) => {
                  const corner = report.layout?.corners[name];
                  return corner ? (
                    <InverseCornerLayout key={name} name={name} corner={corner} />
                  ) : null;
                })}
              </div>
              <p className="muted">
                Positive bias grows silicon: guides widen and the coupler gap closes.
                The ring hole shrinks on the dilated copy and opens on the eroded copy.
              </p>
            </div>
          ) : null}
          {yieldReport ? (
            <div className="plot-block">
              <p className="bar-section">Design-rule yield</p>
              <div className="yield-meter" aria-label="Estimated yield">
                <div
                  className={`yield-fill ${yieldReport.yield_fraction < 0.9 ? "low" : ""}`}
                  style={{ width: `${Math.max(0, Math.min(100, 100 * yieldReport.yield_fraction))}%` }}
                />
              </div>
              <div className="metrics">
                <Metric
                  label="Monte Carlo"
                  value={`${yieldReport.n_pass} / ${yieldReport.n}`}
                />
                <Metric
                  label="Corners"
                  value={`${yieldReport.corner_pass} / ${yieldReport.corner_n}`}
                />
                <Metric label="Invalid samples" value={yieldReport.n_invalid} />
                <Metric
                  label="Offset σ"
                  value={`${fmt(yieldReport.offset_scale_um * 1e3, 0)} nm`}
                />
              </div>
              <ul className="yield-corners">
                {yieldReport.corners.map((corner) => (
                  <li key={corner.name} className={corner.passed ? "ok" : "fail"}>
                    <strong>{corner.name}</strong>
                    <span>
                      {corner.passed ? "pass" : corner.invalid ? "invalid" : "fail"}
                      {" · "}
                      MFS {fmt(corner.fabrication, 3)}
                      {" · "}
                      gap {fmt(corner.gap_nm, 0)} nm
                    </span>
                  </li>
                ))}
              </ul>
              <p className="muted">
                A sample passes when the biased copy is valid, guided, and the foundry
                linewidth, spacing, enclosed-area, and curvature penalties are zero.
                Offsets are normal with σ equal to the larger of the dilation and
                erosion radii ({fmt(yieldReport.dilation_radius_um * 1e3, 0)} /{" "}
                {fmt(yieldReport.erosion_radius_um * 1e3, 0)} nm).
              </p>
            </div>
          ) : null}
          {report.realizations ? (
            <div className="metrics">
              {INVERSE_CORNERS.map((name) => {
                const row = report.realizations?.[name];
                if (!row) return null;
                return (
                  <Metric
                    key={name}
                    label={`${name} FOM`}
                    value={row.fom != null ? fmt(row.fom, 1) : row.invalid ? "invalid" : "—"}
                  />
                );
              })}
            </div>
          ) : null}
          {history.length > 1 ? (
            <LinePlot
              title="Inverse loss"
              xLabel="Step"
              yLabel="Loss"
              x={history.map((_, i) => i)}
              series={[{ name: "loss", y: history, kind: "through" }]}
              yAuto
              xDigits={0}
              note={`Loss moved from ${fmt(report.initial_loss, 3)} to ${fmt(report.loss, 3)}. ${
                report.fabrication_aware
                  ? "Each step scores the worst optical corner plus the fabrication weight times the worst MFS penalty."
                  : "This run scored the nominal sensor only."
              }`}
              noteLabel="Inverse"
            />
          ) : null}
          {report.parameters.device.some((row) => !row.frozen) ? (
            <div className="metrics">
              {report.parameters.device
                .filter((row) => !row.frozen)
                .map((row) => (
                  <Metric
                    key={`${row.node_id}.${row.key}`}
                    label={`${row.node_id} ${row.key}`}
                    value={`${fmt(row.initial, 2)} → ${fmt(row.value, 2)}`}
                  />
                ))}
            </div>
          ) : null}
        </>
      ) : null}
    </>
  );
}

function topologyObjectiveNote(report: TopologyResult): string {
  const h = report.history;
  const first = h[0];
  const last = h[h.length - 1];
  const target = report.kappa_target;
  const start = first.objective;
  const end = last.objective;
  const ratio = end / (Math.abs(start) > 1e-12 ? start : 1e-12);
  let trend: string;
  if (end < 1e-4) {
    trend = `ended near zero (${fmt(end, 4)}), so the scored blueprints are on the κ target`;
  } else if (ratio < 0.7) {
    trend = `fell from ${fmt(start, 3)} to ${fmt(end, 3)}, so the scored blueprints moved closer to the target`;
  } else if (ratio > 1.2) {
    trend = `rose from ${fmt(start, 3)} to ${fmt(end, 3)}; the scored splits did not improve`;
  } else {
    trend = `stayed near ${fmt(end, 3)}; the scored error barely moved`;
  }
  const tgt = target != null ? ` Target κ is ${fmt(target, 2)}.` : "";
  const lastWorst = last.worst ? ` The farthest blueprint on the last step was the ${last.worst} geometry.` : "";
  const hot =
    last.t_drop_off != null && last.t_drop_hot != null
      ? ` Last intermediate κ is ${fmt(last.t_drop_off, 3)} off and ${fmt(last.t_drop_hot, 3)} hot.`
      : "";
  const shift =
    last.shift_nm != null ? ` Last ring shift is ${fmt(last.shift_nm, 3)} nm.` : "";
  const scored = report.fabrication_aware
    ? "the worst optical process corner plus the foundry MFS penalty of the eroded, nominal, and dilated copies"
    : report.thermo_optic
      ? "the sum of (T_drop − κ)² over dilated, intermediate, and eroded, each at heater off and on, plus (κ_hot − κ_off)² and the ring (Δλ)² on every blueprint"
      : "the sum of (T_drop − κ)² over dilated, intermediate, and eroded";
  const both = report.thermo_optic
    ? " Heat is the chip-scale solve, sampled onto the coupler. The ring shift uses that same temperature, and both enter the heat adjoint."
    : " Every step differentiates dilated, intermediate, and eroded.";
  const brush = report.brushes
    ? " A second step follows the circular and notched-square brush gradients, so linewidth, gap, and sidewall jogs move even when the optical gradient is larger. That weight ramps up during the run."
    : "";
  return `Each point is ${scored}, plus a small grayscale penalty on the intended layout and the brush penalty on each blueprint.${tgt} The curve ${trend}.${both}${brush}${lastWorst}${hot}${shift}`;
}

function topologyBrushNote(report: TopologyResult): string {
  const brushes = report.brushes;
  if (!brushes) return "";
  return `Circular brush radius ${fmt(brushes.circular_radius_nm, 0)} nm (about ${fmt(brushes.enforced_feature_nm, 0)} nm across on this grid) penalizes silicon thinner than the brush and gaps the brush cannot enter. The notched square is ${fmt(brushes.notched_side_nm, 0)} nm on a side with ${fmt(brushes.notch_nm, 0)} nm corners removed, so a jog or notch in the sidewall is penalized too. Lower is closer to a legal transition.`;
}

function topologyTDropNote(
  report: TopologyResult,
  etas: { dilated: number; intermediate: number; eroded: number }
): string {
  const last = report.history[report.history.length - 1];
  const d = last.t_drop_dilated;
  const m = last.t_drop_intermediate;
  const e = last.t_drop_eroded;
  if (d == null || m == null || e == null) return "";
  const target = report.kappa_target ?? 0.5;
  const rows: [string, number][] = [
    ["dilated", d],
    ["intermediate", m],
    ["eroded", e],
  ];
  const farthest = rows.reduce((a, b) =>
    Math.abs(b[1] - target) > Math.abs(a[1] - target) ? b : a
  );
  const spread = Math.abs(d - e);
  const final = report.robust;
  const finalBit =
    final?.dilated && final?.eroded
      ? ` On the finished layout, T_drop is ${fmt(final.dilated.t_drop, 3)} dilated and ${fmt(final.eroded.t_drop, 3)} eroded${final.worst ? ` (${final.worst} is worst)` : ""}.`
      : "";
  const spreadBit =
    spread < 0.05
      ? ` Dilated and eroded stay within ${fmt(spread, 3)}, so the split is fairly stable to over/under-etch.`
      : ` Dilated and eroded differ by ${fmt(spread, 3)}; bias still moves the split.`;
  return `The three traces are the same filtered density with η = ${fmt(etas.dilated, 2)} (features grow), ${fmt(etas.intermediate, 2)} (intended chip), and ${fmt(etas.eroded, 2)} (features shrink). Target κ is ${fmt(target, 2)}. Last step: dilated ${fmt(d, 3)}, intermediate ${fmt(m, 3)}, eroded ${fmt(e, 3)}. ${farthest[0]} is farthest from the target (|Δκ| = ${fmt(Math.abs(farthest[1] - target), 3)}).${spreadBit}${finalBit}`;
}

function topologyDensityNote(
  report: TopologyResult,
  etas: { dilated: number; intermediate: number; eroded: number }
): string {
  const gray = report.grayscale;
  const fillPct = report.drc.fill * 100;
  const grayBit =
    gray < 0.08
      ? `Little leftover gray (${fmt(gray, 3)}), so most pixels are binary Si or clad.`
      : `Grayscale is still ${fmt(gray, 3)}; some pixels are neither fully Si nor clad.`;
  const mfs = report.drc.mfs_ok
    ? `min feature ${fmt(report.drc.min_feature_nm, 0)} nm meets the ${fmt(report.drc.mfs_nm, 0)} nm DUV rule`
    : `min feature ${fmt(report.drc.min_feature_nm, 0)} nm is below the ${fmt(report.drc.mfs_nm, 0)} nm DUV MFS`;
  const gap = report.drc.gap_ok
    ? `min gap ${fmt(report.drc.min_gap_meas_nm, 0)} nm is OK`
    : `min gap ${fmt(report.drc.min_gap_meas_nm, 0)} nm is below the ${fmt(report.drc.min_gap_nm, 0)} nm rule`;
  const t =
    report.t_drop != null
      ? ` Intermediate T_drop is ${fmt(report.t_drop, 3)}.`
      : "";
  const brushes = report.brushes;
  const brushBit = brushes
    ? ` Brush penalties on this density: linewidth ${fmt(brushes.width, 3)}, gap ${fmt(brushes.gap, 3)}, notch ${fmt(brushes.notch, 3)}.`
    : "";
  return `Dark is silicon after Helmholtz filtering, tanh projection at η = ${fmt(etas.intermediate, 2)} (the layout you would write), and litho/etch bias. Fill is ${fmt(fillPct, 0)}%. ${grayBit} ${mfs}; ${gap}.${brushBit}${t} ${report.polygon_count} polygon${report.polygon_count === 1 ? "" : "s"} in the GDS.`;
}

function topologyBiasNote(
  kind: "dilated" | "eroded",
  report: TopologyResult,
  etas: { dilated: number; intermediate: number; eroded: number }
): string {
  const eta = etas[kind];
  const t = report.robust?.[kind]?.t_drop;
  const tBit = t != null ? ` T_drop is ${fmt(t, 3)}.` : "";
  if (kind === "dilated") {
    return `η = ${fmt(eta, 2)} grows silicon (over-dose / under-etch). Same filtered density as the intended layout; only the threshold changes. This is one of the three blueprints differentiated in the loop, not a SEM litho model.${tBit}`;
  }
  return `η = ${fmt(eta, 2)} shrinks silicon (under-dose / over-etch). Same filtered density, higher threshold. The optimizer scores this split every step with the other two.${tBit}`;
}

function TopologyPanel({
  report,
  busy,
  onRun,
  onOpticalRun,
  sweep,
  sweepBusy,
  onSweep,
}: {
  report: TopologyResult | null;
  busy: boolean;
  onRun: () => void;
  onOpticalRun: () => void;
  sweep: TopologySweep | null;
  sweepBusy: boolean;
  onSweep: () => void;
}) {
  const etas = report?.etas ?? { dilated: 0.3, intermediate: 0.5, eroded: 0.7 };
  return (
    <>
      <p className="muted">
        Density TO of the coupler: Helmholtz filter and tanh projection for DUV min
        feature size. Each step sums the κ error of dilated / intermediate / eroded
        (η = {fmt(etas.dilated, 2)} / {fmt(etas.intermediate, 2)} / {fmt(etas.eroded, 2)};
        Piggott / Wang), including litho/etch bias, then adds circular and notched-square
        brush penalties so a sidewall transition cannot keep a sub-resolution notch.
        Each default step also scores heater-off and heater-on, the hot-to-cold κ
        drift, and the ring resonance shift, with the optical and heat adjoints in
        that same update. Writes GDS. Same 2.5D strip as FDTD — not a 3D ring solve.
      </p>
      <div className="spectrum-toolbar" style={{ justifyContent: "flex-start", gap: 8 }}>
        <button type="button" onClick={() => onRun()} disabled={busy || sweepBusy}>
          {busy ? "Running topology…" : "Run topology"}
        </button>
        <button type="button" onClick={() => onOpticalRun()} disabled={busy || sweepBusy}>
          {busy ? "Running topology…" : "Run optical TO"}
        </button>
        <button type="button" onClick={onSweep} disabled={busy || sweepBusy}>
          {sweepBusy ? "Sweeping robustness…" : "Sweep dilated / eroded"}
        </button>
      </div>
      {report ? (
        <>
          <div className="metrics">
            <Metric label="Δx" value={`${fmt(report.dx_nm, 0)} nm`} />
            <Metric label="β" value={fmt(report.beta, 1)} />
            <Metric
              label="η dilated / mid / eroded"
              value={`${fmt(etas.dilated, 2)} / ${fmt(etas.intermediate, 2)} / ${fmt(etas.eroded, 2)}`}
            />
            <Metric
              label="κ target"
              value={report.kappa_target != null ? fmt(report.kappa_target, 3) : "—"}
            />
            <Metric label={`T_drop (η=${fmt(etas.intermediate, 2)})`} value={fmt(report.t_drop, 3)} />
            <Metric label="Gray" value={fmt(report.grayscale, 3)} />
            <Metric
              label="MFS"
              value={report.drc.mfs_ok ? `${fmt(report.drc.min_feature_nm, 0)} nm` : "fail"}
            />
            <Metric
              label="Gap"
              value={report.drc.gap_ok ? `${fmt(report.drc.min_gap_meas_nm, 0)} nm` : "fail"}
            />
            {report.brushes ? (
              <Metric
                label="Brush linewidth"
                value={fmt(report.brushes.width, 3)}
              />
            ) : null}
            {report.brushes ? <Metric label="Brush gap" value={fmt(report.brushes.gap, 3)} /> : null}
            {report.brushes ? (
              <Metric label="Notched square" value={fmt(report.brushes.notch, 3)} />
            ) : null}
            <Metric label="Polygons" value={report.polygon_count} />
            {report.worst_case != null ? (
              <Metric label="Worst optical" value={fmt(report.worst_case, 3)} />
            ) : null}
            {report.mfs_penalty != null ? (
              <Metric label="MFS penalty" value={fmt(report.mfs_penalty, 3)} />
            ) : null}
          </div>
          <p className="muted">
            {report.filter}. {report.projection}. {report.vectorizer}.{" "}
            {report.fabrication}.
          </p>
          {report.process_corners && report.process_corners.length > 0 ? (
            <div className="metrics">
              {report.process_corners.map((corner) => (
                <Metric
                  key={corner.name}
                  label={`${corner.name} corner`}
                  value={
                    corner.invalid
                      ? "invalid"
                      : `opt ${fmt(corner.optical, 3)} · MFS ${fmt(corner.fabrication, 3)}`
                  }
                />
              ))}
            </div>
          ) : null}
          {report.thermo_optic && report.thermal ? (
            <>
              <div className="metrics">
                <Metric label="P_heater" value={`${fmt(report.thermal.power_mw, 1)} mW`} />
                <Metric label="ΔT max" value={`${fmt(report.thermal.dt_max_k, 1)} K`} />
                {report.thermal.dt_ring_k != null ? (
                  <Metric label="ΔT ring" value={`${fmt(report.thermal.dt_ring_k, 1)} K`} />
                ) : null}
                {report.thermal.shift_nm != null ? (
                  <Metric label="Δλ ring" value={`${fmt(report.thermal.shift_nm, 3)} nm`} />
                ) : null}
                <Metric label="κ off" value={fmt(report.thermal.t_drop_off, 3)} />
                <Metric label="κ hot" value={fmt(report.thermal.t_drop_hot, 3)} />
                <Metric label="|Δκ|" value={fmt(report.thermal.abs_dkappa, 3)} />
              </div>
              {report.field_t ? (
                <Heatmap
                  title="Heater ΔT on the chip"
                  xLabel="y (μm)"
                  yLabel="x (μm)"
                  field={report.field_t}
                  note={report.thermal.note}
                  noteLabel="Thermo-optic"
                />
              ) : null}
            </>
          ) : null}
          {report.robust?.dilated || report.robust?.eroded || report.robust?.intermediate ? (
            <div className="metrics">
              {report.robust?.dilated ? (
                <Metric
                  label={`Dilated T_drop (η=${fmt(etas.dilated, 2)})`}
                  value={fmt(report.robust.dilated.t_drop, 3)}
                />
              ) : null}
              {report.robust?.eroded ? (
                <Metric
                  label={`Eroded T_drop (η=${fmt(etas.eroded, 2)})`}
                  value={fmt(report.robust.eroded.t_drop, 3)}
                />
              ) : null}
              {report.robust?.t_drop_worst != null ? (
                <Metric
                  label={`Worst T_drop (${report.robust.worst ?? "—"})`}
                  value={fmt(report.robust.t_drop_worst, 3)}
                />
              ) : null}
            </div>
          ) : null}
          {report.gds_b64 ? (
            <button type="button" onClick={() => downloadGds(report.gds_b64)}>
              Download GDS ({report.gds_bytes} B)
            </button>
          ) : null}
          {report.history.length > 1 ? (
            <>
              <LinePlot
                title="TO objective"
                xLabel="Step"
                yLabel={
                  report.fabrication_aware
                    ? "worst optical + MFS penalty"
                    : report.thermo_optic
                      ? "Σ (T−κ)² + drift + (Δλ)² + brush"
                      : "Σ (T_drop − target)² + brush"
                }
                x={report.history.map((h) => h.step)}
                series={[
                  {
                    name: "objective",
                    y: report.history.map((h) => h.objective),
                    kind: "through",
                  },
                ]}
                yAuto
                xDigits={0}
                note={topologyObjectiveNote(report)}
                noteLabel="Objective"
              />
              {report.history.every(
                (h) => h.brush_width != null && h.brush_gap != null && h.brush_notch != null
              ) ? (
                <LinePlot
                  title="Feature-size brush penalty"
                  xLabel="Step"
                  yLabel="mean squared mismatch"
                  x={report.history.map((h) => h.step)}
                  series={[
                    {
                      name: "linewidth",
                      y: report.history.map((h) => h.brush_width as number),
                      kind: "through",
                    },
                    {
                      name: "gap",
                      y: report.history.map((h) => h.brush_gap as number),
                      kind: "drop",
                    },
                    {
                      name: "notched square",
                      y: report.history.map((h) => h.brush_notch as number),
                      kind: "mid",
                    },
                  ]}
                  yAuto
                  xDigits={0}
                  note={topologyBrushNote(report)}
                  noteLabel="Brushes"
                />
              ) : null}
              {report.history.every(
                (h) =>
                  h.t_drop_dilated != null &&
                  h.t_drop_intermediate != null &&
                  h.t_drop_eroded != null
              ) ? (
                <LinePlot
                  title="T_drop dilated / intermediate / eroded"
                  xLabel="Step"
                  yLabel="T_drop"
                  x={report.history.map((h) => h.step)}
                  series={[
                    {
                      name: "dilated",
                      y: report.history.map((h) => h.t_drop_dilated as number),
                      kind: "drop",
                    },
                    {
                      name: "intermediate",
                      y: report.history.map((h) => h.t_drop_intermediate as number),
                      kind: "through",
                    },
                    {
                      name: "eroded",
                      y: report.history.map((h) => h.t_drop_eroded as number),
                      kind: "mid",
                    },
                  ]}
                  xDigits={0}
                  note={topologyTDropNote(report, etas)}
                  noteLabel="T_drop"
                />
              ) : null}
              {report.history.every((h) => h.t_drop_off != null && h.t_drop_hot != null) ? (
                <LinePlot
                  title="T_drop heater off / on"
                  xLabel="Step"
                  yLabel="T_drop"
                  x={report.history.map((h) => h.step)}
                  series={[
                    {
                      name: "off",
                      y: report.history.map((h) => h.t_drop_off as number),
                      kind: "through",
                    },
                    {
                      name: "hot",
                      y: report.history.map((h) => h.t_drop_hot as number),
                      kind: "drop",
                    },
                  ]}
                  xDigits={0}
                  note="Same intermediate blueprint at heater-off and heater-on. Temperature is sampled from the chip-scale heat solve. The update differentiates every blueprint at both temperatures, the drift, and the ring resonance shift."
                  noteLabel="Thermo-optic"
                />
              ) : null}
            </>
          ) : null}
          {report.field ? (
            <Heatmap
              title="Projected density  (dark = Si)"
              xLabel="y (μm)"
              yLabel="x (μm)"
              field={report.field}
              note={topologyDensityNote(report, etas)}
              noteLabel="Projected density"
            />
          ) : null}
          {report.field_dilated ? (
            <Heatmap
              title={`Dilated density  η=${fmt(etas.dilated, 2)}  (dark = Si)`}
              xLabel="y (μm)"
              yLabel="x (μm)"
              field={report.field_dilated}
              note={topologyBiasNote("dilated", report, etas)}
              noteLabel="Dilated"
            />
          ) : null}
          {report.field_eroded ? (
            <Heatmap
              title={`Eroded density  η=${fmt(etas.eroded, 2)}  (dark = Si)`}
              xLabel="y (μm)"
              yLabel="x (μm)"
              field={report.field_eroded}
              note={topologyBiasNote("eroded", report, etas)}
              noteLabel="Eroded"
            />
          ) : null}
          {report.field_ez ? (
            <Heatmap
              title="FDFD |Ez|  (intermediate strip)"
              xLabel="y (μm)"
              yLabel="x (μm)"
              field={report.field_ez}
              note="Scalar |Ez| on the η-intermediate coupler after the last TO step. Same 2.5D strip as the density maps — not a 3D ring field."
              noteLabel="|Ez|"
            />
          ) : null}
          {report.eta_curve?.points?.length ? (
            <EtaCurvePlot curve={report.eta_curve} target={report.kappa_target} />
          ) : null}
        </>
      ) : null}
      {sweep ? <RobustnessSweepPanel sweep={sweep} /> : null}
    </>
  );
}

function EtaCurvePlot({ curve, target }: { curve: EtaCurve; target: number | null }) {
  return (
    <LinePlot
      title="T_drop vs projection η"
      xLabel="η"
      yLabel="T_drop"
      x={curve.points.map((p) => p.eta)}
      series={[
        { name: "T_drop(η)", y: curve.points.map((p) => p.t_drop), kind: "drop" },
        ...(target != null
          ? [
              {
                name: "κ target",
                y: curve.points.map(() => target),
                kind: "mid" as const,
              },
            ]
          : []),
      ]}
      markX={0.5}
      xDigits={2}
      yAuto
      note={`Lower η grows Si (dilated / under-etch); higher η shrinks it (eroded / over-etch). Spread is ${fmt(curve.spread, 3)}. Worst |T_drop − κ| is ${fmt(curve.worst_abs_dkappa, 3)} at η = ${fmt(curve.worst_eta, 2)}. A layout that sits on target at η = 0.5 can still miss after litho bias.`}
      noteLabel="Bias sweep"
    />
  );
}

function RobustnessSweepPanel({ sweep }: { sweep: TopologySweep }) {
  const mfs = sweep.mfs_nm;
  const robust = mfs.map((v) => sweep.rows.find((r) => r.mode === "robust" && r.mfs_nm === v));
  const mid = mfs.map((v) => sweep.rows.find((r) => r.mode === "intermediate" && r.mfs_nm === v));
  const yRobust = robust.map((r) => r?.worst_abs_dkappa ?? 0);
  const yMid = mid.map((r) => r?.worst_abs_dkappa ?? 0);
  const better = yRobust.map((a, i) => (Number.isFinite(a) && Number.isFinite(yMid[i]) ? yMid[i] - a : 0));
  const wins = better.filter((d) => d > 0.01).length;
  const note = `${sweep.note} Target κ is ${fmt(sweep.kappa_target, 3)}. In-loop robust TO beat intermediate-only at ${wins} of ${mfs.length} filter radii (lower worst |Δκ| is better).`;
  return (
    <>
      <p className="bar-section">Robustness experiment</p>
      <div className="metrics">
        <Metric label="Steps / case" value={sweep.steps} />
        <Metric label="κ target" value={fmt(sweep.kappa_target, 3)} />
        <Metric
          label="η-curve spread"
          value={sweep.eta_curve ? fmt(sweep.eta_curve.spread, 3) : "—"}
        />
      </div>
      <LinePlot
        title="Worst |T_drop − κ| vs DUV MFS"
        xLabel="MFS (nm)"
        yLabel="max |Δκ|"
        x={mfs}
        series={[
          { name: "robust (in-loop)", y: yRobust, kind: "through" },
          { name: "intermediate only", y: yMid, kind: "drop" },
        ]}
        xDigits={0}
        yAuto
        note={note}
        noteLabel="Sweep"
      />
      {sweep.eta_curve?.points?.length ? (
        <EtaCurvePlot curve={sweep.eta_curve} target={sweep.kappa_target} />
      ) : null}
    </>
  );
}

function FdtdPanel({
  report,
  compactNeff,
  busy,
  onRun,
}: {
  report: FdtdReport;
  compactNeff: number;
  busy: boolean;
  onRun: () => void;
}) {
  const g = report.geometry;
  const mesh = report.mesh;
  const mat = report.materials;
  const bc = report.boundaries;
  const fde = report.mode;
  const run = report.run;
  return (
    <>
      <p className="muted">
        Design numbers use fitted compact models. This panel is the FDTD setup for that
        geometry. Run 2D FDTD for a scalar FDE n_eff and a coarse in-plane coupler split —
        not a 3D ring solve.
      </p>
      <div className="metrics">
        <Metric label="Primitives" value={g.primitives.length} />
        <Metric label="Yee cells" value={mesh.cells} />
        <Metric label="Δx" value={`${fmt(mesh.dx_nm, 0)} nm`} />
        <Metric label="PML" value={`${bc.npml} cells`} />
        <Metric
          label="FDE n_eff"
          value={fde?.n_eff != null ? fmt(fde.n_eff) : "—"}
        />
        <Metric label="Fitted n_eff" value={fmt(compactNeff)} />
      </div>
      <p className="muted">
        {g.primitives.map((p) => p.role || p.kind).join(", ") || "empty"}.{" "}
        {mesh.subpixel}. {mat.dispersion}. {bc.absorbing}.
      </p>
      <button type="button" onClick={onRun} disabled={busy}>
        {busy ? "Running 2D FDTD…" : "Run 2D FDTD"}
      </button>
      {run?.error ? <p className="muted">{run.error}</p> : null}
      {run && !run.error ? (
        <>
          <p className="muted">
            Port split is |E|² at the end of the 2D coupler, not the design κ.
          </p>
          <div className="metrics">
            <Metric label="Steps" value={run.steps ?? "—"} />
            <Metric label="P_through" value={fmt(run.t_through, 3)} />
            <Metric label="P_drop" value={fmt(run.t_drop, 3)} />
            <Metric label="Split" value={fmt(run.kappa, 3)} />
          </div>
        </>
      ) : null}
      {run?.field ? (
        <Heatmap
          title="2D FDTD |Ez| snapshot"
          xLabel="y (μm)"
          yLabel="x (μm)"
          field={run.field}
        />
      ) : fde?.field ? (
        <Heatmap
          title="FDE eigenmode |ψ|²"
          xLabel="x (nm)"
          yLabel="y (nm)"
          field={fde.field}
        />
      ) : null}
    </>
  );
}

function Metric({ label, value }: { label: string; value: string | number }) {
  return (
    <div className="metric">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function PlotNoteCard({ label, note }: { label: string; note?: string }) {
  if (!note) return null;
  const bits = note
    .split(/(?<=\.)\s+/)
    .map((s) => s.trim())
    .filter(Boolean);
  return (
    <div className="metric plot-note-card">
      <span>{label}</span>
      {bits.length > 1 ? (
        <ul>
          {bits.map((bit) => (
            <li key={bit}>{bit}</li>
          ))}
        </ul>
      ) : (
        <strong>{note}</strong>
      )}
    </div>
  );
}

function downloadGds(b64: string) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  const url = URL.createObjectURL(new Blob([bytes], { type: "application/octet-stream" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = "coupler_to.gds";
  a.click();
  URL.revokeObjectURL(url);
}

function toSvgPoint(e: PointerEvent<SVGElement>, svg: SVGSVGElement) {
  const ctm = svg.getScreenCTM();
  if (!ctm) return null;
  const pt = svg.createSVGPoint();
  pt.x = e.clientX;
  pt.y = e.clientY;
  return pt.matrixTransform(ctm.inverse());
}

function TheoryPanel({ report }: { report: TheoryReport }) {
  const { ok, fail, na } = report.summary;
  return (
    <>
      <p className="muted">{report.note}</p>
      <p className="theory-summary">
        <span className="theory-pill ok">{ok} match</span>
        <span className="theory-pill fail">{fail} off</span>
        {na > 0 ? <span className="theory-pill na">{na} n/a</span> : null}
      </p>
      <div className="theory-list">
        {report.checks.map((c) => {
          const status =
            c.ok === true ? "ok" : c.ok === false ? "fail" : "na";
          const errPct =
            c.rel_error != null ? `${fmt(c.rel_error * 100, 2)}%` : "—";
          const unit = c.unit ? ` ${c.unit}` : "";
          const statusLabel =
            c.id === "kappa_crit"
              ? status === "ok"
                ? "near critical"
                : status === "fail"
                  ? "far from critical"
                  : "n/a"
              : status === "ok"
                ? "match"
                : status === "fail"
                  ? "off"
                  : "n/a";
          return (
            <div key={c.id} className={`theory-row ${status}`}>
              <div className="theory-row-head">
                <strong>{c.name}</strong>
                <span className={`theory-status ${status}`}>{statusLabel}</span>
              </div>
              <p className="theory-formula">{c.formula}</p>
              <div className="theory-vals">
                <span>
                  {c.id === "kappa_crit" ? "Design κ" : c.id === "q_loaded" ? "Spectrum" : "Model"}{" "}
                  <b>{c.model != null ? `${fmt(c.model, 4)}${unit}` : "—"}</b>
                </span>
                <span>
                  {c.id === "kappa_crit"
                    ? "κ_crit"
                    : c.id === "q_loaded"
                      ? "Analytic"
                      : "Theory"}{" "}
                  <b>{c.theory != null ? `${fmt(c.theory, 4)}${unit}` : "—"}</b>
                </span>
                <span>
                  |Δ| <b>{errPct}</b>
                  <span className="theory-tol"> (tol {(c.tol * 100).toFixed(0)}%)</span>
                </span>
              </div>
              {c.note ? <p className="theory-note">{c.note}</p> : null}
            </div>
          );
        })}
      </div>
    </>
  );
}

function SParamTable({ s }: { s?: SParams }) {
  if (!s) return null;
  return (
    <ResultFold title="S-parameters">
      <div className="metrics">
        <Metric label="|S11|" value={fmt(s.s11, 4)} />
        <Metric label="|S21|" value={fmt(s.s21, 4)} />
        <Metric label="|S31|" value={fmt(s.s31, 4)} />
        <Metric label="|S41|" value={fmt(s.s41, 4)} />
        <Metric label="|S21| (dB)" value={fmt(s.s21_db, 2)} />
        <Metric label="|S31| (dB)" value={fmt(s.s31_db, 2)} />
      </div>
    </ResultFold>
  );
}

function jetRgb(v: number): [number, number, number] {
  const t = Math.min(1, Math.max(0, v));
  let r = 0;
  let g = 0;
  let b = 0;
  if (t < 0.125) {
    b = 0.55 + 3.6 * t;
  } else if (t < 0.375) {
    g = (t - 0.125) * 4;
    b = 1;
  } else if (t < 0.625) {
    r = (t - 0.375) * 4;
    g = 1;
    b = 1 - (t - 0.375) * 4;
  } else if (t < 0.875) {
    r = 1;
    g = 1 - (t - 0.625) * 4;
  } else {
    r = 1;
    g = 0;
  }
  return [Math.round(255 * r), Math.round(255 * g), Math.round(255 * b)];
}

function densityRgb(v: number): [number, number, number] {
  const t = Math.min(1, Math.max(0, v));
  return [
    Math.round(236 + (44 - 236) * t),
    Math.round(236 + (44 - 236) * t),
    Math.round(230 + (42 - 230) * t),
  ];
}

function fieldToDataUrl(field: FieldMap) {
  const z = field.intensity;
  const ny = z.length;
  const nx = z[0]?.length ?? 0;
  if (!nx || !ny) return "";
  const canvas = document.createElement("canvas");
  canvas.width = nx;
  canvas.height = ny;
  const ctx = canvas.getContext("2d");
  if (!ctx) return "";
  const img = ctx.createImageData(nx, ny);
  const rgb = field.colormap === "density" ? densityRgb : jetRgb;
  for (let iy = 0; iy < ny; iy++) {
    for (let ix = 0; ix < nx; ix++) {
      const [r, g, b] = rgb(z[iy][ix]);
      const row = ny - 1 - iy;
      const i = (row * nx + ix) * 4;
      img.data[i] = r;
      img.data[i + 1] = g;
      img.data[i + 2] = b;
      img.data[i + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  return canvas.toDataURL();
}

function Heatmap({
  title,
  xLabel,
  yLabel,
  field,
  note,
  noteLabel = "Reading",
}: {
  title: string;
  xLabel: string;
  yLabel: string;
  field: FieldMap;
  note?: string;
  noteLabel?: string;
}) {
  const x = field.x_nm ?? field.x_um ?? [];
  const y = field.y_nm ?? field.z_um ?? [];
  const z = field.intensity;
  const outlines = field.guides ?? (field.core ? [field.core] : []);
  const url = fieldToDataUrl(field);

  if (!x.length || !y.length || !z.length) return null;
  const xmin = x[0];
  const xmax = x[x.length - 1];
  const ymin = y[0];
  const ymax = y[y.length - 1];
  const aspect = (xmax - xmin) / (ymax - ymin || 1);
  const maxW = 270;
  const maxH = field.colormap === "density" || field.layout === "strip" ? 120 : 170;
  const tickD = Math.max(Math.abs(xmax - xmin), Math.abs(ymax - ymin)) >= 20 ? 0 : 2;
  const plotW = aspect > maxW / maxH ? maxW : maxH * aspect;
  const plotH = aspect > maxW / maxH ? maxW / aspect : maxH;
  const barW = 12;
  const pad = { l: 44, r: 48, t: 8, b: 36 };
  const svgW = pad.l + plotW + pad.r;
  const svgH = pad.t + plotH + pad.b;

  function px(v: number) {
    return pad.l + ((v - xmin) / (xmax - xmin || 1)) * plotW;
  }
  function py(v: number) {
    return pad.t + ((ymax - v) / (ymax - ymin || 1)) * plotH;
  }

  return (
    <div className="plot-block">
      <p className="bar-section">{title}</p>
      <svg className="plot field-axes" viewBox={`0 0 ${svgW} ${svgH}`}>
        <image
          href={url}
          x={pad.l}
          y={pad.t}
          width={plotW}
          height={plotH}
          preserveAspectRatio="none"
        />
        <rect x={pad.l} y={pad.t} width={plotW} height={plotH} fill="none" stroke="#ccc" />
        {outlines.map((o, i) => (
          <rect
            key={i}
            className="field-core"
            x={px(o.x0)}
            y={py(o.y0 + o.height)}
            width={px(o.x0 + o.width) - px(o.x0)}
            height={py(o.y0) - py(o.y0 + o.height)}
          />
        ))}
        {field.polygons?.map((poly, i) => (
          <polygon
            key={`p${i}`}
            className="field-core"
            points={poly.map((p) => `${px(p.x)},${py(p.y)}`).join(" ")}
          />
        ))}
        {field.core ? (
          <line className="field-core" x1={pad.l} y1={py(0)} x2={pad.l + plotW} y2={py(0)} />
        ) : null}
        {Array.from({ length: 48 }, (_, i) => {
          const t = i / 47;
          const [r, g, b] = field.colormap === "density" ? densityRgb(t) : jetRgb(t);
          return (
            <rect
              key={i}
              x={pad.l + plotW + 10}
              y={pad.t + plotH - ((i + 1) * plotH) / 48}
              width={barW}
              height={plotH / 48 + 0.5}
              fill={`rgb(${r},${g},${b})`}
            />
          );
        })}
        <text x={pad.l + plotW + 10 + barW + 4} y={pad.t + 10}>
          1
        </text>
        <text x={pad.l + plotW + 10 + barW + 4} y={pad.t + plotH}>
          0
        </text>
        <text x={pad.l} y={svgH - 8}>
          {xmin.toFixed(tickD)}
        </text>
        <text x={pad.l + plotW} y={svgH - 8} textAnchor="end">
          {xmax.toFixed(tickD)} {xLabel}
        </text>
        <text x={8} y={pad.t + 10}>
          {ymax.toFixed(tickD)}
        </text>
        <text x={8} y={pad.t + plotH}>
          {ymin.toFixed(tickD)}
        </text>
        <text x={12} y={pad.t + plotH / 2} transform={`rotate(-90 12 ${pad.t + plotH / 2})`}>
          {yLabel}
        </text>
      </svg>
      <PlotNoteCard label={noteLabel} note={note} />
    </div>
  );
}

type PlotMark = {
  x: number;
  label?: string;
  kind?: "laser" | "res" | "fwhm";
};

function LinePlot({
  title,
  xLabel,
  yLabel,
  x,
  series,
  db = false,
  markX,
  marks,
  xDigits,
  yAuto = false,
  note,
  noteLabel = "Reading",
}: {
  title: string;
  xLabel: string;
  yLabel: string;
  x: number[];
  series: { name: string; y: number[]; kind: "through" | "drop" | "mid" }[];
  db?: boolean;
  markX?: number;
  marks?: PlotMark[];
  xDigits?: number;
  yAuto?: boolean;
  note?: string;
  noteLabel?: string;
}) {
  if (!x.length || !series[0]?.y.length) return null;
  const width = 640;
  const height = 240;
  const pad = { l: 52, r: 16, t: 12, b: 36 };
  const x0 = pad.l;
  const y0 = pad.t;
  const innerW = width - pad.l - pad.r;
  const innerH = height - pad.t - pad.b;
  const xmin = x[0];
  const xmax = x[x.length - 1];
  const mapped = series.map((s) => ({
    ...s,
    y: db ? s.y.map((v) => 10 * Math.log10(Math.max(v, 1e-8))) : s.y,
  }));
  let ymin = yAuto ? mapped[0].y[0] : db ? -40 : 0;
  let ymax = yAuto ? mapped[0].y[0] : db ? 0 : 1;
  for (const s of mapped) {
    for (const v of s.y) {
      if (v < ymin) ymin = v;
      if (v > ymax) ymax = v;
    }
  }
  if (yAuto) {
    const padY = (ymax - ymin) * 0.12 || 0.01;
    ymin -= padY;
    ymax += padY;
  } else if (!db) {
    ymin = 0;
    ymax = Math.max(1, ymax);
  } else {
    ymin = Math.min(-40, ymin);
    ymax = 0;
  }
  const xd = xDigits ?? (db ? 1 : 1);
  const yd = yAuto ? 2 : db ? 0 : 1;

  function px(v: number) {
    return x0 + ((v - xmin) / (xmax - xmin || 1)) * innerW;
  }
  function py(v: number) {
    return y0 + ((ymax - v) / (ymax - ymin || 1)) * innerH;
  }
  function path(ys: number[]) {
    return ys.map((v, i) => `${i ? "L" : "M"} ${px(x[i])} ${py(v)}`).join(" ");
  }

  return (
    <div className="plot-block">
      <p className="bar-section">{title}</p>
      <svg className="plot" viewBox={`0 0 ${width} ${height}`}>
        <line x1={x0} y1={y0} x2={x0} y2={y0 + innerH} />
        <line x1={x0} y1={y0 + innerH} x2={x0 + innerW} y2={y0 + innerH} />
        {mapped.map((s) => (
          <path key={s.name} d={path(s.y)} className={s.kind} />
        ))}
        {(marks ?? (markX != null ? [{ x: markX, kind: "laser" as const }] : [])).map((m, i) =>
          m.x >= xmin && m.x <= xmax ? (
            <g key={`${m.kind ?? "mark"}-${i}`}>
              <line
                className={`guide ${m.kind ?? "laser"}`}
                x1={px(m.x)}
                y1={y0}
                x2={px(m.x)}
                y2={y0 + innerH}
              />
              {m.label ? (
                <text className="mark-label" x={px(m.x) + 3} y={y0 + 10}>
                  {m.label}
                </text>
              ) : null}
            </g>
          ) : null
        )}
        <text x={x0} y={height - 6}>
          {xmin.toFixed(xd)}
        </text>
        <text x={x0 + innerW} y={height - 6} textAnchor="end">
          {xmax.toFixed(xd)} {xLabel}
        </text>
        <text x={8} y={y0 + 10}>
          {ymax.toFixed(yd)}
        </text>
        <text x={8} y={y0 + innerH}>
          {ymin.toFixed(yd)}
        </text>
        <text x={14} y={y0 + innerH / 2} transform={`rotate(-90 14 ${y0 + innerH / 2})`}>
          {yLabel}
        </text>
      </svg>
      <p className="legend">
        {mapped.map((s) => (
          <span key={s.name} className={s.kind}>
            {s.name}
          </span>
        ))}
      </p>
      <PlotNoteCard label={noteLabel} note={note} />
    </div>
  );
}
