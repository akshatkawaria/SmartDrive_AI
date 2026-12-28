export type Trip = {
  diagram?: { t: number; x: number; y: number; start: boolean }[];
  intervals: { start: number; end: number; aggressive: boolean }[];
  events: { kind: string; t: number }[];
  route?: { lat: number; lon: number; t: number; speed_kmh: number }[];
  risk_note: string;
  trip_id: string;
  name: string;
  prediction: string;
  summary: {
    overall_prediction: string;
    mean_prob_aggressive: number;
    n_windows: number;
    trip_duration_s: number;
    analysed_duration_s: number;
    risk_index: number;
    risk_band: string;
    share_windows_outside_training_range: number | null;
    window_counts: Record<string, number>;
    notes: string[];
  };
  windows: {
    t_start: number;
    t_end: number;
    prob_aggressive: number;
    predicted_class: string;
    confidence: number;
    in_training_range?: boolean;
  }[];
  signals: {
    t: number;
    segment: number;
    ax: number;
    ay: number;
    az: number;
    gx: number;
    gy: number;
    gz: number;
    a_h: number;
    a_v: number;
    jerk_h: number;
    yaw_rate: number;
    w_mag: number;
  }[];
  warnings: string[];
  provenance: Record<string, unknown>;
};
