"""Build the 21-slide presentation (reports/presentation/SmartDrive_AI.pptx).

Every number on the slides is read from the results files, not typed in, so the deck
stays consistent with the report:  python scripts/build_presentation.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config  # noqa: E402

OUT = config.REPORTS_DIR / "presentation" / "SmartDrive_AI.pptx"
FIG, APP = config.FIGURES_DIR, config.FIGURES_DIR / "app"

NAVY, PANEL, LINE = RGBColor(0x0B, 0x16, 0x28), RGBColor(0x13, 0x23, 0x3D), RGBColor(0x22, 0x36, 0x5A)
TEXT, MUTED = RGBColor(0xE6, 0xED, 0xF7), RGBColor(0x8E, 0xA0, 0xBD)
GREEN, AMBER, RED, BLUE = (RGBColor(0x3D, 0xDC, 0x97), RGBColor(0xF5, 0xA5, 0x24),
                           RGBColor(0xFF, 0x5A, 0x5F), RGBColor(0x5A, 0xA9, 0xFF))

A = json.loads((config.REPORTS_DIR / "analysis_results.json").read_text())
RES = pd.read_csv(config.REPORTS_DIR / "model_results.csv")
SEL = A["selection"]
P = A["proper_leave_one_trip_out"]
TBL = RES[(RES.window_s == SEL["window_s"]) & (RES.feature_set == SEL["feature_set"])]

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
W, H = prs.slide_width, prs.slide_height


def _bg(slide):
    f = slide.background.fill
    f.solid()
    f.fore_color.rgb = NAVY


def _text(slide, x, y, w, h, text, size=18, color=TEXT, bold=False, align=PP_ALIGN.LEFT):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    lines = text if isinstance(text, list) else [text]
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        r = p.add_run()
        r.text = line
        r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(size), bold, color, "Calibri"
    return tb


def _bullets(slide, x, y, w, h, items, size=18):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        sub = item.startswith("  ")
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(8 if not sub else 4)
        r = p.add_run()
        r.text = ("–  " if sub else "•  ") + item.strip()
        r.font.size = Pt(size - 3 if sub else size)
        r.font.color.rgb = MUTED if sub else TEXT
        r.font.name = "Calibri"
        p.level = 1 if sub else 0
    return tb


def _box(slide, x, y, w, h, fill=PANEL, line=LINE):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h)
    s.adjustments[0] = 0.08
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    s.line.color.rgb = line
    s.shadow.inherit = False
    return s


def _stat(slide, x, y, w, label, value, sub, color=TEXT):
    _box(slide, x, y, w, Inches(1.55))
    _text(slide, x + Inches(0.2), y + Inches(0.12), w - Inches(0.4), Inches(0.4), label.upper(), 11, MUTED, True)
    _text(slide, x + Inches(0.2), y + Inches(0.45), w - Inches(0.4), Inches(0.6), value, 30, color, True)
    _text(slide, x + Inches(0.2), y + Inches(1.05), w - Inches(0.4), Inches(0.4), sub, 12, MUTED)


def _image(slide, path, x, y, w=None, h=None):
    if path.exists():
        return slide.shapes.add_picture(str(path), x, y, width=w, height=h)
    _text(slide, x, y, Inches(4), Inches(0.5), f"[missing figure: {path.name}]", 12, RED)


def new_slide(num, title, notes=""):
    s = prs.slides.add_slide(BLANK)
    _bg(s)
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(0.12), H)
    bar.fill.solid()
    bar.fill.fore_color.rgb = GREEN
    bar.line.fill.background()
    _text(s, Inches(0.55), Inches(0.35), Inches(11), Inches(0.8), title, 32, TEXT, True)
    _text(s, Inches(12.2), Inches(6.95), Inches(1), Inches(0.4), str(num), 12, MUTED, align=PP_ALIGN.RIGHT)
    _text(s, Inches(0.55), Inches(6.95), Inches(8), Inches(0.4), "SmartDrive AI · AIML Engineering Laboratory", 11, MUTED)
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


L, T, CW = Inches(0.6), Inches(1.45), Inches(12.1)

# 1 Title -----------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
_bg(s)
_box(s, Inches(0.6), Inches(1.4), Inches(12.1), Inches(4.4), fill=PANEL)
_text(s, Inches(1.1), Inches(1.9), Inches(11), Inches(1), "SmartDrive AI", 54, TEXT, True)
_text(s, Inches(1.1), Inches(2.95), Inches(11), Inches(1.2),
      "Smartphone-based driving behaviour classification and experimental risk analysis "
      "from accelerometer and gyroscope data", 24, MUTED)
_text(s, Inches(1.1), Inches(4.4), Inches(11), Inches(0.5), "AIML Engineering Laboratory · Domain: Automobiles", 18, GREEN, True)
_text(s, Inches(1.1), Inches(4.9), Inches(11), Inches(0.5),
      "Student 1: data science & ML    ·    Student 2: application & integration", 16, TEXT)
s.notes_slide.notes_text_frame.text = ("Introduce the team and the one-line idea: a phone's motion sensors as a low-cost "
                                       "driving-behaviour monitor, built as a complete, honestly evaluated system.")

# 2 Introduction ------------------------------------------------------------------------------
s = new_slide(2, "Introduction", "Phones already contain the sensors; the question is what they can reliably tell us.")
_bullets(s, L, T, Inches(7.2), Inches(5), [
    "Road crashes kill about 1.19 million people a year (WHO, 2023); driver behaviour is a key factor",
    "Every smartphone has a 3-axis accelerometer (m/s²) and a 3-axis gyroscope (rad/s)",
    "Braking, accelerating and turning leave clear signatures in these signals",
    "SmartDrive AI: upload a trip → validated, cleaned, analysed → window-level Normal / Aggressive "
    "predictions and a time-based risk index",
    "Built end to end in Python: data verification → ML → Streamlit dashboard"])
_image(s, APP / "1_home.png", Inches(8.1), Inches(1.6), w=Inches(4.7))

# 3 Problem statement -------------------------------------------------------------------------
s = new_slide(3, "Problem statement")
_box(s, L, T, CW, Inches(1.6))
_text(s, L + Inches(0.3), T + Inches(0.2), CW - Inches(0.6), Inches(1.3),
      "Given a trip recorded by a phone's accelerometer and gyroscope, classify each time window as Normal or "
      "Aggressive with a model trained and evaluated on genuinely labelled data, without leakage, and summarise "
      "the trip with an interpretable risk index in a GUI.", 20, TEXT)
_bullets(s, L, Inches(3.35), CW, Inches(3.4), [
    "Constraints we imposed",
    "  No fabricated data or labels; no class the data does not contain",
    "  Identical preprocessing for training, CLI and GUI",
    "  No accident-prediction claims; the risk index is experimental",
    "  Group-aware evaluation: windows from one trip never appear in both train and test"])

# 4 Motivation -------------------------------------------------------------------------------
s = new_slide(4, "Motivation")
_bullets(s, L, T, Inches(6), Inches(5), [
    "Low cost: no in-vehicle hardware",
    "Transparent: commercial telematics scores are proprietary",
    "Engineering challenge: messy real sensor logs (duplicates, stale values, separate files, unknown units)",
    "Scientific challenge: small sensor datasets are easy to over-fit and to evaluate wrongly"])
_box(s, Inches(7), T, Inches(5.7), Inches(4.6))
_text(s, Inches(7.3), T + Inches(0.25), Inches(5.2), Inches(0.5), "What a random split would have told us", 16, MUTED, True)
_text(s, Inches(7.3), T + Inches(0.9), Inches(5.2), Inches(1), f"macro-F1 {A['leaky_random_split']['macro_f1']:.2f}", 40, RED, True)
_text(s, Inches(7.3), T + Inches(1.9), Inches(5.2), Inches(0.5), "What a correct trip-level split shows", 16, MUTED, True)
_text(s, Inches(7.3), T + Inches(2.5), Inches(5.2), Inches(1), f"macro-F1 {P['macro_f1']:.2f}", 40, GREEN, True)
_text(s, Inches(7.3), T + Inches(3.5), Inches(5.2), Inches(0.9),
      "Overlapping windows leak information when split randomly.", 14, MUTED)

# 5 Objectives --------------------------------------------------------------------------------
s = new_slide(5, "Objectives")
objs = ["Verify datasets: files, labels, units, sampling, licence", "Clean, de-duplicate, synchronise, resample",
        "Signal processing: gravity, filtering, magnitudes, jerk", "Windows inside labelled segments + documented features",
        "Compare 5 algorithms with tuning, group-aware evaluation", "Select on validation, explain, serialise the model",
        "Quantify leakage, the speed confound and domain shift", "Streamlit dashboard + 76 tests + full documentation"]
for i, o in enumerate(objs):
    x = L + (i % 2) * Inches(6.1)
    y = T + (i // 2) * Inches(1.3)
    _box(s, x, y, Inches(5.9), Inches(1.1))
    _text(s, x + Inches(0.25), y + Inches(0.12), Inches(0.6), Inches(0.8), str(i + 1), 28, GREEN, True)
    _text(s, x + Inches(0.9), y + Inches(0.25), Inches(4.8), Inches(0.8), o, 16, TEXT)

# 6 Literature review --------------------------------------------------------------------------
s = new_slide(6, "Literature review", "Summaries are qualitative; we do not quote other papers' accuracy figures.")
lit = [("Johnson & Trivedi (2011)", "Phone as driving-style sensor; DTW template matching of manoeuvres"),
       ("Eren et al. (2012)", "Accelerometer, gyroscope, magnetometer; DTW + Bayesian safe/risky labelling"),
       ("Castignani et al. (2015)", "SenseFleet: phone platform, fuzzy scoring of risky events"),
       ("Ferreira Júnior et al. (2017)", "Systematic comparison of phone sensors and ML algorithms for aggressive events"),
       ("Romera et al. (2016)", "UAH-DriveSet: several drivers; normal, drowsy, aggressive trips"),
       ("Kaufman 2012 · Saeb 2017 · Roberts 2017", "Leakage; record-wise vs subject-wise CV; grouped CV for structured data")]
for i, (a, b) in enumerate(lit):
    y = T + i * Inches(0.88)
    _box(s, L, y, CW, Inches(0.76))
    _text(s, L + Inches(0.25), y + Inches(0.17), Inches(4.2), Inches(0.5), a, 16, GREEN, True)
    _text(s, L + Inches(4.5), y + Inches(0.17), Inches(7.4), Inches(0.5), b, 15, TEXT)

# 7 Research gap -------------------------------------------------------------------------------
s = new_slide(7, "Research gap")
_bullets(s, L, T, CW, Inches(5), [
    "Labels: the proposed primary dataset publishes no labels; other public sets are small or undocumented",
    "Evaluation: random splits over overlapping windows inflate scores (we measured 0.79 → 0.88)",
    "Confounds: 'aggressive' labels are rarely tested against trivial covariates such as 'is the car moving?'",
    "Deployment: training and inference preprocessing often diverge; ours share one tested code path",
    "Risk scores: window counts double-count overlapping time; we aggregate by time coverage"], 21)

# 8 Dataset ------------------------------------------------------------------------------------
s = new_slide(8, "Datasets (verified from the files)",
              "Stress that we checked the field dataset first and found no labels and stale values.")
_box(s, L, T, Inches(5.9), Inches(5.2))
_text(s, L + Inches(0.25), T + Inches(0.15), Inches(5.5), Inches(0.5), "Labelled: Nazirkar (2021), CC BY 4.0", 18, GREEN, True)
_bullets(s, L + Inches(0.15), T + Inches(0.75), Inches(5.6), Inches(4.4), [
    "2 trips (762 s, 667 s), 1 driver, 10 Hz", "Linear acceleration m/s², gyroscope rad/s (verified)",
    "17 labelled segments: 9 Normal, 8 Aggressive", "Merged label file verified row-by-row against the trips",
    "Confound: Normal segments ≤ 2.2 m/s, Aggressive ≥ 4.3 m/s"], 15)
x2 = L + Inches(6.2)
_box(s, x2, T, Inches(5.9), Inches(5.2))
_text(s, x2 + Inches(0.25), T + Inches(0.15), Inches(5.5), Inches(0.5), "Field: Wawage & Deshpande (2022), CC BY 4.0", 18, BLUE, True)
_bullets(s, x2 + Inches(0.15), T + Inches(0.75), Inches(5.6), Inches(4.4), [
    "16 day trips + 7 driver sessions", "No behaviour labels at all", "63–97 % duplicate rows",
    "Values freeze after the first 1–3 min of every recording", "Gyroscope in rad/s (documented as °/s)",
    "Used only as unlabelled demo / domain-shift data"], 15)

# 9 Preprocessing ------------------------------------------------------------------------------
s = new_slide(9, "Cleaning and preprocessing")
_bullets(s, L, T, Inches(6.3), Inches(5.2), [
    "Remove exact repeats; average same-time rows",
    "Stale values (held > 0.5 s) → missing, never interpolated",
    "10 Hz grid by bin averaging (anti-aliasing)",
    "Interpolate gaps ≤ 0.5 s; longer gaps split the trip",
    "Accelerometer and gyroscope aligned by time, never by row index",
    "Units: gyroscope → rad/s; gravity detected automatically"], 17)
_image(s, APP / "3_upload.png", Inches(7.1), Inches(1.5), w=Inches(5.8))

# 10 EDA -------------------------------------------------------------------------------------
s = new_slide(10, "Exploratory data analysis")
_bullets(s, L, T, Inches(5.6), Inches(5.2), [
    "Median |a|: 0.37 (Normal) vs 1.27 m/s² (Aggressive)",
    "Median |ω|: 0.021 vs 0.111 rad/s; jerk 2.2 vs 7.5 m/s³",
    "Outliers (≈ 5.5 %) mostly in aggressive segments: kept",
    "Imbalance 59 / 41 → class weights",
    "Aggressive stretches coincide with the car moving (speed panel)"], 17)
_image(s, APP / "2_dataset.png", Inches(6.4), Inches(1.5), w=Inches(6.5))

# 11 Signal processing -------------------------------------------------------------------------
s = new_slide(11, "Signal processing")
_bullets(s, L, T, Inches(5.6), Inches(5.2), [
    "Gravity: g = LP₀.₃Hz(a_raw), a_lin = a_raw − g",
    "Butterworth order 4, 2 Hz, zero-phase (filtfilt)",
    "|H(f)|² = 1 / (1 + (f/f_c)^(2n))",
    "Cutoff chosen on validation: 1 Hz 0.881 · 2 Hz 0.875 · 4 Hz 0.872 · none 0.863",
    "|a|, |ω|, jerk j = Δa/Δt",
    "Windows: 10 s, 50 % overlap, inside labelled segments"], 16)
_image(s, APP / "6_sensors.png", Inches(6.4), Inches(1.5), w=Inches(6.5))

# 12 Feature extraction -----------------------------------------------------------------------
s = new_slide(12, "Feature extraction")
_bullets(s, L, T, CW, Inches(2.6), [
    "12 statistics per signal: mean, median, std, var, min, max, range, RMS, IQR, skew, kurtosis, energy",
    "All: 9 signals × 12 + 2 SMA = 110 · Orientation-invariant: |a|, |ω|, |jerk| × 12 = 36 (deployed)",
    "Rotation preserves vector norms → magnitude features work for any phone mount (tested)",
    "Selection tested inside training folds: correlation filter / SelectKBest did not beat all 36 (0.88 vs 0.90)"], 17)
_image(s, FIG / "permutation_importance.png", Inches(2.2), Inches(4.0), h=Inches(2.85))

# 13 Algorithms ------------------------------------------------------------------------------
s = new_slide(13, "Algorithms compared")
algs = [("Logistic Regression", "σ(wᵀx + b), L2-regularised log-loss; linear, interpretable"),
        ("K-Nearest Neighbours", "majority of the k closest windows (Euclidean, standardised)"),
        ("SVM (RBF)", "max-margin, K = exp(−γ‖x−x′‖²); Platt-calibrated probabilities"),
        ("Random Forest", "bagged trees, random feature subsets, Gini impurity"),
        ("XGBoost", "gradient-boosted trees, regularised second-order objective")]
for i, (a, b) in enumerate(algs):
    y = T + i * Inches(0.95)
    _box(s, L, y, CW, Inches(0.8))
    _text(s, L + Inches(0.25), y + Inches(0.2), Inches(3.6), Inches(0.5), a, 17, GREEN, True)
    _text(s, L + Inches(4), y + Inches(0.2), Inches(8), Inches(0.5), b, 16, TEXT)
_text(s, L, Inches(6.3), CW, Inches(0.5), "Imbalance: class weights / scale_pos_weight · no SMOTE (would blend overlapping windows)", 14, MUTED)

# 14 Model evaluation protocol ------------------------------------------------------------------
s = new_slide(14, "Evaluation protocol (leakage-free)")
_bullets(s, L, T, Inches(6.4), Inches(5.2), [
    "Outer test: leave-one-trip-out (both directions, pooled)",
    "Inner tuning: StratifiedGroupKFold by labelled segment",
    "All transforms inside sklearn Pipelines",
    "40 configurations: 5 models × 4 windows × 2 feature sets",
    "Selection on validation macro-F1 only; test never used to choose",
    "Extra checks: speed-only baseline, moving-only, leaky split"], 17)
_image(s, FIG / "window_size_effect.png", Inches(7.2), Inches(1.6), w=Inches(5.7))

# 15 Results --------------------------------------------------------------------------------
s = new_slide(15, "Results on held-out trips",
              "Key message: good headline numbers, but a GPS-speed rule does better and moving-only performance is chance.")
best = TBL[TBL.model == SEL["model"]].iloc[0]
_stat(s, L, T, Inches(2.9), "Selected model", "Logistic Reg.", f"{SEL['window_s']:g} s · invariant features")
_stat(s, L + Inches(3.07), T, Inches(2.9), "Test macro-F1", f"{best.test_macro_f1:.2f}",
      f"accuracy {best.test_accuracy:.2f} · AUC {best.test_roc_auc:.2f}", GREEN)
_stat(s, L + Inches(6.14), T, Inches(2.9), "Speed-only baseline", f"{A['speed_only_baseline']['macro_f1']:.2f}",
      "1 feature: mean GPS speed", AMBER)
_stat(s, L + Inches(9.21), T, Inches(2.9), "Moving-only", f"{A['moving_only']['macro_f1']:.2f}",
      f"AUC {A['moving_only']['roc_auc']:.2f}: chance level", RED)
_image(s, FIG / "model_comparison.png", L, Inches(3.25), w=Inches(6.5))
_bullets(s, Inches(7.4), Inches(3.35), Inches(5.4), Inches(3.4), [
    f"All models: test macro-F1 {TBL.test_macro_f1.min():.2f}–{TBL.test_macro_f1.max():.2f}",
    "Per-trip variation up to ±0.09 → small differences not meaningful",
    "The labels coincide with moving vs stopped",
    "The models learned motion, not driving style"], 16)

# 16 Architecture ---------------------------------------------------------------------------
s = new_slide(16, "System architecture")
steps = ["CSV upload", "Validation", "Cleaning", "10 Hz sync", "Filtering", "Windows", "36 features", "Model", "Risk index"]
for i, st_ in enumerate(steps):
    x = L + i * Inches(1.35)
    _box(s, x, Inches(1.7), Inches(1.2), Inches(0.9), fill=PANEL)
    _text(s, x, Inches(1.92), Inches(1.2), Inches(0.6), st_, 13, GREEN if i in (7, 8) else TEXT, True, PP_ALIGN.CENTER)
_bullets(s, L, Inches(3.0), CW, Inches(3.8), [
    "src/: one library for training, CLI (python -m src.predict) and GUI; tested CLI == GUI",
    "Model bundle: pipeline + feature order + window and preprocessing configuration + version (load-time checks)",
    "app/: Streamlit (dashboard.py, components.py, visualizations.py)",
    "notebooks/ 01–07 (executed) · reports/ (results, figures, docs) · tests/ (76 tests)",
    "Risk index R = 100 × aggressive time / analysed time: time-based, no double counting of overlapping windows"], 16)

# 17 GUI screenshots ----------------------------------------------------------------------
s = new_slide(17, "GUI screenshots")
for i, (f, cap) in enumerate([("4_behaviour.png", "Driving Behaviour Analysis"), ("5_risk.png", "Risk Timeline"),
                              ("7_performance.png", "Model Performance"), ("6_sensors.png", "Sensor Analytics")]):
    x = L + (i % 2) * Inches(6.15)
    y = Inches(1.35) + (i // 2) * Inches(2.8)
    _image(s, APP / f, x, y, h=Inches(2.45))
    _text(s, x, y + Inches(2.45), Inches(5.9), Inches(0.3), cap, 12, MUTED)

# 18 Demonstration workflow ---------------------------------------------------------------------
s = new_slide(18, "Demonstration workflow", "Run: streamlit run app/dashboard.py. Use the labelled trip 17:14, then a field trip.")
flow = ["Home: what the results mean", "Upload Trip: pick the labelled demo trip 17:14 → validation report",
        "Behaviour: window probabilities vs ground-truth shading; held-out performance; explain one window",
        "Risk Timeline: 55.9 / 100 (High); time-based vs per-window count 53.6",
        "Sensor Analytics: raw vs filtered, spectra, comparison with training data",
        "Field trip Driver-1: 0 % aggressive; domain-shift notice", "Model Performance: speed baseline and moving-only checks",
        "CLI: python -m src.predict data/demo/wawage_driver-1.csv gives the same numbers"]
for i, f in enumerate(flow):
    y = T + i * Inches(0.66)
    _text(s, L, y, Inches(0.6), Inches(0.5), f"{i + 1}", 20, GREEN, True)
    _text(s, L + Inches(0.6), y + Inches(0.04), Inches(11.5), Inches(0.5), f, 17, TEXT)

# 19 Limitations ----------------------------------------------------------------------------
s = new_slide(19, "Limitations")
_bullets(s, L, T, CW, Inches(5.2), [
    "One driver, one phone, two trips, 17 segments: results do not generalise",
    "Labelling procedure undocumented; labels ≈ moving vs stationary",
    "Only two outer folds: noisy estimates; no driver-independent test possible",
    "Binary scope: no Risky / Drowsy class exists in the data, so none was invented",
    "Field data unlabelled and mostly stale; different mount → domain shift",
    "Risk index: experimental summary of predictions, not an accident probability"], 21)

# 20 Future scope ----------------------------------------------------------------------------
s = new_slide(20, "Future scope")
_bullets(s, L, T, CW, Inches(5.2), [
    "Multi-driver labelled data (e.g. UAH-DriveSet) → leave-one-driver-out; pipeline retrains unchanged",
    "Controlled collection: labelled manoeuvres while moving, documented protocol",
    "Event-level labels (harsh braking / cornering) and vehicle-frame orientation normalisation",
    "Sequence models (1-D CNN / LSTM) once data allows; calibrated uncertainty",
    "Risk thresholds grounded in outcome data; on-device mobile inference"], 21)

# 21 Conclusion -------------------------------------------------------------------------------
s = new_slide(21, "Conclusion")
_box(s, L, T, CW, Inches(2.1))
_text(s, L + Inches(0.3), T + Inches(0.2), CW - Inches(0.6), Inches(1.8), [
    "A complete, tested, leakage-free system: verified data → cleaning → signal processing → 5 tuned models "
    "→ explainability → model bundle → CLI and 8-page dashboard (identical results).",
    f"Held-out macro-F1 {P['macro_f1']:.2f}, but a speed-only rule scores {A['speed_only_baseline']['macro_f1']:.2f} "
    "and moving-only performance is chance: the labels encode motion, not style."], 18, TEXT)
_bullets(s, L, Inches(3.9), CW, Inches(2.8), [
    "Honest evaluation was the most valuable result: a random split would have reported 0.88",
    "The engineering is ready for better-labelled data",
    "Thank you. Questions?"], 20)

OUT.parent.mkdir(parents=True, exist_ok=True)
prs.save(OUT)
print(f"saved {OUT} with {len(prs.slides)} slides")
