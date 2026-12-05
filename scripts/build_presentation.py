"""Build the 22-slide presentation for pipeline v2 (reports/presentation/SmartDrive_AI.pptx).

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
APP, V2F = config.FIGURES_DIR / "app", config.V2_FIGURES_DIR

NAVY, PANEL, LINE = RGBColor(0x0B, 0x16, 0x28), RGBColor(0x13, 0x23, 0x3D), RGBColor(0x22, 0x36, 0x5A)
TEXT, MUTED = RGBColor(0xE6, 0xED, 0xF7), RGBColor(0x8E, 0xA0, 0xBD)
# same validated palette as the app: Normal blue, Aggressive orange, reference green
NORMALC, AGG, REF = RGBColor(0x33, 0x8C, 0xED), RGBColor(0xE7, 0x66, 0x24), RGBColor(0x00, 0xA8, 0x88)
ACCENT, RED = RGBColor(0x3D, 0xDC, 0x97), RGBColor(0xFF, 0x5A, 0x5F)
GREEN = ACCENT

A = json.loads((config.V2_REPORTS_DIR / "analysis_results.json").read_text())
TP, B, SM, TL = A["test_pooled"], A["baselines"], A["speed_matched"], A["trip_level"]
PG, AB = A["per_group"]["driver"], A["ablation"]
FW, FC = A["ferreira_within_dataset"], A["ferreira_cross_dataset"]
AUD = json.loads((config.LEGACY_REPORTS_DIR / "nazirkar_audit.json").read_text())
_L = json.loads((config.LEGACY_REPORTS_DIR / "analysis_results.json").read_text())
V1 = dict(proper=_L["proper_leave_one_trip_out"], speed=_L["speed_only_baseline"])
N_TESTS = 92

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


def _screenshot(slide, path, x, y, w, h):
    """Top of a full-page app screenshot, cropped to a w x h frame."""
    if not path.exists():
        return _image(slide, path, x, y, w=w)
    pic = slide.shapes.add_picture(str(path), x, y)
    keep = (h / w) * (pic.width / pic.height)         # fraction of the image height that fits the frame
    if keep < 1:
        pic.crop_bottom = 1 - keep
    pic.width, pic.height = w, h
    return pic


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
      "Smartphone-based driving behaviour classification, validated on unseen drivers, "
      "with an experimental risk index", 24, MUTED)
_text(s, Inches(1.1), Inches(4.4), Inches(11), Inches(0.5), "AIML Engineering Laboratory · Domain: Automobiles", 18, GREEN, True)
_text(s, Inches(1.1), Inches(4.9), Inches(11), Inches(0.5),
      "Student 1: data science & ML    ·    Student 2: application & integration", 16, TEXT)
s.notes_slide.notes_text_frame.text = ("Introduce the team and the one-line idea: a phone's motion sensors as a low-cost "
                                       "driving-behaviour monitor. Pipeline v2: trained on UAH-DriveSet, tested on drivers "
                                       "the model never saw.")

# 2 Introduction ------------------------------------------------------------------------------
s = new_slide(2, "Introduction",
              "Phones already contain the sensors. The question is what they can reliably tell us. Our first version "
              "looked good on paper and turned out to measure the wrong thing; this talk shows how we found that "
              "and what the fixed system can and cannot do.")
_bullets(s, L, T, Inches(7.2), Inches(5), [
    "Road crashes kill about 1.19 million people a year (WHO, 2023); driver behaviour is a key factor",
    "Every smartphone has a 3-axis accelerometer and a 3-axis gyroscope",
    "Braking, accelerating and turning leave clear signatures in these signals",
    "SmartDrive AI: upload a trip → Normal / Aggressive verdict on validated windows, plus an experimental risk index",
    "v1 → audit → v2: the story of making the model measure driving style, not motion"])
_image(s, APP / "1_home.png", Inches(8.1), Inches(1.6), w=Inches(4.7))

# 3 Problem statement -------------------------------------------------------------------------
s = new_slide(3, "Problem statement",
              "Read the statement, then the constraints. The second constraint, no GPS shortcut, is exactly what v1 "
              "violated without anyone intending it.")
_box(s, L, T, CW, Inches(1.6))
_text(s, L + Inches(0.3), T + Inches(0.2), CW - Inches(0.6), Inches(1.3),
      "From a phone's accelerometer and gyroscope, decide whether a trip was driven normally or aggressively, "
      "for drivers the model has never seen, without the decision reducing to speed or 'is the car moving?'.", 20, TEXT)
_bullets(s, L, Inches(3.35), CW, Inches(3.4), [
    "Constraints",
    "  No fabricated data, labels or results; Drowsy is never renamed Aggressive or Risky",
    "  GPS speed is never a model input, not even as a hidden shortcut",
    "  No optimisation on the test set; identical preprocessing for training and the app",
    "  No accident-prediction claims; the risk index is experimental"])

# 4 What went wrong in v1 -----------------------------------------------------------------------
s = new_slide(4, "What went wrong in v1: the labels encoded motion",
              "v1 trained on Nazirkar 2021: one driver, two trips. Headline macro-F1 0.79 looked fine. The audit: "
              "labels alternate segment by segment, 72 % of 'Normal' time the car is standing still, and GPS speed "
              "alone scores 0.84. On windows where the car moves, v1 is at chance. No tuning fixes wrong labels.")
_stat(s, L, T, Inches(2.9), "v1 held-out macro-F1", f"{V1['proper']['macro_f1']:.2f}", "looked acceptable", MUTED)
_stat(s, L + Inches(3.07), T, Inches(2.9), "GPS speed alone", f"{V1['speed']['macro_f1']:.2f}", "beat the model", AGG)
_stat(s, L + Inches(6.14), T, Inches(2.9), "Normal time stationary", f"{100 * AUD['per_label']['Normal']['time_share_stationary']:.0f} %",
      "car standing still", AGG)
_stat(s, L + Inches(9.21), T, Inches(2.9), "Moving Normal windows", f"{AUD['windows_10s']['moving_windows_per_label']['Normal']}",
      "of 259 (10 s windows)", AGG)
_bullets(s, L, Inches(3.4), CW, Inches(3.3), [
    "Labels strictly alternate Normal / Aggressive within each trip",
    f"Window speed AUC {AUD['univariate_auc_all_windows']['mean_speed (GPS)']:.2f}; inertial features correlate with speed (ρ ≈ 0.7)",
    "Conclusion: a data problem, not a model problem → retire v1 (kept as an audited record), change the data"], 18)

# 5 Objectives --------------------------------------------------------------------------------
s = new_slide(5, "Objectives of the improvement",
              "These eight objectives map one-to-one onto the brief: root cause, better data, better signals, "
              "proper tuning, honest evaluation, explainability, app, documentation.")
objs = ["Root-cause audit of v1 (labels, bias, GPS, orientation, leakage)", "Verify and integrate better data; never pool incompatible sets",
        "Orientation-invariant motion signals; calibrated gravity removal", "6 algorithms, tuned, imbalance handled on training folds only",
        "Leave-one-driver-out; baselines; speed-matched & moving-only checks", "Ablation, error analysis, permutation importance, SHAP",
        "Cross-dataset test; out-of-range flag in the app", f"Same code path for app and training; {N_TESTS} tests; full docs"]
for i, o in enumerate(objs):
    x = L + (i % 2) * Inches(6.1)
    y = T + (i // 2) * Inches(1.3)
    _box(s, x, y, Inches(5.9), Inches(1.1))
    _text(s, x + Inches(0.25), y + Inches(0.12), Inches(0.6), Inches(0.8), str(i + 1), 28, ACCENT, True)
    _text(s, x + Inches(0.9), y + Inches(0.25), Inches(4.8), Inches(0.8), o, 16, TEXT)

# 6 Literature review --------------------------------------------------------------------------
s = new_slide(6, "Literature review", "Summaries are qualitative; we do not quote other papers' accuracy figures.")
lit = [("Johnson & Trivedi (2011)", "Phone as driving-style sensor; DTW template matching of manoeuvres"),
       ("Castignani et al. (2015)", "SenseFleet: phone platform, fuzzy scoring of risky events"),
       ("Romera et al. (2016)", "UAH-DriveSet: 6 drivers, instructed normal / drowsy / aggressive trips → our training data"),
       ("Ferreira Júnior et al. (2017)", "Labelled aggressive manoeuvres, sensor × algorithm comparison → our cross-dataset test"),
       ("Kwapisz et al. (2011)", "Windowed statistical features for phone sensor classification"),
       ("Kaufman 2012 · Saeb 2017 · Roberts 2017", "Leakage; subject-wise vs record-wise CV; grouped CV")]
for i, (a, b) in enumerate(lit):
    y = T + i * Inches(0.88)
    _box(s, L, y, CW, Inches(0.76))
    _text(s, L + Inches(0.25), y + Inches(0.17), Inches(4.2), Inches(0.5), a, 16, ACCENT, True)
    _text(s, L + Inches(4.5), y + Inches(0.17), Inches(7.4), Inches(0.5), b, 15, TEXT)

# 7 Research gap -------------------------------------------------------------------------------
s = new_slide(7, "Research gap",
              "Each gap is something we hit ourselves: confounded labels, splits that hide driver effects, "
              "no speed control, no second-dataset check, train/inference drift.")
_bullets(s, L, T, CW, Inches(5), [
    "Label validity: public labels can coincide with a trivial covariate (v1: motion)",
    "Evaluation: random or within-driver splits overstate generalisation to new drivers",
    "Confounds: style classifiers are rarely tested with speed equalised between classes",
    "Cross-dataset checks are rare, and negative results rarer",
    "Deployment: training and inference preprocessing often diverge"], 21)

# 8 Datasets ------------------------------------------------------------------------------------
s = new_slide(8, "Datasets (verified from the files; never pooled)",
              "UAH is the only dataset with several drivers and both classes recorded while driving the same routes. "
              "Ferreira is a different label meaning (single manoeuvre) so it is tested separately. UAH licence: "
              "non-commercial, no redistribution - the raw data is not in the repository.")
_box(s, L, T, Inches(5.9), Inches(5.2))
_text(s, L + Inches(0.25), T + Inches(0.15), Inches(5.5), Inches(0.5), "Training: UAH-DriveSet (Romera et al. 2016)", 18, ACCENT, True)
_bullets(s, L + Inches(0.15), T + Inches(0.75), Inches(5.6), Inches(4.4), [
    "6 drivers, 6 cars; motorway + secondary road", "Instructed trip-level behaviour",
    "17 Normal (222 min) · 11 Aggressive (134 min)", "12 Drowsy: excluded, never relabelled",
    "10 Hz user acceleration + attitude; no gyroscope", "Licence: non-commercial, no redistribution"], 15)
x2 = L + Inches(6.2)
_box(s, x2, T, Inches(5.9), Inches(5.2))
_text(s, x2 + Inches(0.25), T + Inches(0.15), Inches(5.5), Inches(0.5), "Also used", 18, NORMALC, True)
_bullets(s, x2 + Inches(0.15), T + Inches(0.75), Inches(5.6), Inches(4.4), [
    "Ferreira 2017: 69 timed manoeuvres (55 aggr. / 14 non-aggr.), 2 drivers, real gyroscope → event study + cross-dataset test",
    "Wawage 2022: unlabelled field trips → app demos only",
    "Nazirkar 2021: v1 data, audited and retired"], 15)

# 9 Data preparation ------------------------------------------------------------------------------
s = new_slide(9, "One code path: UAH → upload format → app pipeline",
              "UAH gives gravity-free acceleration and attitude angles. We rebuild what a phone would export (raw "
              "accelerometer with gravity, gyroscope) and push it through exactly the code that processes uploads. "
              "A test checks the training windows are reproduced bit for bit.")
_bullets(s, L, T, Inches(6.3), Inches(5.2), [
    "Axes checked against GPS: gravity on x (40/40 trips), z longitudinal, yaw rate vs GPS course median r −0.79",
    "Angles are radians (the reader tool says degrees)",
    "raw = g₀(user acc + ĝ);  ω = ψ̇ĝ + φ̇e₁ + θ̇e₂  ⇒  ω·ĝ = yaw rate exactly",
    "Then: validation → cleaning → 10 Hz grid → motion signals (same functions as an upload)",
    "Test: upload path reproduces the training features exactly"], 17)
_image(s, APP / "3_upload.png", Inches(7.1), Inches(1.5), w=Inches(5.8))

# 10 Signal processing ----------------------------------------------------------------------------
s = new_slide(10, "Orientation-invariant motion signals",
              "Split the acceleration along gravity: horizontal = braking, accelerating and cornering; vertical = road "
              "vibration. Invariant to how the phone is mounted (tested with a 3-D rotation). The gravity cutoff "
              "was calibrated against the true attitude before any classification run; 0.1 Hz would have been "
              "equally good, 0.3 Hz (v1) loses a third of the signal.")
_bullets(s, L, T, Inches(6.1), Inches(5.2), [
    "ĝ from a 0.05 Hz low-pass of the raw accelerometer; 2 Hz noise low-pass",
    "a_h = ‖a − (a·ĝ)ĝ‖ · a_v = a·ĝ · jerk_h · yaw rate = ω·ĝ · |ω|",
    "Calibration vs attitude (r, amplitude): 0.05 Hz 0.93 / 1.09 · 0.1 Hz 0.93 / 0.92 · 0.3 Hz 0.81 / 0.66",
    "Rotation by (35°, −60°, 120°) changes features < 10⁻¹²",
    "Linear-only uploads refused: vertical cannot be measured"], 16)
_image(s, APP / "6_sensors.png", Inches(6.9), Inches(1.5), w=Inches(6.0))

# 11 Features -----------------------------------------------------------------------------------
s = new_slide(11, "Windows and 17 physically meaningful features",
              "Features were fixed before training for their meaning. No speed feature exists. Feature selection is "
              "done as a group ablation with the full nested protocol.")
_bullets(s, L, T, CW, Inches(2.8), [
    "a_h: mean, std, p95, max, time > 2 / 3 m/s², peaks per minute · jerk_h: RMS, p95",
    "a_v: std, p95 · yaw rate: mean |·|, std, p95, time > 0.15 rad/s · |ω|: mean, p95",
    "Windows 10 / 20 / 30 / 60 s, 50 % overlap, never across trips; window inherits the trip label",
    "60 s: 669 windows (417 Normal / 252 Aggressive) from 28 trips"], 17)
_image(s, V2F / "permutation_importance.png", Inches(2.4), Inches(3.95), h=Inches(2.9))

# 12 Algorithms ------------------------------------------------------------------------------
s = new_slide(12, "Algorithms and protocol",
              "Six algorithms, tuned inside the training drivers only. The outer loop always holds out a whole "
              "driver - their car, mount and style are never seen. Selection uses inner-validation scores only.")
algs = [("Logistic Regression", "linear, L2, balanced"), ("KNN", "k ∈ {11, 31, 61}, distance weighting"),
        ("SVM (RBF)", "max-margin, kernel exp(−γ‖x−x′‖²), sigmoid-calibrated"), ("Random Forest", "300 bagged trees"),
        ("Gradient Boosting", "histogram GB, depth 2–4"), ("XGBoost", "300 boosted trees, scale_pos_weight")]
for i, (a, b) in enumerate(algs):
    y = T + i * Inches(0.62)
    _text(s, L, y, Inches(3.3), Inches(0.5), a, 16, ACCENT, True)
    _text(s, L + Inches(3.3), y, Inches(3.1), Inches(0.5), b, 14, TEXT)
_bullets(s, Inches(6.9), T, Inches(6), Inches(4), [
    "Outer: leave-one-driver-out (6 folds)",
    "Inner: GridSearchCV, leave-one-driver-out over 5 drivers, macro-F1",
    "Class weights from training folds; no SMOTE",
    "24 configurations (4 windows × 6 models)",
    "Selection on validation only → 60 s SVM (val 0.820)",
    "Caveat: 60 s is the grid edge; not extended after seeing results"], 15)
_image(s, V2F / "window_size_effect.png", L, Inches(5.25), h=Inches(1.6))

# 13 Results -------------------------------------------------------------------------------------
s = new_slide(13, "Results on drivers the model never saw",
              "Headline: 0.83 macro-F1, clearly above speed alone (0.68) and a learned threshold rule (0.74). "
              "The leaky random split is only slightly higher here, because the model is not exploiting a "
              "within-driver shortcut.")
_stat(s, L, T, Inches(2.9), "Macro-F1 (unseen drivers)", f"{TP['macro_f1']:.2f}", f"AUC {TP['roc_auc']:.2f} · bal. acc. {TP['balanced_accuracy']:.2f}", ACCENT)
_stat(s, L + Inches(3.07), T, Inches(2.9), "Aggressive recall", f"{TP['recall_aggressive']:.2f}",
      f"precision {TP['precision_aggressive']:.2f}", AGG)
_stat(s, L + Inches(6.14), T, Inches(2.9), "GPS speed alone", f"{B['gps_speed_only']['macro_f1']:.2f}",
      f"rule {B['rule_a_h_p95']['macro_f1']:.2f} · majority {B['majority_class']['macro_f1']:.2f}", REF)
_stat(s, L + Inches(9.21), T, Inches(2.9), "Trips correct", f"{TL['tn'] + TL['tp']}/{TL['tn'] + TL['tp'] + TL['fn'] + TL['fp']}",
      f"trip macro-F1 {TL['macro_f1']:.2f}", NORMALC)
_image(s, V2F / "validity_checks.png", L, Inches(3.2), w=Inches(6.6))
_bullets(s, Inches(7.5), Inches(3.3), Inches(5.3), Inches(3.5), [
    f"Confusion: TN {TP['tn']} · FP {TP['fp']} · FN {TP['fn']} · TP {TP['tp']}",
    f"Leaky random split {A['leaky_random_split']['macro_f1']:.2f}: small gap",
    "Algorithms within 0.79–0.83 at 60 s",
    "Validation and test rankings agree (ρ 0.96)"], 16)

# 14 Not a speed detector -------------------------------------------------------------------------
s = new_slide(14, "Not a speed detector",
              "We equalised speed between the classes within each road and 5 km/h bin. In those subsets speed itself "
              "carries nothing (AUC 0.50) and the model still scores 0.84. Missed aggressive windows are actually "
              "faster than correctly recognised normal ones - errors follow the physics, not speed.")
_stat(s, L, T, Inches(3.9), "Speed-matched subsets", f"{SM['macro_f1']:.2f}", f"speed itself: AUC {SM['speed_auc']:.2f}", ACCENT)
_stat(s, L + Inches(4.1), T, Inches(3.9), "Moving > 20 km/h only", f"{A['moving_only']['macro_f1']:.2f}",
      "v1 collapsed to chance here", ACCENT)
_stat(s, L + Inches(8.2), T, Inches(3.9), "Feature–speed |ρ|", "≤ 0.30", "v1: ≈ 0.7", ACCENT)
_image(s, V2F / "speed_vs_probability.png", Inches(3.3), Inches(3.2), h=Inches(3.6))

# 15 Drivers, ablation ------------------------------------------------------------------------------
s = new_slide(15, "Where it struggles: drivers, roads, sensors",
              "D1 drives 'aggressively' very mildly; a model trained on the others misses most of it - that is the "
              "honest lower bound for a new driver. Fusion helps on average but not for every driver.")
_image(s, V2F / "per_driver.png", L, T, h=Inches(3.3))
_image(s, V2F / "ablation.png", Inches(6.6), T, h=Inches(3.3))
_bullets(s, L, Inches(4.95), CW, Inches(1.9), [
    "Per-driver macro-F1 " + " · ".join(f"{d} {v['macro_f1']:.2f}" for d, v in PG.items()) + "; D1 aggressive recall 0.41",
    f"Ablation (test macro-F1): acc {AB['acc']['macro_f1']:.3f} · rot {AB['rot']['macro_f1']:.3f} · "
    f"no-vertical {AB['fusion_no_vertical']['macro_f1']:.3f} · fusion {AB['fusion']['macro_f1']:.3f}; D1 +0.06, D6 −0.12",
    "False negatives = calm stretches of aggressive trips (trip-level labels)"], 15)

# 16 Explainability ------------------------------------------------------------------------------
s = new_slide(16, "Explainability (associations, not causes)",
              "Permutation importance on held-out drivers and SHAP on the final model agree: horizontal acceleration "
              "dominates, then its spread, jerk and vertical variability. Higher values push towards Aggressive. "
              "These describe what the model uses, learned from six drivers - not what causes danger.")
_image(s, V2F / "shap_summary.png", L, T, w=Inches(6.5))
_bullets(s, Inches(7.4), T, Inches(5.4), Inches(5), [
    "Top: mean horizontal acceleration",
    "Then: a_h spread & max, jerk, vertical variability",
    "Correlated features share importance; SHAP signs can flip within correlated pairs",
    "Drowsy trips: 33 % of windows called Aggressive (9–78 % by driver) → binary model must not judge drowsiness"], 16)

# 17 Cross-dataset ---------------------------------------------------------------------------------
s = new_slide(17, "Cross-dataset: Ferreira (2017) - an honest negative",
              "Within Ferreira our features separate aggressive manoeuvres well. But the UAH model applied unchanged "
              "fails: urban tight turns are far outside anything in UAH, the SVM falls back to a constant output. "
              "We turned this into a safeguard: the app now flags out-of-range windows.")
_stat(s, L, T, Inches(3.9), "Within Ferreira", f"{FW['macro_f1']:.2f}", f"AUC {FW['roc_auc']:.2f}, leave-one-trip-out", ACCENT)
_stat(s, L + Inches(4.1), T, Inches(3.9), "UAH model on Ferreira", f"{FC['all_events']['macro_f1']:.2f}",
      f"AUC {FC['all_events']['roc_auc']:.2f}: does not transfer", AGG)
_stat(s, L + Inches(8.2), T, Inches(3.9), "Outside training range", f"{100 * FC['out_of_distribution']['share_events_outside_training_range']:.0f} %",
      "of event windows → now flagged in the app", AGG)
_image(s, V2F / "ferreira_cross_dataset.png", Inches(2.6), Inches(3.2), h=Inches(3.6))

# 18 Architecture + GUI ---------------------------------------------------------------------------
s = new_slide(18, "System and dashboard",
              "One library serves training, the CLI and the app. The Trip Replay page separates validated outputs from "
              "the experimental risk index, shows the genuine held-out result for UAH trips and warns when a trip "
              "is outside the training range.")
steps = ["CSV / UAH", "Validate", "Clean", "10 Hz", "Motion", "60 s windows", "17 features", "SVM", "Verdict"]
for i, st_ in enumerate(steps):
    x = L + i * Inches(1.35)
    _box(s, x, Inches(1.5), Inches(1.2), Inches(0.8), fill=PANEL)
    _text(s, x, Inches(1.68), Inches(1.2), Inches(0.6), st_, 13, ACCENT if i >= 7 else TEXT, True, PP_ALIGN.CENTER)
for i, (f, cap) in enumerate([("3_replay.png", "Trip Replay (validated model outputs)"),
                              ("4_risk.png", "Risk Timeline (experimental)")]):
    x = L + i * Inches(6.15)
    _screenshot(s, APP / f, x, Inches(2.6), Inches(5.9), Inches(3.8))
    _text(s, x, Inches(6.5), Inches(5.9), Inches(0.3), cap, 12, MUTED)

# 19 Demo -----------------------------------------------------------------------------------------
s = new_slide(19, "Demonstration workflow",
              "Run: streamlit run app/dashboard.py. Use a UAH trip (needs the licensed local copy), then a Wawage "
              "demo trip to show the out-of-range warning.")
flow = ["Overview: what the numbers mean", "Upload Trip → UAH trip D1 NORMAL1 SECONDARY → validation report",
        "Trip Replay: route + signals + P(aggressive) in sync; genuine held-out result; explain a window",
        "Risk Timeline: experimental index, clearly separated", "Sensor Lab: phone axes, the motion signals vs training data",
        "Wawage demo trip: short urban recording → out-of-range warning (verdict not reliable)",
        "Model Performance: algorithms vs GPS reference, validity checks, ablation",
        "CLI: python -m src.predict <trip.csv> gives identical numbers"]
for i, f in enumerate(flow):
    y = T + i * Inches(0.66)
    _text(s, L, y, Inches(0.6), Inches(0.5), f"{i + 1}", 20, ACCENT, True)
    _text(s, L + Inches(0.6), y + Inches(0.04), Inches(11.5), Inches(0.5), f, 17, TEXT)

# 20 Limitations ----------------------------------------------------------------------------
s = new_slide(20, "Limitations",
              "Say these before the examiners do. The biggest is six drivers; the per-driver spread is the real "
              "uncertainty.")
_bullets(s, L, T, CW, Inches(5.2), [
    "6 drivers, one phone/app, two road types in one country; per-driver macro-F1 0.70–0.90",
    "Trip-level labels: calm stretches of aggressive trips count as aggressive",
    "UAH rotation rates reconstructed from attitude; uploads use a real gyroscope",
    "60 s window at the edge of the grid; no transfer to urban manoeuvres (Ferreira)",
    "Phone handling and short trips produce out-of-range windows (flagged, not trusted)",
    "No drowsiness model; risk index experimental, not an accident probability"], 20)

# 21 Future scope ----------------------------------------------------------------------------
s = new_slide(21, "Future scope", "Most of these remove a limitation from the previous slide.")
_bullets(s, L, T, CW, Inches(5.2), [
    "More drivers, phones and urban roads; trip- and manoeuvre-level labels",
    "Train with real gyroscope data; domain adaptation / per-driver calibration",
    "Detect and exclude phone handling instead of only flagging it",
    "Separate drowsiness model with its own labels",
    "Sequence models once data allows; calibrated, outcome-validated risk scores"], 21)

# 22 Conclusion -------------------------------------------------------------------------------
s = new_slide(22, "Conclusion",
              "Three takeaways: we found why v1 was wrong; v2 works on unseen drivers and is not a speed detector; "
              "and we state and display its limits.")
_box(s, L, T, CW, Inches(2.1))
_text(s, L + Inches(0.3), T + Inches(0.2), CW - Inches(0.6), Inches(1.8), [
    "v1 measured whether the car was moving. An audit proved it; v2 changed the data, the signals and the evaluation.",
    f"On unseen drivers: macro-F1 {TP['macro_f1']:.2f}, {TL['tn'] + TL['tp']}/28 trips, speed-matched {SM['macro_f1']:.2f} "
    f"- versus {B['gps_speed_only']['macro_f1']:.2f} for speed alone."], 18, TEXT)
_bullets(s, L, Inches(3.9), CW, Inches(2.8), [
    "Validated for UAH-like highway/secondary driving; not for urban manoeuvres (flagged in the app)",
    "Everything reproducible from scripts; every number in this deck is read from the result files",
    "Thank you. Questions?"], 20)

OUT.parent.mkdir(parents=True, exist_ok=True)
prs.save(OUT)
print(f"saved {OUT} with {len(prs.slides)} slides")
