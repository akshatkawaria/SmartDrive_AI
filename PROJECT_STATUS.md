# Project status

## Completed
- **Phase 0 – dataset acquisition and verification** (2026-12-04)
  - All 20 Mendeley archives downloaded and SHA-256-verified (`scripts/download_dataset.py`).
  - Paper (Data in Brief 41, 107992) read; inventory produced (`scripts/build_inventory.py` → `reports/dataset_inventory.csv`).
  - Findings: `reports/dataset_feasibility_report.md`. Plan: `reports/implementation_plan.md`.

## Blocked / awaiting decision
- **Label source.** The Mendeley dataset contains no Normal/Aggressive/Risky labels. A team decision is needed between options A/B/C in the plan.

## Known data issues (to be handled in Phase 2)
- 63–97 % exact-repeat rows; Daywise trips contain ~1–3 min of genuine signal each, in bursts.
- `Day-4S` and `Day-4E2` gyroscope files end with a truncated final line (corrected in Phase 1: not concatenated sessions); Day-4S gyro runs ~48 min past its accelerometer.
- `Day-2R`, `Day-6R` have no gyroscope file; `Day-1S` gyroscope covers 209 s; `Day-4E1` and `Driver-2` are near-empty.
- Gyroscope values indicate rad/s, not the documented °/s; this needs empirical confirmation.
- No driver/vehicle/phone mapping for any folder; all GPS files are empty.

## Pending
Phases 1–12 (see the plan).
