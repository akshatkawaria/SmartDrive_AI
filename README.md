# SmartDrive AI

Smartphone-based driving behaviour classification and risk analysis using accelerometer and gyroscope sensors (AIML Engineering Laboratory project, Automobiles domain).

**Status:** Phase 0 complete (dataset verification). See [`PROJECT_STATUS.md`](PROJECT_STATUS.md), [`reports/dataset_feasibility_report.md`](reports/dataset_feasibility_report.md) and [`reports/implementation_plan.md`](reports/implementation_plan.md).

## Get the dataset
Requires `curl` and `unar` (or `p7zip-full`).

```bash
python scripts/download_dataset.py
python scripts/build_inventory.py
```

Dataset: Wawage, P. (2022). *Driver Behavior Detection Using Smartphone – Dataset*, v2. Mendeley Data. doi:10.17632/9vr83n7z5j.2. Licence CC BY 4.0.
