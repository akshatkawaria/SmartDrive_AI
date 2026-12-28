# SmartDrive AI

SmartDrive AI is an academic prototype for smartphone-based driving behaviour analysis. It validates accelerometer and gyroscope recordings, derives orientation-invariant motion signals and classifies 60-second windows as **Normal** or **Aggressive**. A trip verdict uses the mean aggressive probability across windows. The experimental time-based risk index is reported separately; it is **not an accident probability**.

## Architecture

The application now uses a React, TypeScript and Vite frontend with a FastAPI backend. The backend calls the existing `src.predict` inference path used by the command-line tool. Model weights, preprocessing, feature definitions, thresholds and risk calculations remain the original deployed pipeline. The trained RBF-SVM bundle is `models/smartdrive_model.joblib`.

```text
Browser → Nginx / React frontend → FastAPI → src.predict → trained model bundle
```

The interface includes Dashboard, Analyse Trip, Trip Insights, Model & Project and Live Drive. GPS supports display, distance and time matching only. The classifier receives motion data alone.

## Quick start with Docker

Install Docker Desktop with Docker Compose enabled. From the repository root:

```bash
docker compose up --build
```

Open [http://localhost:8000](http://localhost:8000). The model and included demo recordings are copied into the backend image. Raw private datasets and notebooks are excluded. To change the host port or upload limit, copy `.env.example` to `.env` and edit `APP_PORT` or `MAX_UPLOAD_BYTES`.

If the port is busy, set `APP_PORT=8018` in `.env` and open http://localhost:8018. Stop the services with `docker compose down`.

### Optional licensed data

**Private phone demo.** Open your private Render bookmark to go straight to the 28 trip replays. Choose a trip and tap **View GPS replay**. The browser uses the URL fragment to unlock simplified, sampled route diagrams. They contain only canvas positions, elapsed times and breaks in the trace. The saved model output is unchanged. Anyone with the complete link or QR can view the diagrams. Keep both private, including screenshots and browser history. The ordinary public URL has no unlock key.

The one-time local builder `node scripts/prepare_private_demo.mjs` reads the private route file described below. It writes an encrypted asset and a separate local link in the ignored dataset directory. Existing deployments already have an asset. Do not regenerate it for a routine build, and never commit the link.

For a phone demo, run `python -m scripts.prepare_uah_routes` on the computer with your licensed dataset. Copy **only to your own device** the private file `data/raw/uah_driveset/SmartDrive-UAH.json`. Keep it out of Git and web hosting. In the hosted app, select **Analyse Trip → UAH-DriveSet → Add GPS from this device**, choose the file, then select a trip and **View GPS replay**. Alternatively, select a single original `RAW_GPS.txt` and the browser will select the matching trip. The route stays in tab memory until refresh. The frontend verifies the file against a fingerprint and aligns the first fix to motion time. No route coordinates go to the server or model.

When the API has no licensed trips, **Analyse Trip → UAH-DriveSet** offers 28 saved prediction replays. The static site loads them on demand, including on Render. Each replay shows the instructed behaviour and the deployed model’s output on training drivers. Use Model & Project for held-out results. The public replays exclude sensor readings, GPS, original file names and feature vectors. See Romera et al., [UAH-DriveSet](https://www.robesafe.es/personal/eduardo.romera/uah-driveset/).

Run `python -m scripts.export_uah_replays` with the licensed copy and pinned model dependencies to regenerate the public file after a model update. Keep raw data out of Git and Render. Local installations with licensed data retain full analysis and route replay.

Place your licensed copy under `data/raw/uah_driveset/UAH-DRIVESET-v1/D1/...` with the original driver folders. Compose mounts the parent directory read-only. No raw dataset enters an image. Without it, demos and both upload formats still work. Replaying these training trips uses the deployed model. Only the saved evaluation reports show held-out performance.

## Live Drive on iPhone and Android

**Analyse Trip** processes an existing recording. **Live Drive** captures new readings in a foreground browser tab and saves them on the server. Use a current version of Safari on iPhone or Chrome on Android. A compatible phone must provide both motion streams and location. Keep the screen unlocked and the tab visible.

On **iPhone**, open [SmartDrive](https://smartdrive-ai-1.onrender.com/) directly in Safari. While parked, choose **Live Drive → Start Drive** and allow Motion & Orientation, then location. Wait for both motion sensors and a fresh location fix. If you deny access, check the site's permissions and reopen it in Safari. Recording does not start without usable readings. The iPhone path has automated test coverage and still needs physical-device validation.

### Try a real recording

1. Open the HTTPS site on your phone. For an optional local Android test, run Docker and install Android Platform Tools. Connect a USB cable with USB debugging enabled and authorise the computer. With port 8018, run `adb reverse tcp:8018 tcp:8018` and open `http://localhost:8018` in Android Chrome. For the default port use 8000 in all three places. See [Android port forwarding](https://developer.android.com/develop/ui/views/layout/webapps/access-local-server).
2. For an untethered drive, provide a trusted HTTPS origin that serves both the frontend and /api and stays reachable throughout the drive. Plain HTTP on a LAN IP is unsuitable for secure browser APIs. Compose listens on computer loopback by default. Keep this personal prototype behind private access controls.
3. While parked, mount the phone firmly in one orientation. Open **Live Drive**, tap **Start Drive**, and allow motion sensors and precise location. Recording requires a fresh location and readings from both sensors at an adequate rate. If blocked, check phone location settings and browser site permissions.
4. Leave the screen unlocked and the tab visible. Have a passenger operate the interface while moving. Allow at least two minutes of continuous readings to check overlapping windows. A stationary test checks capture and timing only.
5. Once parked, tap **End Drive**. Select a timeline window to highlight its route points. Select a route point to check the windows covering that time. Reopen the report from **Saved drives** in the same browser and origin. Delete test trips when finished.

### Data flow and interpretation

- When the separate sensor APIs are unavailable, Safari uses [DeviceMotionEvent permission](https://developer.mozilla.org/en-US/docs/Web/API/DeviceMotionEvent/requestPermission_static) directly from the button tap. The browser sets the event rate. The recorder keeps acceleration including gravity and converts rotation rates from degrees to radians per second using [WebKit's iOS axis order](https://github.com/WebKit/WebKit/blob/main/Source/WebCore/platform/ios/DeviceMotionClientIOS.mm). Each pair shares the event timestamp. The 20 Hz request below applies only to the separate sensor APIs.

- The browser requests 20 Hz in device axes, with acceleration including gravity in m/s² and angular velocity in rad/s. Motion timestamps use the browser performance origin or Unix time when available. If Android supplies a different clock, both sensors share one offset estimated from the first callback. This preserves sample intervals, though callback delay can shift the alignment slightly. Location uses the browser fix timestamp, which may come from fused positioning. Both are converted to seconds since the same start time, independent of network arrival.
- If an older phone tab has a queued batch with out-of-range motion timestamps, tap **Retry save** before refreshing. When the original clock cannot be aligned, the server preserves the motion time origin and relative samples separately from GPS and withholds predictions. Reload after saving to get the updated recorder.
- Every two seconds or so, the browser sends a numbered HTTP batch. Each response acknowledges delivery and returns available updates. Retries reuse the sequence number. FastAPI validates readings, orders samples within each batch and discards stale or duplicate samples. Synchronous workers perform inference off the event loop. SQLite serialises writes, so this design targets one active driver.
- The existing synchronisation and preprocessing pipeline builds a 10 Hz grid. The first complete window requires 600 samples. Subsequent windows advance by 300 samples. Gaps can delay or interrupt predictions. The server reprocesses available history and issues each eligible start once through `src.predict`. Ending a drive runs the full recording through the pipeline again. Filtering uses neighbouring readings, so later samples can change earlier results. Both issued and final windows are retained.
- Each prediction describes a whole minute. A point at time t belongs to every window with start ≤ t < end. The two timeline rows show overlaps. Boundaries do not locate a manoeuvre. Grey marks unreliable windows and gaps have no prediction. Low confidence flags inputs outside the training range. The displayed probability is for the aggressive class. Covered-time shares use the existing trip summary to avoid double-counting overlap.
- Distance sums adjacent location fixes at most 10 seconds apart with reported accuracy within 50 m at both ends. Drift can add distance and gaps can omit it. Missing fixes never generate a fictional route. OpenStreetMap tile requests can reveal the viewed area to the tile provider.
- The model was evaluated on recorded trips from a small driver population. Live phone accuracy and mounting conditions remain unvalidated. See the model limitations below.

### Storage and interruptions

SQLite stores compressed batches, locations, timestamps and reports in `data/live/trips.sqlite3` (override with `LIVE_DB`). Compose uses the persistent `drive-data` volume. A random browser key in local storage scopes access. Clearing site data loses that access. The database contains sensitive travel history in unencrypted form. The browser key is insufficient for a public multi-user service. Starting a drive prunes trips older than 30 days. Use **Delete** for earlier removal.

Live Drive requests a screen wake lock while recording and renews it when you return. Switching apps or locking the phone keeps the same drive open if the browser retains the tab. The phone can pause motion and GPS while hidden. Missing samples cannot be recovered. Keep Live Drive visible for continuous capture. Tap **End Drive** when parked. The one-hour limit still applies. Pending batches are held in memory during connection loss. A reload or forced close can lose unsent data. Open an interrupted drive to finalise only its saved batches.

## Local development

Use Python 3.13 and Node.js 20+.

Start the API from the repository root:

```bash
python -m pip install -r requirements.txt
uvicorn backend.app.main:app --reload --port 8000
```

In another terminal:

```bash
cd frontend
npm ci
npm run dev
```

Open the Vite address shown in the terminal. The Vite development server proxies `/api` to port 8000. Build the production frontend with `npm run build`.

## API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | API and model availability |
| GET | `/api/model-info` | Deployed model version and metrics |
| POST | `/api/analyze/demo` | Analyse an included demo (`name` query field: Driver-1, Driver-4 or Driver-6) |
| POST | `/api/analyze/upload` | Analyse a single CSV (`file`, optional `gyro_unit` form field) |
| POST | `/api/analyze/sensor-record` | Analyse `accelerometer` and `gyroscope` CSV files |
| GET | `/api/uah/trips` | List eligible trips in the licensed local copy |
| POST | `/api/analyze/uah/{trip_id}` | Analyse an eligible recording and attach display-only GPS when available |
| GET | `/api/results/{trip_id}` | Read a result held in the current backend process memory |
| POST | `/api/live/trips` | Start with `started_ms` in Unix milliseconds |
| GET | `/api/live/trips` | List up to 30 recent drives, including interrupted drives |
| POST | `/api/live/trips/{id}/batches` | Send `seq` starting at 1, `elapsed` in seconds, `acc` and `gyro` arrays of {t,x,y,z} and `gps` array of {t,lat,lon,accuracy}. All t values are elapsed seconds |
| POST | `/api/live/trips/{id}/end` | Submit `elapsed` and retrieve the final report |
| GET | `/api/live/trips/{id}` | Load a saved drive |
| DELETE | `/api/live/trips/{id}` | Remove a drive and its batches |

Live endpoints require the same `X-Drive-Key` header (64 random lowercase hexadecimal characters) for the lifetime of the browser history. Repeating an acknowledged sequence is safe. A missing sequence returns HTTP 409.

The API accepts multipart uploads and automatically cleans up temporary upload files. A result contains its ID, source, model version, CLI summary, windows, coverage intervals, descriptive markers, warnings and sampled motion signals. The browser keeps eight results until refresh. Anyone with a result ID can retrieve it until the process restarts or 16 newer results displace it. Compose binds to loopback for local use. The default per-file limit is 25 MiB. Nginx also limits the entire multipart request to 52 MiB. Errors return a readable message without internal tracebacks.

### Sensor Analysis Lab

Open Trip Insights → Trip replay → Sensor Analysis Lab. Choose a signal and drag the replay slider. The cursor uses the recording clock, with gaps between continuous segments. The chart shows sampled, filtered phone axes (gravity removed from acceleration) and the five v2 motion signals. UAH axes are reconstructed from acceleration and attitude. The API adds the six axes and segment ID to `signals` and distinguishes the driver's instruction from the model output in `provenance`.

## Supported input

A single CSV needs `time_s, acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z`; common aliases are accepted. Time is in seconds, acceleration is raw m/s² including gravity, and gyroscope values are selectable as rad/s or deg/s. At least one 60-second gap-free window is needed; several minutes are recommended. Linear-only acceleration is refused because pipeline v2 needs gravity to estimate vertical and horizontal motion.

Sensor Record uploads use separate `Accelerometer.csv` and `Gyroscope.csv` files with `Timestamp, Milliseconds, X, Y, Z` columns. The demo recordings are unlabelled Wawage examples and should not be treated as validated results.

## Model results and limitations

Nested leave-one-driver-out evaluation on UAH-DriveSet (six drivers) reports macro-F1 **0.832**, balanced accuracy **0.824**, ROC-AUC **0.863**, and aggressive recall **0.734**. Trip-level accuracy was **26/28**. Evaluation details and technical figures are in `reports/v2/` and the research report.

The model was evaluated on motorway and secondary roads, not urban manoeuvres. Out-of-training-range inputs are flagged. Labels apply to whole instructed trips, so individual calm windows in an aggressive trip can be classified aggressive. Drowsy trips were excluded; SmartDrive AI does not detect drowsiness or predict accidents. The risk index is experimental and separate from the model classification.

## Datasets and licences

- **UAH-DriveSet:** primary training and evaluation dataset; non-commercial research/teaching licence; raw dataset is not redistributed.
- **Ferreira (2017):** separate cross-dataset evaluation; not pooled with UAH data.
- **Zenodo Driving Events:** separate seven-class event study under CC BY 4.0; labels are incompatible with the primary task.
- **Wawage:** unlabelled demo recordings under CC BY 4.0.
- **Nazirkar:** retired v1 dataset retained for audit history under CC BY 4.0.

The datasets were not pooled because their labels and recording conditions differ. See `reports/dataset_documentation.md` for references and dataset details. Source code is MIT licensed; dataset terms remain with their owners.

## Project layout

- `frontend/src/` contains the React views, live recorder, replay, API client, TypeScript types and Tailwind styles. Nginx serves the Vite build.
- `backend/app/` contains FastAPI routes and replay presentation helpers. The root Dockerfile installs only inference dependencies.
- `src/` contains the shared Python pipeline, experiments and CLI. `models/` contains the trained bundle and model card.
- `data/demo/` contains Wawage recordings. `reports/v2/` holds the evaluation figures. `tests/` covers scientific functions and API integration.

## CLI and reproduction

```bash
python -m src.predict data/demo/wawage_driver-1.csv --out windows.csv
```

The classifier uses 17 features from horizontal acceleration, vertical acceleration, horizontal jerk, yaw rate and total rotation. Each 60-second window overlaps the next by 50%. A mean probability of at least 0.5 yields Aggressive. More than 25% of windows outside the training range triggers a reliability warning. The experimental index counts each covered sample once using the mean probability of its covering windows.

See [methodology](reports/methodology.md) for the research workflow and [dataset documentation](reports/dataset_documentation.md) for access terms. Wawage and Deshpande (2022) provided the [unlabelled recordings](https://doi.org/10.17632/9vr83n7z5j.2). The archived Nazirkar audit explains the retirement of v1.

## Tests

```bash
python -m pytest
```

With Docker running, exercise Live Drive using the included unlabelled Wawage recording without GPS. Adjust the port to match your installation. This checks the server path only. Use the Android steps above for device verification.

```bash
python scripts/check_live.py --url http://127.0.0.1:8018
```

Frontend tests and build (use Node 22.13+ for TypeScript test loading)

```bash
cd frontend
npm ci
npm test
npx tsc -p .
npm run build
```

## Migration

The former eight-page Streamlit dashboard was removed and consolidated into four React sections. FastAPI now exposes inference endpoints and calls the original Python prediction functions directly. Scientific tests and the command-line inference module remain; frontend requests do not duplicate preprocessing or feature engineering.

## Screenshots

![Dashboard](reports/figures/web/dashboard-1366.png)

[Analyse Trip](reports/figures/web/analyse-1366.png) · [Sensor Analysis Lab](reports/figures/web/sensors-1366.png) · [Model and Project](reports/figures/web/model-1366.png) · [Mobile insights](reports/figures/web/insights-390.png)

![Unlabelled demo with reliability warnings and replay](reports/figures/web/insights-1366.png)

To repeat the browser checks with the app running, install Python Playwright and its Chromium browser, then run `python scripts/screenshot_app.py`. Set `APP_URL` for a different port or `BROWSER_CHANNEL=chrome` to use installed Chrome. Historical captures remain in `reports/figures/app/`.

## Team

Advik Aggarwal, Akshat Kawaria and Aditya Behal · Department of CSE, RV College of Engineering · AIML Experiential Learning (AI253IA), guided by Prof. Savitri Kulkarni.
