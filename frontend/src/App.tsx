import { lazy, Suspense } from "react";
const LiveDrive = lazy(() => import("./live/LiveDrive"));
const UahReplay = lazy(() => import("./UahReplay"));
import MotionLab from "./MotionLab";
import { WindowLab } from "./WindowView";
import Replay, { clock } from "./Replay";
import { apiUrl, catalog, licensed } from "./api";
import { useEffect, useState } from "react";
import {
  LayoutGrid,
  FileUp,
  ArrowRight,
  CarFront,
  ChartNoAxesColumn,
  Check,
  ChevronDown,
  Gauge,
  Info,
  LoaderCircle,
  Radio,
  RotateCcw,
  ShieldAlert,
  Upload,
} from "lucide-react";
import { demo, health, upload } from "./api";
import type { Trip } from "./types";
import type { Routes } from "./uahRoutes";
import { demoMode } from "./privateDemo";

type Page =
  | "Live Drive"
  | "Dashboard"
  | "Analyse Trip"
  | "Trip Insights"
  | "Model & Project";
const nav: Page[] = [
  "Dashboard",
  "Live Drive",
  "Analyse Trip",
  "Trip Insights",
  "Model & Project",
];
export default function App() {
  const [recording, lock] = useState(false);
  const [routes, setRoutes] = useState<Routes>(() => new Map());
  const [page, setPage] = useState<Page>(demoMode ? "Analyse Trip" : "Dashboard"),
    [trip, setTrip] = useState<Trip | null>(null),
    [status, setStatus] = useState("Checking model…"),
    [busy, setBusy] = useState(false),
    [error, setError] = useState(""),
    [method, setMethod] = useState(demoMode ? "UAH-DriveSet" : "Demo trip"),
    [gyro, setGyro] = useState("rad/s"),
    [sub, setSub] = useState("Model Performance");
  const [recent, history] = useState<Trip[]>([]),
    [uah, list] = useState<string[]>([]),
    [record, choose] = useState("");
  useEffect(() => {
    window.scrollTo(0, 0);
  }, [page]);
  useEffect(() => {
    catalog()
      .then((c) => list(c.trips.map((t) => t.trip_id)))
      .catch(() => list([]));
    health()
      .then((h) =>
        setStatus(
          h.model_available ? `Model ready · ${h.model}` : "Model unavailable",
        ),
      )
      .catch(() => setStatus("API unavailable"));
  }, []);
  const run = async (fn: () => Promise<Trip>) => {
    setBusy(true);
    setError("");
    try {
      const t = await fn();
      history((r) => [t, ...r].slice(0, 8));
      setTrip(t);
      setPage("Trip Insights");
    } catch (e) {
      setError(
        e instanceof Error
          ? e.message
          : "Analysis failed. Please check the files and try again.",
      );
    } finally {
      setBusy(false);
    }
  };
  const analyzeFiles = (form: HTMLFormElement) => {
    const data = new FormData(form);
    data.set("gyro_unit", gyro);
    return run(() =>
      upload(method === "Sensor Record" ? "sensor-record" : "upload", data),
    );
  };
  const [open, menu] = useState(false);
  const ready = status.includes("ready");
  const latest = recent[0];
  const navigate = (target: Page) => {
    if (recording || busy) return;
    menu(false);
    setPage(target);
  };
  return (
    <div className="shell">
      <aside className="sidebar">
        <div className="brand">
          <button onClick={() => navigate("Dashboard")}>SmartDrive AI</button>
          <button
            className="secondary mobile"
            aria-expanded={open}
            aria-controls="navigation"
            onClick={() => menu(!open)}
          >
            Menu
          </button>
        </div>
        <nav
          id="navigation"
          aria-label="App"
          className={open ? "expanded" : ""}
        >
          {nav.map((n, i) => (
            <button
              disabled={recording || busy}
              aria-current={page === n ? "page" : undefined}
              key={n}
              onClick={() => navigate(n)}
            >
              {
                [
                  <LayoutGrid />,
                  <CarFront />,
                  <Upload />,
                  <Gauge />,
                  <ChartNoAxesColumn />,
                ][i]
              }
              {n}
            </button>
          ))}
        </nav>
        <div className="side-note">
          Driving behaviour analysis from smartphone sensors
        </div>
      </aside>
      <main className="main">
        <header className="topbar">
          <span className="context">
            Current session{" "}
            <b>
              {recent.length} {recent.length === 1 ? "trip" : "trips"}
            </b>
          </span>
          <div className="statuses">
            <span
              className={
                "chip " +
                (status.startsWith("Checking")
                  ? ""
                  : status.startsWith("API")
                    ? "bad"
                    : "ok")
              }
            >
              {status.startsWith("Checking")
                ? "Connecting"
                : status.startsWith("API")
                  ? "API offline"
                  : "API up"}
            </span>
            <span
              className={
                "chip status-pill " +
                (ready ? "ok" : status.startsWith("Checking") ? "" : "bad")
              }
            >
              {ready
                ? "Model ready"
                : status.startsWith("Checking")
                  ? "Checking model"
                  : "Model unavailable"}
            </span>
            <button
              className="secondary"
              disabled={recording || busy}
              onClick={() => {
                setSub("Model Performance");
                navigate("Model & Project");
              }}
            >
              RBF-SVM <span>Pipeline v2</span>
            </button>
          </div>
        </header>
        <div className="content">
          {page === "Live Drive" && (
            <Suspense fallback={<p>Loading Live Drive…</p>}>
              <LiveDrive lock={lock} />
            </Suspense>
          )}
          {page === "Dashboard" && (
            <>
              <h1>Dashboard</h1>
              <p className="lead">
                How was the car driven? SmartDrive uses phone motion to classify
                a trip as normal or aggressive.
              </p>
              <div className="overview">
                <article>
                  <span>
                    <i className={ready ? "online" : ""} />
                    Analysis status
                  </span>
                  <strong>{ready ? "Ready to analyse" : status}</strong>
                  <small>Accelerometer and gyroscope</small>
                </article>
                <article>
                  <span>
                    <i
                      className={
                        latest
                          ? latest.prediction === "Normal"
                            ? "online"
                            : "attention"
                          : ""
                      }
                    />
                    Latest trip
                  </span>
                  <strong>
                    {latest ? latest.prediction + " driving" : "No trip yet"}
                  </strong>
                  <small>
                    {latest
                      ? latest.name
                      : "Analyse a demo or upload a recording"}
                  </small>
                </article>
                <article>
                  <span>
                    <i />
                    Trip duration
                  </span>
                  <strong className="measured">
                    {latest ? clock(latest.summary.trip_duration_s) : "—"}
                  </strong>
                  <small>
                    {latest
                      ? latest.summary.n_windows + " windows analysed"
                      : "Waiting for a recording"}
                  </small>
                </article>
                <article>
                  <span>
                    <i className="reference" />
                    Validated performance
                  </span>
                  <strong className="measured">
                    26 <em>of 28</em>
                  </strong>
                  <small>Trips correct on unseen drivers</small>
                </article>
              </div>
              {latest?.warnings.length > 0 && (
                <div className="warning">
                  <ShieldAlert size={18} />
                  <div>
                    <b>Latest trip · Check reliability</b>
                    <p>{latest.warnings[0]}</p>
                  </div>
                </div>
              )}
              <div className="section-title">
                {latest ? "Latest analysis" : "Trip analysis"}
              </div>
              <section className="actionPanel">
                <div>
                  <span className="chip">
                    {latest ? "Session result" : "Sensor recording"}
                  </span>
                  <h2>{latest ? latest.name : "Analyse a new trip"}</h2>
                  <p>
                    {latest
                      ? "Review the prediction, replay and reliability warnings."
                      : "Try a demo or upload your phone recording."}
                  </p>
                </div>
                <div className="actions">
                  {latest && (
                    <button
                      className="secondary"
                      onClick={() => {
                        setTrip(latest);
                        navigate("Trip Insights");
                      }}
                    >
                      Open insights
                    </button>
                  )}
                  <button
                    className="primary"
                    onClick={() => navigate("Analyse Trip")}
                  >
                    Analyse New Trip
                  </button>
                </div>
              </section>
              <div className="section-title">
                Driving simulator <span>Illustration only</span>
              </div>
              <MotionLab />
              <div className="section-title">How SmartDrive works</div>
              <div className="steps">
                {[
                  [
                    "Record",
                    "The accelerometer senses movement. The gyroscope senses rotation.",
                  ],
                  ["Validate", "Check for gaps and remove gravity."],
                  ["Classify", "The RBF-SVM checks one minute at a time."],
                  ["Review", "See the overall result and replay the trip."],
                ].map(([label, body], i) => (
                  <article key={label}>
                    <span className="measured">{i + 1}</span>
                    <h3>{label}</h3>
                    <p>{body}</p>
                  </article>
                ))}
              </div>
              {recent.length > 0 && (
                <div className="section-title">Recent trips</div>
              )}
              {recent.map((item, index) => (
                <div key={item.trip_id} className="latest">
                  <div>
                    <span className="eyebrow">
                      {index === 0 ? "LATEST ANALYSED TRIP" : "THIS SESSION"}
                    </span>
                    <h3>
                      {item.name} · {clock(item.summary.trip_duration_s)}
                    </h3>
                  </div>
                  <div className="latest-right">
                    <b
                      className={
                        item.prediction === "Aggressive"
                          ? "aggressive"
                          : "normal"
                      }
                    >
                      {item.prediction} Driving
                    </b>
                    <button
                      className="text-btn"
                      onClick={() => {
                        setTrip(item);
                        setPage("Trip Insights");
                      }}
                    >
                      Open insights <ArrowRight size={15} />
                    </button>
                  </div>
                </div>
              ))}
            </>
          )}
          {page === "Analyse Trip" && (
            <>
              <h1>Analyse Trip</h1>
              <p className="lead">
                Choose a recording source, add the sensor data and review the
                model’s result.
              </p>
              <div className="method-tabs">
                {[
                  "Demo trip",
                  "Single CSV",
                  "Sensor Record",
                  "UAH-DriveSet",
                ].map((x) => (
                  <button
                    className={method === x ? "selected" : ""}
                    disabled={busy}
                    onClick={() => {
                      choose("");
                      setMethod(x);
                      setError("");
                    }}
                    key={x}
                  >
                    {x}
                  </button>
                ))}
              </div>
              {error && (
                <div role="alert" className="error">
                  <ShieldAlert size={18} />
                  {error}
                </div>
              )}
              {method === "UAH-DriveSet" ? (
                <div className="upload-panel">
                  {uah.length && !demoMode ? (
                    <>
                      <h2>Licensed UAH-DriveSet trips</h2>
                      <p>
                        Names include the instructed behaviour. Results use the
                        deployed model fitted on these drivers. Use Model
                        Performance for held-out scores.
                      </p>
                      <select
                        aria-label="Licensed trip"
                        value={record || uah[0]}
                        onChange={(e) => choose(e.target.value)}
                      >
                        {uah.map((id) => (
                          <option key={id}>{id}</option>
                        ))}
                      </select>
                      <button
                        className="primary full"
                        disabled={busy}
                        onClick={() => run(() => licensed(record || uah[0]))}
                      >
                        {busy ? "Analysing…" : "Analyse Trip"}
                      </button>
                    </>
                  ) : (
                    <Suspense fallback={<p>Loading trip replays…</p>}>
                      <UahReplay routes={routes} setRoutes={setRoutes} open={(trip) => run(async () => trip)} />
                    </Suspense>
                  )}
                </div>
              ) : method === "Demo trip" ? (
                <div className="upload-panel">
                  <div className="upload-icon">
                    <CarFront />
                  </div>
                  <h2>Try an included demo recording</h2>
                  <p>
                    Unlabelled Wawage smartphone data. Treat the result as a
                    demonstration; it is not validated driving behaviour.
                  </p>
                  <label className="field-label" htmlFor="demoName">
                    RECORDING
                  </label>
                  <select id="demoName">
                    <option>
                      Field session Driver-1 (Wawage 2022, unlabelled)
                    </option>
                    <option>
                      Field session Driver-4 (Wawage 2022, unlabelled)
                    </option>
                    <option>
                      Field session Driver-6 (Wawage 2022, unlabelled)
                    </option>
                  </select>
                  <button
                    className="primary full"
                    disabled={busy}
                    onClick={() =>
                      run(() =>
                        demo(
                          (
                            document.getElementById(
                              "demoName",
                            ) as HTMLSelectElement
                          ).value,
                        ),
                      )
                    }
                  >
                    {busy ? (
                      <>
                        <LoaderCircle className="spin" /> Analysing trip…
                      </>
                    ) : (
                      <>
                        Analyse demo trip <ArrowRight size={17} />
                      </>
                    )}
                  </button>
                </div>
              ) : (
                <form
                  key={method}
                  className="upload-panel"
                  onDragOver={(e) => e.preventDefault()}
                  onDrop={(e) => {
                    e.preventDefault();
                    const input = (e.target as HTMLElement)
                      .closest("label")
                      ?.querySelector("input");
                    if (input && e.dataTransfer.files.length === 1) {
                      input.files = e.dataTransfer.files;
                      setError("");
                    } else
                      setError("Drop one CSV into each matching file area.");
                  }}
                  onSubmit={(e) => {
                    e.preventDefault();
                    analyzeFiles(e.currentTarget);
                  }}
                >
                  <div className="upload-icon">
                    <Upload />
                  </div>
                  <h2>
                    {method === "Single CSV"
                      ? "Upload a sensor CSV"
                      : "Upload Sensor Record files"}
                  </h2>
                  <p>
                    Raw accelerometer data including gravity and gyroscope data
                    are required. Use a fixed phone mount. Linear-only
                    acceleration is refused. Default limit is 25 MiB per CSV.
                  </p>
                  {method === "Single CSV" ? (
                    <label className="dropzone">
                      <FileUp size={22} />
                      <b>Drop or choose a CSV recording</b>
                      <small>
                        time_s, acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z
                      </small>
                      <input
                        required
                        type="file"
                        name="file"
                        accept=".csv,text/csv"
                      />
                    </label>
                  ) : (
                    <div className="two-files">
                      <label className="file-box">
                        <Radio />
                        Accelerometer CSV
                        <input
                          required
                          type="file"
                          name="accelerometer"
                          accept=".csv,text/csv"
                        />
                      </label>
                      <label className="file-box">
                        <RotateCcw />
                        Gyroscope CSV
                        <input
                          required
                          type="file"
                          name="gyroscope"
                          accept=".csv,text/csv"
                        />
                      </label>
                    </div>
                  )}
                  <div className="form-row">
                    <label>
                      <span className="field-label">GYROSCOPE UNITS</span>
                      <select
                        value={gyro}
                        onChange={(e) => setGyro(e.target.value)}
                      >
                        <option>rad/s</option>
                        <option>deg/s</option>
                      </select>
                    </label>
                    <div className="info-note">
                      <Info size={16} />
                      <span>
                        Time in seconds, acceleration in m/s². Record at 10 Hz
                        or faster for at least 60 seconds of gap-free data.
                        Sensor Record columns: Timestamp, Milliseconds, X, Y, Z.
                      </span>
                    </div>
                  </div>
                  <button className="primary full" disabled={busy}>
                    {busy ? (
                      <>
                        <LoaderCircle className="spin" /> Analysing trip…
                      </>
                    ) : (
                      <>
                        Analyse trip <ArrowRight size={17} />
                      </>
                    )}
                  </button>
                </form>
              )}
              <div className="upload-foot">
                <Check size={16} /> Uploads are processed temporarily and aren’t
                saved as recordings.
              </div>
            </>
          )}
          {page === "Trip Insights" &&
            (!trip ? (
              <Empty onClick={() => setPage("Analyse Trip")} />
            ) : (
              <Insights key={trip.trip_id} trip={trip} />
            ))}
          {page === "Model & Project" && (
            <>
              <h1>Model &amp; Project</h1>
              <p className="lead">
                Evaluation, datasets and methodology behind the deployed
                classifier.
              </p>
              <div className="method-tabs inner-tabs">
                {[
                  "Model Performance",
                  "Datasets",
                  "Methodology",
                  "About & Limitations",
                ].map((x) => (
                  <button
                    className={sub === x ? "selected" : ""}
                    onClick={() => setSub(x)}
                    key={x}
                  >
                    {x}
                  </button>
                ))}
              </div>
              {sub === "Model Performance" && (
                <section className="info-section">
                  <h2>Held out driver evaluation</h2>
                  <p>
                    Nested leave-one-driver-out evaluation on UAH-DriveSet. Each
                    test driver was excluded from model training and tuning.
                  </p>
                  <div className="metric-table">
                    {[
                      ["Macro-F1", "0.832"],
                      ["Balanced accuracy", "0.824"],
                      ["ROC-AUC", "0.863"],
                      ["Aggressive recall", "0.734"],
                      ["Trip-level accuracy", "26 / 28 correct"],
                    ].map(([a, b]) => (
                      <div key={a}>
                        <span>{a}</span>
                        <b>{b}</b>
                      </div>
                    ))}
                  </div>
                  <details>
                    <summary>
                      Technical results <ChevronDown size={16} />
                    </summary>
                    <p>
                      GPS alone scored 0.681 macro-F1. The motion model scored
                      0.840 on speed-matched subsets. GPS speed was a
                      display/reference baseline only and is not a model input.
                    </p>
                    {Object.entries({
                      model_comparison: "Six algorithms",
                      confusion_matrix: "Confusion matrix",
                      roc_curves: "ROC curves",
                      precision_recall: "Precision and recall",
                      per_driver: "Driver results",
                      ablation: "Sensor ablation",
                      validity_checks: "Speed baselines and controls",
                    }).map(([file, title]) => (
                      <details key={file}>
                        <summary>{title}</summary>
                        <img
                          loading="lazy"
                          className="mt-4 max-w-full"
                          src={apiUrl("/api/figures/" + file + ".png")}
                          alt={title}
                        />
                      </details>
                    ))}
                  </details>
                </section>
              )}
              {sub === "Datasets" && (
                <section className="info-section">
                  <h2>Datasets and their roles</h2>
                  <p>
                    Different labels and recording conditions prevented pooling
                    these datasets.
                  </p>
                  {[
                    [
                      "UAH-DriveSet",
                      "Primary training and evaluation dataset. Drowsy trips excluded. Not redistributed; non-commercial research and teaching licence.",
                    ],
                    [
                      "Ferreira 2017",
                      "Separate urban evaluation. No licence file, no redistribution.",
                    ],
                    [
                      "Zenodo Driving Events",
                      "Separate seven-class event study. Incompatible labels; kept separate. CC BY 4.0.",
                    ],
                    ["Wawage", "Unlabelled demo recordings. CC BY 4.0."],
                    [
                      "Nazirkar",
                      "Retired v1 dataset retained for audit history. CC BY 4.0.",
                    ],
                  ].map(([a, b]) => (
                    <div className="dataset-row" key={a}>
                      <b>{a}</b>
                      <p>{b}</p>
                    </div>
                  ))}
                </section>
              )}
              {sub === "Methodology" && (
                <section className="info-section">
                  <h2>From phone sensors to trip summary</h2>
                  <WindowLab />
                  <div className="pipeline">
                    {[
                      "Raw phone sensors",
                      "Validation and cleaning",
                      "Resampling",
                      "Gravity removal",
                      "Motion signals",
                      "Feature engineering",
                      "RBF-SVM",
                      "Trip summary",
                    ].map((x, i) => (
                      <div key={x}>
                        <span>{String(i + 1).padStart(2, "0")}</span>
                        <b>{x}</b>
                        {i < 7 && <ArrowRight size={15} />}
                      </div>
                    ))}
                  </div>
                  <details>
                    <summary>
                      Technical configuration <ChevronDown size={16} />
                    </summary>
                    <p>
                      10 Hz resampling · 0.05 Hz gravity estimation · 2 Hz
                      filtering · five orientation-invariant signals · 60-second
                      overlapping windows · 17 engineered features.
                    </p>
                  </details>
                </section>
              )}
              {sub === "About & Limitations" && (
                <section className="info-section">
                  <h2>Research objective</h2>
                  <p>
                    Academic prototype for smartphone-based classification of
                    instructed normal or aggressive driving behaviour.
                  </p>
                  <h3>Known limitations</h3>
                  <ul>
                    <li>
                      Six drivers, one phone app and two road types in the
                      primary dataset.
                    </li>
                    <li>
                      Not validated for urban manoeuvres; out-of-training-range
                      trips receive a warning.
                    </li>
                    <li>
                      Trip labels apply to full trips, so individual calm
                      windows can be labelled aggressive.
                    </li>
                    <li>
                      Does not detect drowsiness or predict accidents. The
                      experimental risk index is not accident probability.
                    </li>
                  </ul>
                  <h3>Project notes</h3>
                  <p>
                    Advik Aggarwal, Akshat Kawaria and Aditya Behal · Department
                    of CSE, RV College of Engineering · AIML Experiential
                    Learning, AI253IA. Guided by Prof. Savitri Kulkarni. React
                    and Vite connect to FastAPI and scikit-learn through Nginx.
                    Dataset licences appear under Datasets.
                  </p>
                  <p>
                    Future work includes testing more drivers, devices and urban
                    routes.
                  </p>
                  <p>
                    <a href="https://github.com/akshatkawaria/SmartDrive_AI">
                      Project documentation
                    </a>{" "}
                    ·{" "}
                    <a href="https://github.com/akshatkawaria/SmartDrive_AI/blob/HEAD/reports/methodology.md">
                      Methodology
                    </a>
                  </p>
                </section>
              )}
            </>
          )}
        </div>
      </main>
    </div>
  );
}

function Empty({ onClick }: { onClick: () => void }) {
  return (
    <div className="empty">
      <div className="upload-icon">
        <Gauge />
      </div>
      <h2>No trip analysed yet</h2>
      <p>
        Upload a recording or run a demo trip to see its verdict and sensor
        analysis.
      </p>
      <button className="primary" onClick={onClick}>
        Analyse a trip <ArrowRight size={16} />
      </button>
    </div>
  );
}
function shortWarning(message: string) {
  if (message.startsWith("Unlabelled Wawage"))
    return "Unlabelled demo. This result may be unreliable.";
  if (message.startsWith("Trip-level accuracy"))
    return "Short trip. The model has fewer windows to judge.";
  if (message.includes("outside the range seen in training"))
    return (
      message.split(" ")[0] +
      " of windows fall outside the training range. Treat this result with caution."
    );
  if (message.startsWith("Urban driving"))
    return "Urban driving has not been validated.";
  return message;
}
function Insights({ trip: t }: { trip: Trip }) {
  const s = t.summary;
  return (
    <>
      <h1>Trip Insights</h1>
      <p className="lead">{t.name}</p>
      {t.warnings.length > 0 && (
        <div className="warning">
          <ShieldAlert size={19} />
          <div>
            <b>Review this trip’s reliability</b>
            {t.warnings.map((w, i) => (
              <p key={i}>{shortWarning(w)}</p>
            ))}
          </div>
        </div>
      )}
      <section
        className={`verdict ${t.prediction === "Aggressive" ? "verdict-aggressive" : ""}`}
      >
        <div>
          <span className="eyebrow">MODEL CLASSIFICATION</span>
          <h2>{t.prediction} Driving</h2>
          <p>
            {t.prediction === "Aggressive"
              ? "The average across all windows was at least 50%."
              : "The average across all windows was below 50%."}
          </p>
        </div>
        <div className="verdict-score">
          <b>{(s.mean_prob_aggressive * 100).toFixed(0)}%</b>
          <span>average aggressive probability</span>
        </div>
      </section>
      <div className="summary-line">
        <div>
          <span>TRIP DURATION</span>
          <b>{clock(s.trip_duration_s)}</b>
        </div>
        <div>
          <span>WINDOWS ANALYSED</span>
          <b>{s.n_windows}</b>
        </div>
        <div>
          <span>WINDOW MIX</span>
          <b>
            {Object.entries(s.window_counts)
              .map(([k, v]) => `${k} ${v}`)
              .join(" · ")}
          </b>
        </div>
      </div>
      <Replay trip={t} />
      <section className="info-section">
        <h2>Experimental risk index</h2>
        <div className="risk-line">
          <span>
            Share of analysed time classified as aggressive.
            <small>This does not predict accidents.</small>
          </span>
          <b>{s.risk_index.toFixed(1)} / 100</b>
        </div>
      </section>
      <div className="provenance">
        <Info size={16} /> {String(t.provenance.source)} · RBF-SVM
        {t.provenance.instructed_behaviour
          ? " · Driver instruction: " +
            String(t.provenance.instructed_behaviour) +
            " · Training trip"
          : ""}
      </div>
    </>
  );
}
