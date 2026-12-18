import csv
import json
import math
import pickle
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "Energy_consumption.csv"
MODEL_PATH = ROOT / "energy_model.pkl"
HOST = "127.0.0.1"
PORT = 8000

NUMERIC_FEATURES = (
    "Temperature",
    "Humidity",
    "SquareFootage",
    "Occupancy",
    "RenewableEnergy",
)
CATEGORICAL_FEATURES = (
    "HVACUsage",
    "LightingUsage",
    "DayOfWeek",
    "Holiday",
)
TARGET = "EnergyConsumption"
MODEL: dict[str, Any] = {}

PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Energy Consumption Predictor</title>
  <style>
    :root {
      color-scheme: light;
      font-family: Inter, "Segoe UI", Arial, sans-serif;
      color: #172c2a;
      background: #f3f7f5;
      font-synthesis: none;
      text-rendering: optimizeLegibility;
      -webkit-font-smoothing: antialiased;
      --ink: #172c2a;
      --muted: #71817e;
      --green: #157761;
      --line: #e6eeea;
    }
    * { box-sizing: border-box; }
    body {
      min-width: 320px;
      min-height: 100vh;
      margin: 0;
      padding: 34px 24px 48px;
      background:
        radial-gradient(ellipse at 12% 0%, rgb(213 237 225 / 65%), transparent 36%),
        #f3f7f5;
    }
    .app-shell { width: min(1120px, 100%); margin: 0 auto; }
    .topbar {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      margin-bottom: 48px;
    }
    .brand { display: flex; align-items: center; gap: 12px; }
    .brand-mark {
      display: grid;
      width: 43px;
      height: 43px;
      place-items: center;
      border-radius: 14px;
      color: #fff;
      background: linear-gradient(145deg, #1a9676, #11664f);
      box-shadow: 0 7px 16px rgb(21 119 97 / 20%);
    }
    .brand-name { font-size: 14px; font-weight: 750; letter-spacing: -0.02em; }
    .brand-caption {
      display: block;
      margin-top: 3px;
      color: var(--muted);
      font-size: 10px;
      font-weight: 700;
      letter-spacing: 0.13em;
      text-transform: uppercase;
    }
    .live-badge {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 9px 13px;
      border: 1px solid #dfece5;
      border-radius: 999px;
      color: #356858;
      background: rgb(255 255 255 / 75%);
      font-size: 12px;
      font-weight: 650;
    }
    .live-dot { width: 7px; height: 7px; border-radius: 50%; background: #30aa76; }
    .intro { max-width: 660px; margin-bottom: 26px; }
    .eyebrow {
      margin: 0 0 10px;
      color: var(--green);
      font-size: 11px;
      font-weight: 750;
      letter-spacing: 0.15em;
      text-transform: uppercase;
    }
    h1 {
      margin: 0;
      color: var(--ink);
      font-size: clamp(30px, 4vw, 43px);
      line-height: 1.12;
      letter-spacing: -0.045em;
    }
    .intro-copy {
      max-width: 590px;
      margin: 13px 0 0;
      color: var(--muted);
      font-size: 15px;
      line-height: 1.7;
    }
    .dashboard-grid {
      display: grid;
      grid-template-columns: minmax(0, 0.88fr) minmax(0, 1.12fr);
      align-items: stretch;
      gap: 20px;
    }
    .overview-card, .form-card {
      border: 1px solid rgb(222 233 227 / 85%);
      border-radius: 22px;
      box-shadow: 0 16px 44px rgb(30 69 55 / 7%);
    }
    .overview-card {
      position: relative;
      display: flex;
      min-height: 100%;
      flex-direction: column;
      overflow: hidden;
      padding: 28px;
      color: #f4fbf7;
      background: linear-gradient(150deg, #163c35 0%, #105447 100%);
    }
    .overview-card::after {
      position: absolute;
      right: -74px;
      bottom: 116px;
      width: 230px;
      height: 230px;
      border: 1px solid rgb(216 251 229 / 10%);
      border-radius: 50%;
      box-shadow: 0 0 0 28px rgb(216 251 229 / 4%), 0 0 0 58px rgb(216 251 229 / 3%);
      content: "";
      pointer-events: none;
    }
    .overview-tag {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      align-self: flex-start;
      padding: 7px 10px;
      border: 1px solid rgb(230 255 242 / 17%);
      border-radius: 999px;
      color: #c3e8d5;
      background: rgb(255 255 255 / 6%);
      font-size: 11px;
      font-weight: 650;
    }
    .overview-title {
      max-width: 340px;
      margin: 42px 0 10px;
      font-size: clamp(24px, 2.6vw, 32px);
      line-height: 1.18;
      letter-spacing: -0.035em;
    }
    .overview-copy {
      max-width: 340px;
      margin: 0;
      color: #b8d2c8;
      font-size: 13px;
      line-height: 1.7;
    }
    .metrics {
      position: relative;
      z-index: 1;
      display: grid;
      gap: 10px;
      margin-top: auto;
      padding-top: 38px;
    }
    .metric {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      padding: 14px 15px;
      border: 1px solid rgb(231 250 240 / 12%);
      border-radius: 13px;
      background: rgb(255 255 255 / 6%);
    }
    .metric-label { color: #c1d9cf; font-size: 12px; }
    .metric-value { color: #fff; font-size: 17px; font-weight: 750; letter-spacing: -0.02em; }
    .form-card {
      padding: 27px;
      background: #fff;
    }
    .form-heading {
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 15px;
      margin-bottom: 23px;
    }
    .form-title { margin: 0; font-size: 19px; letter-spacing: -0.025em; }
    .form-copy { margin: 6px 0 0; color: var(--muted); font-size: 12px; line-height: 1.6; }
    .form-icon {
      display: grid;
      width: 39px;
      height: 39px;
      flex: 0 0 auto;
      place-items: center;
      border-radius: 12px;
      color: #16755d;
      background: #eaf5ef;
    }
    #fields {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 17px 14px;
    }
    label { display: grid; min-width: 0; gap: 8px; color: #344944; font-size: 12px; font-weight: 650; }
    input, select, button {
      box-sizing: border-box;
      width: 100%;
      min-height: 45px;
      padding: 0 12px;
      border: 1px solid #dce7e1;
      border-radius: 10px;
      color: #20342f;
      background: #fbfdfc;
      font: inherit;
      font-size: 13px;
      transition: border-color 150ms ease, box-shadow 150ms ease, background 150ms ease;
    }
    input:hover, select:hover { border-color: #b9d1c4; }
    input:focus, select:focus {
      border-color: #42a181;
      outline: none;
      background: #fff;
      box-shadow: 0 0 0 3px rgb(66 161 129 / 13%);
    }
    button {
      display: flex;
      align-items: center;
      justify-content: center;
      gap: 9px;
      min-height: 49px;
      margin-top: 21px;
      border: 0;
      color: #fff;
      background: linear-gradient(100deg, #17866b, #116c56);
      box-shadow: 0 7px 14px rgb(21 119 97 / 17%);
      font-size: 13px;
      font-weight: 700;
      cursor: pointer;
    }
    button:hover:not(:disabled) {
      background: linear-gradient(100deg, #11765f, #0d5d49);
      box-shadow: 0 9px 18px rgb(21 119 97 / 23%);
      transform: translateY(-1px);
    }
    button:focus-visible { outline: 3px solid rgb(66 161 129 / 40%); outline-offset: 3px; }
    button:disabled { opacity: 0.65; cursor: wait; }
    #result {
      display: flex;
      min-height: 62px;
      align-items: center;
      gap: 12px;
      margin: 17px 0 0;
      padding: 13px 15px;
      border: 1px solid #e2eee7;
      border-radius: 12px;
      color: #597168;
      background: #f5faf7;
      font-size: 13px;
      font-weight: 600;
      line-height: 1.5;
    }
    .result-icon {
      display: grid;
      width: 33px;
      height: 33px;
      flex: 0 0 auto;
      place-items: center;
      border-radius: 10px;
      color: #168065;
      background: #e1f2e9;
    }
    @media (max-width: 820px) {
      body { padding: 25px 18px 36px; }
      .topbar { margin-bottom: 38px; }
      .dashboard-grid { grid-template-columns: minmax(0, 1fr); }
      .overview-card { min-height: 300px; }
      .overview-title { margin-top: 28px; }
      .metrics { grid-template-columns: repeat(3, minmax(0, 1fr)); padding-top: 27px; }
      .metric { align-items: flex-start; flex-direction: column; gap: 6px; }
    }
    @media (max-width: 520px) {
      body { padding: 19px 13px 28px; }
      .topbar { margin-bottom: 34px; }
      .brand-caption { font-size: 9px; }
      .live-badge { padding: 8px 10px; font-size: 10px; }
      .intro { margin-bottom: 20px; }
      .intro-copy { font-size: 14px; }
      .overview-card, .form-card { padding: 21px; border-radius: 18px; }
      .overview-card { min-height: 0; }
      .metrics { grid-template-columns: 1fr; }
      .metric { align-items: center; flex-direction: row; }
      #fields { gap: 14px 10px; }
      label { font-size: 11px; }
      input, select { padding: 0 9px; font-size: 12px; }
    }
    @media (prefers-reduced-motion: reduce) {
      *, *::before, *::after { scroll-behavior: auto !important; transition-duration: 0.01ms !important; }
    }
  </style>
</head>
<body>
  <div class="app-shell">
    <header class="topbar">
      <div class="brand">
        <div class="brand-mark" aria-hidden="true">
          <svg width="23" height="23" viewBox="0 0 24 24" fill="none">
            <path d="M13.2 2.8 5.8 13h5.1l-.5 8.2 7.8-11h-5.3l.3-7.4Z" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"/>
          </svg>
        </div>
        <div><span class="brand-name">Energy Insights</span><span class="brand-caption">Consumption intelligence</span></div>
      </div>
      <div class="live-badge"><span class="live-dot"></span>Local model ready</div>
    </header>

    <section class="intro">
      <p class="eyebrow">Building energy analytics</p>
      <h1>Understand your energy use.</h1>
      <p class="intro-copy">Explore an energy estimate from your building conditions and usage. Adjust the inputs to see how each scenario changes the prediction.</p>
    </section>

    <main class="dashboard-grid">
      <aside class="overview-card" aria-label="Model performance">
        <div class="overview-tag"><span class="live-dot"></span>Model overview</div>
        <h2 class="overview-title">A smarter starting point for every energy decision.</h2>
        <p class="overview-copy">Predictions are generated locally from your trained energy consumption model.</p>
        <div class="metrics" id="metrics" aria-live="polite">
          <div class="metric"><span class="metric-label">Test MAE</span><span class="metric-value">—</span></div>
          <div class="metric"><span class="metric-label">R² score</span><span class="metric-value">—</span></div>
          <div class="metric"><span class="metric-label">Test samples</span><span class="metric-value">—</span></div>
        </div>
      </aside>

      <section class="form-card" aria-labelledby="form-title">
        <div class="form-heading">
          <div>
            <h2 class="form-title" id="form-title">Prediction inputs</h2>
            <p class="form-copy">Enter the building details below to calculate an estimate.</p>
          </div>
          <div class="form-icon" aria-hidden="true">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none">
              <path d="M4 19V9m5 10V5m5 14v-7m5 7V8M2 19h20" stroke="currentColor" stroke-width="1.7" stroke-linecap="round"/>
            </svg>
          </div>
        </div>
        <form id="prediction-form">
          <div id="fields">Loading model inputs…</div>
          <button id="submit-button" type="submit" disabled>
            <span>Predict consumption</span>
            <svg width="17" height="17" viewBox="0 0 24 24" fill="none" aria-hidden="true">
              <path d="M5 12h14m-6-6 6 6-6 6" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
            </svg>
          </button>
        </form>
        <p id="result" role="status" aria-live="polite">
          <span class="result-icon" aria-hidden="true">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none">
              <path d="M12 3.5v17m5-12.5c0-1.7-2.2-3-5-3s-5 1.3-5 3 2.2 3 5 3 5 1.3 5 3-2.2 3-5 3-5-1.3-5-3" stroke="currentColor" stroke-width="1.7" stroke-linecap="round"/>
            </svg>
          </span>
          <span id="result-text">Your estimate will appear here after you run a prediction.</span>
        </p>
      </section>
    </main>
  </div>
  <script>
    const form = document.querySelector("#prediction-form");
    const fields = document.querySelector("#fields");
    const button = document.querySelector("#submit-button");
    const result = document.querySelector("#result-text");
    const metrics = document.querySelector("#metrics");
    const labels = {
      SquareFootage: "Square footage",
      RenewableEnergy: "Renewable energy",
      HVACUsage: "HVAC usage",
      LightingUsage: "Lighting usage",
      DayOfWeek: "Day of week",
    };

    function makeLabel(text, control) {
      const label = document.createElement("label");
      label.append(document.createTextNode(text), control);
      return label;
    }

    async function loadMetadata() {
      const response = await fetch("/metadata");
      const metadata = await response.json();
      if (!response.ok) throw new Error(metadata.error || "Could not load model inputs.");

      const evaluation = metadata.evaluation;
      const metricValues = [
        evaluation.mae.toFixed(2),
        evaluation.r2.toFixed(3),
        String(evaluation.test_rows),
      ];
      for (const [index, value] of metricValues.entries()) {
        metrics.children[index].querySelector(".metric-value").textContent = value;
      }

      fields.replaceChildren();
      for (const feature of metadata.numeric_features) {
        const input = document.createElement("input");
        input.name = feature;
        input.type = "number";
        input.step = "any";
        input.required = true;
        input.value = metadata.numeric_defaults[feature];
        fields.append(makeLabel(labels[feature] || feature, input));
      }

      for (const [feature, choices] of Object.entries(metadata.categories)) {
        const select = document.createElement("select");
        select.name = feature;
        select.required = true;
        for (const choice of choices) {
          const option = document.createElement("option");
          option.value = choice;
          option.textContent = choice;
          select.append(option);
        }
        fields.append(makeLabel(labels[feature] || feature, select));
      }
      button.disabled = false;
    }

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      button.disabled = true;
      result.textContent = "Calculating…";
      const payload = Object.fromEntries(new FormData(form).entries());
      try {
        const response = await fetch("/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || "Prediction failed.");
        result.textContent = `Estimated energy consumption: ${data.prediction.toFixed(2)}`;
      } catch (error) {
        result.textContent = error.message;
      } finally {
        button.disabled = false;
      }
    });

    loadMetadata().catch((error) => {
      fields.textContent = error.message;
    });
  </script>
</body>
</html>
"""


def train_and_save_model() -> dict[str, Any]:
    if not CSV_PATH.is_file():
        raise FileNotFoundError(f"Dataset not found: {CSV_PATH}")

    with CSV_PATH.open(newline="", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        required = set(NUMERIC_FEATURES + CATEGORICAL_FEATURES + (TARGET,))
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"CSV is missing columns: {', '.join(sorted(missing))}")
        rows = list(reader)

    if len(rows) < 2:
        raise ValueError("At least two data rows are required.")

    categories = {
        column: sorted({row[column] for row in rows})
        for column in CATEGORICAL_FEATURES
    }

    def make_row(row: dict[str, str]) -> list[float]:
        values = [float(row[column]) for column in NUMERIC_FEATURES]
        values.extend(
            float(row[column] == category)
            for column in CATEGORICAL_FEATURES
            for category in categories[column]
        )
        return [1.0, *values]

    try:
        features = np.asarray([make_row(row) for row in rows], dtype=np.float64)
        targets = np.asarray([float(row[TARGET]) for row in rows], dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError("CSV contains invalid or missing feature values.") from error

    if not np.isfinite(features).all() or not np.isfinite(targets).all():
        raise ValueError("CSV contains non-finite numeric values.")

    indices = np.random.default_rng(42).permutation(len(rows))
    test_count = int(math.ceil(0.2 * len(indices)))
    test_indices = indices[:test_count]
    train_indices = indices[test_count:]

    test_coefficients, *_ = np.linalg.lstsq(
        features[train_indices], targets[train_indices], rcond=None
    )
    test_predictions = features[test_indices] @ test_coefficients
    residuals = targets[test_indices] - test_predictions
    total_sum_squares = np.sum(
        (targets[test_indices] - targets[test_indices].mean()) ** 2
    )
    if total_sum_squares == 0:
        raise ValueError("R2 is undefined because the test targets are constant.")

    mae = float(np.mean(np.abs(residuals)))
    r2 = float(1 - np.sum(residuals**2) / total_sum_squares)
    coefficients, *_ = np.linalg.lstsq(features, targets, rcond=None)
    model = {
        "format_version": 1,
        "numeric_features": list(NUMERIC_FEATURES),
        "categories": categories,
        "numeric_defaults": {
            column: float(np.mean([float(row[column]) for row in rows]))
            for column in NUMERIC_FEATURES
        },
        "coefficients": coefficients.tolist(),
        "evaluation": {"mae": mae, "r2": r2, "test_rows": int(len(test_indices))},
    }

    with MODEL_PATH.open("wb") as model_file:
        pickle.dump(model, model_file, protocol=pickle.HIGHEST_PROTOCOL)
    with MODEL_PATH.open("rb") as model_file:
        saved_model = pickle.load(model_file)

    print(f"Saved model: {MODEL_PATH}")
    print(f"Rows: {len(rows)}")
    print(f"Test MAE: {mae:.4f}")
    print(f"Test R2: {r2:.4f}")
    return saved_model


def predict(payload: Any) -> float:
    if not isinstance(payload, dict):
        raise ValueError("Request body must be a JSON object.")

    values = [1.0]
    for column in MODEL["numeric_features"]:
        value = payload.get(column)
        if isinstance(value, bool):
            raise ValueError(f"{column} must be a number.")
        try:
            number = float(value)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{column} must be a number.") from error
        if not math.isfinite(number):
            raise ValueError(f"{column} must be finite.")
        values.append(number)

    for column, choices in MODEL["categories"].items():
        value = payload.get(column)
        if value not in choices:
            raise ValueError(f"Choose a valid {column} value.")
        values.extend(float(value == choice) for choice in choices)

    return float(sum(a * b for a, b in zip(MODEL["coefficients"], values)))


class EnergyHandler(BaseHTTPRequestHandler):
    def send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/metadata":
            self.send_json(
                200,
                {
                    "numeric_features": MODEL["numeric_features"],
                    "categories": MODEL["categories"],
                    "numeric_defaults": MODEL["numeric_defaults"],
                    "evaluation": MODEL["evaluation"],
                },
            )
        elif self.path in ("/", "/index.html"):
            body = PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_error(404, "Not found")

    def do_POST(self) -> None:
        if self.path != "/predict":
            self.send_error(404, "Not found")
            return
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self.send_json(400, {"error": "Invalid Content-Length header."})
            return
        if content_length <= 0 or content_length > 16_384:
            self.send_json(400, {"error": "Request body must be 1 to 16384 bytes."})
            return
        try:
            payload = json.loads(self.rfile.read(content_length))
            prediction = predict(payload)
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as error:
            self.send_json(400, {"error": str(error)})
            return
        self.send_json(200, {"prediction": prediction})

    def log_message(self, format: str, *args: Any) -> None:
        print(f"{self.address_string()} - {format % args}")


def main() -> None:
    global MODEL
    MODEL = train_and_save_model()
    server = ThreadingHTTPServer((HOST, PORT), EnergyHandler)
    print(f"Dashboard: http://{HOST}:{PORT}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping dashboard.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
