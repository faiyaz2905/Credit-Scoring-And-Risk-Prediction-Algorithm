# -*- coding: utf-8 -*-
"""
CreditScope - Flask Web Application
Upload CSV -> Get credit scores, risk predictions -> Download results
"""

import os
import sys
import io

# Force UTF-8 on Windows before any other imports
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

from flask import Flask, request, jsonify, render_template, send_file
from flask_cors import CORS
import pandas as pd
from pipeline import CreditRiskPipeline

app = Flask(__name__)
allowed_origins = [
    origin.strip()
    for origin in os.environ.get("ALLOWED_ORIGINS", "*").split(",")
    if origin.strip()
]
CORS(
    app,
    resources={
        r"/predict": {"origins": allowed_origins},
        r"/health": {"origins": allowed_origins},
    },
)

pipeline = CreditRiskPipeline()

# Store last results for download
last_results = None


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    global last_results

    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    if not file.filename.endswith(".csv"):
        return jsonify({"error": "Please upload a CSV file"}), 400

    try:
        df = pd.read_csv(file)
        print(f"[UPLOAD] Received {file.filename} with {len(df)} rows, {len(df.columns)} columns")

        # Run the pipeline
        results = pipeline.predict(df)
        last_results = results.copy()

        # Summary stats
        summary = {
            "total": len(results),
            "high_risk": int((results["Probability_of_Default"] >= 0.5).sum()),
            "medium_risk": int(((results["Probability_of_Default"] >= 0.25) & (results["Probability_of_Default"] < 0.5)).sum()),
            "low_risk": int((results["Probability_of_Default"] < 0.25).sum()),
            "avg_score": int(results["Credit_Score"].mean()),
            "anomalies": int((results["Anomaly_Score"] < 0).sum()) if "Anomaly_Score" in results.columns else 0,
        }

        # Preview (first 100 rows)
        preview = results.head(100).to_dict(orient="records")

        return jsonify({
            "summary": summary,
            "preview": preview,
            "results": results.to_dict(orient="records"),
            "total_rows": len(results),
        })

    except Exception as e:
        print(f"[ERROR] {e}")
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/download")
def download():
    global last_results
    if last_results is None:
        return jsonify({"error": "No results to download. Run prediction first."}), 400

    output_path = os.path.join(os.path.dirname(__file__), "credit_risk_results.csv")
    last_results.to_csv(output_path, index=False)
    return send_file(output_path, as_attachment=True, download_name="credit_risk_results.csv")


@app.route("/health")
def health():
    return jsonify({"status": "ok", "models_loaded": pipeline.models_loaded})


if __name__ == "__main__":
    print("")
    print("=" * 50)
    print("  CreditScope")
    print("  Open in browser: http://localhost:5000")
    print("=" * 50)
    print("")
    app.run(debug=True, host="0.0.0.0", port=5000)
