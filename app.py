import csv
import io
import os
import numpy as np
from flask import Flask, render_template, request, jsonify, Response

app = Flask(__name__)

BASELINE_PERSON_DAYS = 50.0  # 10 days * 5 contributors baseline


def run_monte_carlo(
    committed_points: float,
    historical_velocity: float,
    velocity_std_dev: float,
    sprint_days: int,
    team_size: int,
    dependencies: int,
    carryover_points: float,
    target_confidence: float = 80.0,
    dep_penalty_pct: float = 3.5,
    carryover_factor_pct: float = 50.0,
    iterations: int = 5000,
) -> dict:
    rng = np.random.default_rng()

    # Scale baseline historical velocity by sprint capacity changes (days * contributors)
    current_person_days = max(float(sprint_days * team_size), 1.0)
    capacity_multiplier = current_person_days / BASELINE_PERSON_DAYS
    capacity_adjusted_velocity = historical_velocity * capacity_multiplier

    # Subtract carryover drag directly (independent of committed scope) and apply dependency drag
    carryover_drag_pts = carryover_points * (carryover_factor_pct / 100.0)
    dependency_multiplier = max(0.5, 1.0 - (dependencies * (dep_penalty_pct / 100.0)))
    effective_mean = max(1.0, (capacity_adjusted_velocity - carryover_drag_pts) * dependency_multiplier)

    # Scale standard deviation proportionally with capacity
    scaled_std = max(velocity_std_dev * np.sqrt(capacity_multiplier), 1.0)

    # 5,000-trial Monte Carlo simulation bounded at 0
    simulated_points = np.clip(
        rng.normal(loc=effective_mean, scale=scaled_std, size=iterations),
        0.0,
        None,
    )

    raw_prob = float(np.mean(simulated_points >= committed_points) * 100.0)
    if 0.0 < raw_prob < 1.0:
        prob_display = "<1%"
    elif raw_prob == 0.0:
        prob_display = "<1%"
    else:
        prob_display = f"{round(raw_prob, 1)}%"

    p10, p50, p90 = np.percentile(simulated_points, [10, 50, 90])

    # Scope that hits the user's chosen target confidence (e.g., 80% confidence -> 20th percentile)
    target_percentile = np.clip(100.0 - target_confidence, 1.0, 99.0)
    recommended_scope = int(np.floor(np.percentile(simulated_points, target_percentile)))

    # Risk score calibrated so <=70% completion odds cannot be labeled "Low Risk"
    failure_prob = 100.0 - raw_prob
    points_per_person_day = committed_points / current_person_days
    overcommit_ratio = committed_points / max(effective_mean, 1.0)

    raw_risk = (
        (failure_prob * 0.70)
        + min(dependencies * 4.0, 16.0)
        + min(max(overcommit_ratio - 1.0, 0.0) * 30.0, 14.0)
    )
    risk_score = int(np.clip(round(raw_risk), 5, 99))

    if risk_score >= 65 or raw_prob < 50.0:
        risk_label = "High Risk"
    elif risk_score >= 30 or raw_prob < 80.0:
        risk_label = "Moderate Risk"
    else:
        risk_label = "Low Risk"

    # Build numeric histogram spanning up to max(simulated_max, committed_points + 4)
    upper_bound = max(float(np.max(simulated_points)), committed_points + 4.0)
    lower_bound = max(0.0, float(np.min(simulated_points)) - 2.0)
    counts, bin_edges = np.histogram(simulated_points, bins=18, range=(lower_bound, upper_bound))

    bars = []
    for i in range(len(counts)):
        x0 = round(float(bin_edges[i]), 1)
        x1 = round(float(bin_edges[i + 1]), 1)
        mid = round((x0 + x1) / 2.0, 2)
        bars.append({
            "x": mid,
            "range_label": f"{int(round(x0))}-{int(round(x1))} pts",
            "y": int(counts[i]),
            "meets_target": x0 >= committed_points,
        })

    # Actionable diagnostics
    observations = []
    recommendations = []

    if committed_points > recommended_scope:
        trim_pts = int(committed_points - recommended_scope)
        observations.append(
            f"Scope Gap: {int(committed_points)} committed points exceeds your {int(target_confidence)}% confidence capacity ({recommended_scope} pts) by {trim_pts} pts."
        )
        recommendations.append(
            f"Defer {trim_pts} points of lower-priority work to reach a ~{int(target_confidence)}% completion probability."
        )
    else:
        buffer_pts = int(recommended_scope - committed_points)
        observations.append(
            f"Target Aligned: {int(committed_points)} committed points fits within your {int(target_confidence)}% confidence threshold ({recommended_scope} pts)."
        )
        recommendations.append(
            f"Up to {buffer_pts} points of stretch capacity is available if no new blockers emerge."
        )

    if dependencies >= 3:
        observations.append(
            f"External Dependency Count: {dependencies} cross-team items logged (applying assumed {dep_penalty_pct}% drag per dependency)."
        )
        recommendations.append(
            "Confirm external handoff dates and owners before sprint kickoff, or decouple blocked stories."
        )

    if carryover_points > 0:
        observations.append(
            f"Carryover Load: {int(carryover_points)} unfinished points from last sprint reduce net capacity by ~{round(carryover_drag_pts, 1)} pts."
        )
        recommendations.append(
            "Complete carried-over work before pulling new feature tickets and split stories larger than 8 points."
        )

    if points_per_person_day > 1.2:
        observations.append(
            f"High Workload Density: {round(points_per_person_day, 2)} pts/person-day exceeds the 1.2 pts/person-day guideline."
        )
        recommendations.append(
            "Rebalance assignments across contributors to preserve QA and code-review buffer."
        )

    return {
        "kpis": {
            "completion_probability": round(raw_prob, 1),
            "completion_probability_display": prob_display,
            "risk_score": risk_score,
            "risk_label": risk_label,
            "effective_velocity": round(effective_mean, 1),
            "recommended_scope": recommended_scope,
            "target_confidence": int(target_confidence),
            "p10": round(float(p10), 1),
            "p50": round(float(p50), 1),
            "p90": round(float(p90), 1),
            "committed_points": committed_points,
        },
        "chart": {
            "bars": bars,
            "x_min": int(np.floor(lower_bound)),
            "x_max": int(np.ceil(upper_bound)),
            "committed_points": committed_points,
        },
        "diagnostics": {
            "observations": observations,
            "recommendations": recommendations,
        },
    }


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/api/sample-data", methods=["GET"])
def get_sample_data():
    sample_rows = [
        {"sprint": "Sprint 21", "completed_points": 34, "carryover_points": 4, "dependencies": 2},
        {"sprint": "Sprint 22", "completed_points": 38, "carryover_points": 2, "dependencies": 1},
        {"sprint": "Sprint 23", "completed_points": 31, "carryover_points": 6, "dependencies": 3},
        {"sprint": "Sprint 24", "completed_points": 36, "carryover_points": 3, "dependencies": 2},
        {"sprint": "Sprint 25", "completed_points": 35, "carryover_points": 2, "dependencies": 1},
        {"sprint": "Sprint 26", "completed_points": 33, "carryover_points": 5, "dependencies": 2},
    ]
    pts = [r["completed_points"] for r in sample_rows]
    latest = sample_rows[-1]
    return jsonify({
        "status": "success",
        "data": {
            "sprints_analyzed": len(sample_rows),
            "column_used": "Completed Points",
            "mean_velocity": round(float(np.mean(pts)), 1),
            "std_dev": round(float(np.std(pts, ddof=1)), 2),
            "latest_carryover": latest["carryover_points"],
            "latest_dependencies": latest["dependencies"],
            "warning": None,
        },
    })


@app.route("/sample-csv", methods=["GET"])
def download_sample_csv():
    sample_content = (
        "Sprint,Completed Points,Carryover Points,Dependencies\n"
        "Sprint 21,34,4,2\n"
        "Sprint 22,38,2,1\n"
        "Sprint 23,31,6,3\n"
        "Sprint 24,36,3,2\n"
        "Sprint 25,35,2,1\n"
        "Sprint 26,33,5,2\n"
    )
    return Response(
        sample_content,
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment;filename=sample_sprint_history.csv"},
    )


@app.route("/api/upload-csv", methods=["POST"])
def upload_csv():
    if "file" not in request.files:
        return jsonify({"status": "error", "message": "No CSV file uploaded."}), 400

    file_storage = request.files["file"]
    try:
        raw_text = file_storage.read().decode("utf-8-sig")
        reader = csv.DictReader(io.StringIO(raw_text))
        headers = reader.fieldnames or []

        # Detect ticket-level exports (e.g., Issue Key / Summary without Sprint summary rows)
        lower_headers = [h.lower().strip() for h in headers]
        if ("issue key" in lower_headers or "summary" in lower_headers) and "completed points" not in lower_headers:
            return jsonify({
                "status": "error",
                "message": "Ticket-level Jira export detected. Upload a sprint-level summary CSV with one row per sprint (columns: Sprint, Completed Points, Carryover Points, Dependencies)."
            }), 400

        points_history = []
        carryover_history = []
        dep_history = []
        matched_column = None

        for row in reader:
            for col in ("Completed Points", "Delivered Points", "Velocity", "completed_points", "velocity"):
                if col in row and row[col] and row[col].strip():
                    points_history.append(float(row[col].strip()))
                    matched_column = col
                    break

            for c_col in ("Carryover Points", "Carryover", "carryover_points"):
                if c_col in row and row[c_col] and row[c_col].strip():
                    carryover_history.append(float(row[c_col].strip()))
                    break

            for d_col in ("Dependencies", "External Dependencies", "dependencies"):
                if d_col in row and row[d_col] and row[d_col].strip():
                    dep_history.append(int(float(row[d_col].strip())))
                    break

        if not points_history:
            return jsonify({
                "status": "error",
                "message": "Missing sprint velocity column. Include 'Completed Points', 'Delivered Points', or 'Velocity' (one row per sprint)."
            }), 400

        warning = None
        if len(points_history) < 5:
            warning = f"Small sample warning: only {len(points_history)} sprints imported. Variance estimates stabilize after 5+ sprints."

        mean_vel = float(np.mean(points_history))
        std_vel = float(np.std(points_history, ddof=1)) if len(points_history) > 1 else round(mean_vel * 0.15, 2)

        return jsonify({
            "status": "success",
            "data": {
                "sprints_analyzed": len(points_history),
                "column_used": matched_column,
                "mean_velocity": round(mean_vel, 1),
                "std_dev": round(std_vel, 2),
                "latest_carryover": carryover_history[-1] if carryover_history else None,
                "latest_dependencies": dep_history[-1] if dep_history else None,
                "warning": warning,
            },
        })
    except Exception as exc:
        return jsonify({"status": "error", "message": f"CSV parse error: {str(exc)}"}), 400


@app.route("/api/analyze", methods=["POST"])
def analyze():
    data = request.get_json(force=True)
    try:
        result = run_monte_carlo(
            committed_points=float(data.get("committed_points", 44)),
            historical_velocity=float(data.get("historical_velocity", 38)),
            velocity_std_dev=float(data.get("velocity_std_dev", 5)),
            sprint_days=int(data.get("sprint_days", 10)),
            team_size=int(data.get("team_size", 5)),
            dependencies=int(data.get("dependencies", 3)),
            carryover_points=float(data.get("carryover_points", 6)),
            target_confidence=float(data.get("target_confidence", 80)),
            dep_penalty_pct=float(data.get("dep_penalty_pct", 3.5)),
            carryover_factor_pct=float(data.get("carryover_factor_pct", 50.0)),
        )
        return jsonify({"status": "success", "data": result})
    except (ValueError, TypeError) as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
