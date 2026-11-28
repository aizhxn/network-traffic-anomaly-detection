import os
import io
import pickle
import pandas as pd
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify, Response

MODEL_PATH   = os.environ.get("MODEL_PATH", "xgb_top10.pkl")
SCALER_PATH  = os.environ.get("SCALER_PATH", "scaler_top10.pkl")
FEATURES_PKL = os.environ.get("FEATURES_PATH", "top10_features.pkl")
DATASET_PATH = os.environ.get("DATASET_PATH", "anomaly_detection_asem_columns.csv")

APP_NAME = "Network Anomaly Detector"
PROTO_MAP = {"tcp": 1, "udp": 2, "icmp": 0}

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "dev-secret-key-change-in-production")

def load_pickle_if_exists(path: str):
    try:
        if path and os.path.exists(path):
            with open(path, "rb") as f:
                return pickle.load(f)
    except Exception:
        pass
    return None

model = load_pickle_if_exists(MODEL_PATH)
if model is None:
    raise RuntimeError(f"Model not found: {MODEL_PATH}")

scaler = load_pickle_if_exists(SCALER_PATH)

top_features = load_pickle_if_exists(FEATURES_PKL)
if top_features is None:
    try:
        top_features = list(model.get_booster().feature_names)
    except Exception:
        top_features = [
            "srcbytes", "protocoltype", "lastflag", "count", "dsthostsrvcount",
            "dsthostsrvserrorrate", "dstbytes", "diffsrvrate", "loggedin",
            "dsthostsamesrcportrate"
        ]

if "protocoltype" not in top_features:
    top_features.insert(1, "protocoltype")

LABEL_MAP = {0: "Attack", 1: "Normal"}

_dataset_cache = None

def get_dataset():
    global _dataset_cache
    if _dataset_cache is None and os.path.exists(DATASET_PATH):
        _dataset_cache = pd.read_csv(DATASET_PATH)
    return _dataset_cache

def get_feature_importances():
    try:
        importances = model.feature_importances_
        fi = list(zip(top_features, [float(x) for x in importances]))
        fi.sort(key=lambda x: x[1], reverse=True)
        return fi
    except Exception:
        return [(f, 1.0 / len(top_features)) for f in top_features]

def get_feature_contributions(input_row: dict, label_id: int):
    fi_dict = dict(get_feature_importances())

    attack_signals = {
        "dsthostsrvserrorrate": lambda v: v > 0.5,
        "loggedin": lambda v: v == 0.0,
        "srcbytes": lambda v: v == 0.0,
        "dstbytes": lambda v: v == 0.0,
        "dsthostsamesrcportrate": lambda v: v > 0.5,
        "count": lambda v: v <= 2,
        "dsthostsrvcount": lambda v: v <= 2,
        "diffsrvrate": lambda v: v > 0.5,
    }

    raw_values = [float(input_row.get(f, 0)) for f in top_features]
    X = pd.DataFrame([raw_values], columns=top_features)
    if scaler is not None:
        scaled_arr = scaler.transform(X)[0]
    else:
        scaled_arr = X.values[0]

    scaled_map = dict(zip(top_features, scaled_arr))

    raw_scores = {}
    for feat in top_features:
        importance = fi_dict.get(feat, 0)
        scaled_val = abs(float(scaled_map.get(feat, 0)))
        raw_scores[feat] = importance * (scaled_val + 1e-6)

    total = sum(raw_scores.values()) or 1.0

    contributions = []
    for feat in top_features:
        val = float(input_row.get(feat, 0))
        pct = round(raw_scores[feat] / total * 100, 2)
        is_attack_signal = attack_signals[feat](val) if feat in attack_signals else False
        display_val = val
        if feat == "protocoltype":
            display_val = {0.0: "ICMP", 1.0: "TCP", 2.0: "UDP"}.get(val, val)
        contributions.append({
            "feature": feat,
            "value": val,
            "display_value": display_val,
            "importance": pct,
            "contribution_level": pct,
            "is_attack_signal": is_attack_signal,
            "is_normal_signal": not is_attack_signal,
        })

    contributions.sort(key=lambda x: x["importance"], reverse=True)
    return contributions

def prepare_features_from_form(form) -> pd.DataFrame:
    values = []
    for feat in top_features:
        v = form.get(feat, "").strip()
        if v == "":
            raise ValueError(f"'{feat}' field cannot be empty")
        if feat == "protocoltype":
            v = v.lower()
            if v in PROTO_MAP:
                values.append(float(PROTO_MAP[v]))
            else:
                try:
                    values.append(float(v))
                except ValueError:
                    raise ValueError("'protocoltype' must be tcp/udp/icmp or 0/1/2")
        else:
            try:
                values.append(float(v))
            except ValueError:
                raise ValueError(f"'{feat}' must be numeric")
    return pd.DataFrame([values], columns=top_features)

def calibrate_prob(p: float, temperature: float = 2.5) -> float:
    import math
    p = max(1e-7, min(1 - 1e-7, p))
    logit = math.log(p / (1.0 - p))
    calibrated = 1.0 / (1.0 + math.exp(-logit / temperature))
    return float(calibrated)

def predict_df(df: pd.DataFrame):
    X = df.copy()
    if scaler is not None:
        X_scaled = scaler.transform(X)
        X = pd.DataFrame(X_scaled, columns=top_features, index=X.index)
    y_pred = model.predict(X)
    try:
        y_proba = model.predict_proba(X)
        prob_normal = calibrate_prob(float(y_proba[0][1]))
        prob_attack = 1.0 - prob_normal
    except Exception:
        prob_normal = 0.0
        prob_attack = 0.0
    return int(y_pred[0]), prob_normal, prob_attack

@app.route("/")
def home():
    df = get_dataset()
    dataset_size = len(df) if df is not None else 0
    attack_count = int((df["target"] == 0).sum()) if df is not None else 0
    normal_count = int((df["target"] == 1).sum()) if df is not None else 0
    return render_template(
        "home.html",
        app_name=APP_NAME,
        dataset_size=dataset_size,
        attack_count=attack_count,
        normal_count=normal_count,
    )

@app.route("/predict", methods=["GET", "POST"])
def predict_page():
    if request.method == "POST":
        try:
            X = prepare_features_from_form(request.form)
            label_id, prob_normal, prob_attack = predict_df(X)
            input_dict = X.iloc[0].to_dict()
            contributions = get_feature_contributions(input_dict, label_id)
            return render_template(
                "result.html",
                app_name=APP_NAME,
                features=top_features,
                inputs=input_dict,
                label=LABEL_MAP.get(label_id, str(label_id)),
                label_id=label_id,
                prob_normal=prob_normal * 100,
                prob_attack=prob_attack * 100,
                contributions=contributions,
            )
        except Exception as e:
            flash(str(e), "error")
            return redirect(url_for("predict_page"))
    return render_template(
        "predict.html",
        app_name=APP_NAME,
        features=top_features,
        proto_map=PROTO_MAP,
    )

@app.route("/predict_file", methods=["POST"])
def predict_file():
    try:
        file = request.files.get("csv_file")
        if not file or file.filename == "":
            flash("No file selected.", "error")
            return redirect(url_for("predict_page"))
        df_upload = pd.read_csv(file)
        missing = [f for f in top_features if f not in df_upload.columns]
        if missing:
            flash(f"Missing columns in uploaded file: {missing}", "error")
            return redirect(url_for("predict_page"))
        X = df_upload[top_features].iloc[[0]]
        label_id, prob_normal, prob_attack = predict_df(X)
        input_dict = X.iloc[0].to_dict()
        contributions = get_feature_contributions(input_dict, label_id)
        true_label = None
        if "target" in df_upload.columns:
            true_val = int(df_upload["target"].iloc[0])
            true_label = LABEL_MAP.get(true_val, str(true_val))
        return render_template(
            "result.html",
            app_name=APP_NAME,
            features=top_features,
            inputs=input_dict,
            label=LABEL_MAP.get(label_id, str(label_id)),
            label_id=label_id,
            prob_normal=prob_normal * 100,
            prob_attack=prob_attack * 100,
            contributions=contributions,
            true_label=true_label,
            from_file=True,
        )
    except Exception as e:
        flash(f"Error: {str(e)}", "error")
        return redirect(url_for("predict_page"))

@app.route("/download_sample")
def download_sample():
    df = get_dataset()
    if df is None:
        return jsonify({"error": "Dataset not found"}), 404
    sample = df.sample(1)
    output = io.StringIO()
    sample.to_csv(output, index=False)
    output.seek(0)
    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment;filename=traffic_sample.csv"},
    )

@app.route("/live")
def live_page():
    return render_template("live.html", app_name=APP_NAME)

@app.route("/api/live_sample")
def api_live_sample():
    try:
        df = get_dataset()
        if df is None:
            return jsonify({"success": False, "error": "Dataset not found"}), 404
        sample = df.sample(1)
        true_label_id = int(sample["target"].iloc[0]) if "target" in sample.columns else None
        X = sample[top_features].copy()
        label_id, prob_normal, prob_attack = predict_df(X)
        input_dict = {k: float(v) for k, v in X.iloc[0].to_dict().items()}
        contributions = get_feature_contributions(input_dict, label_id)
        proto_val = input_dict.get("protocoltype", 1.0)
        proto_display = {0.0: "ICMP", 1.0: "TCP", 2.0: "UDP"}.get(proto_val, str(proto_val))
        return jsonify({
            "success": True,
            "prediction": LABEL_MAP[label_id],
            "label_id": label_id,
            "true_label": LABEL_MAP.get(true_label_id) if true_label_id is not None else None,
            "prob_normal": round(prob_normal * 100, 2),
            "prob_attack": round(prob_attack * 100, 2),
            "inputs": input_dict,
            "proto_display": proto_display,
            "contributions": contributions[:5],
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route("/about")
def about_page():
    return render_template("about.html", app_name=APP_NAME)

@app.route("/results")
def results():
    metrics = {
        "accuracy": 99.92,
        "precision": 99.98,
        "recall": 99.87,
        "f1_score": 99.92,
        "model_type": "XGBoost",
        "features_count": len(top_features),
        "dataset": "NSL-KDD",
    }
    return render_template("results.html", app_name=APP_NAME, metrics=metrics)

@app.route("/features")
def features_page():
    feature_descriptions = {
        "srcbytes": "Number of bytes sent from source",
        "protocoltype": "Protocol type (0=ICMP, 1=TCP, 2=UDP)",
        "lastflag": "Last packet flag value",
        "count": "Number of connections in last 2 seconds",
        "dsthostsrvcount": "Number of connections to destination host service",
        "dsthostsrvserrorrate": "Rate of SYN errors",
        "dstbytes": "Number of bytes sent to destination",
        "diffsrvrate": "Rate of different services",
        "loggedin": "Login status (0/1)",
        "dsthostsamesrcportrate": "Rate of same source port",
    }
    return render_template(
        "features.html",
        app_name=APP_NAME,
        features=top_features,
        descriptions=feature_descriptions,
    )

@app.route("/api/predict", methods=["POST"])
def api_predict():
    try:
        data = request.get_json()
        values = [float(data.get(f, 0)) for f in top_features]
        X = pd.DataFrame([values], columns=top_features)
        label_id, prob_normal, prob_attack = predict_df(X)
        return jsonify({
            "success": True,
            "prediction": LABEL_MAP[label_id],
            "label_id": label_id,
            "probabilities": {
                "normal": round(prob_normal * 100, 2),
                "attack": round(prob_attack * 100, 2),
            },
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400

@app.route("/api/random_example")
def api_random_example():
    try:
        label_type = request.args.get("label", "normal").lower()
        df = get_dataset()
        if df is None:
            return jsonify({"success": False, "error": "Dataset not found"}), 404
        if "target" not in df.columns:
            return jsonify({"success": False, "error": "Dataset has no 'target' column"}), 500
        target_val = 1 if label_type == "normal" else 0
        filtered = df[df["target"] == target_val]
        if filtered.empty:
            return jsonify({"success": False, "error": f"No {label_type} samples found"}), 404
        sample = filtered.sample(1)
        X = sample[top_features].iloc[0].to_dict()
        proto_val = float(X.get("protocoltype", 1.0))
        proto_display = {0.0: "icmp", 1.0: "tcp", 2.0: "udp"}.get(proto_val, "tcp")
        return jsonify({
            "success": True,
            "data": {k: float(v) for k, v in X.items()},
            "proto_display": proto_display,
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)