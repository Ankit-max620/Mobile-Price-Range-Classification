
import os
import joblib
import pandas as pd
import numpy as np

from flask import Flask, render_template, request
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from src.pipeline.predict_pipeline import (
    CustomData,
    PredictPipeline,
    FEATURE_COLUMNS
)

app = Flask(__name__)

MODEL_PATH = os.path.join("artifacts", "model.pkl")
TEST_PATH = os.path.join("artifacts", "test.csv")
TRAIN_PATH = os.path.join("artifacts", "train.csv")



def get_model_metrics():
    # Load trained model
    model = joblib.load(MODEL_PATH)

    # Load test dataset
    test_data = pd.read_csv(TEST_PATH)

    X_test = test_data[FEATURE_COLUMNS]
    y_test = test_data["price_range"]

    # Generate predictions
    predictions = model.predict(X_test)

    # Calculate feature importance from Logistic Regression
    classifier = model.named_steps["classifier"]
    coefficients = classifier.coef_

    importance = abs(coefficients).mean(axis=0)

    ranking = sorted(
        zip(FEATURE_COLUMNS, importance),
        key=lambda item: item[1],
        reverse=True
    )

    feature_importance = [
        {
            "feature": feature,
            "importance": round(float(score), 4)
        }
        for feature, score in ranking
    ]

    # Calculate all model metrics
    return {
        "accuracy": round(
            accuracy_score(y_test, predictions) * 100, 2
        ),

        "precision": round(
            precision_score(
                y_test, predictions, average="weighted"
            ) * 100, 2
        ),

        "recall": round(
            recall_score(
                y_test, predictions, average="weighted"
            ) * 100, 2
        ),

        "f1_score": round(
            f1_score(
                y_test, predictions, average="weighted"
            ) * 100, 2
        ),

        "confusion_matrix": confusion_matrix(
            y_test, predictions, labels=[0, 1, 2, 3]
        ).tolist(),

        "class_report": classification_report(
            y_test,
            predictions,
            labels=[0, 1, 2, 3],
            output_dict=True,
            zero_division=0
        ),

        "class_distribution": (
            pd.read_csv(TRAIN_PATH)["price_range"]
            .value_counts()
            .sort_index()
            .to_dict()
        ),

        "feature_importance": feature_importance
    }



def get_dashboard_charts():
    """Build all dashboard chart data from the real training dataset."""
    df = pd.read_csv(TRAIN_PATH)
    class_labels = [str(x) for x in sorted(df["price_range"].dropna().unique())]
    numeric_features = [
        "battery_power", "clock_speed", "fc", "int_memory", "mobile_wt",
        "n_cores", "pc", "px_height", "px_width", "ram", "sc_h",
        "sc_w", "talk_time"
    ]
    available = [c for c in numeric_features if c in df.columns]
    grouped = df.groupby("price_range")

    def class_means(column):
        values = grouped[column].mean().reindex(sorted(df["price_range"].unique()))
        return [round(float(v), 2) if pd.notna(v) else None for v in values]

    def histogram(column, bins=12):
        values = pd.to_numeric(df[column], errors="coerce").dropna()
        counts, edges = np.histogram(values, bins=bins)
        labels = [f"{edges[i]:.0f}–{edges[i+1]:.0f}" for i in range(len(edges)-1)]
        return labels, counts.astype(int).tolist()

    charts = {
        "class_labels": class_labels,
        "class_counts": [int(v) for v in df["price_range"].value_counts().reindex(sorted(df["price_range"].unique())).fillna(0)],
        "feature_names": available,
        "feature_importance_labels": [],
        "feature_importance_values": [],
        "ram_by_class": class_means("ram"),
        "battery_by_class": class_means("battery_power"),
        "front_camera_by_class": class_means("fc"),
        "rear_camera_by_class": class_means("pc"),
        "internal_memory_by_class": class_means("int_memory"),
        "clock_speed_by_class": class_means("clock_speed"),
        "weight_by_class": class_means("mobile_wt"),
        "talk_time_by_class": class_means("talk_time"),
        "screen_height_by_class": class_means("sc_h"),
        "screen_width_by_class": class_means("sc_w"),
        "pixel_width_by_class": class_means("px_width"),
        "pixel_height_by_class": class_means("px_height"),
    }
    for col in ["four_g", "three_g", "blue", "dual_sim", "wifi", "touch_screen"]:
        if col in df:
            charts.setdefault("connectivity", {})[col] = [
                round(float(grouped[col].mean().reindex(sorted(df["price_range"].unique())).fillna(0).iloc[i] * 100), 1)
                for i in range(len(class_labels))
            ]
    charts["ram_hist_labels"], charts["ram_hist_values"] = histogram("ram")
    charts["battery_hist_labels"], charts["battery_hist_values"] = histogram("battery_power")
    charts["correlation_labels"] = available
    charts["correlation_matrix"] = df[available].corr().round(2).fillna(0).values.tolist()
    return charts



def get_explore_summary():
    """Summarize the real training data for the Smartphone Analysis page."""
    df = pd.read_csv(TRAIN_PATH)
    class_counts = (
        df["price_range"].value_counts().sort_index().to_dict()
        if "price_range" in df.columns else {}
    )

    def average(column):
        if column not in df.columns:
            return None
        value = pd.to_numeric(df[column], errors="coerce").mean()
        return round(float(value), 1) if pd.notna(value) else None

    return {
        "records": int(len(df)),
        "classes": int(df["price_range"].nunique()) if "price_range" in df.columns else 0,
        "avg_ram": average("ram"),
        "avg_battery": average("battery_power"),
        "avg_weight": average("mobile_wt"),
        "avg_memory": average("int_memory"),
        "class_labels": [str(k) for k in class_counts.keys()],
        "class_counts": [int(v) for v in class_counts.values()],
        "ram_by_class": [
            round(float(v), 1)
            for v in df.groupby("price_range")["ram"].mean().sort_index().tolist()
        ] if "ram" in df.columns and "price_range" in df.columns else [],
        "battery_by_class": [
            round(float(v), 1)
            for v in df.groupby("price_range")["battery_power"].mean().sort_index().tolist()
        ] if "battery_power" in df.columns and "price_range" in df.columns else [],
    }


def get_recommended_phones(predicted_class):
    catalogue_path = os.path.join("data", "catalogue", "smartphones.csv")
    if not os.path.exists(catalogue_path):
        return []
    phones = pd.read_csv(catalogue_path)
    price_col = "price_inr" if "price_inr" in phones.columns else "indicative_price_inr"
    if price_col not in phones.columns:
        return []
    phones[price_col] = pd.to_numeric(phones[price_col], errors="coerce")
    # Provisional catalogue bands only; the classifier itself predicts relative classes.
    bands = {0: (0, 14999), 1: (15000, 24999), 2: (25000, 39999), 3: (40000, float("inf"))}
    low, high = bands[int(predicted_class)]
    matches = phones[phones[price_col].between(low, high, inclusive="both")].copy()
    if price_col != "price_inr":
        matches["price_inr"] = matches[price_col]
    return matches.sort_values("price_inr").head(8).to_dict("records")


def render_page(page, **extra_context):
    try:
        metrics = get_model_metrics()
    except Exception as e:
        print("Dashboard error:", e)
        metrics = None

    try:
        dashboard_charts = get_dashboard_charts()
    except Exception as e:
        print("Dashboard charts error:", e)
        dashboard_charts = None

    try:
        explore_summary = get_explore_summary()
    except Exception as e:
        print("Smartphone analysis summary error:", e)
        explore_summary = None

    return render_template(
        "index.html",
        page=page,
        metrics=metrics,
        dashboard_charts=dashboard_charts,
        explore_summary=explore_summary,
        feature_importance=(
            metrics["feature_importance"] if metrics else []
        ),
        **extra_context
    )


@app.route("/")
@app.route("/dashboard")
def dashboard():
    return render_page("dashboard")


@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "GET":
        return render_page("predict")

    try:
        data = CustomData(
            battery_power=float(request.form["battery_power"]),
            blue=int(request.form["blue"]),
            clock_speed=float(request.form["clock_speed"]),
            dual_sim=int(request.form["dual_sim"]),
            fc=float(request.form["fc"]),
            four_g=int(request.form["four_g"]),
            int_memory=float(request.form["int_memory"]),
            m_dep=float(request.form["m_dep"]),
            mobile_wt=float(request.form["mobile_wt"]),
            n_cores=float(request.form["n_cores"]),
            pc=float(request.form["pc"]),
            px_height=float(request.form["px_height"]),
            px_width=float(request.form["px_width"]),
            ram=float(request.form["ram"]),
            sc_h=float(request.form["sc_h"]),
            sc_w=float(request.form["sc_w"]),
            talk_time=float(request.form["talk_time"]),
            three_g=int(request.form["three_g"]),
            touch_screen=int(request.form["touch_screen"]),
            wifi=int(request.form["wifi"])
        )

        input_df = data.get_data_as_dataframe()

        predicted_class, confidence, probabilities = (
            PredictPipeline().predict(input_df)
        )

        return render_page(
            "predict",
            prediction=f"Price Range Class {int(predicted_class)}",
            predicted_class=int(predicted_class),
            confidence=f"{confidence:.2f}%",
            probabilities=probabilities,
            recommended_phones=get_recommended_phones(predicted_class)
        )

    except Exception as error:
        return render_page(
            "predict",
            error=f"Prediction error: {str(error)}",
            recommended_phones=[]
        )


@app.route("/model-performance")
def model_performance():
    return render_page("performance")


@app.route("/explainability")
def explainability():
    return render_page("explainability")


@app.route("/explore")
def explore():
    catalogue_path = os.path.join("data", "catalogue", "smartphones.csv")
    phones = pd.DataFrame()
    catalogue_available = os.path.exists(catalogue_path)

    if catalogue_available:
        try:
            phones = pd.read_csv(catalogue_path)
            if "price_inr" not in phones.columns and "indicative_price_inr" in phones.columns:
                phones["price_inr"] = phones["indicative_price_inr"]
            if "price_inr" not in phones.columns:
                phones["price_inr"] = pd.NA

            for column in ["brand", "model"]:
                if column not in phones.columns:
                    phones[column] = "Unknown"

            phones["price_inr"] = pd.to_numeric(
                phones["price_inr"], errors="coerce"
            )
        except Exception as error:
            print("Catalogue loading error:", error)
            phones = pd.DataFrame()
            catalogue_available = False

    search_query = request.args.get("search", "").strip()
    selected_brand = request.args.get("brand", "").strip()
    max_price = request.args.get("max_price", "").strip()

    filtered = phones.copy()

    if not filtered.empty and search_query:
        mask = (
            filtered["brand"].astype(str).str.contains(
                search_query, case=False, na=False
            )
            | filtered["model"].astype(str).str.contains(
                search_query, case=False, na=False
            )
        )
        filtered = filtered[mask]

    if not filtered.empty and selected_brand:
        filtered = filtered[
            filtered["brand"].astype(str) == selected_brand
        ]

    if not filtered.empty and max_price:
        try:
            filtered = filtered[
                filtered["price_inr"] <= float(max_price)
            ]
        except ValueError:
            max_price = ""

    brands = (
        sorted(phones["brand"].dropna().astype(str).unique().tolist())
        if not phones.empty else []
    )

    return render_page(
        "explore",
        phones=filtered.to_dict("records"),
        brands=brands,
        catalogue_available=catalogue_available,
        catalogue_count=int(len(phones)),
        search_query=search_query,
        selected_brand=selected_brand,
        max_price=max_price
    )


@app.route("/compare", methods=["GET", "POST"])
def compare():
    catalogue_path = os.path.join(
        "data", "catalogue", "smartphones.csv"
    )

    phones_df = pd.read_csv(catalogue_path)

    # Clean catalogue values
    phones_df["brand"] = phones_df["brand"].fillna("Unknown").astype(str)
    phones_df["model"] = phones_df["model"].fillna("Unknown").astype(str)

    # Create a unique selection value for every phone
    phones_df["phone_key"] = (
        phones_df["brand"] + "||" + phones_df["model"]
    )

    selected_keys = [
        request.values.get(f"phone{i}", "").strip()
        for i in range(1, 4)
    ]

    selected_keys = [key for key in selected_keys if key]

    # Retrieve selected smartphones
    selected_phones = []

    for key in selected_keys:
        match = phones_df[phones_df["phone_key"] == key]

        if not match.empty:
            selected_phones.append(
                match.iloc[0].to_dict()
            )

    # Available phones for dropdowns
    available_phones = phones_df.sort_values(
        ["brand", "model"]
    ).to_dict("records")

    return render_page(
        "compare",
        available_phones=available_phones,
        selected_phones=selected_phones,
        selected_keys=selected_keys
    )



@app.route("/brands")
def brands():
    catalogue_path = os.path.join(
        "data", "catalogue", "smartphones.csv"
    )

    df = pd.read_csv(catalogue_path)

    required_columns = [
        "brand", "company", "hq_city", "hq_country",
        "hq_latitude", "hq_longitude"
    ]

    brand_df = df[required_columns].drop_duplicates(
        subset=["brand"]
    ).copy()

    phone_counts = df.groupby("brand").size().to_dict()

    brand_locations = []

    for _, row in brand_df.iterrows():
        if pd.isna(row["hq_latitude"]) or pd.isna(row["hq_longitude"]):
            continue

        brand_locations.append({
            "brand": str(row["brand"]),
            "company": str(row["company"]),
            "city": str(row["hq_city"]),
            "country": str(row["hq_country"]),
            "latitude": float(row["hq_latitude"]),
            "longitude": float(row["hq_longitude"]),
            "phone_count": int(phone_counts.get(row["brand"], 0))
        })

    return render_page(
        "brands",
        brand_locations=brand_locations,
        total_brands=len(brand_locations),
        total_phones=len(df)
    )


@app.route("/about")
def about():
    return render_page("about")


if __name__ == "__main__":
    app.run(debug=True)
