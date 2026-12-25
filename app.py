
from flask import Flask, render_template, request
from src.pipeline.predict_pipeline import CustomData, PredictPipeline

app = Flask(__name__)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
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

        pipeline = PredictPipeline()
        predicted_class, confidence = pipeline.predict(input_df)

        return render_template(
            "index.html",
            prediction=f"Price Range Class {predicted_class}",
            confidence=f"{confidence:.2f}%"
        )

    except Exception as e:
        return render_template(
            "index.html",
            error=f"Prediction error: {str(e)}"
        )


if __name__ == "__main__":
    app.run(debug=True)
