
import os
import joblib
import pandas as pd


FEATURE_COLUMNS = [
    "battery_power", "blue", "clock_speed", "dual_sim", "fc",
    "four_g", "int_memory", "m_dep", "mobile_wt", "n_cores",
    "pc", "px_height", "px_width", "ram", "sc_h", "sc_w",
    "talk_time", "three_g", "touch_screen", "wifi"
]


class CustomData:

    def __init__(
        self, battery_power, blue, clock_speed, dual_sim, fc,
        four_g, int_memory, m_dep, mobile_wt, n_cores,
        pc, px_height, px_width, ram, sc_h, sc_w,
        talk_time, three_g, touch_screen, wifi
    ):
        self.battery_power = battery_power
        self.blue = blue
        self.clock_speed = clock_speed
        self.dual_sim = dual_sim
        self.fc = fc
        self.four_g = four_g
        self.int_memory = int_memory
        self.m_dep = m_dep
        self.mobile_wt = mobile_wt
        self.n_cores = n_cores
        self.pc = pc
        self.px_height = px_height
        self.px_width = px_width
        self.ram = ram
        self.sc_h = sc_h
        self.sc_w = sc_w
        self.talk_time = talk_time
        self.three_g = three_g
        self.touch_screen = touch_screen
        self.wifi = wifi

    def get_data_as_dataframe(self):
        data = {
            column: [getattr(self, column)]
            for column in FEATURE_COLUMNS
        }

        return pd.DataFrame(data, columns=FEATURE_COLUMNS)


class PredictPipeline:

    def predict(self, features):
        model_path = os.path.join("artifacts", "model.pkl")

        model = joblib.load(model_path)

        prediction = model.predict(features)
        probabilities = model.predict_proba(features)[0]

        predicted_class = int(prediction[0])
        confidence = float(max(probabilities) * 100)

        probability_details = []

        for class_label, probability in zip(
            model.classes_, probabilities
        ):
            probability_details.append({
                "class": int(class_label),
                "probability": round(float(probability) * 100, 2)
            })

        return predicted_class, confidence, probability_details
