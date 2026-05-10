import os
import time
import pandas as pd
import matplotlib
matplotlib.use('Agg')

from flask import Flask, render_template, request

from solar_logic3 import predict_energy as predict_solar
from wind_logic3 import predict_wind_energy as predict_wind

import matplotlib.pyplot as plt

# ---------------- APP ----------------
app = Flask(__name__)

# ---------------- LOAD DATASET (FOR CITY DROPDOWN ONLY) ----------------
solar_df = pd.read_csv("data/solar_dataset_v3.csv")
wind_df = pd.read_csv("data/wind_dataset_v3.csv")

cities = sorted(
    list(
        set(solar_df['City'].str.strip())
        .union(set(wind_df['City'].str.strip()))
    )
)

print("Flask started successfully")
print("Cities loaded:", len(cities))

# ---------------- HOME ----------------
@app.route('/')
def home():
    return render_template(
        "index.html",
        cities=cities,
        table="",
        annual="",
        error=""
    )


# ---------------- PREDICT ----------------
@app.route('/predict', methods=['POST'])
def predict():

    try:
        energy_type = request.form.get('type')
        city = request.form.get('city')
        efficiency = request.form.get('efficiency')

        # ---------------- BASIC VALIDATION ----------------
        if not energy_type or not city or not efficiency:
            return render_template(
                "index.html",
                error="Missing required inputs",
                cities=cities
            )

        efficiency = float(efficiency)

        # ---------------- SOLAR ----------------
        if energy_type == "solar":

            area = request.form.get('area')
            if not area:
                return render_template(
                    "index.html",
                    error="Panel area missing",
                    cities=cities
                )

            area = float(area)
            result, annual = predict_solar(city, area, efficiency)

        # ---------------- WIND ----------------
        else:

            radius = request.form.get('radius')
            if not radius:
                return render_template(
                    "index.html",
                    error="Rotor radius missing",
                    cities=cities
                )

            radius = float(radius)
            result, annual = predict_wind(city, radius, efficiency)

        # ---------------- RESULT CHECK ----------------
        if result is None or result.empty:
            return render_template(
                "index.html",
                error=str(annual),
                cities=cities,
                table="",
                annual=""
            )

        table = result.to_html(classes='table', index=False)

        # ---------------- COLUMN CHECK ----------------
        if "Energy Produced (kWh)" not in result.columns:
            return render_template(
                "index.html",
                error="Invalid model output format",
                cities=cities
            )

        x = result["Month"].astype(str)
        y = pd.to_numeric(result["Energy Produced (kWh)"], errors='coerce').fillna(0)

        os.makedirs("static", exist_ok=True)

        # ---------------- LINE GRAPH ----------------
        plt.figure(figsize=(9, 5))
        plt.plot(x, y, marker='o', linewidth=2)
        plt.title(f"{energy_type.capitalize()} Energy - Line Graph")
        plt.xlabel("Month")
        plt.ylabel("Energy (kWh)")
        plt.tight_layout()
        plt.savefig("static/line.png", dpi=150)
        plt.close()

        # ---------------- BAR GRAPH ----------------
        plt.figure(figsize=(9, 5))
        plt.bar(x, y)
        plt.title(f"{energy_type.capitalize()} Energy - Bar Graph")
        plt.xlabel("Month")
        plt.ylabel("Energy (kWh)")
        plt.tight_layout()
        plt.savefig("static/bar.png", dpi=150)
        plt.close()

        cache_buster = str(time.time())

        return render_template(
            "index.html",
            cities=cities,
            table=table,
            annual=round(float(annual), 2),
            line_graph=f"line.png?v={cache_buster}",
            bar_graph=f"bar.png?v={cache_buster}"
        )

    except Exception as e:
        return render_template(
            "index.html",
            error=str(e),
            cities=cities,
            table="",
            annual=""
        )


# ---------------- RUN ----------------
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)