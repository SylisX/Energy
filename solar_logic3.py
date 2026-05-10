import pandas as pd
import numpy as np
import joblib
import os

# --------------------- Paths ---------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "solar_dataset_v3.csv")
MODEL_PATH = os.path.join(BASE_DIR, "model", "solar_model3.pkl")

# --------------------- Lazy Loading (IMPORTANT FIX) ---------------------
df = None
model = None


def load_resources():
    global df, model

    if df is None:
        df = pd.read_csv(DATA_PATH)
        df['City_clean'] = df['City'].str.strip().str.lower()

    if model is None:
        model = joblib.load(MODEL_PATH)


# --------------------- Prediction Function ---------------------
def predict_energy(city_name, panel_area, efficiency=15):
    load_resources()

    city_name_clean = city_name.strip().lower()

    if city_name_clean not in df['City_clean'].values:
        return None, "City not found!"

    city_data = df[df['City_clean'] == city_name_clean]

    latitude = city_data['Latitude'].iloc[0]
    longitude = city_data['Longitude'].iloc[0]

    monthly_radiation = []

    for month in range(1, 13):
        month_data = city_data[city_data['Month'] == month]

        if month_data.empty:
            temp = city_data['Temperature'].mean()
            cloud = city_data['Cloud'].mean()
            humidity = city_data['Humidity'].mean()
        else:
            temp = month_data['Temperature'].mean()
            cloud = month_data['Cloud'].mean()
            humidity = month_data['Humidity'].mean()

        input_df = pd.DataFrame(
            [[latitude, longitude, month, temp, cloud, humidity]],
            columns=["Latitude", "Longitude", "Month", "Temperature", "Cloud", "Humidity"]
        )

        pred = model.predict(input_df)[0]
        monthly_radiation.append(pred)

    avg_days = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]

    def adjusted_efficiency(temp, base_eff, beta=0.004):
        return base_eff * (1 - beta * (temp - 25))

    monthly_energy = []

    for rad, days, month in zip(monthly_radiation, avg_days, range(1, 13)):
        month_data = city_data[city_data['Month'] == month]

        if month_data.empty:
            temp = city_data['Temperature'].mean()
        else:
            temp = month_data['Temperature'].mean()

        eff_adj = adjusted_efficiency(temp, efficiency / 100)
        energy = rad * panel_area * eff_adj * days
        monthly_energy.append(energy)

    monthly_df = pd.DataFrame({
        "Month": range(1, 13),
        "Predicted Radiation (kWh/m²)": monthly_radiation,
        "Energy Produced (kWh)": monthly_energy,
        "Efficiency (%)": [efficiency] * 12
    })

    annual_energy = sum(monthly_energy)

    return monthly_df, annual_energy


# --------------------- Local Testing Only ---------------------
if __name__ == "__main__":
    city = input("Enter city name: ")
    area = float(input("Enter panel area (m²): "))
    eff = float(input("Enter efficiency (%): "))

    monthly_df, annual_energy = predict_energy(city, area, eff)

    if monthly_df is None:
        print(annual_energy)
    else:
        print("\nMonthly Prediction:\n")
        print(monthly_df)
        print(f"\nAnnual Energy Output: {annual_energy:.2f} kWh")