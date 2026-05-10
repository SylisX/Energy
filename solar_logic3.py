import pandas as pd
import numpy as np
import joblib
import os

# --------------------- Paths ---------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "solar_dataset_v3.csv")
MODEL_PATH = os.path.join(BASE_DIR, "model", "solar_model3.pkl")

# --------------------- Lazy Globals ---------------------
df = None
model = None
loaded = False


def load_resources():
    global df, model, loaded

    if loaded:
        return

    df = pd.read_csv(DATA_PATH)
    df['City_clean'] = df['City'].str.strip().str.lower()

    model = joblib.load(MODEL_PATH)

    loaded = True


# --------------------- Core Function ---------------------
def predict_energy(city_name, panel_area, efficiency=15):
    load_resources()

    city_name_clean = city_name.strip().lower()

    if city_name_clean not in df['City_clean'].values:
        return None, "City not found!"

    city_data = df[df['City_clean'] == city_name_clean]

    lat = city_data['Latitude'].iloc[0]
    lon = city_data['Longitude'].iloc[0]

    monthly_radiation = []

    for month in range(1, 13):
        m = city_data[city_data['Month'] == month]

        temp = m['Temperature'].mean() if not m.empty else city_data['Temperature'].mean()
        cloud = m['Cloud'].mean() if not m.empty else city_data['Cloud'].mean()
        humidity = m['Humidity'].mean() if not m.empty else city_data['Humidity'].mean()

        input_df = pd.DataFrame([[lat, lon, month, temp, cloud, humidity]],
                                columns=["Latitude", "Longitude", "Month",
                                         "Temperature", "Cloud", "Humidity"])

        monthly_radiation.append(model.predict(input_df)[0])

    days = [31,28,31,30,31,30,31,31,30,31,30,31]

    def adjust_eff(temp, base):
        return base * (1 - 0.004 * (temp - 25))

    energy = []

    for rad, d, month in zip(monthly_radiation, days, range(1, 13)):
        temp = city_data[city_data['Month'] == month]['Temperature'].mean()

        eff = adjust_eff(temp, efficiency / 100)
        energy.append(rad * panel_area * eff * d)

    df_out = pd.DataFrame({
        "Month": range(1, 13),
        "Radiation": monthly_radiation,
        "Energy": energy,
        "Efficiency": [efficiency]*12
    })

    return df_out, sum(energy)


# --------------------- CLI TEST (CMD SAFE) ---------------------
if __name__ == "__main__":
    print("\n=== SOLAR ENERGY TEST MODE ===\n")

    city = input("Enter city: ")
    area = float(input("Panel area (m²): "))
    eff = float(input("Efficiency (%): "))

    result = predict_energy(city, area, eff)

    if result[0] is None:
        print(result[1])
    else:
        df_out, total = result
        print("\nMONTHLY OUTPUT:\n")
        print(df_out)
        print(f"\nTOTAL ENERGY: {total:.2f} kWh")