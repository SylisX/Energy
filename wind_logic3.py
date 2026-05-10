import pandas as pd
import numpy as np
import joblib
import os

# --------------------- Paths ---------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "wind_dataset_v3.csv")
MODEL_PATH = os.path.join(BASE_DIR, "model", "wind_model3.pkl")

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


# --------------------- Prediction Function ---------------------
def predict_wind_energy(city_name, rotor_radius, efficiency=35):

    load_resources()

    city_name_clean = city_name.strip().lower()

    # faster lookup (better than scanning .values each time)
    city_mask = df['City_clean'] == city_name_clean

    if not city_mask.any():
        return None, "City not found!"

    city_data = df[city_mask]

    latitude = city_data["Latitude"].iloc[0]
    longitude = city_data["Longitude"].iloc[0]

    wind_speeds = []

    for month in range(1, 13):
        month_data = city_data[city_data["Month"] == month]

        if month_data.empty:
            temp = city_data["Temperature"].mean()
            pressure = city_data["Pressure"].mean()
            dir_x = city_data["WindDir_X"].mean()
            dir_y = city_data["WindDir_Y"].mean()
        else:
            temp = month_data["Temperature"].mean()
            pressure = month_data["Pressure"].mean()
            dir_x = month_data["WindDir_X"].mean()
            dir_y = month_data["WindDir_Y"].mean()

        input_df = pd.DataFrame(
            [[latitude, longitude, month, temp, pressure, dir_x, dir_y]],
            columns=["Latitude", "Longitude", "Month", "Temperature",
                     "Pressure", "WindDir_X", "WindDir_Y"]
        )

        wind_speeds.append(model.predict(input_df)[0])

    # --------------------- Energy Calculation ---------------------
    air_density = 1.225
    rotor_area = np.pi * rotor_radius ** 2
    Cp = efficiency / 100

    avg_days = [31,28,31,30,31,30,31,31,30,31,30,31]

    monthly_energy = []

    for v, days in zip(wind_speeds, avg_days):
        energy = 0.5 * air_density * rotor_area * (v ** 3) * Cp * days * 24 / 1000
        monthly_energy.append(energy)

    monthly_df = pd.DataFrame({
        "Month": range(1, 13),
        "Predicted Wind Speed (m/s)": wind_speeds,
        "Energy Produced (kWh)": monthly_energy
    })

    return monthly_df, sum(monthly_energy)


# --------------------- Local CMD Testing ---------------------
if __name__ == "__main__":

    print("\n=== WIND ENERGY TEST MODE ===\n")

    city = input("Enter city name: ")
    radius = float(input("Enter rotor radius (m): "))
    eff = float(input("Enter efficiency (%): "))

    result = predict_wind_energy(city, radius, eff)

    if result[0] is None:
        print(result[1])
    else:
        df_out, total = result
        print("\nMONTHLY OUTPUT:\n")
        print(df_out)
        print(f"\nANNUAL ENERGY OUTPUT: {total:.2f} kWh")