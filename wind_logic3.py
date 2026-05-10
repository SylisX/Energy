import pandas as pd
import numpy as np
import joblib
import os

# --------------------- Load Dataset & Model ---------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

df = pd.read_csv(os.path.join(BASE_DIR, "data", "wind_dataset_v3.csv"))
model = joblib.load(os.path.join(BASE_DIR, "model", "wind_model3.pkl"))

# Clean city names
df['City_clean'] = df['City'].str.strip().str.lower()

# --------------------- Prediction Function ---------------------
def predict_wind_energy(city_name, rotor_radius, efficiency=35):

    city_name_clean = city_name.strip().lower()

    # City validation
    if city_name_clean not in df['City_clean'].values:
        return None, "City not found!"

    # Get all data for that city
    city_data = df[df['City_clean'] == city_name_clean]

    wind_speeds = []

    # Coordinates (same for all rows)
    latitude = city_data["Latitude"].iloc[0]
    longitude = city_data["Longitude"].iloc[0]

    # --------------------- Month-wise Prediction ---------------------
    for month in range(1, 13):
        month_data = city_data[city_data["Month"] == month]

        # Handle missing monthly data safely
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

        # Model input
        input_df = pd.DataFrame(
            [[latitude, longitude, month, temp, pressure, dir_x, dir_y]],
            columns=["Latitude", "Longitude", "Month", "Temperature",
                     "Pressure", "WindDir_X", "WindDir_Y"]
        )

        pred = model.predict(input_df)[0]
        wind_speeds.append(pred)

    # --------------------- Energy Calculation ---------------------
    air_density = 1.225  # kg/m³
    rotor_area = np.pi * rotor_radius**2
    Cp = efficiency / 100

    # Days in each month
    avg_days = [31,28,31,30,31,30,31,31,30,31,30,31]

    monthly_energy = []

    for v, days in zip(wind_speeds, avg_days):
        # Power formula for wind energy
        energy = 0.5 * air_density * rotor_area * (v ** 3) * Cp * days * 24 / 1000
        monthly_energy.append(energy)

    # --------------------- Create DataFrame ---------------------
    monthly_df = pd.DataFrame({
        "Month": range(1, 13),
        "Predicted Wind Speed (m/s)": wind_speeds,
        "Energy Produced (kWh)": monthly_energy
    })

    # Annual energy calculation
    annual_energy = sum(monthly_energy)

    return monthly_df, annual_energy


# --------------------- Example Run ---------------------
if __name__ == "__main__":

    city = input("Enter city name: ")
    radius = float(input("Enter rotor radius (m): "))
    eff = float(input("Enter efficiency (%): "))

    monthly_df, annual_energy = predict_wind_energy(city, radius, eff)

    if monthly_df is None:
        print(annual_energy)
    else:
        print("\nMonthly Prediction:\n")
        print(monthly_df)

        print(f"\nAnnual Energy Output: {annual_energy:.2f} kWh")