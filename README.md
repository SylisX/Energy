# Renewable Energy Production Predictor

A Flask web application that estimates monthly and annual solar or wind energy production for a selected city. It uses pre-trained Random Forest regression models to estimate solar radiation or wind speed from location and weather features, then applies simplified energy equations using the user-provided installation size and efficiency.

## Features

- Select a city from the locations in the committed solar and wind datasets.
- Choose solar or wind prediction.
- Enter solar panel area and efficiency, or wind rotor radius and efficiency.
- View monthly output, an annual total, and line and bar charts.
- Normalize city-name whitespace and letter case before lookup.

## How predictions are produced

### Solar

The solar model predicts monthly solar radiation from latitude, longitude, month, temperature, cloud cover, and humidity. The application then estimates energy from predicted radiation, panel area, temperature-adjusted panel efficiency, and the number of days in each month.

### Wind

The wind model predicts monthly wind speed from latitude, longitude, month, temperature, pressure, and the X/Y representation of wind direction. The application estimates energy using rotor swept area (`π × radius²`), air density (1.225 kg/m³), the entered efficiency as a power coefficient, predicted wind speed cubed, and the hours in each month.

These are educational estimates based on the supplied datasets and simplified physical assumptions. They are not guaranteed measurements or engineering-grade production forecasts.

## Technology

- Python
- Flask and Jinja templates
- pandas and NumPy for data handling and calculations
- scikit-learn Random Forest regression models, loaded through joblib
- Matplotlib for result charts
- HTML and CSS for the interface
- Select2 and jQuery from CDNs for searchable city selection
- Gunicorn is listed as a deployment dependency

## Repository contents

```text
.
├── data/
│   ├── solar_dataset_v3.csv
│   └── wind_dataset_v3.csv
├── model/
│   ├── solar_model3.pkl
│   └── wind_model3.pkl
├── static/
│   ├── bar.png
│   ├── default.jpg
│   ├── line.png
│   ├── solar.jpg
│   ├── style.css
│   └── wind.jpg
├── templates/
│   └── index.html
├── flask_app2.py
├── solar_logic3.py
├── wind_logic3.py
├── requirements.txt
└── .gitignore
```

The repository’s `.gitignore` excludes `notebook/`, `Extra/`, Python cache files, and Jupyter notebooks. The model training notebooks and additional dataset-generation materials therefore are not part of this Git version. The CSV datasets and serialized model files are committed directly under `data/` and `model/`.

## Run locally

Use Python 3. Install the dependencies from the repository root:

```bash
python -m venv .venv
```

Activate the virtual environment, then run:

```bash
python -m pip install -r requirements.txt
python flask_app2.py
```

Open <http://127.0.0.1:10000> in a browser. Run the commands from the repository root because the Flask app loads the CSV files using relative paths. The app also reads the `PORT` environment variable and defaults to port `10000`.

## Input data and models

Each committed CSV contains 93,312 rows, including a header row, and has city, coordinates, year/month, and weather or energy-target fields. Solar model features are `Latitude`, `Longitude`, `Month`, `Temperature`, `Cloud`, and `Humidity`; its target is `Solar_Radiation`. Wind model features are `Latitude`, `Longitude`, `Month`, `Temperature`, `Pressure`, `WindDir_X`, and `WindDir_Y`; its target is `WindSpeed`.

The pre-trained `.pkl` files are loaded at runtime from `model/`. They were serialized with joblib and scikit-learn. Use compatible Python, joblib, NumPy, and scikit-learn versions when loading the models; the repository does not pin dependency versions.

## Current implementation note

The committed solar prediction function returns its generated energy column as `Energy`, while the Flask route expects `Energy Produced (kWh)` for charting. As currently written, the solar route can return an “Invalid model output format” error after prediction. The wind prediction function returns the column name the route expects. Aligning the solar output column name with the route would resolve this mismatch.

## Scope

This project demonstrates a complete small ML application workflow: model artifacts and tabular datasets, inference functions, a Flask interface, and generated visualizations. The estimates depend on the training data and simplified formulas and should be treated as project predictions rather than guaranteed renewable-energy output.
