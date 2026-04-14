# Andhra Pradesh Flood Early Warning System

This project is a Streamlit-based flood monitoring and forecast app for Andhra Pradesh villages.

It uses:
- historical rainfall data from 2021 to 2025
- canal shapefiles
- embankment shapefiles
- a LightGBM model trained on village-level rainfall history

## Project Structure

- `app.py`: Streamlit dashboard
- `train_model.py`: training and forecast-support generation
- `Rainfall_Dataset/`: rainfall CSV files for 2021 to 2025
- `Canals-20260401T053859Z-3-001/`: canal shapefiles
- `Embankments-20260401T053924Z-3-001/`: embankment shapefiles
- `models/`: saved model files

## Features

- future date selection with a calendar
- village-level risk prediction
- monitoring map with canals and embankments
- table with district, mandal, village, risk, emergency, and rainfall values

## Recommended Setup

Use Python 3.12 on Windows.

```powershell
cd "c:\Users\Annapurna\Downloads\Fflood_early_warning_system_"
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
```

## Train the Model

```powershell
python train_model.py
```

This creates:
- `models/global_rainfall_model.pkl`
- `models/village_code_map.pkl`
- `models/forecast_support.pkl`

## Run the App

```powershell
python -m streamlit run app.py
```

## Workflow

1. Train the model from the 2021 to 2025 rainfall dataset.
2. Start the Streamlit app.
3. Select a future date from the sidebar calendar.
4. Click `Predict Future Risk`.
5. Review the monitoring map and forecast table.

## Note

The app predicts future risk from historical rainfall patterns in the available dataset. For stronger real-world accuracy, live weather and river-level data can be added later.
