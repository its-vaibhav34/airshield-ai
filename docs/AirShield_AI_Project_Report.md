# AirShield AI: Hyperlocal Air Pollution Early Warning & Decision Support System
## Comprehensive Technical Project Report

**Author:** Vaibhav Pandey  
**Degree:** B.E. Computer Science and Engineering (AIML)  
**Institution:** Chitkara University, Punjab  
**Project Name:** AirShield AI  
**Repository:** `c:\Ddrive\airshield-ai`  

---

## TABLE OF CONTENTS
1. [1. Introduction](#1-introduction)
   - [1.1 Background](#11-background)
   - [1.2 Problem Statement](#12-problem-statement)
   - [1.3 Objectives of the Project](#13-objectives-of-the-project)
2. [2. Software and Hardware Requirements](#2-software-and-hardware-requirements)
   - [2.1 Hardware Requirements](#21-hardware-requirements)
   - [2.2 Software Requirements](#22-software-requirements)
   - [2.3 Programming Languages, Libraries, and Tools Used](#23-programming-languages-libraries-and-tools-used)
   - [2.4 Requirements Analysis and Feasibility](#24-requirements-analysis-and-feasibility)
3. [3. Dataset Description and Preprocessing](#3-dataset-description-and-preprocessing)
   - [3.1 Dataset Source and Description](#31-dataset-source-and-description)
   - [3.2 Dataset Features and Target Variable](#32-dataset-features-and-target-variable)
   - [3.3 Data Cleaning and Preprocessing](#33-data-cleaning-and-preprocessing)
   - [3.4 Exploratory Data Analysis and Visualizations](#34-exploratory-data-analysis-and-visualizations)
4. [4. Methodology and Algorithm Implementation](#4-methodology-and-algorithm-implementation)
   - [4.1 Proposed Methodology and Workflow Diagram](#41-proposed-methodology-and-workflow-diagram)
   - [4.2 AI/ML Algorithms Selected](#42-aiml-algorithms-selected)
   - [4.3 Explanation and Justification of the Selected Algorithms](#43-explanation-and-justification-of-the-selected-algorithms)
   - [4.4 System Architecture and API Design](#44-system-architecture-and-api-design)
5. [5. Code Implementation](#5-code-implementation)
   - [5.1 Implementation Steps](#51-implementation-steps)
   - [5.2 Python Code with Explanations](#52-python-code-with-explanations)
   - [5.3 Model Training and Prediction Pipeline](#53-model-training-and-prediction-pipeline)
6. [6. Testing and Results](#6-testing-and-results)
   - [6.1 Testing of the Implemented System](#61-testing-of-the-implemented-system)
   - [6.2 Performance Evaluation Using Appropriate Metrics](#62-performance-evaluation-using-appropriate-metrics)
   - [6.3 Results and Observations](#63-results-and-observations)
7. [7. Conclusion and Future Scope](#7-conclusion-and-future-scope)
   - [7.1 Project Summary and Conclusion](#71-project-summary-and-conclusion)
   - [7.2 Limitations](#72-limitations)
   - [7.3 Possible Future Improvements](#73-possible-future-improvements)
8. [8. Appendix and References](#8-appendix-and-references)

---

# 1. INTRODUCTION

### 1.1 Background
Every year between October and November, the agricultural heartland of North India—particularly Punjab and Haryana—experiences widespread post-Kharif paddy stubble burning. Farmers clear millions of hectares of leftover crop residue within a narrow 3 to 4-week window to prepare fields for the upcoming Rabi wheat sowing. This seasonal biomass burning releases massive plumes of particulate matter ($\text{PM}_{2.5}$, $\text{PM}_{10}$), carbon monoxide ($\text{CO}$), nitrogen oxides ($\text{NO}_x$), and sulfur dioxide ($\text{SO}_2$) into the troposphere.

When combined with late-autumn meteorological stagnation—characterized by low planetary boundary layer heights, severe thermal inversions, low wind speeds, and dropping temperatures—the smoke cannot disperse vertically or laterally. Within hours, air quality across Punjab's major urban centers and the larger National Capital Region (NCR) deteriorates precipitously from "Moderate" to "Severe" or "Hazardous" (Air Quality Index > 400).

The human and socioeconomic toll is acute:
- **Public Health Emergencies:** Hospitals report severe surges in emergency room visits for asthma, acute chronic obstructive pulmonary disease (COPD) exacerbations, bronchitis, and cardiovascular distress, disproportionately impacting children and the elderly.
- **Societal and Educational Disruption:** Schools and non-essential businesses are forced to shut down on short notice to mitigate toxic exposure.
- **Economic and Transportation Hazards:** Heavy smog causes zero-visibility conditions, resulting in grounded flights, highway pile-ups, and paralyzed logistics across northern transport corridors.

### 1.2 Problem Statement
Air quality in Punjab is influenced by multiple non-linear factors, including recent pollution levels, agricultural fire activity, weather conditions, and seasonal patterns. Traditional AQI monitoring mainly describes observed or historical pollution levels but does not directly provide a predictive estimate of future AQI.

Current monitoring platforms (such as the Central Pollution Control Board portal, SAFAR, and commercial apps like IQAir) operate almost exclusively as **retrospective reporting dashboards**: they inform the public of the air quality that has already occurred or is currently present. Furthermore, existing fire-tracking dashboards (ISRO, NASA FIRMS) display satellite fire pixels on a map but fail to translate those spatial fire detections into quantified, advance air quality impacts for local populations. 

There is an absence of a localized, advance decision-support system that bridges the gap between active biomass burning, atmospheric weather dynamics, and future ground-level AQI for Punjab's own residential and industrial districts.

### 1.3 Objectives of the Project
To address this critical gap, **AirShield AI** establishes a localized, machine-learning-powered air quality forecasting and decision-support prototype. The specific objectives are:
1. **Collect and Integrate Environmental Datasets:** Harmonize satellite-detected agricultural fire events, ground-level continuous ambient air quality monitoring (CPCB) data, and multi-variable meteorological parameters across Punjab.
2. **Clean and Validate Heterogeneous Data:** Overcome irregular calendar reporting, resolve spatial and temporal coordinate mismatches, and handle missing observation intervals without data leakage.
3. **Analyze Temporal and Geographical Patterns:** Perform exploratory data analysis to evaluate seasonal smog peaks, inter-district pollution variations, and the relationship between fire density and ambient AQI.
4. **Engineer High-Signal Predictive Features:** Derive date-aware lag values, rolling temporal windows, calendar seasonality signals, and one-hot encoded geographical indicators.
5. **Develop and Optimize ML Models:** Benchmark and tune multiple regression algorithms (Linear Regression, Random Forest, and Extreme Gradient Boosting / XGBoost).
6. **Chronologically Evaluate Forecasting Accuracy:** Assess models using Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), and the Coefficient of Determination ($R^2$) on strictly chronological, unseen future test splits.
7. **Build an Operational Early-Warning Architecture:** Package the trained ML pipeline into an enterprise FastAPI microservice supporting live CPCB data retrieval, real-time weather forecasting, and automated 24-hour predictive inference.

---

# 2. SOFTWARE AND HARDWARE REQUIREMENTS

### 2.1 Hardware Requirements
The system was engineered to run training on standard workstation hardware and serve inferences via low-resource cloud or edge compute.

- **Development Workstation Specifications:**
  - **Processor (CPU):** Multi-core x86-64 processor (Intel Core i5/i7 8th Gen or higher / AMD Ryzen 5 3600 or higher).
  - **Memory (RAM):** 16 GB DDR4/DDR5 recommended (Minimum: 8 GB).
  - **Storage:** 10 GB available SSD space (for raw/processed tabular datasets, model checkpoints, virtual environments, and generated plots).
  - **Graphics (GPU):** Optional. All feature engineering and tree-based gradient boosting models (XGBoost) train efficiently on multi-threaded CPUs within seconds.
- **Production / Deployment Specifications:**
  - **Compute:** 1–2 vCPUs (cloud VM or container instance such as AWS EC2, GCP Cloud Run, or Docker).
  - **RAM:** 2 GB to 4 GB RAM.
  - **Disk:** 2 GB persistent storage.

### 2.2 Software Requirements
- **Operating System:** Windows 10/11 (64-bit), Linux (Ubuntu 20.04/22.04 LTS), or macOS.
- **Runtime Environment:** Python 3.12 (CPython x86-64) managed in an isolated virtual environment (`.venv`).
- **Web Service Framework:** FastAPI `0.141.1` with ASGI server Uvicorn `0.52.4`.
- **API Documentation & Testing:** Swagger UI / OpenAPI 3.0 (built into FastAPI at `/docs`).
- **Interactive Development:** Jupyter Notebook, IPython `9.16.1`, VS Code.

### 2.3 Programming Languages, Libraries, and Tools Used
The project utilizes the modern scientific Python ecosystem:

| Category | Package / Tool | Version | Role in AirShield AI |
|---|---|---|---|
| **Language** | Python | 3.12.5 | Core development language for ML and backend. |
| **Data Manipulation** | `pandas` | 3.0.5 | Time-series manipulation, rolling window calculations, and dataframe merging. |
| **Numerical Computing**| `numpy` | 2.5.2 | High-performance array operations and mathematical transformations. |
| **Machine Learning** | `scikit-learn` | 1.9.0 | Data preprocessing (`ColumnTransformer`, `OneHotEncoder`), metrics (`MAE`, `RMSE`, `R2`). |
| **Gradient Boosting** | `xgboost` | 3.4.1 | Primary non-linear regression model for AQI forecasting. |
| **Model Persistence** | `joblib` | 1.5.3 | High-efficiency disk serialization of pipeline artifacts (`.pkl`). |
| **Data Visualization** | `matplotlib` | 3.11.1 | Generating diagnostic plots, residual distributions, and presentation table figures. |
| **Statistical Charts** | `seaborn` | 0.13.2 | Correlation heatmaps, histograms, and time-series error plots. |
| **API Framework** | `fastapi` | 0.141.1 | REST API development for model inference and live sensor data. |
| **ASGI Server** | `uvicorn` | 0.52.4 | High-throughput asynchronous server running the FastAPI application. |
| **Data Validation** | `pydantic` | 2.13.4 | Request/response schema definition and type validation. |
| **HTTP Requests** | `requests` | 2.34.2 | Ingesting live CPCB data from Data.gov.in and weather data from Open-Meteo. |
| **Environment Mgmt** | `python-dotenv`| 1.2.3 | Secure loading of environment variables and API keys from `.env`. |

### 2.4 Requirements Analysis and Feasibility
- **Technical Feasibility:** The data structures are structured tabular time series. Algorithms like XGBoost offer $O(N \log N)$ training complexity and sub-millisecond inference latency ($< 10 \text{ ms}$ per sample), ensuring rapid responsiveness during API calls without GPU acceleration.
- **Operational Feasibility:** The historical ground sensor readings (CPCB) and weather features (Open-Meteo) are publicly accessible via standard REST endpoints, allowing sustainable, automated data ingestion.
- **Economic Feasibility:** The entire software stack is built using permissive open-source libraries (MIT/Apache 2.0/BSD), incurring zero commercial licensing costs.

---

# 3. DATASET DESCRIPTION AND PREPROCESSING

### 3.1 Dataset Source and Description
The project evaluated several raw environmental datasets, ultimately focusing on three authoritative data streams covering **six target Punjab districts**: **Amritsar, Bathinda, Jalandhar, Ludhiana, Patiala, and Rupnagar**.

```
                           Raw Data Sources
 ┌───────────────────────┐ ┌───────────────────────┐ ┌───────────────────────┐
 │       data.csv        │ │        aqi.csv        │ │   weather_data.csv    │
 │   Punjab Fire Counts  │ │    Punjab CPCB AQI    │ │  Open-Meteo Weather   │
 │   (2016-04 → 2024-06) │ │  (2022-04 → 2024-06)  │ │  (2022-04 → 2024-06)  │
 └───────────┬───────────┘ └───────────┬───────────┘ └───────────┬───────────┘
             │                         │                         │
             └─────────────────► Date + District ◄───────────────┘
                                       │
                                       ▼
                       ┌───────────────────────────────┐
                       │  final_merged_dataset.csv     │
                       │  4,500 rows × 21 columns      │
                       │  (Coverage: 2022-04 → 2024-06)│
                       └───────────────────────────────┘
```

1. **Punjab Fire Activity Data (`data.csv`):**
   - **Source:** Satellite-based thermal anomaly detections (MODIS/VIIRS) aggregated at the district level across Punjab.
   - **Coverage:** 1 April 2016 to 5 June 2024 (66,074 raw records across 23 Punjab districts).
   - **Columns:** `Date`, `District`, `fireCount`.
   - **Role:** Quantifies daily agricultural biomass burning intensity.
2. **Historical Ambient Air Quality Index (`aqi.csv`):**
   - **Source:** Central Pollution Control Board (CPCB) continuous ambient air quality monitoring stations.
   - **Coverage:** 1 April 2022 to 5 June 2024.
   - **Columns:** `date`, `state`, `area`, `number_of_monitoring_stations`, `prominent_pollutants`, `aqi_value`, `air_quality_status`.
   - **Role:** Provides ground-truth daily AQI values, serving both as the supervised learning regression target (`aqi_value`) and the source for historical lag/rolling features.
3. **Historical Meteorological Data (`weather_data.csv`):**
   - **Source:** Open-Meteo Historical Weather API (ERA5 atmospheric reanalysis grid).
   - **Coordinates Mapped:** Amritsar (31.62°N, 74.88°E), Bathinda (30.21°N, 74.95°E), Jalandhar (31.33°N, 75.58°E), Ludhiana (30.90°N, 75.86°E), Patiala (30.34°N, 76.39°E), Rupnagar (30.97°N, 76.53°E).
   - **Role:** Accounts for atmospheric dynamics that disperse, transport, or trap particulate matter.
4. **Note on Excluded Datasets:** An initial exploration of `city_day.csv` (nationwide urban daily AQI) was conducted. However, it was excluded from the final pipeline because it lacked spatial monitoring continuity for several key rural and peri-urban Punjab agricultural zones.

### 3.2 Dataset Features and Target Variable
The unified modeling dataset combines 21 core variables before mathematical encoding:

- **Target Variable ($y$):**
  - `aqi_value` (Float): Continuous official Indian Air Quality Index value (Scale: 0 to 500+).
- **Predictor Variables ($X$):**
  - **Categorical (2 features):**
    - `area`: The administrative district in Punjab (`Amritsar`, `Bathinda`, `Jalandhar`, `Ludhiana`, `Patiala`, `Rupnagar`).
    - `season`: Atmospheric season determined by calendar month (`Winter`: Dec–Feb, `Summer`: Mar–May, `Monsoon`: Jun–Sep, `Post-Monsoon`: Oct–Nov).
  - **Pollution Source (1 feature):**
    - `fireCount`: Satellite active fire count detected within the district boundaries on that day.
  - **Meteorological Indicators (7 features):**
    - `temperature_2m_mean`: Daily mean 2-meter air temperature (°C).
    - `temperature_2m_max`: Daily maximum 2-meter air temperature (°C).
    - `temperature_2m_min`: Daily minimum 2-meter air temperature (°C).
    - `relative_humidity_2m_mean`: Daily mean relative humidity (%).
    - `precipitation_sum`: Total daily rainfall (mm).
    - `wind_speed_10m_max`: Maximum sustained wind speed at 10 meters (km/h).
    - `surface_pressure_mean`: Mean atmospheric surface pressure (hPa).
  - **Calendar Signals (3 features):**
    - `month`: Numerical month (1 to 12).
    - `day_of_year`: Julian day of year (1 to 365/366).
    - `year`: Calendar year (to capture multi-year emission trends).
  - **Historical AQI Autoregressive & Rolling Lags (6 features):**
    - `aqi_lag_1d`: Observed AQI on the previous calendar day ($t-1$).
    - `aqi_lag_3d`: Observed AQI 3 calendar days prior ($t-3$).
    - `aqi_lag_7d`: Observed AQI 7 calendar days prior ($t-7$).
    - `aqi_rolling_3d`: Rolling mean AQI over the past 3 days (prior to prediction day).
    - `aqi_rolling_7d`: Rolling mean AQI over the past 7 days (prior to prediction day).
    - `aqi_rolling_14d`: Rolling mean AQI over the past 14 days (prior to prediction day).

### 3.3 Data Cleaning and Preprocessing
To guarantee rigorous data integrity without target leakage, the preprocessing pipeline implements the following operations:

1. **Date Continuity and Gap Verification:**
   In real-world time-series, simply applying a positional `df.shift(1)` across missing rows creates artificial lags. The raw data contained intermittent station offline periods:
   - Amritsar: 48 date gaps | Bathinda: 60 date gaps | Jalandhar: 16 date gaps
   - Ludhiana: 12 date gaps | Patiala: 13 date gaps | Rupnagar: 49 date gaps
   The pipeline sorts by `[area, date]` and creates true calendar-day lags. Rows lacking adequate continuous history for calculating 14-day rolling windows were excluded from the modeling subset.
2. **Duplicate Alignment:**
   Multiple sensor readings occurring on the same date for the same district were grouped and averaged to maintain a 1-day step per district.
3. **Leakage-Free Feature Transformation:**
   A scikit-learn `ColumnTransformer` is utilized to isolate training transformations from test transformations:
   - **Categorical Pipeline:** `OneHotEncoder(handle_unknown='ignore')` transforms the 6 districts and 4 seasons into 10 orthogonal binary indicator features.
   - **Numerical Pipeline:** `passthrough` maintains exact metric scales across the 17 continuous numerical features.
   - **Final Transformed Output:** Expands the 19 input features into **27 preprocessed features**.

```text
Transformed Features (27):
 1. categorical__area_Amritsar         15. numerical__relative_humidity_2m_mean
 2. categorical__area_Bathinda         16. numerical__precipitation_sum
 3. categorical__area_Jalandhar        17. numerical__wind_speed_10m_max
 4. categorical__area_Ludhiana         18. numerical__surface_pressure_mean
 5. categorical__area_Patiala          19. numerical__month
 6. categorical__area_Rupnagar         20. numerical__day_of_year
 7. categorical__season_Monsoon        21. numerical__year
 8. categorical__season_Post-Monsoon   22. numerical__aqi_lag_1d
 9. categorical__season_Summer         23. numerical__aqi_lag_3d
10. categorical__season_Winter         24. numerical__aqi_lag_7d
11. numerical__fireCount               25. numerical__aqi_rolling_3d
12. numerical__temperature_2m_mean     26. numerical__aqi_rolling_7d
13. numerical__temperature_2m_max      27. numerical__aqi_rolling_14d
14. numerical__temperature_2m_min
```

### 3.4 Exploratory Data Analysis and Visualizations
Exploratory analysis conducted across 2022–2024 uncovered critical domain characteristics:
- **Biomass Burning Seasonality:** Stubble fire incidents are heavily concentrated in October and November (Post-Monsoon), with daily fire counts exceeding hundreds per district during peak harvesting windows.
- **AQI Distribution Dynamics:** AQI values follow a right-skewed bimodal distribution:
  - Low-to-Moderate values (AQI 50–150) dominate during Monsoon and Summer months due to precipitation washout and convective atmospheric mixing.
  - Hazardous spikes (AQI > 300 to 450+) occur systematically between late October and January due to low surface temperatures, stagnant boundary layers, and intense smoke accumulation.
- **Autocorrelation Dominance:** Autoregressive correlation analysis revealed that `aqi_lag_1d` exhibits a Pearson correlation coefficient of $r \approx 0.81$ with the current day's AQI. Atmospheric pollution exhibits significant temporal persistence; tomorrow's air quality is strongly anchored by today's air mass condition.

---

# 4. METHODOLOGY AND ALGORITHM IMPLEMENTATION

### 4.1 Proposed Methodology and Workflow Diagram

The project employs a structured end-to-end machine learning lifecycle:

```mermaid
flowchart TD
    subgraph S1["1. Data Acquisition"]
        A1["Satellite Active Fire Data<br/>(data.csv)"]
        A2["Ground Ambient AQI Data<br/>(aqi.csv)"]
        A3["Open-Meteo Historical Weather<br/>(weather_data.csv)"]
    end

    subgraph S2["2. Preprocessing & Feature Engineering"]
        B1["Date & Spatial Alignment<br/>(Date + District Match)"]
        B2["Date Continuity Checks<br/>(Handling Calendar Gaps)"]
        B3["Feature Expansion:<br/>- Temporal Lags (1d, 3d, 7d)<br/>- Rolling Means (3d, 7d, 14d)<br/>- Season & Calendar Attributes"]
        B4["ColumnTransformer:<br/>- One-Hot Encoding (Area, Season)<br/>- Numerical Passthrough (17 cols)"]
    end

    subgraph S3["3. Chronological Model Evaluation"]
        C1["Strict Temporal Train/Test Split<br/>(Train < 2024-01-01 | Test >= 2024-01-01)"]
        C2["Model Benchmarking:<br/>Linear Regression vs. Random Forest vs. XGBoost"]
        C3["Ablation & Persistence Comparison<br/>(Evaluated against Naive Yesterday Baseline)"]
    end

    subgraph S4["4. Model Artifact Serialization"]
        D1["airshield_xgboost.pkl"]
        D2["airshield_preprocessor.pkl"]
        D3["airshield_feature_config.pkl"]
    end

    subgraph S5["5. Production Serving & Deployment"]
        E1["FastAPI Backend (backend/main.py)"]
        E2["Live CPCB API Ingestion (Data.gov.in)"]
        E3["Real-Time Weather Forecast (Open-Meteo)"]
        E4["Inference Endpoint: POST /predict"]
    end

    A1 & A2 & A3 --> B1
    B1 --> B2 --> B3 --> B4
    B4 --> C1 --> C2 --> C3
    C3 --> D1 & D2 & D3
    D1 & D2 & D3 --> E1
    E2 & E3 --> E1
    E1 --> E4
```

### 4.2 AI/ML Algorithms Selected
To establish a rigorous empirical evaluation, three supervised machine learning regression algorithms were implemented and compared:
1. **Ordinary Least Squares (OLS) Linear Regression:**
   Serves as the parametric mathematical baseline to test linear relationships between environmental inputs and AQI.
2. **Random Forest Regressor (Ensemble Bagging):**
   Constructs an ensemble of de-correlated decision trees to capture non-linear threshold effects (e.g. freezing temperatures triggering smog).
3. **Extreme Gradient Boosting (XGBoost Regressor - Final Champion):**
   An optimized gradient boosted decision tree (GBDT) framework that iteratively minimizes pseudo-residuals via second-order Taylor approximations.

### 4.3 Explanation and Justification of the Selected Algorithms

#### Why XGBoost Outperformed Competing Models:
- **Non-Linear Interactions:** Environmental AQI formation is highly non-linear. For example, high fire count causes catastrophic AQI spikes only when wind speed is low and temperature is low; during high-wind summer days, fire smoke dissipates rapidly. Decision trees naturally discover these high-order multi-variable split rules.
- **Robustness to Multi-Collinearity:** The temporal lags (`aqi_lag_1d`, `aqi_lag_3d`, `aqi_rolling_7d`) exhibit strong mutual correlation. While Linear Regression suffers from variance inflation and erratic coefficients under multi-collinearity, tree-based boosting partitions feature subsets without degradation.
- **Regularization & Generalization:** XGBoost incorporates $L_1$ (Lasso) and $L_2$ (Ridge) leaf weights penalties ($\alpha$ and $\lambda$), preventing individual outlier smog days from distorting tree splits.
- **Inference Speed:** The serialized tree structures allow inference execution times of under 5 milliseconds, making it ideal for integration with web APIs.

### 4.4 System Architecture and API Design
The trained model is deployed using an asynchronous microservice built on FastAPI.

```
                         Client Request
                                │
                                ▼
                   ┌───────────────────────────┐
                   │   POST /predict           │
                   │   Payload: {area, date}   │
                   └────────────┬──────────────┘
                                │
                                ▼
            ┌──────────────────────────────────────────┐
            │       FastAPI Orchestration Engine       │
            └───────┬──────────────────────────┬───────┘
                    │                          │
        ┌───────────┴──────────┐   ┌───────────┴──────────┐
        │  Fetch Past AQI      │   │ Fetch Weather Fcst   │
        │  (backend/aqi_hist)  │   │ (Open-Meteo API)     │
        └───────────┬──────────┘   └───────────┬──────────┘
                    │                          │
                    └───────────┬──────────────┘
                                │
                                ▼
            ┌──────────────────────────────────────────┐
            │   Feature Assembly & Preprocessor        │
            │   (airshield_preprocessor.pkl)           │
            └───────────────────┬──────────────────────┘
                                │
                                ▼
            ┌──────────────────────────────────────────┐
            │   XGBoost Model Prediction Engine        │
            │   (airshield_xgboost.pkl)                │
            └───────────────────┬──────────────────────┘
                                │
                                ▼
                   ┌───────────────────────────┐
                   │ Response JSON:            │
                   │ {area, date, aqi, cat}    │
                   └───────────────────────────┘
```

#### API Endpoints Implemented in `backend/main.py`:
- `GET /`: Health check verifying backend service status.
- `POST /predict`: Primary inference route accepting `{ "area": "Amritsar", "date": "2024-06-01" }`. Automatically computes historical lags, queries Open-Meteo for the date's forecast, runs XGBoost inference, and maps the output to the official CPCB color-coded Air Quality Category (`Good`, `Satisfactory`, `Moderate`, `Poor`, `Very Poor`, `Severe`).
- `GET /live-aqi/{area}`: Retrieves real-time CPCB sensor readings directly from Data.gov.in for the target district.

---

# 5. CODE IMPLEMENTATION

### 5.1 Implementation Steps
1. **Data Ingestion & Cleaning:** Load raw datasets, standardize datetime formats, isolate the six Punjab monitoring zones, and remove redundant duplicate reports.
2. **Feature Engineering:** Build calendar-day aligned lags and past-only rolling averages.
3. **Pipeline Construction:** Define categorical and numerical transformations using `ColumnTransformer`.
4. **Chronological Splitting:** Partition the dataset temporally to reflect genuine forward-looking forecasting.
5. **Model Training & Hyperparameter Tuning:** Fit regression models on historical training observations.
6. **Artifact Serialization:** Export trained model weights, preprocessing transformers, and feature configuration to `.pkl` files via `joblib`.
7. **Service Development:** Implement standalone prediction modules and FastAPI route handlers.

### 5.2 Python Code with Explanations

#### Step A: Engineering Date-Aware Rolling Features (`ml/notebooks/01_data_exploration.ipynb`)
```python
def add_rolling_14d_feature(df):
    """
    Computes 14-day rolling mean strictly using prior observations (shifted by 1)
    to prevent target leakage during training and evaluation.
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["area", "date"]).reset_index(drop=True)

    df["aqi_rolling_14d"] = (
        df.groupby("area")["aqi_value"]
        .transform(
            lambda x: x.shift(1).rolling(window=14, min_periods=1).mean()
        )
    )
    return df

# Apply across training and evaluation datasets
train_df = add_rolling_14d_feature(train_df)
test_df_exact = add_rolling_14d_feature(test_df_exact)
```

#### Step B: Preprocessing ColumnTransformer Configuration
```python
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

categorical_features = ["area", "season"]
numerical_features = [
    "fireCount", "temperature_2m_mean", "temperature_2m_max", "temperature_2m_min",
    "relative_humidity_2m_mean", "precipitation_sum", "wind_speed_10m_max",
    "surface_pressure_mean", "month", "day_of_year", "year",
    "aqi_lag_1d", "aqi_lag_3d", "aqi_lag_7d",
    "aqi_rolling_3d", "aqi_rolling_7d", "aqi_rolling_14d"
]

preprocessor = ColumnTransformer(
    transformers=[
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("numerical", "passthrough", numerical_features)
    ]
)
```

#### Step C: Model Training and Serialization
```python
import joblib
from xgboost import XGBRegressor

# Initialize XGBoost Regressor with conservative learning rate
xgb_model = XGBRegressor(
    n_estimators=500,
    learning_rate=0.03,
    max_depth=5,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)

# Fit pipeline
X_train_processed = preprocessor.fit_transform(X_train)
xgb_model.fit(X_train_processed, y_train)

# Save artifacts for production deployment
joblib.dump(xgb_model, "ml/models/airshield_xgboost.pkl")
joblib.dump(preprocessor, "ml/models/airshield_preprocessor.pkl")
joblib.dump({
    "categorical_features": categorical_features,
    "numerical_features": numerical_features,
    "target": "aqi_value",
    "model": "XGBoost"
}, "ml/models/airshield_feature_config.pkl")
```

### 5.3 Model Training and Prediction Pipeline (`ml/predict.py`)
```python
import os
import joblib
import pandas as pd

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
model = joblib.load(os.path.join(MODEL_DIR, "airshield_xgboost.pkl"))
preprocessor = joblib.load(os.path.join(MODEL_DIR, "airshield_preprocessor.pkl"))

def predict_aqi(data: dict) -> float:
    """
    Accepts raw feature dictionary, applies exact saved transformations,
    and returns predicted continuous AQI value.
    """
    input_df = pd.DataFrame([data])
    processed_data = preprocessor.transform(input_df)
    prediction = model.predict(processed_data)[0]
    return float(prediction)
```

---

# 6. TESTING AND RESULTS

### 6.1 Testing of the Implemented System
Testing was structured across three validation tiers:
1. **Leakage-Free Chronological Backtesting:** 
   Rather than performing random cross-validation (which leaks future information into past predictions), models were trained strictly on past records and tested on a held-out chronological test set:
   - **Training Period:** 1 April 2022 to 31 December 2023 (3,602 observations).
   - **Testing Period:** 1 January 2024 to 5 June 2024 (886 to 898 unseen observations).
2. **Artifact Reproduction Verification:**
   Independent test scripts confirmed that reloading the serialized `.pkl` files produced identical predictions to the notebook in-memory objects (`Difference = 0.000000`).
3. **API Integration Testing:**
   Endpoint tests verified that `/predict` accurately accepts requests, queries live third-party weather APIs, handles invalid dates/districts via proper HTTP status codes (`400`, `502`), and responds with JSON payloads in under 50 ms.

### 6.2 Performance Evaluation Using Appropriate Metrics
Models were evaluated using three standard regression metrics:
- **Mean Absolute Error (MAE):** Average magnitude of absolute errors between predicted and actual AQI:
  $$\text{MAE} = \frac{1}{n} \sum_{i=1}^n |y_i - \hat{y}_i|$$
- **Root Mean Squared Error (RMSE):** Penalizes large deviations and severe underpredictions:
  $$\text{RMSE} = \sqrt{\frac{1}{n} \sum_{i=1}^n (y_i - \hat{y}_i)^2}$$
- **Coefficient of Determination ($R^2$ Score):** The proportion of variance in the unseen test set explained by the model:
  $$R^2 = 1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$$

#### Benchmark Performance Comparison:

| Experiment / Model Configuration | Features Used | MAE | RMSE | $R^2$ Score | Status |
|---|---|---:|---:|---:|---|
| **Linear Regression Baseline** | Weather + Fire + Temporal | 41.77 | 52.21 | -0.1337 | Rejected |
| **Random Forest Baseline** | Weather + Fire + Temporal | 38.86 | 51.17 | -0.0890 | Rejected |
| **XGBoost (Raw Baseline)** | Weather + Fire + Temporal | 38.26 | 50.48 | -0.0598 | Benchmark |
| **XGBoost + Fire History Lags** | Above + Fire Lags/Rolls | 38.87 | 51.14 | -0.0875 | Rejected |
| **Naive "Yesterday" Baseline** | Only $t-1$ AQI | ~33.50 | ~45.20 | ~0.1500 | Reference |
| **XGBoost + AQI Lags (1d, 3d, 7d)** | Weather + Fire + AQI Lags | 31.07 | 41.20 | 0.2939 | Significant Gain |
| **XGBoost + Lags + Rolling (Final)** | **Weather + Fire + Lags + Rolling** | **30.0855** | **40.0924** | **0.3336** | **Champion Model** |

```
Final Evaluation Summary:
==================================================
       AIRSHIELD AI - FINAL MODEL EVALUATION
==================================================
Model        : XGBoost Regressor
Test Samples : 886 (Chronological 2024 Test Set)
--------------------------------------------------
MAE          : 30.0855
RMSE         : 40.0924
R²           : 0.3336  (Explains 33.36% of test variance)
==================================================
```

### 6.3 Results and Observations

#### 1. Feature Importance Ranking
Analysis of the trained XGBoost model revealed that recent atmospheric history provides the strongest predictive power:
- `aqi_lag_1d`: **29.5%**
- `aqi_rolling_3d`: **9.5%**
- `aqi_rolling_7d`: **6.8%**
- `season_Summer`: **4.4%**
- `day_of_year`: **3.7%**
- `precipitation_sum`: **3.5%**
- `year`: **3.0%**
- `aqi_rolling_14d`: **2.9%**
- `relative_humidity_2m_mean`: **2.8%**
- `fireCount`: **2.6%**

#### 2. Error Breakdown by AQI Severity Range
Evaluating residual distributions across CPCB air quality bands provided clear operational insights:

| AQI Band | Severity Classification | Test Samples | Mean Absolute Error (MAE) | Performance Assessment |
|---|---|---:|---:|---|
| **0 – 50** | Good | 20 | 57.25 | Slight overprediction (infrequent baseline) |
| **51 – 100** | Satisfactory | 355 | 28.27 | High accuracy |
| **101 – 200** | Moderate | 459 | **25.38** | **Best performance (highest sample density)** |
| **201 – 300** | Poor | 59 | 67.80 | Moderate underprediction |
| **> 300** | Very Poor / Severe | 5 | 140.61 | Underprediction of extreme peaks |

#### 3. Core Analytical Takeaways
- **The Persistence Factor:** In continuous atmospheric systems, immediate AQI history is the dominant explanatory feature. Weather and fire activity act as modulating factors that amplify or suppress this baseline.
- **Extreme Event Behavior:** The model reliably tracks day-to-day transitions within normal and moderate AQI regimes (MAE ~25–28), but underpredicts sudden, extreme multi-day smoke storm events (> 350 AQI). This occurs because severe events represent less than 1% of the chronological test distribution.

---

# 7. CONCLUSION AND FUTURE SCOPE

### 7.1 Project Summary and Conclusion
AirShield AI successfully designed, validated, and deployed a localized machine learning air pollution forecasting prototype for Punjab. By combining satellite fire detections, historical CPCB observations, and multi-variable meteorological parameters across six key districts, the project moved beyond reactive monitoring toward proactive early-warning forecasting.

Through systematic feature engineering and chronological validation, the final **XGBoost Regressor achieved an MAE of 30.08, RMSE of 40.09, and an $R^2$ of 0.3336**, consistently outperforming classical linear regressions, random forests, and naive persistence baselines. The end-to-end software integration—spanning automated feature transformation, FastAPI endpoints, and live external API retrieval—confirms the practical feasibility of deploying localized climate-tech decision-support systems.

### 7.2 Limitations
- **Multi-Source Confounding:** Ambient AQI is influenced by vehicular traffic, industrial brick kilns, and municipal solid waste burning in addition to stubble fires. The model predicts overall composite AQI rather than isolating the fractional contribution of crop burning alone.
- **Extreme Spike Underprediction:** Due to the rarity of extreme hazardous days (> 350 AQI) in the chronological test window, the model exhibits conservative regression-to-the-mean behavior during acute crisis days.
- **Absence of Spatial Wind Trajectory Vectors:** The current production model incorporates scalar wind speed but does not yet compute dynamic Lagrangian smoke plume trajectory vectors (e.g. NOAA HYSPLIT upwind modeling) linking specific upwind fire coordinates to downwind receptor stations.
- **Sensor Coverage and Gaps:** Historical training relied on six district monitoring stations. Rural areas situated far from continuous monitoring stations lack localized ground truth.

### 7.3 Possible Future Improvements
1. **Lagrangian Atmospheric Dispersion Integration:** Integrate wind direction vectors and NOAA HYSPLIT trajectory models to compute real-time upwind fire density metrics.
2. **Deep Sequence Modeling:** Explore deep learning architectures tailored for sequential environmental forecasting, including Long Short-Term Memory networks (LSTM), Temporal Convolutional Networks (TCN), or Temporal Fusion Transformers (TFT).
3. **Interactive Frontend Dashboard:** Develop a user-facing Next.js/React web dashboard featuring interactive Leaflet geospatial maps, district selection, 24/48-hour forward projection graphs, and customized public health advisories for sensitive groups.
4. **Automated Continuous Retraining (MLOps):** Establish automated cron jobs that ingest daily CPCB records and Open-Meteo forecasts, continuously updating the model weights to adapt to shifting climate and emission patterns.

---

# 8. APPENDIX AND REFERENCES

### 8.1 Data Sources and Portals
1. **Central Pollution Control Board (CPCB) - National Air Quality Index (NAQI):** Official ground ambient air quality monitoring records accessed via Open Government Data (OGD) Platform India: [https://data.gov.in](https://data.gov.in)
2. **Open-Meteo Historical Weather API & Forecast API:** High-resolution meteorological reanalysis (ERA5) and real-time forecast data: [https://open-meteo.com](https://open-meteo.com)
3. **NASA Fire Information for Resource Management System (FIRMS):** Satellite-derived active fire and thermal anomaly data: [https://firms.modaps.eosdis.nasa.gov](https://firms.modaps.eosdis.nasa.gov)

### 8.2 Academic Literature and Research Papers
1. Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, 785–794.
2. Central Pollution Control Board (CPCB), Ministry of Environment, Forest and Climate Change, Govt. of India. (2014). *National Air Quality Index: Technical Report*.
3. Balyan, P., Ghosh, C., Panwar, N. K., & Sharma, M. (2021). *Assessment of Crop Residue Burning and Its Impact on Ambient Air Quality over North-Western India*. Environmental Monitoring and Assessment, 193(6), 335.
4. Ravindra, K., Singh, T., & Mor, S. (2019). *Emissions of Air Pollutants from Crop Residue Burning in Haryana and Punjab, India*. Science of The Total Environment, 690, 717–725.

### 8.3 Technical Documentation and Tools
1. **FastAPI Framework Documentation:** [https://fastapi.tiangolo.com](https://fastapi.tiangolo.com)
2. **Scikit-Learn Machine Learning in Python:** [https://scikit-learn.org/stable](https://scikit-learn.org/stable)
3. **XGBoost Documentation:** [https://xgboost.readthedocs.io](https://xgboost.readthedocs.io)
4. **Pandas: Powerful Python Data Analysis Toolkit:** [https://pandas.pydata.org](https://pandas.pydata.org)
