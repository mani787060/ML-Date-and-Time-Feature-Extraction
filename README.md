# Feature Engineering: Temporal Analysis & Datetime Feature Extraction
[![Machine Learning](https://img.shields.io/badge/Domain-Feature%20Engineering-blue)](https://scikit-learn.org/)
[![Preprocessing](https://img.shields.io/badge/Strategy-Temporal%20Extraction-orange)](https://pandas.pydata.org/docs/user_guide/timeseries.html)
[![Datasets](https://img.shields.io/badge/Datasets-Orders%20%26%20Messages-green)](#-datasets-used)

## 🏗️ Project Overview
Raw timestamp records—such as order placement points in `orders.csv` or notification dispatches in `messages.csv`—are essentially useless when fed directly into machine learning algorithms as plain text strings or raw UNIX integers. However, embedded within these timestamps are highly predictive cyclical behaviors, seasonal shifts, and human behavioral patterns (e.g., weekend shopping spikes, morning vs. evening communication traffic).

This repository demonstrates advanced **Date and Time Feature Extraction** techniques to convert linear timestamps into multi-dimensional numerical matrices. By parsing raw date-time streams using Python's data engineering ecosystem, this project builds structured temporal dimensions that allow machine learning models to capture time-dependent trends, seasonality coefficients, and operational schedules.

---

## 🛠️ Advanced Engineering Mechanics

### 1. Multi-Level Temporal Decomposition
To unlock the predictive value hidden in timestamps, raw date-time objects are systematically broken down across multiple distinct granularities:
* **Calendar Granularities:** Extracting `Year`, `Month`, `Day`, and `Day of Year` to isolate long-term market trends, quarterly fiscal adjustments, and recurring monthly cycles.
* **Intraday Time Horizons:** Extracting `Hour`, `Minute`, and `Second` vectors to map out high-frequency user engagement profiles (e.g., peak transaction hours vs. late-night system messages).
* **Behavioral Categorization:** Computing `Day of Week` (0-6 mapping Monday-Sunday) and flag fields like `is_weekend` to explicitly capture changes in consumer behavior between workdays and weekends.

### 2. The Extraction Workflow
The system ingests raw string data streams, standardizes them into structured `datetime64[ns]` vector arrays, parses independent cyclical time components concurrently, and prepares a tabular feature matrix.


```text
                 ┌─────────────────────────────────────┐
                 │      Raw Datetime Data Streams      │
                 └─────────────────────────────────────┘
                                   │
        ┌──────────────────────────┼──────────────────────────┐
        │                          │                          │
        ▼                          ▼                          ▼

   Calendar Vectors         Intraday Horizons         Behavioral Flags
        │                          │                          │
        ▼                          ▼                          ▼

 Year, Month, Day         Hour, Minute, Second      DayOfWeek, is_weekend
    DayOfYear
        │                          │                          │
        └──────────────────────────┼──────────────────────────┘
                                   ▼

                 ┌─────────────────────────────────────┐
                 │    Engineered Time-Based Features   │
                 └─────────────────────────────────────┘
```


---

## 🔬 Implementation Workflows

The source notebook `ML-Date-and-Time-Feature-Extraction.ipynb` executes a highly structured pipeline across `orders.csv` and `messages.csv`:

1. **Format Standardization:** Utilizing `pd.to_datetime()` with explicit formatting arguments to safely unify mixed or invalid date formats into clean datetime objects.
2. **Transactional Feature Construction (`orders.csv`):**
   * Extracting macroeconomic calendar horizons to trace purchase trends across months and fiscal quarters.
   * Isolating weekend purchasing tendencies using boolean mask constraints.
3. **Communication Interaction Profiling (`messages.csv`):**
   * Extracting exact hourly and minute markers to map messaging velocity.
   * Calculating temporal differences ($\Delta t$) between consecutive rows to build time-elapsed velocity indicators.
4. **Data Verification:** Stripping away the original high-cardinality raw timestamp strings to output a highly optimized, purely numerical matrix ready for modeling.

---

## 📊 Temporal Feature Extraction Matrix

| Extracted Feature | Output Type | Mathematical Range | Captured Pattern / Behavioral Signal |
| :--- | :--- | :--- | :--- |
| **`Month`** | Discrete Integer | $1 \to 12$ | Annual seasonality (e.g., Holiday shopping rushes) |
| **`Day of Week`** | Discrete Integer | $0 \to 6$ | Weekly cycles (Workday routines vs. Weekend leisure) |
| **`Hour`** | Discrete Integer | $0 \to 23$ | Intraday habits (Morning commutes, lunch breaks, peak use) |
| **`is_weekend`** | Binary Indicator | $0 \text{ or } 1$ | Strict structural changes in consumer lifestyle profiles |

---

## 💻 Tech Stack & Requirements
* **Language Environment:** Python 3.9+
* **Data Processing Libraries:** Pandas, NumPy
* **Core Built-in Modules:** `datetime` standard library
* **Visualization Engine:** Matplotlib, Seaborn
* **Workspace Interface:** Jupyter Notebook

---

## 🚀 Getting Started

1.  **Clone the Repository:**
    ```bash
    git clone [https://github.com/your-username/ML-Date-and-Time-Feature-Extraction.git](https://github.com/your-username/ML-Date-and-Time-Feature-Extraction.git)
    cd ML-Date-and-Time-Feature-Extraction
    ```
2.  **Install Essential Dependencies:**
    ```bash
    pip install pandas numpy matplotlib seaborn jupyter
    ```
3.  **Execute the Extraction Suite:**
    ```bash
    jupyter notebook
    ```
    Open `ML-Date-and-Time-Feature-Extraction.ipynb` to step through the automated datetime extraction arrays and analyze how temporal transformations are constructed.
