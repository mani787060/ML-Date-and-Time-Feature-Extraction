# Date and Time Feature Extraction in Machine Learning

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://www.python.org/)
[![Domain](https://img.shields.io/badge/Domain-Feature%20Engineering-blue)](https://scikit-learn.org/)
[![Library](https://img.shields.io/badge/Library-Pandas-orange)](https://pandas.pydata.org/)
[![Focus](https://img.shields.io/badge/Focus-Datetime%20Preprocessing-green)](https://pandas.pydata.org/docs/user_guide/timeseries.html)
[![Dataset](https://img.shields.io/badge/Datasets-Orders%20%26%20Messages-lightgrey)](https://github.com/mani787060/ML-Date-and-Time-Feature-Extraction)

## 📌 Project Overview

Date and time information is commonly found in real-world datasets, including e-commerce transactions, customer activities, communication logs, and business operations.

However, raw timestamps are not always directly useful for machine learning algorithms. Important information such as seasonal patterns, weekly trends, daily activity, and time-based behavior is often hidden inside datetime columns.

This project demonstrates **Date and Time Feature Extraction**, a feature engineering technique that transforms raw timestamp information into meaningful numerical and categorical features.

Using Python and Pandas, the project explores how to convert timestamp columns into structured datetime objects and extract useful components such as year, month, day, hour, minute, second, day of the week, and day of the year.

The implementation uses sample datasets such as `orders.csv` and `messages.csv` to demonstrate temporal feature engineering in different data scenarios.

---

## 🎯 Project Objectives

- Understand how datetime information is represented in datasets.
- Convert string-based timestamps into proper datetime objects.
- Extract calendar-based and time-based features.
- Identify weekly, monthly, and daily patterns.
- Create additional features such as weekend indicators.
- Handle missing and invalid datetime values.
- Prepare timestamp information for downstream machine learning workflows.

---

## 🧩 Why Date and Time Feature Extraction?

Consider an e-commerce dataset containing an order timestamp:

```text
2024-08-17 14:35:42
```

Instead of treating this value as a single timestamp, we can extract multiple useful features:

| Feature | Extracted Value |
|---|---:|
| Year | 2024 |
| Month | 8 |
| Day | 17 |
| Hour | 14 |
| Minute | 35 |
| Second | 42 |
| Day of Week | 5 |
| Is Weekend | 1 |

These features can help machine learning models identify patterns such as:

- Changes in purchasing activity across months.
- Differences between weekdays and weekends.
- Peak hours for customer interactions.
- Daily and seasonal activity trends.

The usefulness of each feature depends on the dataset and the prediction problem.

---

## ⚙️ Feature Engineering Workflow

The project follows a structured datetime preprocessing workflow.

```text
              Raw Dataset
                   |
                   v
          Identify Datetime Columns
                   |
                   v
          Convert to Datetime Format
             (pd.to_datetime)
                   |
                   v
          Handle Missing / Invalid Values
                   |
                   v
          Extract Temporal Components
                   |
        +----------+----------+
        |          |          |
        v          v          v
      Calendar   Clock     Behavioral
      Features  Features    Features
        |          |          |
        v          v          v
   Year, Month  Hour, Min   Day of Week
   Day, Quarter Second      Is Weekend
        |          |          |
        +----------+----------+
                   |
                   v
          Engineered Feature Matrix
                   |
                   v
          Machine Learning Workflow
```

---

## 🔬 Implementation Concepts

### 1. Datetime Conversion

Raw timestamps are often stored as strings or object-type columns. Pandas provides `pd.to_datetime()` to convert them into datetime objects.

```python
import pandas as pd

df = pd.read_csv("orders.csv")

df["date"] = pd.to_datetime(
    df["date"],
    errors="coerce"
)
```

Using `errors="coerce"` converts invalid datetime values into `NaT`, allowing them to be identified and handled separately.

### 2. Calendar Feature Extraction

Calendar features help identify long-term and recurring patterns.

Common features include:

| Feature | Description |
|---|---|
| Year | Calendar year |
| Month | Month number (1–12) |
| Day | Day of the month |
| Day of Year | Position within the year |
| Day of Week | Weekday number (Monday = 0) |
| Week Number | Week number of the year |
| Quarter | Calendar quarter |

Example:

```python
df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["day"] = df["date"].dt.day

df["day_of_week"] = df["date"].dt.dayofweek
df["day_of_year"] = df["date"].dt.dayofyear
df["week_number"] = df["date"].dt.isocalendar().week
```

### 3. Time-Based Feature Extraction

For datasets containing detailed timestamps, individual clock components can also be extracted.

```python
df["hour"] = df["date"].dt.hour
df["minute"] = df["date"].dt.minute
df["second"] = df["date"].dt.second
```

These features can help identify intraday activity patterns, such as peak transaction hours or communication frequency.

### 4. Day-of-Week and Weekend Features

Weekly behavior can be useful in transaction and customer activity datasets.

Pandas uses the following day-of-week mapping:

| Value | Day |
|---:|---|
| 0 | Monday |
| 1 | Tuesday |
| 2 | Wednesday |
| 3 | Thursday |
| 4 | Friday |
| 5 | Saturday |
| 6 | Sunday |

A weekend indicator can be constructed as follows:

```python
df["is_weekend"] = (
    df["day_of_week"] >= 5
).astype(int)
```

The resulting feature contains:

- `0` for weekdays.
- `1` for Saturdays and Sundays.

### 5. Handling Missing and Invalid Datetime Values

Real-world datasets may contain missing timestamps or incorrectly formatted date values.

These values should be checked before extracting datetime components.

```python
df["date"] = pd.to_datetime(
    df["date"],
    errors="coerce"
)

print(df["date"].isnull().sum())
```

Depending on the application, missing timestamps can be removed, imputed using an appropriate strategy, or handled separately.

---

## 📂 Datasets Used

This repository includes two sample datasets for exploring datetime feature extraction.

| Dataset | Purpose |
|---|---|
| `orders.csv` | Exploring date and time information in order-related records |
| `messages.csv` | Exploring temporal patterns in communication-related records |

These datasets provide practical examples of how datetime information can be transformed into structured features.

---

## 📊 Temporal Feature Reference

| Feature | Output Type | Typical Range | Purpose |
|---|---|---|---|
| `year` | Integer | Depends on dataset | Long-term trends |
| `month` | Integer | 1–12 | Monthly seasonality |
| `day` | Integer | 1–31 | Daily patterns |
| `day_of_week` | Integer | 0–6 | Weekly behavior |
| `day_of_year` | Integer | 1–366 | Annual position |
| `week_number` | Integer | 1–53 | Weekly analysis |
| `hour` | Integer | 0–23 | Intraday activity |
| `minute` | Integer | 0–59 | Fine-grained timing |
| `second` | Integer | 0–59 | Timestamp detail |
| `is_weekend` | Binary | 0 or 1 | Weekend behavior |

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Datetime conversion and feature extraction |
| NumPy | Numerical operations |
| datetime | Python date and time utilities |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Jupyter Notebook | Interactive development environment |

---

## 📁 Repository Structure

```text
ML-Date-and-Time-Feature-Extraction/
│
├── Date-And-Time.ipynb
├── orders.csv
├── messages.csv
└── README.md
```

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/mani787060/ML-Date-and-Time-Feature-Extraction.git

cd ML-Date-and-Time-Feature-Extraction
```

### 2. Install Dependencies

```bash
pip install pandas numpy matplotlib seaborn jupyter
```

### 3. Launch Jupyter Notebook

```bash
jupyter notebook
```

### 4. Run the Notebook

Open `Date-And-Time.ipynb` and execute the cells to explore datetime conversion, temporal feature extraction, and the included sample datasets.

---

## 💡 Key Learning Outcomes

After completing this project, you should understand:

- How to convert raw timestamps into datetime objects.
- How to extract calendar and clock components using Pandas.
- How to generate day-of-week and weekend indicators.
- How to identify missing or invalid datetime values.
- How to transform raw timestamp information into useful machine learning features.
- Why temporal feature engineering is important when working with time-dependent data.

---

## 🔮 Possible Improvements

The project can be extended through additional feature engineering techniques:

- Cyclical encoding of hour, weekday, and month using sine and cosine transformations.
- Extraction of quarter, month-start, and month-end indicators.
- Time-difference and elapsed-time features.
- Time-zone conversion and normalization.
- Holiday and special-event indicators.
- Integration with Scikit-learn Pipelines for end-to-end preprocessing.

These techniques can help capture more complex temporal patterns when supported by the dataset.

---

## 👨‍💻 Author

**Mani Ratan**

B.Tech Computer Science and Engineering (AI & Data Science)

- GitHub: [@mani787060](https://github.com/mani787060)
- Kaggle: [@mani787060](https://www.kaggle.com/mani787060)
- LinkedIn: [Mani Ratan](https://www.linkedin.com/in/mani-ratan-159963289/)

---

## 📄 License

This project is intended for educational and learning purposes. Add a license file to the repository if you want to specify reuse and distribution permissions.
