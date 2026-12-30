# Air Quality Index (AQI) Prediction and Classification Using Machine Learning

## Project Overview

This project focuses on predicting and classifying the Air Quality Index (AQI) using Machine Learning algorithms. It analyzes historical air pollution data across multiple cities to understand pollution patterns, predict AQI values, and classify air quality into different categories.

The project uses regression and classification techniques to study the relationship between major air pollutants and AQI, helping provide data-driven insights for environmental monitoring and decision-making.

## Objectives

- Predict continuous AQI values using regression algorithms.
- Classify air quality into different AQI categories.
- Analyze the relationship between pollutants and AQI.
- Identify seasonal and monthly air pollution trends.
- Compare machine learning models using performance metrics.
- Generate visual insights for better environmental understanding.

## Technologies Used

- **Programming Language:** Python
- **Libraries:** Pandas, NumPy, Scikit-learn
- **Visualization:** Matplotlib, Seaborn
- **Environment:** Jupyter Notebook

## Dataset Description

The project uses city-level historical air quality monitoring data containing pollutant measurements and AQI values.

Important features include:

- PM2.5
- PM10
- NO2
- SO2
- CO
- O3
- City
- Date
- AQI

## Methodology

### 1. Data Preprocessing
- Handled missing numerical values using median imputation.
- Removed records with missing AQI values.
- Applied one-hot encoding to categorical features such as city names.
- Standardized numerical features.
- Extracted month information from date values.

### 2. Regression Models

The following algorithms were implemented to predict continuous AQI values:

- Linear Regression
- Polynomial Regression
- Decision Tree Regressor
- K-Nearest Neighbors (KNN) Regressor

### 3. Classification Models

The following algorithms were used to classify air quality levels:

- Logistic Regression
- Decision Tree Classifier
- KNN Classifier
- Naive Bayes

### 4. Performance Evaluation

Regression models were evaluated using:
- R² Score
- Root Mean Square Error (RMSE)

Classification models were evaluated using:
- Accuracy

## Results

### Regression Model Performance

| Model | R² Score | RMSE |
|---|---:|---:|
| Linear Regression | 0.82 | 57.0 |
| Polynomial Regression | 0.85 | 52.3 |
| Decision Tree Regressor | 0.88 | 47.1 |
| KNN Regressor | **0.89** | **46.0** |

### Classification Model Performance

| Model | Accuracy |
|---|---:|
| Logistic Regression | 77% |
| Decision Tree Classifier | **80%** |
| KNN Classifier | 79% |
| Naive Bayes | 13% |

**Key Findings:**
- KNN Regressor achieved the highest regression performance with an R² score of 0.89.
- Decision Tree Classifier achieved the highest classification accuracy of 80%.
- PM2.5 and PM10 showed strong positive relationships with AQI.
- Higher AQI values were generally observed during winter months.
- Lower AQI values were observed during monsoon months.

## Data Visualization

The project includes:
- Correlation heatmap of pollutants and AQI.
- Pair plots for pollutant relationships.
- AQI category distribution charts.
- Monthly AQI trend analysis.
- Actual vs. predicted AQI visualizations.

## Project Structure

```text
Air-Quality-Index-Prediction/
│
├── dataset/
│   └── air_quality.csv
│
├── notebooks/
│   └── AQI_Prediction.ipynb
│
├── images/
│   ├── correlation_heatmap.png
│   ├── monthly_aqi_trend.png
│   └── prediction_results.png
│
├── predictive analysis report.pdf
└── README.md
```

*Note: Adjust the folder and filenames according to the actual files in your repository.*

## Installation and Execution

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Air-Quality-Index-Prediction
```

### 2. Install Required Libraries

```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
```

### 3. Run the Project

```bash
jupyter notebook
```

Open the AQI prediction notebook and execute the cells.

## Future Scope

- Integrating real-time air quality data from IoT sensors.
- Using LSTM and GRU models for time-series prediction.
- Incorporating weather information such as temperature, humidity, and wind speed.
- Developing real-time AQI monitoring dashboards.
- Improving prediction accuracy using advanced deep learning techniques.

## Conclusion

This project demonstrates how machine learning can be applied to predict and classify air quality levels using historical pollution data. By comparing multiple regression and classification algorithms, the study identifies effective approaches for AQI prediction and environmental analysis.

The findings can support environmental monitoring, pollution awareness, and data-driven decision-making.

## Author

**Manik Prabhu**

B.Tech – Computer Science and Engineering  
Lovely Professional University

- GitHub: [MANIKPRABHU18](https://github.com/MANIKPRABHU18)
- LinkedIn: [Manik Prabhu](https://linkedin.com/in/manik-prabhu/)

## Academic Year

2025–2026

**Guided by:** Ms. Maneet Kaur  
Department of Computer Science and Engineering  
Lovely Professional University
