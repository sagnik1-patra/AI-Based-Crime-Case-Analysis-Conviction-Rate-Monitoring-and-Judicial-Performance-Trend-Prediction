
# AI-Based Crime Case Analysis, Conviction Rate Monitoring and Judicial Performance Trend Prediction

## 📌 Project Overview

The **AI-Based Crime Case Analysis, Conviction Rate Monitoring and Judicial Performance Trend Prediction** project is a machine learning and optimization-based analytical framework designed to study annual crime case statistics.

The project analyzes the relationship between the number of cases launched and the number of cases penalized or resulting in convictions across different financial years.

It integrates data preprocessing, exploratory data analysis, statistical analysis, machine learning, Artificial Immune System (AIS) optimization, and Particle Swarm Optimization (PSO) to identify patterns, compare model performance, and explore predictive trends.

The framework generates comprehensive analytical visualizations, prediction reports, evaluation metrics, and serialized machine learning models.

---

## 🎯 Project Objectives

The main objectives of this project are:

- Analyze annual crime case statistics across financial years.
- Study the number of cases launched and penalized/convictions.
- Calculate annual penalization/conviction-to-launched-case ratios.
- Identify year-wise variations in reported case statistics.
- Analyze relationships between different numerical variables.
- Develop machine learning regression models for case-volume analysis.
- Optimize regression parameters using AIS and PSO algorithms.
- Compare traditional ML, AIS-based, and PSO-based approaches.
- Evaluate models using MAE, MSE, RMSE, and R².
- Generate actual-versus-predicted visualizations.
- Save trained models and analytical outputs in reusable formats.
- Provide an organized framework for crime statistics monitoring.

---

## 📂 Dataset Information

**Dataset Name:** `RS_Session_269_AU_1090_A_to_D.csv`

**Dataset Format:** CSV

### Dataset Features

| Feature | Description |
|---|---|
| Year | Financial year of the reported statistics |
| Number of Cases Launched | Total number of cases launched during the year |
| Number of Cases Penalized/Convictions | Reported number of cases penalized or resulting in convictions |

### Dataset Coverage

The dataset contains annual observations from:

- 2020–21
- 2021–22
- 2022–23
- 2023–24
- 2024–25

### Dataset Characteristics

- Structured numerical dataset.
- Financial-year-based observations.
- Two primary numerical variables.
- Suitable for exploratory statistical analysis.
- Supports experimental regression and optimization workflows.

---

## ⚙️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Dataset loading and preprocessing |
| NumPy | Numerical computations |
| Scikit-learn | Machine learning and evaluation |
| Matplotlib | Graph generation |
| Seaborn | Statistical visualizations |
| HDF5 / h5py | Numerical dataset storage |
| Pickle | Model serialization |
| YAML | Configuration management |
| JSON | Metadata storage |

---

## 🧠 Machine Learning Algorithms

The project incorporates traditional regression algorithms and optimization-based approaches.

### 1. Traditional Machine Learning

The following algorithms are implemented:

- Linear Regression
- Ridge Regression
- Decision Tree Regression
- Random Forest Regression
- Support Vector Regression (SVR)
- K-Nearest Neighbors Regression (KNN)

These algorithms are used to analyze relationships between financial-year indices and reported case statistics.

### 2. Artificial Immune System (AIS)

The project implements an Artificial Immune System using the **Clonal Selection Algorithm**.

AIS optimizes regression parameters through an artificial antibody population.

Main operations include:

- Antibody population initialization.
- Fitness calculation.
- Antibody selection.
- Cloning.
- Hypermutation.
- Population replacement.
- Optimization convergence monitoring.

The objective is to minimize the Mean Squared Error (MSE) between actual and predicted case statistics.

### 3. Particle Swarm Optimization (PSO)

Particle Swarm Optimization is implemented to optimize regression parameters.

Each particle represents a candidate solution containing:

- Regression slope.
- Regression intercept.

The algorithm uses:

- Particle initialization.
- Fitness evaluation.
- Personal best position.
- Global best position.
- Velocity updates.
- Position updates.
- Iterative optimization.

The objective is to identify regression parameters that minimize prediction error.

---

## 🔬 Proposed System Methodology

The proposed framework follows these stages:

1. Dataset Collection
2. Data Loading
3. Data Validation
4. Data Preprocessing
5. Feature Engineering
6. Exploratory Data Analysis
7. Statistical Analysis
8. Machine Learning Model Development
9. AIS Optimization
10. PSO Optimization
11. Model Evaluation
12. Prediction Analysis
13. Visualization Generation
14. Model Serialization
15. Result Export

### Feature Engineering

The following additional features are generated:

| Feature | Description |
|---|---|
| Year_Index | Sequential numerical representation of financial years |
| Annual_Ratio_Percent | Penalized/convictions divided by launched cases, multiplied by 100 |
| Annual_Case_Difference | Difference between launched and penalized/conviction figures |
| Launched_Annual_Change | Year-over-year percentage change in launched cases |
| Penalized_Annual_Change | Year-over-year percentage change in penalized/conviction figures |
| Annual_Ratio_Change | Change in the annual comparison ratio |

**Note:** The annual ratio is a same-year comparison indicator. It is not necessarily a true conviction rate because cases penalized or convicted in a particular year may have been launched in previous years.

---

## 📊 Model Evaluation Metrics

The project evaluates regression models using the following metrics:

### 1. Mean Absolute Error (MAE)

Measures the average absolute difference between actual and predicted values.

Formula:

MAE = (1/n) × Σ |Actual - Predicted|

### 2. Mean Squared Error (MSE)

Measures the average squared prediction error.

Formula:

MSE = (1/n) × Σ (Actual - Predicted)²

### 3. Root Mean Squared Error (RMSE)

Measures prediction error in the original target units.

Formula:

RMSE = √MSE

### 4. R² Score

Measures the proportion of variation explained by the regression predictions relative to the evaluation observations.

Formula:

R² = 1 - (SS_res / SS_tot)

A higher R² generally indicates better fit. Negative R² values are possible and indicate performance worse than predicting the evaluation-set mean.

### Validation Strategy

The implementations use **Leave-One-Out Cross-Validation (LOOCV)**.

For each observation:

- One observation is kept for testing.
- Remaining observations are used for training.
- The model predicts the excluded observation.
- This process is repeated for every observation.

The resulting predictions are used to calculate evaluation metrics.

---

## 📈 Project Visualizations

The project generates multiple visualizations to understand annual trends, relationships between variables, and model performance.

### 1. Accuracy Graph

The accuracy graph compares the R² scores of different machine learning algorithms.

**Standard ML Accuracy Graph**

![Accuracy Graph](visualizations/accuracy_graph.png)

**AIS Accuracy Graph**

![AIS Accuracy Graph](ais_outputs/ais_accuracy_graph.png)

**PSO Accuracy Graph**

![PSO Accuracy Graph](pso_outputs/pso_accuracy_graph.png)

### 2. Correlation Heatmap

The heatmap represents relationships between:

- Cases Launched
- Cases Penalized/Convictions
- Annual Ratio
- Annual Case Difference
- Launched Annual Change
- Penalized Annual Change

![Correlation Heatmap](visualizations/heatmap.png)

### 3. Model Comparison Graph

Compares regression models using MAE, MSE, and RMSE.

![Comparison Graph](visualizations/comparison_graph.png)

### 4. Model Evaluation Result Graph

Visualizes model error measurements to understand prediction performance.

![Result Graph](visualizations/result_graph.png)

### 5. Prediction Graph

Compares actual and predicted case statistics.

![Prediction Graph](visualizations/prediction_graph.png)

### 6. AIS Optimization Convergence

Displays the change in best fitness over AIS generations.

![AIS Convergence](ais_outputs/ais_convergence_graph.png)

### 7. PSO Optimization Convergence

Displays the best fitness achieved over PSO iterations.

![PSO Convergence](pso_outputs/pso_convergence_graph.png)

---

## 📁 Project Structure

```text
AI-Based-Crime-Case-Analysis/
│
├── RS_Session_269_AU_1090_A_to_D.csv
│
├── main.py
├── ais_main.py
├── pso_main.py
│
├── visualizations/
│   ├── accuracy_graph.png
│   ├── heatmap.png
│   ├── comparison_graph.png
│   ├── result_graph.png
│   └── prediction_graph.png
│
├── results/
│   ├── results.csv
│   ├── predictions.csv
│   └── processed_dataset.csv
│
├── models/
│   └── crime_case_models.pkl
│
├── ais_outputs/
│   ├── ais_accuracy_graph.png
│   ├── ais_heatmap.png
│   ├── ais_comparison_graph.png
│   ├── ais_result_graph.png
│   ├── ais_prediction_graph.png
│   ├── ais_convergence_graph.png
│   ├── ais_results.csv
│   ├── ais_predictions.csv
│   ├── ais_processed_dataset.csv
│   ├── ais_crime_case_analysis.h5
│   ├── ais_crime_case_model.pkl
│   ├── ais_config.yaml
│   └── ais_metadata.json
│
├── pso_outputs/
│   ├── pso_accuracy_graph.png
│   ├── pso_heatmap.png
│   ├── pso_comparison_graph.png
│   ├── pso_result_graph.png
│   ├── pso_prediction_graph.png
│   ├── pso_convergence_graph.png
│   ├── pso_results.csv
│   ├── pso_predictions.csv
│   ├── pso_processed_dataset.csv
│   ├── pso_crime_case_analysis.h5
│   ├── pso_crime_case_model.pkl
│   ├── pso_config.yaml
│   └── pso_metadata.json
│
├── crime_case_analysis.h5
├── config.yaml
├── metadata.json
│
├── requirements.txt
│
└── README.md
```

---

## 🚀 Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/your-username/AI-Based-Crime-Case-Analysis.git
```

### Step 2: Navigate to Project Directory

```bash
cd AI-Based-Crime-Case-Analysis
```

### Step 3: Install Required Dependencies

```bash
pip install numpy pandas matplotlib seaborn scikit-learn h5py pyyaml
```

### Step 4: Verify Dataset

Ensure the following dataset exists in the project directory:

```text
RS_Session_269_AU_1090_A_to_D.csv
```

### Step 5: Execute Traditional Machine Learning

```bash
python main.py
```

### Step 6: Execute AIS Optimization

```bash
python ais_main.py
```

### Step 7: Execute PSO Optimization

```bash
python pso_main.py
```

All three implementations generate their outputs independently.

---

## 📦 Generated Output Files

### HDF5 File (.h5)

Stores:

- Processed numerical dataset.
- Financial-year information.
- Case statistics.
- Annual ratios.
- Prediction information.
- Optimization information where applicable.

### Pickle File (.pkl)

Stores:

- Trained regression models.
- Selected model information.
- Model parameters.
- Evaluation results.
- Feature and target definitions.

### YAML File (.yaml)

Stores:

- Project configuration.
- Dataset information.
- Algorithm configuration.
- Model parameters.
- Evaluation metrics.
- Output file information.

### JSON File (.json)

Stores:

- Dataset metadata.
- Statistical summaries.
- Model evaluation information.
- Selected model information.
- Generated output information.

### CSV Files

The project generates:

- Results CSV.
- Predictions CSV.
- Processed dataset CSV.

These files can be used for further statistical analysis and reporting.

---

## 📋 Expected Results

The framework produces:

1. Annual crime case statistical summaries.
2. Annual case comparison indicators.
3. Traditional machine learning evaluation results.
4. AIS-optimized regression results.
5. PSO-optimized regression results.
6. Actual versus predicted comparisons.
7. Optimization convergence analysis.
8. Correlation heatmaps.
9. Model comparison visualizations.
10. Reusable trained model artifacts.

The three implementations allow experimental comparison between conventional regression and optimization-based regression.

No particular algorithm is assumed to be superior before evaluating its results.

---

## 🔍 Research Contribution

The project introduces an integrated analytical framework combining conventional machine learning with bio-inspired and swarm-intelligence optimization techniques.

The key contributions include:

### 1. Annual Crime Statistics Analysis

A structured approach to analyzing reported annual case launches and penalization/conviction figures.

### 2. Feature-Based Statistical Monitoring

Generation of additional analytical indicators to study year-wise variations and relationships.

### 3. AIS-Based Regression Optimization

Application of the Artificial Immune System Clonal Selection Algorithm for optimizing regression parameters.

### 4. PSO-Based Regression Optimization

Application of Particle Swarm Optimization to search for regression parameters that minimize prediction error.

### 5. Comparative Evaluation

Evaluation of traditional regression, AIS, and PSO implementations using consistent regression metrics and cross-validation principles.

### 6. Automated Analytical Reporting

Generation of structured CSV, HDF5, Pickle, YAML, JSON, and graphical outputs.

---

## ⚠️ Limitations

The current dataset contains only five annual observations.

Therefore:

- Statistical correlations may be unstable.
- Cross-validation estimates have substantial uncertainty.
- Model evaluation results should be treated as exploratory.
- High R² values do not establish reliable future prediction.
- AIS and PSO optimization results depend on parameter bounds and optimization settings.
- The annual comparison ratio should not be interpreted as a cohort-based conviction rate.
- The difference between launched and penalized cases cannot automatically be interpreted as pending cases.
- Judicial performance cannot be fully assessed using these two aggregate variables alone.

For stronger predictive research, additional historical years and preferably district-wise, state-wise, category-wise, or monthly observations should be collected.

---

## 🔮 Future Enhancements

Potential extensions include:

- Integration of additional historical crime datasets.
- District-wise and state-wise crime statistics analysis.
- Crime category-based statistical comparisons.
- More detailed judicial outcome analysis.
- Additional optimization algorithms such as Genetic Algorithms and Grey Wolf Optimization.
- Hyperparameter optimization for traditional ML models.
- Time-series forecasting after obtaining sufficient observations.
- Interactive Streamlit dashboard.
- Automated PDF analytical report generation.
- Integration of additional socioeconomic and demographic indicators where appropriate.

---

## 👨‍💻 Applications

Potential applications include:

- Crime statistics monitoring.
- Annual enforcement trend analysis.
- Statistical reporting.
- Data-driven research.
- Public-sector data analytics.
- Academic machine learning research.
- Comparative optimization research.

The project is an analytical research prototype and is not intended to evaluate individual judges, determine guilt, or make operational law-enforcement decisions.

---

## 🏁 Conclusion

The **AI-Based Crime Case Analysis, Conviction Rate Monitoring and Judicial Performance Trend Prediction** project presents an integrated approach to analyzing annual crime case statistics through machine learning and optimization techniques.

By combining traditional regression algorithms, Artificial Immune System optimization, and Particle Swarm Optimization, the framework provides multiple approaches for exploring relationships between reported case launches and penalization/conviction figures.

The generated graphs, evaluation reports, prediction files, and serialized models provide a structured foundation for further analytical research.

The framework can be extended with more comprehensive historical data to support stronger statistical analysis and more reliable predictive modeling.

---

## 📜 License

This project is intended for educational, academic, and research purposes.

Add an appropriate open-source license before distributing or publishing the repository.

---

## ⭐ Acknowledgement

This project demonstrates the application of:

- Machine Learning
- Artificial Intelligence
- Artificial Immune Systems
- Particle Swarm Optimization
- Statistical Data Analysis
- Predictive Modeling
- Data Visualization

**Project Domain:** Artificial Intelligence, Machine Learning, Data Analytics and Optimization.
