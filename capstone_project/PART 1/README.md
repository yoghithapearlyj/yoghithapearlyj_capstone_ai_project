# Part 1 – Data Acquisition, Cleaning, and Exploratory Data Analysis
## Dataset
Dataset: Online Shoppers Purchasing Intention Dataset
Source:
https://archive.ics.uci.edu/ml/datasets/Online+Shoppers+Purchasing+Intention+Dataset
The dataset contains information about online shopping sessions and whether the visitor made a purchase.
## Project Objectives
This project performs:
- Data loading
- Missing value analysis
- Duplicate removal
- Data type correction
- Descriptive statistics
- Skewness analysis
- Outlier detection using IQR
- Exploratory Data Analysis
- Correlation analysis
- Grouped aggregation
- Saving cleaned dataset
## Libraries Used
- pandas
- numpy
- matplotlib
- seaborn
## How to Run
Install dependencies:
```bash
pip install -r requirements.txt
```
Run:
```bash
python part1.py
```
or open
```
part1.ipynb
```
and run all cells.
## Dataset Cleaning
### Missing Values
- Missing values were identified using `isnull().sum()`.
- Columns with less than 20% missing values were imputed using the median.
- Median was chosen because it is less affected by outliers than the mean.
### Duplicate Removal
Duplicate rows were detected using
```
df.duplicated()
```
and removed using
```
df.drop_duplicates()
```
### Data Type Correction
- Weekend converted to integer.
- Revenue converted to integer.
- Month converted to category.
- VisitorType converted to category.
## Descriptive Statistics
Summary statistics were generated using
```
df.describe()
```
## Skewness Analysis
The skewness of every numeric column was calculated.
Positive skew means:
- Long tail towards higher values.
Negative skew means:
- Long tail towards lower values.
Columns with large skewness were imputed using the median because the mean is affected by extreme values.
## Outlier Detection
Outliers were detected using the Interquartile Range (IQR).
Formula:
```
IQR = Q3 − Q1
Lower Bound = Q1 − 1.5 × IQR
Upper Bound = Q3 + 1.5 × IQR
```
Outliers were documented but not removed.
## Visualizations
The following plots were generated:
- Line Plot
- Bar Chart
- Histogram
- Scatter Plot
- Box Plot
- Correlation Heatmap
## Correlation Analysis
Pearson correlation matrix was computed.
The heatmap shows relationships between numerical variables.
Highly correlated variables may contain similar information.
Correlation does not imply causation.
## Spearman Correlation
Spearman correlation was compared with Pearson correlation.
Spearman captures monotonic relationships.
Pearson captures linear relationships.
## Group Aggregation
Grouped statistics were calculated using:
```
mean
std
count
```
The group with the highest mean and highest standard deviation were identified.
## Output Files
The project generates:
```
cleaned_data.csv
plots/
    line_plot.png
    bar_chart.png
    histogram.png
    scatter_plot.png
    box_plot.png
    correlation_heatmap.png
```