
# -------- Cell 1: code --------
# Step 1: Import required libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Display all columns
pd.set_option("display.max_columns", None)

# Set visualization style
sns.set_style("whitegrid")

print("Libraries imported successfully!")

# -------- Cell 2: code --------
train_df = pd.read_csv(
    r"D:\Mobile-Price-Range-Classification\data\raw\train.csv"
)
train_df.head()

# -------- Cell 3: code --------
# Step 3: Check dataset dimensions

print("Number of rows:", train_df.shape[0])
print("Number of columns:", train_df.shape[1])

# -------- Cell 4: code --------
# Step 4: Display all column names

print("Dataset Columns:")

for column in train_df.columns:
    print(column)

# -------- Cell 5: code --------
# Step 5: Check data types

train_df.info()

# -------- Cell 6: code --------
# Step 6: Check missing values

missing_values = train_df.isnull().sum()

print("Missing Values in Each Column:")
print(missing_values)

print("\nTotal Missing Values:", missing_values.sum())

# -------- Cell 7: code --------
# Check duplicate rows
duplicates = train_df.duplicated().sum()
print("Total Duplicate Rows:", duplicates)

# -------- Cell 8: code --------
# Statistical summary of numerical columns
train_df.describe()

# -------- Cell 9: code --------
# Count mobile phones in each price category

print(train_df["price_range"].value_counts().sort_index())

# -------- Cell 10: code --------
# Visualize the price range distribution

plt.figure(figsize=(8, 5))

sns.countplot(data=train_df, x="price_range")

plt.title("Distribution of Mobile Price Ranges")
plt.xlabel("Price Range")
plt.ylabel("Number of Mobile Phones")

plt.show()

# -------- Cell 11: code --------
# RAM distribution by price range

plt.figure(figsize=(8, 5))

sns.boxplot(data=train_df, x="price_range", y="ram")

plt.title("RAM Distribution Across Price Ranges")
plt.xlabel("Price Range")
plt.ylabel("RAM")

plt.show()

# -------- Cell 12: code --------
# Battery power distribution by price range

plt.figure(figsize=(8, 5))

sns.boxplot(data=train_df, x="price_range", y="battery_power")

plt.title("Battery Power vs Price Range")
plt.show()

# -------- Cell 13: code --------
# Internal memory distribution

plt.figure(figsize=(8, 5))

sns.boxplot(data=train_df, x="price_range", y="int_memory")

plt.title("Internal Memory vs Price Range")
plt.show()

# -------- Cell 14: code --------
# Mobile weight distribution

plt.figure(figsize=(8, 5))

sns.boxplot(data=train_df, x="price_range", y="mobile_wt")

plt.title("Mobile Weight vs Price Range")
plt.show()

# -------- Cell 15: code --------
# Pixel width distribution

plt.figure(figsize=(8, 5))

sns.boxplot(data=train_df, x="price_range", y="px_width")

plt.title("Pixel Width vs Price Range")
plt.show()

# -------- Cell 16: code --------
# Step 23: Calculate correlation

correlation = train_df.corr()

correlation.head()

# -------- Cell 17: code --------
# Step 24: Correlation heatmap

plt.figure(figsize=(16, 12))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap of Mobile Features")
plt.show()

# -------- Cell 18: code --------
# Step 25: Correlation with target variable

price_correlation = correlation["price_range"].sort_values(
    ascending=False
)

print(price_correlation)

# -------- Cell 19: code --------
# Step 26: Visualize feature correlations with price

price_correlation.drop("price_range").sort_values().plot(
    kind="barh",
    figsize=(10, 7)
)

plt.title("Feature Correlation with Mobile Price Range")
plt.xlabel("Correlation")
plt.ylabel("Features")
plt.show()

# -------- Cell 20: code --------
plt.figure(figsize=(8, 5))

plt.hist(train_df["ram"], bins=30, edgecolor="black")

plt.title("Distribution of Mobile RAM")
plt.xlabel("RAM")
plt.ylabel("Frequency")

plt.show()

# -------- Cell 21: code --------
plt.figure(figsize=(8, 5))

sns.kdeplot(data=train_df, x="battery_power", fill=True)

plt.title("Battery Power Density Distribution")
plt.xlabel("Battery Power")

plt.show()

# -------- Cell 22: code --------
plt.figure(figsize=(8, 5))

sns.violinplot(data=train_df, x="price_range", y="ram")

plt.title("RAM Distribution by Price Range")
plt.show()

# -------- Cell 23: code --------
plt.figure(figsize=(8, 5))

sns.boxplot(y=train_df["mobile_wt"])

plt.title("Mobile Weight Outlier Analysis")
plt.ylabel("Mobile Weight")

plt.show()

# -------- Cell 24: code --------
plt.figure(figsize=(8, 5))

sns.countplot(data=train_df, x="price_range")

plt.title("Mobile Phones by Price Category")
plt.xlabel("Price Range")
plt.ylabel("Count")

plt.show()

# -------- Cell 25: code --------
plt.figure(figsize=(8, 5))

sns.barplot(data=train_df, x="price_range", y="ram", errorbar=None)

plt.title("Average RAM by Price Range")
plt.xlabel("Price Range")
plt.ylabel("Average RAM")

plt.show()

# -------- Cell 26: code --------
price_counts = train_df["price_range"].value_counts().sort_index()

plt.figure(figsize=(7, 7))

plt.pie(
    price_counts,
    labels=price_counts.index,
    autopct="%1.1f%%",
    startangle=90
)

plt.title("Mobile Price Category Percentage")
plt.show()

# -------- Cell 27: code --------
four_g_data = pd.crosstab(
    train_df["price_range"],
    train_df["four_g"]
)

four_g_data.plot(
    kind="bar",
    stacked=True,
    figsize=(8, 5)
)

plt.title("4G Availability by Price Range")
plt.xlabel("Price Range")
plt.ylabel("Number of Phones")
plt.legend(title="4G (0 = No, 1 = Yes)")

plt.show()

# -------- Cell 28: code --------
plt.figure(figsize=(9, 6))

sns.scatterplot(
    data=train_df,
    x="ram",
    y="battery_power",
    hue="price_range",
    palette="viridis"
)

plt.title("RAM vs Battery Power")
plt.show()

# -------- Cell 29: code --------
avg_ram = train_df.groupby("price_range")["ram"].mean()

plt.figure(figsize=(8, 5))

plt.plot(avg_ram.index, avg_ram.values, marker="o")

plt.title("Average RAM Across Price Categories")
plt.xlabel("Price Range")
plt.ylabel("Average RAM")
plt.xticks([0, 1, 2, 3])

plt.grid(True)
plt.show()

# -------- Cell 30: code --------
sns.jointplot(
    data=train_df,
    x="ram",
    y="int_memory",
    kind="scatter",
    height=7
)

plt.show()

# -------- Cell 31: code --------
selected_features = [
    "battery_power",
    "ram",
    "px_width",
    "mobile_wt",
    "price_range"
]

sns.pairplot(
    train_df[selected_features],
    hue="price_range",
    corner=True
)

plt.show()

# -------- Cell 32: code --------
plt.figure(figsize=(15, 10))

sns.heatmap(
    train_df.corr(),
    cmap="RdYlBu_r",
    center=0,
    linewidths=0.5
)

plt.title("Mobile Dataset Correlation Heatmap")
plt.show()

# -------- Cell 33: code --------
plt.figure(figsize=(9, 5))

sns.boxenplot(
    data=train_df,
    x="price_range",
    y="ram"
)

plt.title("RAM Distribution Using Boxen Plot")
plt.show()

# -------- Cell 34: code --------
plt.figure(figsize=(9, 5))

sns.ecdfplot(
    data=train_df,
    x="ram",
    hue="price_range"
)

plt.title("Cumulative RAM Distribution by Price Range")
plt.xlabel("RAM")
plt.ylabel("Cumulative Proportion")

plt.show()

# -------- Cell 35: code --------
####Machine Learning Model Training

# -------- Cell 36: code --------
# Step 27: Find strongest positive correlation

strongest_feature = (
    price_correlation.drop("price_range").idxmax()
)

strongest_value = (
    price_correlation.drop("price_range").max()
)

print("Strongest positively correlated feature:", strongest_feature)
print("Correlation value:", round(strongest_value, 3))

# -------- Cell 37: code --------
# Step 1: Separate features and target

X = train_df.drop("price_range", axis=1)
y = train_df["price_range"]

print("Features shape:", X.shape)
print("Target shape:", y.shape)

# -------- Cell 38: code --------
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

# -------- Cell 39: code --------
# Step 3: Logistic Regression

from sklearn.linear_model import LogisticRegression

logistic_model = LogisticRegression(max_iter=1000)

logistic_model.fit(X_train, y_train)

print("Logistic Regression trained successfully!")

# -------- Cell 40: code --------
# Step 4: Decision Tree

from sklearn.tree import DecisionTreeClassifier

decision_tree_model = DecisionTreeClassifier(
    random_state=42
)

decision_tree_model.fit(X_train, y_train)

print("Decision Tree trained successfully!")

# -------- Cell 41: code --------
# Step 5: Random Forest

from sklearn.ensemble import RandomForestClassifier

random_forest_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

random_forest_model.fit(X_train, y_train)

print("Random Forest trained successfully!")

# -------- Cell 42: code --------
# Step 6: K-Nearest Neighbors

from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

knn_model = make_pipeline(
    StandardScaler(),
    KNeighborsClassifier(n_neighbors=5)
)

knn_model.fit(X_train, y_train)

print("KNN trained successfully!")


# -------- Cell 43: code --------
# Step 7: Support Vector Machine

from sklearn.svm import SVC

svm_model = make_pipeline(
    StandardScaler(),
    SVC(kernel="rbf")
)

svm_model.fit(X_train, y_train)

print("SVM trained successfully!")

# -------- Cell 44: code --------
# Step 8: Compare model accuracy

from sklearn.metrics import accuracy_score

models = {
    "Logistic Regression": logistic_model,
    "Decision Tree": decision_tree_model,
    "Random Forest": random_forest_model,
    "KNN": knn_model,
    "SVM": svm_model
}

results = []

for name, model in models.items():

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    results.append({
        "Model": name,
        "Accuracy": accuracy
    })

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Accuracy",
    ascending=False
)

print(results_df.to_string(index=False))

# -------- Cell 45: code --------
# Step 9: Model accuracy comparison

plt.figure(figsize=(10, 6))

sns.barplot(
    data=results_df,
    x="Accuracy",
    y="Model"
)

plt.title("Machine Learning Model Accuracy Comparison")
plt.xlabel("Accuracy")
plt.ylabel("Model")
plt.xlim(0, 1)

plt.show()

# -------- Cell 46: code --------
# Step 10: Classification report for best model

from sklearn.metrics import classification_report

best_model_name = results_df.iloc[0]["Model"]
best_model = models[best_model_name]

best_predictions = best_model.predict(X_test)

print("Best Model:", best_model_name)

print(
    classification_report(
        y_test,
        best_predictions,
        zero_division=0
    )
)

# -------- Cell 47: code --------
# Step 11: Confusion matrix

from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, best_predictions)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=[0, 1, 2, 3],
    yticklabels=[0, 1, 2, 3]
)

plt.title(f"Confusion Matrix - {best_model_name}")
plt.xlabel("Predicted Price Range")
plt.ylabel("Actual Price Range")

plt.show()

# -------- Cell 48: code --------
# Step 12: Save the best model

import joblib
from pathlib import Path

MODEL_DIR = Path("artifacts")
MODEL_DIR.mkdir(exist_ok=True)

joblib.dump(
    best_model,
    MODEL_DIR / "best_model.pkl"
)

print("Best model saved successfully!")
print("Model:", best_model_name)

# -------- Cell 49: code --------
# Step 13: Baseline model accuracy and AUC

from sklearn.metrics import accuracy_score, roc_auc_score

# Baseline predictions
baseline_predictions = logistic_model.predict(X_test)

# Predicted probabilities
baseline_probabilities = logistic_model.predict_proba(X_test)

# Calculate accuracy
baseline_accuracy = accuracy_score(
    y_test,
    baseline_predictions
)

# Calculate multiclass AUC
baseline_auc = roc_auc_score(
    y_test,
    baseline_probabilities,
    multi_class="ovr",
    average="weighted"
)

print("Baseline Model: Logistic Regression")
print("Accuracy:", round(baseline_accuracy, 4))
print("AUC:", round(baseline_auc, 4))

# -------- Cell 50: code --------


# -------- Cell 51: code --------


# -------- Cell 52: code --------
# Test Dataset Analysis and Prediction

# -------- Cell 53: code --------
# Load test dataset

test_df = pd.read_csv(
    r"D:\Mobile-Price-Range-Classification\data\raw\test.csv"
)

print("Test dataset shape:", test_df.shape)

test_df.head()

# -------- Cell 54: code --------
# Check test dataset information

test_df.info()

print("Missing values:", test_df.isnull().sum().sum())
print("Duplicate rows:", test_df.duplicated().sum())

# -------- Cell 55: code --------
# Check test dataset information

test_df.info()

print("Missing values:", test_df.isnull().sum().sum())
print("Duplicate rows:", test_df.duplicated().sum())

# -------- Cell 56: code --------
# Separate ID and input features

test_ids = test_df["id"]

X_final_test = test_df.drop("id", axis=1)

print("Test features:", X_final_test.shape)

# -------- Cell 57: code --------
# Step 19: Predict mobile price categories

final_test_predictions = best_model.predict(X_final_test)

print("Predictions generated successfully!")
print("Total predictions:", len(final_test_predictions))

print("First 20 predictions:")
print(final_test_predictions[:20])

# -------- Cell 58: code --------
# Step 20: Create prediction DataFrame

submission = pd.DataFrame({
    "id": test_ids,
    "price_range": final_test_predictions
})

submission.head(10)

# -------- Cell 59: code --------
# Step 21: Count predictions in each category

print(submission["price_range"].value_counts().sort_index())

# -------- Cell 60: code --------
# Step 22: Visualize predicted price categories

plt.figure(figsize=(8, 5))

sns.countplot(
    data=submission,
    x="price_range"
)

plt.title("Predicted Mobile Price Categories - Test Dataset")
plt.xlabel("Predicted Price Range")
plt.ylabel("Number of Mobile Phones")

plt.show()

# -------- Cell 61: code --------
# Step 23: Save predictions

submission.to_csv(
    "mobile_price_predictions.csv",
    index=False
)

print("Prediction file saved successfully!")

# -------- Cell 62: code --------
from pathlib import Path

OUTPUT_PATH = Path.cwd().parent / "mobile_price_predictions.csv"

submission.to_csv(OUTPUT_PATH, index=False)

print("File saved at:", OUTPUT_PATH)

# -------- Cell 63: code --------
import os

print("Current Working Directory:")
print(os.getcwd())

# -------- Cell 64: markdown --------
# # Step 30: Baseline model evaluation
# 
# from sklearn.metrics import accuracy_score, roc_auc_score
# 
# baseline_predictions = logistic_model.predict(X_test)
# baseline_probabilities = logistic_model.predict_proba(X_test)
# 
# baseline_accuracy = accuracy_score(
#     y_test, baseline_predictions
# )
# 
# baseline_auc = roc_auc_score(
#     y_test,
#     baseline_probabilities,
#     multi_class="ovr",
#     average="weighted"
# )
# 
# print("Baseline Accuracy:", round(baseline_accuracy, 4))
# print("Baseline AUC:", round(baseline_auc, 4))

# -------- Cell 65: markdown --------
# Accuracy = 67.75%: Logistic Regression correctly classified approximately 68 out of every 100 validation records.
# 
# 
# 
# AUC = 0.8977: The model has good ability to distinguish between the four price categories using the one-vs-rest approach.

# -------- Cell 66: markdown --------
# #The Logistic Regression model was used as the baseline model for mobile price range classification. It achieved an accuracy of 67.75% and a weighted ROC-AUC score of 0.8977. These results provide a starting point for comparing other machine learning models. The performance of Decision Tree, Random Forest, KNN and SVM can be compared with this baseline to identify the most suitable model

# -------- Cell 67: markdown --------
# # Exploratory Data Analysis - Key Findings
# 
# ## 1. Dataset Overview
# The training dataset contains 2,000 records and 21 columns.
# It includes 20 input features and one target variable called price_range.
# 
# ## 2. Data Quality
# Missing values and duplicate records were checked to understand
# the quality of the dataset.
# 
# ## 3. Price Distribution
# The dataset contains four mobile price categories:
# 0, 1, 2 and 3.
# 
# ## 4. Important Features
# RAM, battery power, internal memory, pixel width and mobile weight
# were explored to understand their relationship with mobile price range.
# 
# ## 5. Correlation Analysis
# A correlation heatmap was created to identify relationships
# between numerical features and the target variable.
# 
# ## 6. Machine Learning
# Five classification algorithms were trained and compared:
# Logistic Regression, Decision Tree, Random Forest, KNN and SVM.
# 
# ## 7. Final Prediction
# The selected model was used to predict price categories
# for 1,000 unseen records from test.csv.

# -------- Cell 68: code --------


# -------- Cell 69: code --------


# -------- Cell 70: code --------

