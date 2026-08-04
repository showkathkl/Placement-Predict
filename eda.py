import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

# -----------------------------
# Load Dataset
# -----------------------------
df = pd.read_csv("placement_predict_50k Dataset.csv")

print("First 5 Records")
print(df.head())

print("\nDataset Information")
print(df.info())

# -----------------------------
# Missing Values
# -----------------------------
missing_values = df.isnull().sum()

print("\nMissing Values")
print(missing_values)

missing = missing_values[missing_values > 0]

if len(missing) > 0:
    plt.figure(figsize=(10,5))
    sns.barplot(x=missing.index, y=missing.values)
    plt.title("Missing Values")
    plt.xticks(rotation=45)
    plt.show()

# -----------------------------
# Numeric Features
# -----------------------------
numeric_cols = df.select_dtypes(include=['number']).columns

print("\nNumeric Columns")
print(numeric_cols)

print("\nStatistics")
print(df.describe())

# -----------------------------
# Outlier Analysis
# -----------------------------
cols = [c for c in numeric_cols if c not in ['StudentID','PlacementStatus','IsAnomaly']]

plt.figure(figsize=(15,25))

for i,col in enumerate(cols,1):
    plt.subplot((len(cols)+1)//2,2,i)
    sns.boxplot(y=df[col])
    plt.title(col)

plt.tight_layout()
plt.show()

# -----------------------------
# Correlation Heatmap
# -----------------------------
corr = df[cols].corr()

plt.figure(figsize=(14,12))
sns.heatmap(corr,
            annot=True,
            cmap="coolwarm",
            fmt=".2f")

plt.title("Correlation Heatmap")
plt.show()

# -----------------------------
# Missing Value Imputation
# -----------------------------
missing_columns = [
    'Workshops',
    'AptitudeTestScore',
    'SoftSkillsRating',
    'CodingTestScore',
    'MockInterviewScore'
]

for col in missing_columns:
    if col in df.columns:
        df[col].fillna(df[col].mean(), inplace=True)

print("\nMissing Values After Imputation")
print(df[missing_columns].isnull().sum())

# -----------------------------
# Feature Correlation
# -----------------------------
features = [
    'CGPA',
    'AttendancePercent',
    'Internships',
    'Projects',
    'Workshops',
    'Certifications',
    'Publications',
    'AptitudeTestScore',
    'SoftSkillsRating',
    'CodingTestScore',
    'MockInterviewScore',
    'ExtraCurricular'
]

target = 'PlacementStatus'

correlation = df[features+[target]].corr()[target].drop(target)

correlation = correlation.sort_values(ascending=False)

plt.figure(figsize=(10,6))
sns.barplot(x=correlation.values,
            y=correlation.index)

plt.title("Feature Importance")
plt.show()

print(correlation)

# -----------------------------
# Distribution Plots
# -----------------------------
distribution = [
    'CGPA',
    'AttendancePercent',
    'Internships',
    'Projects',
    'Workshops',
    'Certifications',
    'AptitudeTestScore',
    'SoftSkillsRating',
    'CodingTestScore',
    'MockInterviewScore'
]

plt.figure(figsize=(12,18))

for i,col in enumerate(distribution,1):
    plt.subplot(5,2,i)
    sns.histplot(df[col], kde=True)
    plt.title(col)

plt.tight_layout()
plt.show()

# -----------------------------
# Standardization
# -----------------------------
scaler = StandardScaler()

standardize = [
    'AptitudeTestScore',
    'SoftSkillsRating',
    'CodingTestScore',
    'MockInterviewScore'
]

for col in standardize:
    df["Standardized_"+col] = scaler.fit_transform(df[[col]])

print("\nStandardized Features")
print(df[[f"Standardized_{c}" for c in standardize]].head())

# -----------------------------
# Boxplots vs Placement
# -----------------------------
plt.figure(figsize=(12,18))

for i,col in enumerate(standardize,1):
    plt.subplot(2,2,i)
    sns.boxplot(x='PlacementStatus',
                y=col,
                data=df)

plt.tight_layout()
plt.show()

# -----------------------------
# Gender vs Placement
# -----------------------------
plt.figure(figsize=(8,5))

sns.countplot(x='Gender',
              hue='PlacementStatus',
              data=df)

plt.title("Placement by Gender")
plt.show()

# -----------------------------
# Categorical Analysis
# -----------------------------
categorical = [
    "Gender",
    "CollegeTier",
    "CGPA_Tier",
    "Stream",
    "HistoryOfBacklogs",
    "Hostel"
]

fig, axes = plt.subplots(3,2,figsize=(14,15))
axes = axes.flatten()

for i,col in enumerate(categorical):

    temp = df.groupby(col)["PlacementStatus"].mean().reset_index()

    sns.barplot(x=col,
                y="PlacementStatus",
                data=temp,
                ax=axes[i])

    axes[i].set_title(col)

plt.tight_layout()
plt.show()

print("\nEDA Completed Successfully")