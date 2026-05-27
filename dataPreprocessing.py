import pandas as pd
from sklearn.preprocessing import StandardScaler

#load dataset
df=pd.read_csv('KLWeather.csv')

#check how many missing value
missing_value=df.isnull().sum()
print(missing_value)

# Fill missing value in 'sealevelpressure' with the mean
df = df.assign(sealevelpressure=df['sealevelpressure'].fillna(df['sealevelpressure'].mean()))

# Check again how many missing values
missing_values = df.isnull().sum()
print(missing_values)

# Features and target attribute selected
columns_to_drop = ['icon', 'datetime']  # drop icon (target attribute) and datetime (non-numerical feature)
X = df.drop(columns=columns_to_drop).values
y = df['icon']

#standardization
scaler = StandardScaler()
# Fit and transform the features
X_standardized = scaler.fit_transform(X)

from sklearn.model_selection import train_test_split
# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


