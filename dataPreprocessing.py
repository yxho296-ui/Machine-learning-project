import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

df=pd.read_csv('KLWeather.csv')

missing_value=df.isnull().sum()
print(missing_value)

df = df.assign(sealevelpressure=df['sealevelpressure'].fillna(df['sealevelpressure'].mean()))

missing_values = df.isnull().sum()
print(missing_values)

columns_to_drop = ['icon', 'datetime']  # drop icon (target attribute) and datetime (non-numerical feature)
X = df.drop(columns=columns_to_drop).values
y = df['icon']

scaler = StandardScaler()
# Fit and transform the features
X_standardized = scaler.fit_transform(X)


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


