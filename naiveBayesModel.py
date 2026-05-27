import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import roc_curve, auc, precision_recall_curve
from sklearn.feature_selection import mutual_info_classif

df=pd.read_csv('KLWeatherAfterPreprocess.csv')

columns_to_drop = ['icon', 'datetime']
X = df.drop(columns=columns_to_drop)
y = df['icon']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

corr_matrix = X.corr()
plt.figure(figsize=(10, 8))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm')
plt.title('Correlation Matrix')
plt.show()

plt.figure(figsize=(16, 12))
for i, col in enumerate(X.columns):
    plt.subplot(3, 3, i + 1)
    if X[col].dtype == 'object':
        sns.countplot(x=col, data=X)
    else:
        sns.histplot(x=X[col], kde=True)
    plt.title(col)
plt.tight_layout()
plt.show()


mi_scores = mutual_info_classif(X, y, discrete_features=False, random_state=0)
mi_scores = pd.Series(mi_scores, name="MI Scores", index=X.columns)
mi_scores = mi_scores.sort_values(ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(x=mi_scores, y=mi_scores.index)
plt.title('Mutual Information Scores for Each Feature')
plt.xlabel('Mutual Information Score')
plt.ylabel('Features')
plt.show()

print("Missing values in each column:\n", df.isnull().sum())

model = GaussianNB()

model.fit(X_train, y_train);

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, pos_label='rain')
recall = recall_score(y_test, y_pred, pos_label='rain')
f1 = f1_score(y_test, y_pred, pos_label='rain')

print(f'Accuracy: {accuracy:.4f}')
print(f'Precision: {precision:.4f}')
print(f'Recall: {recall:.4f}')
print(f'F1 Score: {f1:.4f}')

cm = confusion_matrix(y_test, y_pred, labels=['rain', 'partly-cloudy-day'])
print(f'Confusion Matrix:\n{cm}')

cm = confusion_matrix(y_test, y_pred, labels=['rain', 'partly-cloudy-day'])
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['rain', 'partly-cloudy-day'], yticklabels=['rain', 'partly-cloudy-day'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()

y_scores = model.predict_proba(X_test)[:, 1]  # Probabilities for the positive class ('rain')
fpr, tpr, thresholds = roc_curve(y_test, y_scores, pos_label='rain')
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(10, 8))
lw = 2
plt.plot(fpr, tpr, color='darkorange', lw=lw, label=f'ROC curve (area = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=lw, linestyle='--', label='No Skill')
plt.scatter(fpr, tpr, color='red', marker='o', s=10, label='Threshold Points')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate', fontsize=14)
plt.ylabel('True Positive Rate', fontsize=14)
plt.title('Receiver Operating Characteristic (ROC) Curve', fontsize=16)
plt.legend(loc="lower right")
plt.show()

precisions, recalls, thresholds_pr = precision_recall_curve(y_test, y_scores, pos_label='rain')
pr_auc = auc(recalls, precisions)

plt.figure(figsize=(10, 8))
plt.plot(recalls, precisions, color='b', lw=2, label=f'Precision-Recall curve (area = {pr_auc:.2f})')
plt.xlabel('Recall', fontsize=14)
plt.ylabel('Precision', fontsize=14)
plt.title('Precision-Recall Curve', fontsize=16)
plt.legend(loc="lower left")
plt.grid(True)
plt.show()
