import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score,confusion_matrix
import seaborn as sns
from sklearn.metrics import roc_curve, auc, precision_recall_curve

df = pd.read_csv('KLWeatherAfterPreprocess.csv') 

columns_to_drop = ['icon', 'datetime'] 
X = df.drop(columns=columns_to_drop).values
y = df['icon']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

k_values = range(1, 31)
cv_scores = [cross_val_score(KNeighborsClassifier(n_neighbors=k), X_train, y_train, cv=10).mean() for k in k_values]
optimal_k = k_values[cv_scores.index(max(cv_scores))]
print(f"Optimal k: {optimal_k}")

plt.figure(figsize=(10, 6))
plt.plot(k_values, cv_scores, marker='o', linestyle='-', color='b', label='Cross-Validation Accuracy')
plt.xlabel('K Values')
plt.ylabel('Accuracy score')
plt.title('Cross-Validation Accuracy vs. K Values')
plt.axvline(x=optimal_k, color='r', linestyle='--', label=f'Best k = {optimal_k}')
plt.scatter(optimal_k, max(cv_scores), color='red')
plt.xticks(k_values)
plt.grid(True)
plt.legend()
plt.show()

knn = KNeighborsClassifier(n_neighbors=optimal_k)

knn.fit(X_train, y_train)

y_pred = knn.predict(X_test)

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

k_values = range(1, 31)
train_accuracy = []
test_accuracy = []

for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    train_pred = knn.predict(X_train)
    train_acc = accuracy_score(y_train, train_pred)
    train_accuracy.append(train_acc)
    test_pred = knn.predict(X_test)
    test_acc = accuracy_score(y_test, test_pred)
    test_accuracy.append(test_acc)

plt.figure(figsize=(10, 6))
plt.plot(k_values, train_accuracy, marker='o', linestyle='-', color='b', label='Train accuracy')
plt.plot(k_values, test_accuracy, marker='o', linestyle='-', color='r', label='Test accuracy')
plt.xlabel('K Values')
plt.ylabel('Accuracy rate')
plt.title('Accuracy rate vs. K Values')
plt.xticks(k_values)
plt.legend()
plt.grid(True)
plt.show()

# Plot ROC Curve
y_scores = knn.predict_proba(X_test)[:, 1] 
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

# Plot Precision-Recall Curve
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
