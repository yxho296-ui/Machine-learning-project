import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
import pydotplus
from sklearn.tree import export_graphviz
from IPython.display import Image
from io import StringIO
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import GridSearchCV
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, precision_recall_curve


df = pd.read_csv('KLWeatherAfterPreprocess.csv')

columns_to_drop = ['icon', 'datetime']
X = df.drop(columns=columns_to_drop)
y = df['icon']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

param_grid = {
    'criterion': ['gini', 'entropy'],
    'max_depth': [3, 5, 7, 10, None],
    'min_samples_split': [2, 5, 10, 20]  
}

grid_search = GridSearchCV(estimator=DecisionTreeClassifier(random_state=42), param_grid=param_grid, cv=5, scoring='accuracy', n_jobs=-1)

grid_search.fit(X_train, y_train)

best_params = grid_search.best_params_
print(f'Best parameters: {best_params}')


clf = DecisionTreeClassifier(criterion='gini', max_depth=3, min_samples_split=2, random_state=42)

# Train Decision Tree classifier
clf = clf.fit(X_train, y_train)

# Predict the response for the test dataset
y_pred = clf.predict(X_test)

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

dot_data = StringIO()
export_graphviz(clf, out_file=dot_data, filled=True, rounded=True,
                special_characters=True,feature_names = X.columns,class_names=['0','1'])
graph = pydotplus.graph_from_dot_data(dot_data.getvalue())
graph.write_png('WeatherDecisionTree.png')
Image(graph.create_png())


# Generate ROC curve data
y_scores = clf.predict_proba(X_test)[:, 1]
# Compute false positive rate, true positive rate, and thresholds
fpr, tpr, thresholds = roc_curve(y_test, y_scores, pos_label='rain')
# Compute Area Under the Curve (AUC) for the ROC
roc_auc = auc(fpr, tpr)
# plot ROC curve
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

feature_importances = clf.feature_importances_

importance_df = pd.DataFrame({
    'Feature': X.columns,
    'Importance': feature_importances
}).sort_values(by='Importance', ascending=False)
print(importance_df)

'''
#Decision tree model after removing precip feature
# Define features and target attribute
columns_to_drop = ['icon', 'datetime', 'precip']  # Remove 'precip'
X = df.drop(columns=columns_to_drop)
y = df['icon']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

clf = clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, pos_label='rain')
recall = recall_score(y_test, y_pred, pos_label='rain')
f1 = f1_score(y_test, y_pred, pos_label='rain')

print(f'Accuracy after removing precip: {accuracy:.4f}')
print(f'Precision after removing precip: {precision:.4f}')
print(f'Recall after removing precip: {recall:.4f}')
print(f'F1 Score after removing precip: {f1:.4f}')

cm = confusion_matrix(y_test, y_pred, labels=['rain', 'partly-cloudy-day'])
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['rain', 'partly-cloudy-day'], yticklabels=['rain', 'partly-cloudy-day'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()

dot_data = StringIO()
export_graphviz(clf, out_file=dot_data,
                filled=True, rounded=True,
                special_characters=True,feature_names = X.columns,class_names=['0','1'])
graph = pydotplus.graph_from_dot_data(dot_data.getvalue())
graph.write_png('WeatherDecisionTreeRemovePrecip.png')
Image(graph.create_png())
'''



