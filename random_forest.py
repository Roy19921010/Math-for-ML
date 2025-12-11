import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn import preprocessing
from sklearn.metrics import accuracy_score, confusion_matrix

# --- Load and preprocess data ---
AH_data = pd.read_csv("mushroom.csv")
data_clean = AH_data.dropna()
le = preprocessing.LabelEncoder()
data_clean = data_clean.apply(le.fit_transform)

# --- Select features and target ---
predictors = data_clean[['cap-shape','cap-surface','cap-color','bruises%3F','odor',
                         'gill-attachment','gill-spacing','gill-size','gill-color',
                         'stalk-shape','stalk-root','stalk-surface-above-ring',
                         'stalk-surface-below-ring','stalk-color-above-ring',
                         'stalk-color-below-ring','veil-type','veil-color','ring-number',
                         'ring-type','spore-print-color','population','habitat']]

targets = data_clean['class']

# --- Split train/test sets ---
pred_train, pred_test, tar_train, tar_test = train_test_split(predictors, targets, test_size=0.4, random_state=42)

# --- Random Forest ---
rf_classifier = RandomForestClassifier(n_estimators=50, random_state=42)
rf_classifier.fit(pred_train, tar_train)
predictions = rf_classifier.predict(pred_test)

# --- Metrics ---
print("Confusion Matrix:\n", confusion_matrix(tar_test, predictions))
print("Accuracy:", accuracy_score(tar_test, predictions))

# --- Extra Trees for Feature Importance ---
et_model = ExtraTreesClassifier(random_state=42)
et_model.fit(pred_train, tar_train)
print("Feature Importances (%):")
for feature, importance in zip(predictors.columns, et_model.feature_importances_*100):
    print(f"{feature}: {importance:.2f}")

# --- Accuracy vs Number of Trees ---
trees = range(1, 26)
accuracy = []

for n in trees:
    rf = RandomForestClassifier(n_estimators=n, random_state=42)
    rf.fit(pred_train, tar_train)
    pred = rf.predict(pred_test)
    accuracy.append(accuracy_score(tar_test, pred))

plt.figure(figsize=(8,6))
plt.plot(trees, accuracy, marker='o')
plt.xlabel('Number of Trees')
plt.ylabel('Accuracy')
plt.title('Random Forest Accuracy vs Number of Trees')
plt.grid(True)
plt.savefig("rf_accuracy_vs_trees.png", dpi=300, bbox_inches='tight')
plt.show()

# --- Plot a single Decision Tree from the Random Forest ---
# Choose the first tree in the forest
first_tree = rf_classifier.estimators_[0]

plt.figure(figsize=(20,12))
plot_tree(first_tree, feature_names=predictors.columns, class_names=['edible','poisonous'], filled=True, fontsize=8)
plt.title("Single Decision Tree from Random Forest")
plt.savefig("rf_single_tree.png", dpi=300, bbox_inches='tight')
plt.show()
