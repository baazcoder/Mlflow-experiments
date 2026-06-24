import mlflow
import mlflow.sklearn
from sklearn.datasets import load_wine
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
import matplotlib.pyplot as plt
import seaborn as sns

import dagshub
dagshub.init(repo_owner='baazcoder', repo_name='Mlflow-experiments', mlflow=True)
mlflow.set_tracking_uri('https://dagshub.com/baazcoder/Mlflow-experiments.mlflow')


# Load Wine dataset
wine = load_wine()
X = wine.data
y = wine.target

# Train test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.10, random_state=42)

# Define the params for RF model


# Mention your experiment below
mlflow.set_experiment('MLOPS_Exp2')

with mlflow.start_run():
    dt = DecisionTreeClassifier(random_state=42)
    dt.fit(X_train,y_train)
    y_pred = dt.predict(X_test)
    accuracy = accuracy_score(y_test,y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')

    mlflow.log_metric('accuracy ',accuracy)
    mlflow.log_metric('precision ',precision)
    mlflow.log_metric('recall ',recall)
    

    cm = confusion_matrix(y_test,y_pred)
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt = 'd', xticklabels=wine.target_names,
                yticklabels=wine.target_names)
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.title("Confusion Matrix")
    
    plt.savefig("Confusion_matrix.png")
    
    mlflow.log_artifact('Confusion_matrix.png')
    mlflow.log_artifact(__file__)

    #tags
    mlflow.set_tags({"Author": 'Shehbaz',
                     "Project": 'Wine classification'})
    
    # log the model
    mlflow.sklearn.log_model(dt, "DecisionTreeClassifier")

    print("accuracy: ",accuracy)
    print(precision)
    print(recall)