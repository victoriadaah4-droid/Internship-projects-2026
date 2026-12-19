import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report,confusion_matrix, ConfusionMatrixDisplay

#Load data
iris=load_iris()
x,y= iris.data, iris.target

x_train, x_test, y_train, y_test= train_test_split(
    x,y, test_size=0.2, random_state=42, stratify=y
)

scaler=StandardScaler()
x_train= scaler.fit_transform(x_train)
x_test= scaler.transform(x_test)

models={
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
}

for name, model in models.items():
    model.fit(x_train, y_train)
    pred= model.predict(x_test)
    print(f"\n==={name}===")
    print("Accuracy:", accuracy_score(y_test, pred))
    print(confusion_matrix(y_test, pred))
    print(classification_report(y_test, pred, target_names=iris.target_names))

    disp= ConfusionMatrixDisplay.from_predictions(
        y_test, pred, display_labels=iris.target_names
    )
    disp.ax_.set_title(f"{name} Confusion Matrix")
    plt.tight_layout()
    plt.show()