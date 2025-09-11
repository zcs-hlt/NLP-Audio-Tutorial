# Machine Learning Basic Workflow
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from tqdm import tqdm

# Data preparation
X = np.random.randn(1000, 20)
y = np.random.randint(0, 2, 1000)

# Data split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Model training
print("Training Logistic Regression...")
model = LogisticRegression()
model.fit(X_train, y_train)

# Model evaluation
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Logistic Regression Accuracy: {accuracy:.4f}")
