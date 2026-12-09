import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pickle

# Load dataset with semicolon separator
df = pd.read_csv("winequality-red.csv", sep=";")

print("Columns:", df.columns)  # just to check
print(df.head())

# Features and target
X = df.drop("quality", axis=1)
y = df["quality"]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train a model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Save trained model
with open("wine_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ Model trained and saved as wine_model.pkl")
