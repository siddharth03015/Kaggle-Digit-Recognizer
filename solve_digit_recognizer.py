import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import time

def main():
    print("Loading data...")
    # Read the data
    train_df = pd.read_csv("train.csv/train.csv")
    test_df = pd.read_csv("test.csv/test.csv")
    
    print(f"Training data shape: {train_df.shape}")
    print(f"Test data shape: {test_df.shape}")
    
    # Separate features and labels
    X = train_df.drop('label', axis=1).values
    y = train_df['label'].values
    X_test = test_df.values
    
    # Normalize features to [0, 1]
    X = X / 255.0
    X_test = X_test / 255.0
    
    # Split training data for validation
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.1, random_state=42)
    print(f"Train set: {X_train.shape}, Validation set: {X_val.shape}")
    
    # Train the model
    print("Training RandomForestClassifier...")
    start_time = time.time()
    
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    
    print(f"Training took {time.time() - start_time:.2f} seconds")
    
    # Evaluate on validation set
    print("Evaluating on validation set...")
    val_preds = model.predict(X_val)
    val_acc = accuracy_score(y_val, val_preds)
    print(f"Validation Accuracy: {val_acc:.4f}")
    
    # Make predictions on test set
    print("Making predictions on test set...")
    test_preds = model.predict(X_test)
    
    # Save predictions to submission format
    print("Saving predictions to submission.csv...")
    submission = pd.DataFrame({
        "ImageId": np.arange(1, len(test_preds) + 1),
        "Label": test_preds
    })
    submission.to_csv("submission.csv", index=False)
    print("Done! Predictions saved to submission.csv")

if __name__ == "__main__":
    main()
