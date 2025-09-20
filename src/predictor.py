import numpy as np

def predict_crop(model, scaler, features):
    """Predict crop based on input features."""
    features = np.array([features])
    features = scaler.transform(features)
    return model.predict(features)[0]
