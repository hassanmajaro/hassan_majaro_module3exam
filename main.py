from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import joblib
import uvicorn


app = FastAPI()

class define_features(BaseModel):
    fixed_acidity: float
    volatile_acidity: float
    citric_acid: float
    residual_sugar: float
    chlorides: float
    free_sulfur_dioxide: float
    total_sulfur_dioxide: float
    density: float
    pH: float
    sulphates: float
    alcohol: float

@app.get("/")
def Home():
    return {"White Wine Dataset"}

@app.post("/predict")
def predict_quality(payload: define_features):
    features = np.array([[payload.fixed_acidity, 
                          payload.volatile_acidity, 
                          payload.citric_acid,
                          payload.residual_sugar, 
                          payload.chlorides, 
                          payload.free_sulfur_dioxide,
                          payload.total_sulfur_dioxide, 
                          payload.density,
                          payload.pH,
                          payload.sulphates, payload.alcohol
                          ]])
    
    scaler = joblib.load("scaler.pkl")
    model = joblib.load("model.pkl")

    features = scaler.transform(features)
    prediction = model.predict(features)
    return str(prediction[0])

if __name__ == "__main__":
    host = "127.0.0.1"
    port = 8000
    uvicorn.run(app, host=host, port=port)
    
 






