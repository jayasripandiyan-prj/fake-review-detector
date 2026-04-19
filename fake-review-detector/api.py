from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
import torch
import shap
import pickle
import numpy as np
import uvicorn

app = FastAPI(title="Fake Review Detector API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model and tokenizer
print("Loading model...")
model = DistilBertForSequenceClassification.from_pretrained('./saved_model')
tokenizer = DistilBertTokenizer.from_pretrained('./saved_model')
model.eval()

# Load SHAP explainer
print("Loading SHAP explainer...")
with open('./saved_model/shap_explainer.pkl', 'rb') as f:
    shap_explainer = pickle.load(f)

class ReviewRequest(BaseModel):
    review_text: str

class ReviewResponse(BaseModel):
    prediction: str
    confidence: float
    fake_probability: float
    real_probability: float
    explanation: dict

def predict_proba(text):
    inputs = tokenizer(text, return_tensors='pt', truncation=True, max_length=128, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
    return probs.numpy()[0]

def get_shap_explanation(text):
    try:
        shap_values = shap_explainer([text])
        # Get word importance
        if len(shap_values.values) > 0:
            words = text.split()
            values = shap_values.values[0].mean(axis=1) if len(shap_values.values[0].shape) > 1 else shap_values.values[0]
            # Get top 5 influential words
            word_importance = sorted(zip(words, values[:len(words)]), key=lambda x: abs(x[1]), reverse=True)[:5]
            return {word: float(imp) for word, imp in word_importance}
    except:
        pass
    return {}

@app.post("/predict", response_model=ReviewResponse)
async def predict(review: ReviewRequest):
    try:
        probs = predict_proba(review.review_text)
        fake_prob = float(probs[1])
        real_prob = float(probs[0])
        
        prediction = "fake" if fake_prob > 0.5 else "real"
        confidence = max(fake_prob, real_prob)
        
        explanation = get_shap_explanation(review.review_text)
        
        return ReviewResponse(
            prediction=prediction,
            confidence=round(confidence, 4),
            fake_probability=round(fake_prob, 4),
            real_probability=round(real_prob, 4),
            explanation=explanation
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health():
    return {"status": "healthy", "model_loaded": True}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)