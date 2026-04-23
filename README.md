# Deep Learning Image Classification

End-to-end image classification project: dataset sourcing, preprocessing, two models (CNN + Transfer Learning), evaluation, and a web app.

## Checklist
- [x] Dataset: Intel Image Classification (Kaggle) -- 6 classes
- [x] Preprocessing: resize, normalize
- [x] Augmentation: flip, rotation, crop, color jitter
- [x] Model A: CNN from scratch (4 conv blocks)
- [x] Model B: Transfer Learning (MobileNetV2, 2-phase)
- [x] Evaluation: accuracy/loss curves, confusion matrix
- [x] Web App: FastAPI backend + React frontend
- [x] Deployment: Dockerfile ready

## Quick Start
```bash
# Backend
pip install -r requirements.txt
python train.py           # Train both models
py -m uvicorn main:app --reload  # Start API

# Frontend
cd client
npm install
npm run dev               # http://localhost:5173
```

## Tech Stack
PyTorch, FastAPI, React, Tailwind CSS, Recharts, GSAP
