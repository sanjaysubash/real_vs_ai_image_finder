"""Copilot Header: FastAPI application for real-vs-ai project.
Exposes /verify POST endpoint to classify an uploaded image file.
"""
from __future__ import annotations
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware

from inference import predict_image_bytes, load_model

app = FastAPI(title="Real vs AI Image Verification")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model once at startup
load_model()

@app.get("/", response_class=HTMLResponse)
async def root():
    return "<h3>Real vs AI Image Verification API</h3><p>POST /verify with form-data file=@image.jpg</p>"

@app.post("/verify")
async def verify(file: UploadFile = File(...)):
    content = await file.read()
    result = predict_image_bytes(content)
    return result
