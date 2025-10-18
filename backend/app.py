from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import os
import sys

# Ensure this file can be executed directly (python backend/app.py)
# by adding the backend directory to sys.path so we can import face_service.
sys.path.insert(0, os.path.dirname(__file__))
import face_service

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/analyze")
async def analyze(image: UploadFile = File(...)):
    content = await image.read()
    try:
        result = face_service.process_image_bytes(content)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return result


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
