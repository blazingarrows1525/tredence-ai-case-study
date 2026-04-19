import torch
import sys
import os
from fastapi import FastAPI, UploadFile, File
from PIL import Image
import io
import torchvision.transforms as transforms

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))
from pruning_engine import PrunableCIFAR10MLP

app = FastAPI(title="Self-Pruning Neural Network Inference API")
model = PrunableCIFAR10MLP(hidden_dim=1024, num_classes=10)
model.eval()

transform = transforms.Compose()

@app.post("/predict")
async def predict_image(file: UploadFile = File(...)):
    image_data = await file.read()
    image = Image.open(io.BytesIO(image_data)).convert('RGB')
    input_tensor = transform(image).unsqueeze(0)
    
    with torch.no_grad():
        logits = model(input_tensor)
        confidence, predicted_idx = torch.max(torch.nn.functional.softmax(logits, dim=1), 1)
        
    return {"filename": file.filename, "class_id": predicted_idx.item(), "confidence": f"{confidence.item() * 100:.2f}%"}