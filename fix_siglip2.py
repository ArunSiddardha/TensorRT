import torch
import torch.nn as nn
from transformers import AutoModel, AutoProcessor
import subprocess
from urllib.request import urlopen
from PIL import Image
import numpy as np

model_path = "model"

# load model
device = "cuda" if torch.cuda.is_available() else "cpu"
model = AutoModel.from_pretrained('google/siglip2-base-patch16-256').to(device)
processor = AutoProcessor.from_pretrained('google/siglip2-base-patch16-256')
model.eval()
model = model.half()  # Set to FP16 for export

# export image encoder
class ImageEncoder(nn.Module):
    def __init__(self, model, processor):
        super().__init__()
        self.model = model
        self.processor = processor

    def forward(self, image):
        # image is PIL Image
        inputs = self.processor(images=image, return_tensors="pt")
        pixel_values = inputs['pixel_values'].to(device).half()  # Ensure FP16
        image_features = self.model.get_image_features(pixel_values)
        return image_features

image_encoder = ImageEncoder(model, processor)

dummy_img = Image.open(urlopen(
    'https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/beignets-task-guide.png'
)).convert('RGB')

torch.onnx.export(image_encoder,
                  (dummy_img),
                  f"{model_path}/img_en_ori.onnx",
                  export_params=True,
                  opset_version=16,
                  do_constant_folding=True,
                  input_names=['img'],
                  output_names=['image_feature'])

subprocess.run(["onnxsim", f"{model_path}/img_en_ori.onnx", f"{model_path}/img_en_ori.onnx"], check=True)