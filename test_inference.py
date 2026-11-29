import torch
import psutil
from src.model import load_model

torch.set_num_threads(4)

model, loaded = load_model(
    checkpoint_path="checkpoints/best_model.pth",
    device="cpu"
)

print("Weights loaded:", loaded)
print("RAM before inference (GB):",
      round(psutil.virtual_memory().available / 1024**3, 2))

x = torch.randn(1, 4, 64, 64, 64)

with torch.no_grad():
    output = model(x)

print("Output shape:", output.shape)
print("RAM after inference (GB):",
      round(psutil.virtual_memory().available / 1024**3, 2))