# file: export_onnx.py
import torch
from model_loader import RedNet, load_model

# 1. Load the trained model
model, device, _ = load_model("red_classifier.pth")
model.eval()  # ensure evaluation mode

# 2. Dummy input matching training size: (batch, channels, height, width)
dummy_input = torch.randn(1, 3, 128, 128, device=device)

# 3. Export to ONNX
torch.onnx.export(
    model,                     # model to export
    dummy_input,               # example input
    "red_classifier.onnx",     # output file
    input_names=["input"],     # optional
    output_names=["output"],   # optional
    opset_version=11,          # ONNX opset version
    dynamic_axes={
        "input": {0: "batch_size"},   # allow variable batch size
        "output": {0: "batch_size"}
    }
)

print("✅ ONNX model exported as red_classifier.onnx")
