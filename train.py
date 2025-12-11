import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from tqdm import tqdm
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from model_loader import RedNet  # Only imports the model class

# ==========================
# Configuration
# ==========================
DATA_DIR = "dataset"
BATCH_SIZE = 32
NUM_EPOCHS = 30
PATIENCE = 12
WEIGHTS_PATH = "red_classifier.pth"
IMAGE_SIZE = 128

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Training on: {device}")

# ==========================
# Strong Augmentations
# ==========================
train_transform = transforms.Compose([
    transforms.Resize((140, 140)),
    transforms.RandomCrop(128),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.4, contrast=0.5, saturation=0.6, hue=0.2),
    transforms.RandomGrayscale(p=0.2),
    transforms.RandomAffine(degrees=15, translate=(0.15, 0.15), scale=(0.85, 1.15)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3),
    transforms.RandomErasing(p=0.7, scale=(0.02, 0.25), value='random'),
])

val_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3),
])

# ==========================
# Datasets & Loaders
# ==========================
train_dataset = datasets.ImageFolder(os.path.join(DATA_DIR, "train"), transform=train_transform)
val_dataset   = datasets.ImageFolder(os.path.join(DATA_DIR, "val"),   transform=val_transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0, pin_memory=True)
val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

# Class weights
labels = [label for _, label in train_dataset]
num_neg = labels.count(0)
num_pos = labels.count(1)
total = len(labels)
weight_neg = total / (2.0 * num_neg) if num_neg > 0 else 1.0
weight_pos = total / (2.0 * num_pos) if num_pos > 0 else 1.0
class_weights = torch.tensor([weight_neg, weight_pos], dtype=torch.float).to(device)

print(f"Classes → Negative: {num_neg}, Positive: {num_pos} | Weights: [{weight_neg:.2f}, {weight_pos:.2f}]")

# ==========================
# Model, Loss, Optimizer
# ==========================
model = RedNet(dropout=0.6).to(device)
criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
optimizer = optim.AdamW(model.parameters(), lr=0.0008, weight_decay=1e-3)

# ←←← FIXED LINE: removed 'verbose' argument → works on all PyTorch versions
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='max', factor=0.5, patience=6, threshold=0.0001
)

# ==========================
# Training Loop
# ==========================
best_acc = 0.0
patience_counter = 0
history = {"epoch": [], "train_loss": [], "train_acc": [], "val_acc": [], "precision": [], "recall": []}

print("\n" + "="*70)
print("            STARTING TRAINING (No more fake 100%!)")
print("="*70 + "\n")

for epoch in range(1, NUM_EPOCHS + 1):
    # --- Train ---
    model.train()
    train_loss = 0.0
    correct = total = 0

    for inputs, labels in tqdm(train_loader, desc=f"Epoch {epoch} [Train]", leave=False):
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    train_acc = 100.0 * correct / total
    avg_loss = train_loss / len(train_loader)

    # --- Validate ---
    model.eval()
    val_correct = val_total = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in tqdm(val_loader, desc=f"Epoch {epoch} [Val]", leave=False):
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            val_correct += (preds == labels).sum().item()
            val_total += labels.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    val_acc = 100.0 * val_correct / val_total if val_total > 0 else 0.0
    precision, recall, _, _ = precision_recall_fscore_support(all_labels, all_preds, average='weighted', zero_division=0)

    # Update LR scheduler
    scheduler.step(val_acc)

    # Logging
    history["epoch"].append(epoch)
    history["train_loss"].append(avg_loss)
    history["train_acc"].append(train_acc)
    history["val_acc"].append(val_acc)
    history["precision"].append(precision * 100)
    history["recall"].append(recall * 100)

    print(f"Epoch {epoch:2d} | Loss: {avg_loss:.4f} | Train: {train_acc:.2f}% → Val: {val_acc:.2f}% | P: {precision*100:.1f}% R: {recall*100:.1f}%")

    # Save best model
    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(model.state_dict(), WEIGHTS_PATH)
        print(f"   → New best model saved! ({best_acc:.2f}%)")
        patience_counter = 0
    else:
        patience_counter += 1
        if patience_counter >= PATIENCE:
            print(f"\nEarly stopping at epoch {epoch}")
            break

print(f"\nTraining finished! Best Validation Accuracy: {best_acc:.2f}%\n")

# ==========================
# Save plots & final confusion matrix
# ==========================
df = pd.DataFrame(history)
df.to_csv("training_history.csv", index=False)

# Accuracy curve
plt.figure(figsize=(10,6))
plt.plot(df["epoch"], df["train_acc"], label="Train Acc", marker='o')
plt.plot(df["epoch"], df["val_acc"], label="Val Acc", marker='s')
plt.title("Training vs Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("accuracy_curve.png", dpi=200, bbox_inches='tight')
plt.close()

# Final confusion matrix
model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device))
model.eval()
all_preds, all_labels = [], []
with torch.no_grad():
    for x, y in val_loader:
        x = x.to(device)
        out = model(x)
        all_preds.extend(out.argmax(1).cpu().numpy())
        all_labels.extend(y.numpy())

cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(7,6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Not Red', 'Red'], yticklabels=['Not Red', 'Red'])
plt.title("Final Confusion Matrix")
plt.ylabel("True")
plt.xlabel("Predicted")
plt.savefig("confusion_matrix.png", dpi=200, bbox_inches='tight')
plt.close()

print("All done! Model → red_classifier.pth")
print("Plots  → accuracy_curve.png, confusion_matrix.png, training_history.csv")