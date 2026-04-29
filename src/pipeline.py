# src/pipeline.py

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
import numpy as np
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from models.unet_model import UNET


# -----------------------------
# CONFIGURATION
# -----------------------------

LEARNING_RATE = 1e-3
BATCH_SIZE = 2
NUM_EPOCHS = 40

IMAGE_HEIGHT = 256
IMAGE_WIDTH = 256

TRAIN_IMG_DIR = "../data/train/images/"
TRAIN_MASK_DIR = "../data/train/masks/"


# -----------------------------
# DATASET
# -----------------------------

class IndiaFloodDataset(Dataset):

    def __init__(self, image_dir, mask_dir):

        self.image_dir = image_dir
        self.mask_dir = mask_dir

        self.images = os.listdir(image_dir)

        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.Normalize([0.5,0.5,0.5],[0.5,0.5,0.5])
        ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):

        img_path = os.path.join(self.image_dir, self.images[index])

        mask_name = self.images[index].replace(".jpg", ".png")
        mask_path = os.path.join(self.mask_dir, mask_name)

        image = Image.open(img_path).convert("RGB")
        image = image.resize((IMAGE_WIDTH, IMAGE_HEIGHT))

        mask = Image.open(mask_path).convert("L")
        mask = mask.resize((IMAGE_WIDTH, IMAGE_HEIGHT))

        image = np.array(image)
        mask = np.array(mask)

        mask = (mask > 0).astype(np.float32)

        image = self.transform(image)

        mask = torch.tensor(mask).unsqueeze(0)

        return image, mask


# -----------------------------
# DICE LOSS
# -----------------------------

class DiceLoss(nn.Module):

    def __init__(self):
        super(DiceLoss, self).__init__()

    def forward(self, preds, targets):

        preds = torch.sigmoid(preds)

        smooth = 1e-5

        intersection = (preds * targets).sum()

        union = preds.sum() + targets.sum()

        dice = (2 * intersection + smooth) / (union + smooth)

        return 1 - dice


# -----------------------------
# TRAIN FUNCTION
# -----------------------------

def train_model():

    print("⏳ Loading Dataset...")

    images = os.listdir(TRAIN_IMG_DIR)

    if len(images) == 0:
        print("❌ No training images found.")
        return

    print(f"✅ Training on {len(images)} images.")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = UNET(in_channels=3, out_channels=1).to(device)

    bce_loss = nn.BCEWithLogitsLoss()
    dice_loss = DiceLoss()

    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    dataset = IndiaFloodDataset(TRAIN_IMG_DIR, TRAIN_MASK_DIR)

    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    model.train()

    for epoch in range(NUM_EPOCHS):

        loop = tqdm(loader)

        total_correct = 0
        total_pixels = 0

        for data, targets in loop:

            data = data.to(device)
            targets = targets.to(device)

            predictions = model(data)

            loss1 = bce_loss(predictions, targets)
            loss2 = dice_loss(predictions, targets)

            loss = loss1 + loss2

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            preds = torch.sigmoid(predictions) > 0.5

            total_correct += (preds == targets).sum().item()
            total_pixels += torch.numel(preds)

            loop.set_description(f"Epoch [{epoch+1}/{NUM_EPOCHS}]")
            loop.set_postfix(loss=loss.item())

        accuracy = (total_correct / total_pixels) * 100

        print(f"Accuracy: {accuracy:.2f}%\n")

    os.makedirs("../models", exist_ok=True)

    torch.save(model.state_dict(), "../models/trained_model.pth")

    print("🎉 Training complete. Model saved.")


# -----------------------------
# RUN
# -----------------------------

if __name__ == "__main__":
    train_model()