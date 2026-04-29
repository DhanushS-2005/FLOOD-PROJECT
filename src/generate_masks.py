# src/generate_masks.py

import os
import cv2
import numpy as np
import rasterio

PRE_DIR = "../data/raw/pre_flood"
POST_DIR = "../data/raw/post_flood"

MASK_DIR = "../data/train/masks"
IMAGE_DIR = "../data/train/images"

os.makedirs(MASK_DIR, exist_ok=True)
os.makedirs(IMAGE_DIR, exist_ok=True)

pre_files = sorted(os.listdir(PRE_DIR))
post_files = sorted(os.listdir(POST_DIR))

print("Generating flood masks...")

def read_tif(path):

    with rasterio.open(path) as src:
        img = src.read(1)   # first band

    img = np.nan_to_num(img)

    # normalize
    img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)

    return img.astype(np.uint8)


for pre_file, post_file in zip(pre_files, post_files):

    pre_path = os.path.join(PRE_DIR, pre_file)
    post_path = os.path.join(POST_DIR, post_file)

    pre_img = read_tif(pre_path)
    post_img = read_tif(post_path)

    pre_img = cv2.resize(pre_img, (256,256))
    post_img = cv2.resize(post_img, (256,256))

    # flood detection
    diff = cv2.absdiff(pre_img, post_img)

    _, mask = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)

    kernel = np.ones((3,3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    name = post_file.split(".")[0]

    mask_path = os.path.join(MASK_DIR, name + ".png")
    image_path = os.path.join(IMAGE_DIR, name + ".jpg")

    cv2.imwrite(mask_path, mask)
    cv2.imwrite(image_path, post_img)

    print(f"Created mask for {name}")

print("All flood masks generated successfully!")