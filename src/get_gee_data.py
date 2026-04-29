# src/get_gee_data.py

import ee
import geemap
import os

# --------------------------------
# GOOGLE EARTH ENGINE PROJECT ID
# --------------------------------
PROJECT_ID = "flood-detection-project-488612"

# --------------------------------
# OUTPUT FOLDERS
# --------------------------------
pre_dir = "data/raw/pre_flood"
post_dir = "data/raw/post_flood"

os.makedirs(pre_dir, exist_ok=True)
os.makedirs(post_dir, exist_ok=True)

# --------------------------------
# AUTHENTICATION
# --------------------------------
try:
    ee.Initialize(project=PROJECT_ID)
    print("✅ Connected to Google Earth Engine")
except Exception:
    print("⚠️ Authentication required...")
    ee.Authenticate()
    ee.Initialize(project=PROJECT_ID)
    print("✅ Authentication successful")

# --------------------------------
# REGION DATA WITH FLOOD EVENTS
# --------------------------------
regions = {
    "Odisha": {
        "coords": [85.70, 20.10, 86.10, 20.50],
        "pre": ["2019-05-01", "2019-05-10"],
        "post": ["2019-06-20", "2019-06-30"]
    }
}

# --------------------------------
# SENTINEL-1 IMAGE FUNCTION
# --------------------------------
def get_s1_image(roi, start, end):

    collection = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(roi)
        .filterDate(start, end)
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .select(["VV"])
    )

    return collection.mosaic().clip(roi)

# --------------------------------
# DOWNLOAD LOOP
# --------------------------------
for region_name, info in regions.items():

    print(f"\n📍 Processing {region_name}")

    roi = ee.Geometry.Rectangle(info["coords"])

    pre_start, pre_end = info["pre"]
    post_start, post_end = info["post"]

    pre_img = get_s1_image(roi, pre_start, pre_end)
    post_img = get_s1_image(roi, post_start, post_end)

    pre_path = os.path.join(pre_dir, f"{region_name}_Pre.tif")
    post_path = os.path.join(post_dir, f"{region_name}_Post.tif")

    print("⬇️ Downloading Pre-Flood Image...")
    geemap.ee_export_image(
        pre_img,
        filename=pre_path,
        scale=20,
        region=roi,
        file_per_band=False
    )

    print("⬇️ Downloading Post-Flood Image...")
    geemap.ee_export_image(
        post_img,
        filename=post_path,
        scale=20,
        region=roi,
        file_per_band=False
    )

print("\n🎉 All flood images downloaded successfully!")