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

    "Kolkata": {
        "coords": [88.25, 22.50, 88.45, 22.70],
        "pre": ["2020-06-01", "2020-06-10"],
        "post": ["2020-08-01", "2020-08-10"]
    },

    "Hyderabad": {
        "coords": [78.30, 17.30, 78.60, 17.50],
        "pre": ["2020-09-01", "2020-09-10"],
        "post": ["2020-10-13", "2020-10-20"]
    },

    "Bangalore": {
        "coords": [77.45, 12.85, 77.75, 13.05],
        "pre": ["2022-07-01", "2022-07-10"],
        "post": ["2022-09-05", "2022-09-15"]
    },

    "Odisha": {
        "coords": [85.70, 20.10, 86.00, 20.40],
        "pre": ["2019-06-01", "2019-06-10"],
        "post": ["2019-08-20", "2019-08-30"]
    },

    "Uttarakhand": {
        "coords": [78.10, 30.00, 78.40, 30.30],
        "pre": ["2013-05-01", "2013-05-10"],
        "post": ["2013-06-20", "2013-06-30"]
    },

    "Punjab": {
        "coords": [75.20, 31.20, 75.50, 31.50],
        "pre": ["2019-07-01", "2019-07-10"],
        "post": ["2019-08-20", "2019-08-30"]
    },

    "Gujarat": {
        "coords": [72.50, 23.00, 72.90, 23.30],
        "pre": ["2020-07-01", "2020-07-10"],
        "post": ["2020-08-10", "2020-08-20"]
    },

    "Andhra_Pradesh": {
        "coords": [80.50, 16.40, 80.80, 16.70],
        "pre": ["2020-09-01", "2020-09-10"],
        "post": ["2020-10-20", "2020-10-30"]
    },

    "West_Bengal": {
        "coords": [87.80, 23.10, 88.10, 23.40],
        "pre": ["2021-06-01", "2021-06-10"],
        "post": ["2021-07-20", "2021-07-30"]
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