# # scripts/fetch_sentinel_fixed.py
# """
# FIXED: Download all required bands for proper NDVI/NDBI calculation
# """

# import os
# from pathlib import Path
# from datetime import datetime, timedelta
# import numpy as np
# from sentinelhub import (
#     SHConfig, BBox, CRS, DataCollection,
#     SentinelHubRequest, MimeType, bbox_to_dimensions
# )


# from dotenv import load_dotenv

# def fetch_sentinel_multispectral(aoi, date, output_path=None):
#     """
#     ✅ FIXED: Download RGB + NIR + SWIR bands
#     Returns 6-channel image: [R, G, B, NIR, SWIR1, SWIR2]
#     """
    
#     config = SHConfig()
#     load_dotenv()
#     config.sh_client_id = os.getenv('SH_CLIENT_ID')
#     config.sh_client_secret = os.getenv('SH_CLIENT_SECRET')
    
#     bbox = BBox(bbox=aoi, crs=CRS.WGS84)
#     size = bbox_to_dimensions(bbox, resolution=10)
    
#     target_date = datetime.strptime(date, "%Y-%m-%d")
#     time_interval = (
#         (target_date - timedelta(days=30)).strftime("%Y-%m-%d"),
#         (target_date + timedelta(days=30)).strftime("%Y-%m-%d")
#     )
    
#     # ✅ FIXED EVALSCRIPT - Get all bands needed
#     evalscript = """
#     //VERSION=3
#     function setup() {
#         return {
#             input: ["B04", "B03", "B02", "B08", "B11", "B12", "SCL", "dataMask"],
#             output: { 
#                 bands: 7,  // R, G, B, NIR, SWIR1, SWIR2, mask
#                 sampleType: "FLOAT32"
#             }
#         };
#     }
    
#     function evaluatePixel(sample) {
#         // Cloud filtering
#         if (sample.SCL == 3 || sample.SCL == 8 || sample.SCL == 9 || sample.SCL == 10) {
#             return [0, 0, 0, 0, 0, 0, 0];
#         }
        
#         // Return all bands (normalized to 0-1)
#         return [
#             sample.B04,  // Red
#             sample.B03,  // Green
#             sample.B02,  // Blue
#             sample.B08,  // NIR (CRITICAL for NDVI)
#             sample.B11,  // SWIR1 (CRITICAL for NDBI)
#             sample.B12,  // SWIR2
#             sample.dataMask
#         ];
#     }
#     """
    
#     request = SentinelHubRequest(
#         evalscript=evalscript,
#         input_data=[
#             SentinelHubRequest.input_data(
#                 data_collection=DataCollection.SENTINEL2_L2A,
#                 time_interval=time_interval,
#                 maxcc=0.3,
#                 other_args={"dataFilter": {"mosaickingOrder": "leastCC"}}
#             )
#         ],
#         responses=[
#             SentinelHubRequest.output_response('default', MimeType.TIFF)
#         ],
#         bbox=bbox,
#         size=size,
#         config=config
#     )
    
#     print("📡 Downloading multispectral data...")
#     data = request.get_data()
    
#     if not data or len(data) == 0:
#         print("❌ No data available")
#         return None, None
    
#     img = data[0]  # Shape: (H, W, 7)
    
#     # Separate bands and mask
#     rgb_nir_swir = img[:, :, :6]  # First 6 channels
#     mask = img[:, :, 6]  # Last channel is mask
    
#     # Validate data quality
#     valid_pixels_pct = (mask > 0).sum() / mask.size * 100
#     print(f"📊 Valid pixels: {valid_pixels_pct:.1f}%")
    
#     if valid_pixels_pct < 50:
#         print("❌ Too much cloud/missing data")
#         return None, None
    
#     # Get actual acquisition date
#     actual_date = date
#     try:
#         timestamps = request.get_timestamps()
#         if timestamps:
#             actual_date = timestamps[0].strftime("%Y-%m-%d")
#             print(f"📅 Actual date: {actual_date}")
#     except:
#         pass
    
#     # Save as numpy array (preserve all bands)
#     if output_path:
#         os.makedirs(os.path.dirname(output_path), exist_ok=True)
#         np.save(output_path.replace('.png', '.npy'), rgb_nir_swir)
        
#         # Also save RGB preview
#         from PIL import Image
#         rgb = rgb_nir_swir[:, :, :3]
#         rgb_uint8 = np.clip(rgb * 255 * 2.5, 0, 255).astype(np.uint8)
#         Image.fromarray(rgb_uint8).save(output_path)
        
#         print(f"💾 Saved multispectral: {output_path.replace('.png', '.npy')}")
#         print(f"💾 Saved RGB preview: {output_path}")
    
#     return rgb_nir_swir, actual_date



# if __name__ == "__main__":
#     # Test download
#     test_aoi = [72.8376, 19.0076, 72.8576, 19.0276]  # Mahim Creek
    
#     print("="*70)
#     print("DOWNLOADING BEFORE IMAGE (T0)")
#     print("="*70)
    
#     img_before, date_before = fetch_sentinel_multispectral(
#         aoi=test_aoi,
#         date="2023-09-01",
#         output_path="data/raw/t0_multispectral.png"
#     )
    
#     if img_before is not None:
#         print(f"✅ Before image shape: {img_before.shape}")
#         print(f"   Bands: [R, G, B, NIR, SWIR1, SWIR2]")
    
#     # ✅ ADD THIS - Download AFTER image
#     print("\n" + "="*70)
#     print("DOWNLOADING AFTER IMAGE (T1)")
#     print("="*70)
    
#     img_after, date_after = fetch_sentinel_multispectral(
#         aoi=test_aoi,
#         date="2024-03-01",
#         output_path="data/raw/t1_multispectral.png"
#     )
    
#     if img_after is not None:
#         print(f"✅ After image shape: {img_after.shape}")
#         print(f"   Bands: [R, G, B, NIR, SWIR1, SWIR2]")
        
#         # Check if both downloaded
#         if img_before is not None:
#             print("\n" + "="*70)
#             print("✅ BOTH IMAGES DOWNLOADED SUCCESSFULLY!")
#             print("="*70)
#             print(f"Before date: {date_before}")
#             print(f"After date: {date_after}")
#             print(f"\nFiles created:")
#             print(f"  - data/raw/t0_multispectral.npy ({img_before.shape})")
#             print(f"  - data/raw/t1_multispectral.npy ({img_after.shape})")
#             print(f"  - data/raw/t0_multispectral.png (RGB preview)")
#             print(f"  - data/raw/t1_multispectral.png (RGB preview)")
#     else:
#         print("❌ Failed to download after image")

"""
FIXED & STABLE:
Download Sentinel-2 multispectral data (RGB + NIR + SWIR)
for NDVI / NDBI based change detection
"""

import os
from pathlib import Path
from datetime import datetime, timedelta

import numpy as np
from dotenv import load_dotenv
from PIL import Image

from sentinelhub import (
    SHConfig,
    BBox,
    CRS,
    DataCollection,
    SentinelHubRequest,
    MimeType,
    bbox_to_dimensions,
)

# --------------------------------------------------
# LOAD ENV FIRST (CRITICAL FOR OAUTH)
# --------------------------------------------------
load_dotenv()

# --------------------------------------------------
# SENTINEL HUB CONFIG
# --------------------------------------------------
def get_sh_config():
    config = SHConfig()

    config.sh_client_id = os.getenv("SH_CLIENT_ID")
    config.sh_client_secret = os.getenv("SH_CLIENT_SECRET")

    if not config.sh_client_id or not config.sh_client_secret:
        raise RuntimeError(
            "❌ Sentinel Hub credentials not found.\n"
            "Make sure SH_CLIENT_ID and SH_CLIENT_SECRET are set in .env"
        )

    return config


# --------------------------------------------------
# MAIN DOWNLOAD FUNCTION
# --------------------------------------------------
def fetch_sentinel_multispectral(aoi, date, output_path=None):
    """
    Download Sentinel-2 L2A multispectral image

    Returns:
        img: numpy array (H, W, 6) -> [R, G, B, NIR, SWIR1, SWIR2]
        actual_date: acquisition date
    """

    config = get_sh_config()

    bbox = BBox(bbox=aoi, crs=CRS.WGS84)
    size = bbox_to_dimensions(bbox, resolution=10)

    target_date = datetime.strptime(date, "%Y-%m-%d")
    time_interval = (
        (target_date - timedelta(days=30)).strftime("%Y-%m-%d"),
        (target_date + timedelta(days=30)).strftime("%Y-%m-%d"),
    )

    # --------------------------------------------------
    # EVALSCRIPT
    # --------------------------------------------------
    evalscript = """
    //VERSION=3
    function setup() {
        return {
            input: ["B04", "B03", "B02", "B08", "B11", "B12", "SCL", "dataMask"],
            output: {
                bands: 7,
                sampleType: "FLOAT32"
            }
        };
    }

    function evaluatePixel(sample) {
        // Cloud & shadow masking
        if (sample.SCL == 3 || sample.SCL == 8 || sample.SCL == 9 || sample.SCL == 10) {
            return [0, 0, 0, 0, 0, 0, 0];
        }

        return [
            sample.B04,  // Red
            sample.B03,  // Green
            sample.B02,  // Blue
            sample.B08,  // NIR
            sample.B11,  // SWIR1
            sample.B12,  // SWIR2
            sample.dataMask
        ];
    }
    """

    request = SentinelHubRequest(
        evalscript=evalscript,
        input_data=[
            SentinelHubRequest.input_data(
                data_collection=DataCollection.SENTINEL2_L2A,
                time_interval=time_interval,
                maxcc=0.3,
                other_args={
                    "dataFilter": {"mosaickingOrder": "leastCC"}
                },
            )
        ],
        responses=[
            SentinelHubRequest.output_response("default", MimeType.TIFF)
        ],
        bbox=bbox,
        size=size,
        config=config,
    )

    print("📡 Downloading multispectral data...")
    data = request.get_data()

    if not data:
        print("❌ No data returned")
        return None, None

    img = data[0]  # (H, W, 7)

    bands = img[:, :, :6]
    mask = img[:, :, 6]

    valid_pct = (mask > 0).sum() / mask.size * 100
    print(f"📊 Valid pixels: {valid_pct:.1f}%")

    if valid_pct < 50:
        print("❌ Too many clouds / invalid pixels")
        return None, None

    # --------------------------------------------------
    # GET ACTUAL ACQUISITION DATE
    # --------------------------------------------------
    actual_date = date
    try:
        timestamps = request.get_timestamps()
        if timestamps:
            actual_date = timestamps[0].strftime("%Y-%m-%d")
            print(f"📅 Actual acquisition date: {actual_date}")
    except Exception:
        pass

    # --------------------------------------------------
    # SAVE OUTPUTS
    # --------------------------------------------------
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        npy_path = output_path.replace(".png", ".npy")
        np.save(npy_path, bands)

        rgb = bands[:, :, :3]
        rgb_uint8 = np.clip(rgb * 255 * 2.5, 0, 255).astype(np.uint8)
        Image.fromarray(rgb_uint8).save(output_path)

        print(f"💾 Saved multispectral array: {npy_path}")
        print(f"💾 Saved RGB preview: {output_path}")

    return bands, actual_date


# --------------------------------------------------
# TEST RUN
# --------------------------------------------------
if __name__ == "__main__":

    test_aoi = [72.8376, 19.0076, 72.8576, 19.0276]  # Mahim Creek

    print("=" * 70)
    print("DOWNLOADING BEFORE IMAGE (T0)")
    print("=" * 70)

    img_before, date_before = fetch_sentinel_multispectral(
        aoi=test_aoi,
        date="2023-09-01",
        output_path="data/raw/t0_multispectral.png",
    )

    if img_before is not None:
        print(f"✅ Before image shape: {img_before.shape}")
        print("   Bands: [R, G, B, NIR, SWIR1, SWIR2]")

    print("\n" + "=" * 70)
    print("DOWNLOADING AFTER IMAGE (T1)")
    print("=" * 70)

    img_after, date_after = fetch_sentinel_multispectral(
        aoi=test_aoi,
        date="2024-03-01",
        output_path="data/raw/t1_multispectral.png",
    )

    if img_after is not None:
        print(f"✅ After image shape: {img_after.shape}")
        print("   Bands: [R, G, B, NIR, SWIR1, SWIR2]")

        if img_before is not None:
            print("\n" + "=" * 70)
            print("✅ BOTH IMAGES DOWNLOADED SUCCESSFULLY!")
            print("=" * 70)
            print(f"Before date: {date_before}")
            print(f"After date: {date_after}")
