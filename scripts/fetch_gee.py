"""
Fetch Sentinel-2 images using Google Earth Engine - CLOUD-FREE VERSION
Replaces Sentinel Hub with free GEE access
"""

import os
import ee
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from PIL import Image
from dotenv import load_dotenv
import sys

sys.path.append(str(Path(__file__).parent.parent))
from src.preprocess.enhance_satellite import enhance_for_change_detection


class GEEImageFetcher:
    """Google Earth Engine image fetcher with cloud masking"""
    
    def __init__(self, project_id: str = None):
        """
        Initialize GEE with authentication
        
        Args:
            project_id: GEE project ID (e.g., 'urbaneye-476904')
        """
        self.project_id = project_id or os.getenv("GEE_PROJECT_ID")
        
        if not self.project_id:
            raise ValueError("❌ GEE_PROJECT_ID not set in environment or constructor")
        
        try:
            # Try to initialize with existing credentials
            ee.Initialize(project=self.project_id)
            print(f"✅ GEE initialized with project: {self.project_id}")
        except Exception as e:
            print(f"⚠️  Attempting authentication...")
            try:
                ee.Authenticate()
                ee.Initialize(project=self.project_id)
                print(f"✅ GEE authenticated and initialized")
            except Exception as auth_error:
                raise ValueError(f"❌ Failed to authenticate with GEE: {auth_error}")
    
    @staticmethod
    def mask_s2_clouds(image):
        """
        Advanced cloud masking for Sentinel-2 using QA60 and SCL bands
        """
        # QA60 band for cloud detection
        qa = image.select('QA60')
        
        # Bits 10 and 11 are clouds and cirrus
        cloud_bit_mask = 1 << 10
        cirrus_bit_mask = 1 << 11
        
        # Both flags should be set to zero, indicating clear conditions
        mask = qa.bitwiseAnd(cloud_bit_mask).eq(0).And(
               qa.bitwiseAnd(cirrus_bit_mask).eq(0))
        
        # Use SCL (Scene Classification) for additional masking
        scl = image.select('SCL')
        
        # Mask out clouds (3), cloud shadows (8), cirrus (9), and snow (11)
        scl_mask = scl.neq(3).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(11))
        
        # Combine masks
        final_mask = mask.And(scl_mask)
        
        return image.updateMask(final_mask)
    
    def get_cloud_free_composite(
        self,
        aoi_bounds: list,
        start_date: str,
        end_date: str,
        cloud_percentage: int = 20
    ):
        """
        Get cloud-free composite image from Sentinel-2
        
        Args:
            aoi_bounds: [lon_min, lat_min, lon_max, lat_max]
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            cloud_percentage: Maximum cloud cover percentage (default: 20)
        
        Returns:
            ee.Image: Cloud-free composite
        """
        # Define AOI
        aoi = ee.Geometry.Rectangle(aoi_bounds)
        
        # Load Sentinel-2 Surface Reflectance collection
        collection = (
            ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
            .filterBounds(aoi)
            .filterDate(start_date, end_date)
            .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', cloud_percentage))
            .map(self.mask_s2_clouds)
            .select(['B4', 'B3', 'B2', 'SCL'])  # RGB + Scene Classification
        )
        
        # Check if we have images
        count = collection.size().getInfo()
        print(f"📊 Found {count} cloud-free images in date range")
        
        if count == 0:
            print(f"⚠️  No images found. Expanding search...")
            # Expand date range
            start_dt = datetime.strptime(start_date, "%Y-%m-%d")
            end_dt = datetime.strptime(end_date, "%Y-%m-%d")
            
            new_start = (start_dt - timedelta(days=30)).strftime("%Y-%m-%d")
            new_end = (end_dt + timedelta(days=30)).strftime("%Y-%m-%d")
            
            collection = (
                ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
                .filterBounds(aoi)
                .filterDate(new_start, new_end)
                .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', cloud_percentage))
                .map(self.mask_s2_clouds)
                .select(['B4', 'B3', 'B2', 'SCL'])
            )
            
            count = collection.size().getInfo()
            print(f"📊 Expanded search found {count} images")
        
        # Create median composite (more robust than mean)
        composite = collection.median().select(['B4', 'B3', 'B2'])
        
        return composite, aoi
    
    def download_image(
        self,
        aoi_bounds: list,
        date: str,
        output_path: str,
        enhance: bool = True,
        resolution: int = 10,
        date_window: int = 45
    ):
        """
        Download cloud-free Sentinel-2 image
        
        Args:
            aoi_bounds: [lon_min, lat_min, lon_max, lat_max]
            date: Target date (YYYY-MM-DD)
            output_path: Path to save image
            enhance: Apply enhancement
            resolution: Spatial resolution in meters (default: 10m)
            date_window: Days before/after target date (default: 45)
        
        Returns:
            tuple: (numpy array, actual date used)
        """
        try:
            target_date = datetime.strptime(date, "%Y-%m-%d")
            start_date = (target_date - timedelta(days=date_window)).strftime("%Y-%m-%d")
            end_date = (target_date + timedelta(days=date_window)).strftime("%Y-%m-%d")
            
            print(f"🔍 Searching: {start_date} to {end_date}")
            print(f"📍 AOI: {aoi_bounds}")
            
            # Get cloud-free composite
            composite, aoi = self.get_cloud_free_composite(
                aoi_bounds, start_date, end_date
            )
            
            # Calculate dimensions based on resolution
            lon_min, lat_min, lon_max, lat_max = aoi_bounds
            
            # Approximate dimensions (at equator, 1 degree ≈ 111 km)
            width_km = (lon_max - lon_min) * 111 * np.cos(np.radians((lat_min + lat_max) / 2))
            height_km = (lat_max - lat_min) * 111
            
            # Calculate pixel dimensions
            width_px = int((width_km * 1000) / resolution)
            height_px = int((height_km * 1000) / resolution)
            
            # Limit to reasonable size
            max_dimension = 2000
            if width_px > max_dimension or height_px > max_dimension:
                scale_factor = max_dimension / max(width_px, height_px)
                width_px = int(width_px * scale_factor)
                height_px = int(height_px * scale_factor)
            
            print(f"📐 Image size: {width_px}x{height_px} pixels")
            
            # Visualization parameters
            vis_params = {
                'bands': ['B4', 'B3', 'B2'],
                'min': 0,
                'max': 3000,
                'gamma': 1.4,
                'dimensions': f'{width_px}x{height_px}',
                'region': aoi,
                'format': 'png'
            }
            
            # Get download URL
            print("📡 Requesting data from GEE...")
            url = composite.getThumbURL(vis_params)
            
            # Download image
            import requests
            response = requests.get(url, timeout=60)
            
            if response.status_code != 200:
                print(f"❌ Failed to download: HTTP {response.status_code}")
                return None, None
            
            # Load image
            from io import BytesIO
            img = Image.open(BytesIO(response.content))
            img_array = np.array(img)
            
            # Validate image
            if img_array.size == 0:
                print("❌ Empty image received")
                return None, None
            
            mean_val = img_array.mean()
            var_val = np.var(img_array)
            
            print(f"📊 Mean: {mean_val:.2f}, Variance: {var_val:.2f}")
            
            if mean_val < 10 or mean_val > 240 or var_val < 100:
                print("❌ Invalid or low-quality image")
                return None, None
            
            print("✅ Image validation passed")
            
            # Get actual acquisition date
            actual_date = date
            try:
                # Get the first image date from collection
                collection = (
                    ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
                    .filterBounds(aoi)
                    .filterDate(start_date, end_date)
                    .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 20))
                    .sort('system:time_start')
                )
                
                first_image = collection.first()
                if first_image:
                    timestamp = first_image.get('system:time_start').getInfo()
                    actual_date = datetime.fromtimestamp(timestamp / 1000).strftime("%Y-%m-%d")
                    print(f"📅 Actual date used: {actual_date}")
            except Exception as e:
                print(f"⚠️  Could not get exact date: {e}")
            
            # Enhance image
            if enhance:
                print("🎨 Enhancing image...")
                try:
                    img_array = enhance_for_change_detection(img_array)
                except Exception as e:
                    print(f"⚠️  Enhancement skipped: {e}")
            
            # Save image
            if output_path:
                os.makedirs(os.path.dirname(output_path), exist_ok=True)
                Image.fromarray(img_array).save(output_path)
                print(f"💾 Saved: {output_path}")
            
            return img_array, actual_date
            
        except Exception as e:
            print(f"❌ Error fetching image: {e}")
            import traceback
            traceback.print_exc()
            return None, None


# ============================================================================
# STANDALONE FUNCTIONS (Compatible with existing code)
# ============================================================================

def init_gee_config():
    """Initialize GEE configuration from environment"""
    env_path = Path(__file__).parent.parent / ".env"
    if not env_path.exists():
        print(f"⚠️  .env file not found at {env_path}")
    else:
        load_dotenv(env_path)
    
    project_id = os.getenv("GEE_PROJECT_ID")
    if not project_id:
        raise ValueError("❌ GEE_PROJECT_ID not set in .env file")
    
    return project_id


def fetch_sentinel_image(aoi, date, output_path=None, enhance=True):
    """
    Fetch cloud-free Sentinel-2 image using GEE
    
    Args:
        aoi: [lon_min, lat_min, lon_max, lat_max]
        date: Target date (YYYY-MM-DD)
        output_path: Path to save image
        enhance: Apply enhancement
    
    Returns:
        tuple: (numpy array, actual date used)
    """
    try:
        # Initialize GEE
        project_id = init_gee_config()
        fetcher = GEEImageFetcher(project_id=project_id)
        
        # Download image
        return fetcher.download_image(
            aoi_bounds=aoi,
            date=date,
            output_path=output_path,
            enhance=enhance
        )
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return None, None


# ============================================================================
# BATCH DOWNLOAD UTILITY
# ============================================================================

def download_time_series(
    aoi_bounds: list,
    dates: list,
    output_dir: str,
    enhance: bool = True
):
    """
    Download multiple images for time series analysis
    
    Args:
        aoi_bounds: [lon_min, lat_min, lon_max, lat_max]
        dates: List of dates (YYYY-MM-DD)
        output_dir: Directory to save images
        enhance: Apply enhancement
    
    Returns:
        dict: {date: (image_path, actual_date)}
    """
    project_id = init_gee_config()
    fetcher = GEEImageFetcher(project_id=project_id)
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    results = {}
    
    for i, date in enumerate(dates, 1):
        print(f"\n{'='*70}")
        print(f"📅 Downloading {i}/{len(dates)}: {date}")
        print(f"{'='*70}")
        
        output_path = output_dir / f"image_{date.replace('-', '')}.png"
        
        img_array, actual_date = fetcher.download_image(
            aoi_bounds=aoi_bounds,
            date=date,
            output_path=str(output_path),
            enhance=enhance
        )
        
        if img_array is not None:
            results[date] = (str(output_path), actual_date)
            print(f"✅ Success: {date} → {actual_date}")
        else:
            print(f"❌ Failed: {date}")
    
    print(f"\n{'='*70}")
    print(f"📊 Downloaded {len(results)}/{len(dates)} images")
    print(f"{'='*70}\n")
    
    return results


# ============================================================================
# TESTING & EXAMPLES
# ============================================================================

if __name__ == "__main__":
    """Test the GEE image fetcher"""
    
    # Example 1: Single image download
    print("Example 1: Download single image")
    print("="*70)
    
    # Mumbai coordinates
    aoi = [72.82, 19.07, 72.85, 19.09]
    date = "2024-01-15"
    output = "data/raw/test_gee_image.png"
    
    img, actual_date = fetch_sentinel_image(aoi, date, output, enhance=True)
    
    if img is not None:
        print(f"✅ Successfully downloaded image")
        print(f"   Shape: {img.shape}")
        print(f"   Requested: {date}")
        print(f"   Actual: {actual_date}")
    
    # Example 2: Time series download
    print("\n\nExample 2: Time series download")
    print("="*70)
    
    dates = ["2023-01-15", "2023-06-15", "2024-01-15"]
    results = download_time_series(
        aoi_bounds=aoi,
        dates=dates,
        output_dir="data/raw/time_series",
        enhance=True
    )
    
    print("\nDownloaded images:")
    for date, (path, actual) in results.items():
        print(f"  {date} → {actual}: {path}")