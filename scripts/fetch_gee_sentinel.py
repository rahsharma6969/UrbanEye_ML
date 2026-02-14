# """
# Fetch Sentinel-2 images using Google Earth Engine
# TRUE COLOR ONLY - Simplified version
# """

# import os
# import ee
# import numpy as np
# import requests
# from io import BytesIO
# from PIL import Image
# from pathlib import Path
# from datetime import datetime, timedelta
# import sys

# # Try to import enhancement function
# try:
#     sys.path.append(str(Path(__file__).parent.parent))
#     from src.preprocess.enhance_satellite import enhance_for_change_detection
# except ImportError:
#     print("⚠️ enhance_satellite not found, using mock function")
#     def enhance_for_change_detection(img):
#         return img


# def init_gee(project_id='urbaneye-476904'):
#     """
#     Initialize Google Earth Engine
    
#     Args:
#         project_id: Your GEE project ID
#     """
#     try:
#         ee.Initialize(project=project_id)
#         print(f"✅ GEE initialized with project: {project_id}")
#         return True
#     except Exception as e:
#         print(f"❌ GEE initialization failed: {e}")
#         print("\n💡 First time setup:")
#         print("   1. Run: earthengine authenticate")
#         print("   2. Follow the browser login")
#         print("   3. Run this script again")
#         return False


# def fetch_sentinel_image(aoi, date, output_path=None, enhance=True, resolution=10):
#     """
#     Fetch cloud-free Sentinel-2 TRUE COLOR image using Google Earth Engine
    
#     Args:
#         aoi: [lon_min, lat_min, lon_max, lat_max]
#         date: "YYYY-MM-DD" format
#         output_path: Where to save the image
#         enhance: Apply post-processing enhancement
#         resolution: Meters per pixel (default: 10)
    
#     Returns:
#         img_array: numpy array (H, W, 3) RGB or None
#         actual_date: date of image used or None
#     """
#     try:
#         # Initialize GEE
#         if not init_gee():
#             return None, None
        
#         print(f"\n{'='*70}")
#         print(f"Fetching Sentinel-2 TRUE COLOR image")
#         print(f"{'='*70}")
        
#         # Parse date and create time window
#         target_date = datetime.strptime(date, "%Y-%m-%d")
#         start_date = (target_date - timedelta(days=45)).strftime("%Y-%m-%d")
#         end_date = (target_date + timedelta(days=45)).strftime("%Y-%m-%d")
        
#         print(f"📍 Area: {aoi}")
#         print(f"🔍 Searching: {start_date} to {end_date}")
        
#         # Create AOI geometry
#         region = ee.Geometry.Rectangle(aoi)
        
#         # Get Sentinel-2 with strict cloud filtering (matching your original GEE code)
#         s2_collection = (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
#                         .filterBounds(region)
#                         .filterDate(start_date, end_date)
#                         .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 5))
#                         .sort('CLOUDY_PIXEL_PERCENTAGE')
#                         .select(['B4', 'B3', 'B2']))  # RGB only
        
#         # Check if any images found
#         count = s2_collection.size().getInfo()
#         print(f"✅ Found {count} image(s) with <5% clouds")
        
#         if count == 0:
#             print("❌ No cloud-free images found")
#             print("💡 Try:")
#             print("   - Different date (e.g., 2024-11-01)")
#             print("   - Different location")
#             return None, None
        
#         # Get the best image
#         s2_image = s2_collection.first()
        
#         # Get image info
#         image_date = ee.Date(s2_image.get('system:time_start')).format('YYYY-MM-dd').getInfo()
#         cloud_pct = s2_image.get('CLOUDY_PIXEL_PERCENTAGE').getInfo()
        
#         print(f"📅 Using image from: {image_date}")
#         print(f"☁️ Cloud coverage: {cloud_pct:.2f}%")
        
#         # TRUE COLOR visualization (matching your GEE code exactly)
#         true_color_vis = {
#             'bands': ['B4', 'B3', 'B2'],
#             'min': 0,
#             'max': 2500,
#             'gamma': 1.2
#         }
        
#         # Calculate dimensions
#         lon_range = aoi[2] - aoi[0]
#         lat_range = aoi[3] - aoi[1]
        
#         meters_per_degree_lon = 111320 * np.cos(np.radians((aoi[1] + aoi[3]) / 2))
#         meters_per_degree_lat = 111320
        
#         width_m = lon_range * meters_per_degree_lon
#         height_m = lat_range * meters_per_degree_lat
        
#         width_px = int(width_m / resolution)
#         height_px = int(height_m / resolution)
        
#         # Limit to reasonable size
#         max_dimension = 2048
#         if width_px > max_dimension or height_px > max_dimension:
#             scale_factor = max(width_px, height_px) / max_dimension
#             width_px = int(width_px / scale_factor)
#             height_px = int(height_px / scale_factor)
#             actual_resolution = resolution * scale_factor
#             print(f"⚠️ Image scaled down to {width_px}x{height_px} (resolution: {actual_resolution:.1f}m)")
#         else:
#             print(f"📐 Image size: {width_px}x{height_px} pixels")
        
#         # Get thumbnail URL from GEE
#         print("📡 Generating image URL...")
#         url = s2_image.getThumbURL({
#             'region': region,
#             'dimensions': f'{width_px}x{height_px}',
#             'format': 'png',
#             **true_color_vis
#         })
        
#         # Download the image
#         print("⬇️ Downloading image...")
#         response = requests.get(url, timeout=60)
        
#         if response.status_code != 200:
#             print(f"❌ Download failed: HTTP {response.status_code}")
#             return None, None
        
#         # Convert to numpy array
#         img_pil = Image.open(BytesIO(response.content))
#         img_array = np.array(img_pil)
        
#         # Ensure RGB format
#         if len(img_array.shape) == 2:
#             # Grayscale - convert to RGB
#             img_array = np.stack([img_array] * 3, axis=-1)
#         elif img_array.shape[-1] == 4:
#             # RGBA - drop alpha
#             img_array = img_array[:, :, :3]
        
#         # Validate image quality
#         mean_val = img_array.mean()
#         var_val = np.var(img_array)
        
#         print(f"📊 Image quality:")
#         print(f"   Mean brightness: {mean_val:.2f}")
#         print(f"   Variance: {var_val:.2f}")
#         print(f"   Shape: {img_array.shape}")
        
#         if mean_val < 5 or mean_val > 250:
#             print("⚠️ Warning: Unusual brightness levels")
        
#         if var_val < 50:
#             print("⚠️ Warning: Low variance (might be cloudy)")
        
#         print("✅ Image downloaded successfully")
        
#         # Apply enhancement if requested
#         if enhance:
#             print("🎨 Enhancing image...")
#             try:
#                 img_array = enhance_for_change_detection(img_array)
#                 print("   Enhancement applied ✓")
#             except Exception as e:
#                 print(f"⚠️ Enhancement skipped: {e}")
        
#         # Save if output path provided
#         if output_path:
#             os.makedirs(os.path.dirname(output_path), exist_ok=True)
#             Image.fromarray(img_array).save(output_path)
#             print(f"💾 Saved: {output_path}")
        
#         return img_array, image_date
        
#     except ee.EEException as e:
#         print(f"❌ GEE Error: {e}")
#         print("💡 Check:")
#         print("   - GEE authentication: earthengine authenticate")
#         print("   - Project ID is correct")
#         print("   - Area coordinates are valid")
#         return None, None
        
#     except Exception as e:
#         print(f"❌ Error: {e}")
#         import traceback
#         traceback.print_exc()
#         return None, None


# # ═══════════════════════════════════════════════════════════════
# # TEST SCRIPT
# # ═══════════════════════════════════════════════════════════════

# def run_test():
#     """Test GEE-based TRUE COLOR fetch function"""
#     print("=" * 70)
#     print("TESTING GEE TRUE COLOR FETCH")
#     print("=" * 70)
    
#     # Test coordinates - Bhayandar area
#     test_aoi = [72.84, 19.29, 72.86, 19.31]
#     test_date = "2024-12-15"
    
#     output_dir = Path("test_outputs_gee")
#     output_dir.mkdir(exist_ok=True)
    
#     print(f"\n📍 Test Area: Bhayandar, Mumbai")
#     print(f"   AOI: {test_aoi}")
#     print(f"   Date: {test_date}")
    
#     # Test 1: With enhancement
#     print("\n" + "─" * 70)
#     print("TEST 1: True Color with Enhancement")
#     print("─" * 70)
    
#     img1, date1 = fetch_sentinel_image(
#         aoi=test_aoi,
#         date=test_date,
#         output_path=str(output_dir / "test_enhanced.png"),
#         enhance=True
#     )
    
#     if img1 is not None:
#         print(f"✅ Test 1 PASSED")
#         print(f"   Image shape: {img1.shape}")
#         print(f"   Date used: {date1}")
#     else:
#         print("❌ Test 1 FAILED")
    
#     # Test 2: Without enhancement
#     print("\n" + "─" * 70)
#     print("TEST 2: True Color without Enhancement")
#     print("─" * 70)
    
#     img2, date2 = fetch_sentinel_image(
#         aoi=test_aoi,
#         date=test_date,
#         output_path=str(output_dir / "test_no_enhance.png"),
#         enhance=False
#     )
    
#     if img2 is not None:
#         print(f"✅ Test 2 PASSED")
#         print(f"   Image shape: {img2.shape}")
#     else:
#         print("❌ Test 2 FAILED")
    
#     # Test 3: Smaller area (faster)
#     print("\n" + "─" * 70)
#     print("TEST 3: Smaller Area (500m)")
#     print("─" * 70)
    
#     small_aoi = [72.85, 19.30, 72.855, 19.305]
#     img3, date3 = fetch_sentinel_image(
#         aoi=small_aoi,
#         date=test_date,
#         output_path=str(output_dir / "test_small_area.png"),
#         enhance=True
#     )
    
#     if img3 is not None:
#         print(f"✅ Test 3 PASSED")
#         print(f"   Image shape: {img3.shape}")
#     else:
#         print("❌ Test 3 FAILED")
    
#     # Summary
#     print("\n" + "=" * 70)
#     print("TEST SUMMARY")
#     print("=" * 70)
    
#     tests_passed = sum([img1 is not None, img2 is not None, img3 is not None])
#     print(f"Tests passed: {tests_passed}/3")
    
#     if tests_passed > 0:
#         print(f"\n✅ Check outputs in: {output_dir.absolute()}")
        
#         # Create comparison if matplotlib available
#         if tests_passed >= 2 and img1 is not None and img2 is not None:
#             try:
#                 import matplotlib.pyplot as plt
                
#                 fig, axes = plt.subplots(1, 2, figsize=(12, 6))
                
#                 axes[0].imshow(img1)
#                 axes[0].set_title("With Enhancement", fontweight='bold', fontsize=14)
#                 axes[0].axis('off')
                
#                 axes[1].imshow(img2)
#                 axes[1].set_title("Without Enhancement", fontweight='bold', fontsize=14)
#                 axes[1].axis('off')
                
#                 plt.tight_layout()
#                 comp_path = output_dir / "comparison.png"
#                 plt.savefig(comp_path, dpi=150, bbox_inches='tight')
#                 print(f"✅ Comparison saved: {comp_path}")
#                 plt.show()
                
#             except ImportError:
#                 print("ℹ️ Install matplotlib for visual comparison")
#     else:
#         print("\n❌ All tests failed")
#         print("💡 Make sure:")
#         print("   1. GEE is authenticated: earthengine authenticate")
#         print("   2. Project ID is correct in init_gee()")
#         print("   3. You have internet connection")


# if __name__ == "__main__":
#     try:
#         run_test()
#     except KeyboardInterrupt:
#         print("\n⚠️ Test interrupted")
#     except Exception as e:
#         print(f"\n❌ Error: {e}")
#         import traceback
#         traceback.print_exc()


"""
Fetch Sentinel-2 images using Google Earth Engine
TRUE COLOR ONLY - Simplified version
"""

import os
import ee
import numpy as np
import requests
from io import BytesIO
from PIL import Image
from pathlib import Path
from datetime import datetime, timedelta
import sys

# Try to import enhancement function
try:
    sys.path.append(str(Path(__file__).parent.parent))
    from src.preprocess.enhance_satellite import enhance_for_change_detection
except ImportError:
    print("⚠️ enhance_satellite not found, using mock function")
    def enhance_for_change_detection(img):
        return img


def init_gee(project_id='urbaneye-476904'):
    """
    Initialize Google Earth Engine
    
    Args:
        project_id: Your GEE project ID
    """
    try:
        ee.Initialize(project=project_id)
        print(f"✅ GEE initialized with project: {project_id}")
        return True
    except Exception as e:
        print(f"❌ GEE initialization failed: {e}")
        print("\n💡 First time setup:")
        print("   1. Run: earthengine authenticate")
        print("   2. Follow the browser login")
        print("   3. Run this script again")
        return False


def fetch_sentinel_image(aoi, date, output_path=None, enhance=False, resolution=10):
    """
    Fetch cloud-free Sentinel-2 TRUE COLOR image using Google Earth Engine
    
    Args:
        aoi: [lon_min, lat_min, lon_max, lat_max]
        date: "YYYY-MM-DD" format
        output_path: Where to save the image
        enhance: Apply post-processing enhancement (default: False - real satellite image)
        resolution: Meters per pixel (default: 10)
    
    Returns:
        img_array: numpy array (H, W, 3) RGB or None
        actual_date: date of image used or None
    """
    try:
        # Initialize GEE
        if not init_gee():
            return None, None
        
        print(f"\n{'='*70}")
        print(f"Fetching Sentinel-2 TRUE COLOR image")
        print(f"{'='*70}")
        
        # Parse date and create time window
        target_date = datetime.strptime(date, "%Y-%m-%d")
        start_date = (target_date - timedelta(days=45)).strftime("%Y-%m-%d")
        end_date = (target_date + timedelta(days=45)).strftime("%Y-%m-%d")
        
        print(f"📍 Area: {aoi}")
        print(f"🔍 Searching: {start_date} to {end_date}")
        
        # Create AOI geometry
        region = ee.Geometry.Rectangle(aoi)
        
        # Get Sentinel-2 with strict cloud filtering (matching your original GEE code)
        s2_collection = (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
                        .filterBounds(region)
                        .filterDate(start_date, end_date)
                        .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 5))
                        .sort('CLOUDY_PIXEL_PERCENTAGE')
                        .select(['B4', 'B3', 'B2']))  # RGB only
        
        # Check if any images found
        count = s2_collection.size().getInfo()
        print(f"✅ Found {count} image(s) with <5% clouds")
        
        if count == 0:
            print("❌ No cloud-free images found")
            print("💡 Try:")
            print("   - Different date (e.g., 2024-11-01)")
            print("   - Different location")
            return None, None
        
        # Get the best image
        s2_image = s2_collection.first()
        
        # Get image info
        image_date = ee.Date(s2_image.get('system:time_start')).format('YYYY-MM-dd').getInfo()
        cloud_pct = s2_image.get('CLOUDY_PIXEL_PERCENTAGE').getInfo()
        
        print(f"📅 Using image from: {image_date}")
        print(f"☁️ Cloud coverage: {cloud_pct:.2f}%")
        
        # TRUE COLOR visualization (matching your GEE code exactly)
        true_color_vis = {
            'bands': ['B4', 'B3', 'B2'],
            'min': 0,
            'max': 2500,
            'gamma': 1.2
        }
        
        # Calculate dimensions
        lon_range = aoi[2] - aoi[0]
        lat_range = aoi[3] - aoi[1]
        
        meters_per_degree_lon = 111320 * np.cos(np.radians((aoi[1] + aoi[3]) / 2))
        meters_per_degree_lat = 111320
        
        width_m = lon_range * meters_per_degree_lon
        height_m = lat_range * meters_per_degree_lat
        
        width_px = int(width_m / resolution)
        height_px = int(height_m / resolution)
        
        # Limit to reasonable size
        max_dimension = 2048
        if width_px > max_dimension or height_px > max_dimension:
            scale_factor = max(width_px, height_px) / max_dimension
            width_px = int(width_px / scale_factor)
            height_px = int(height_px / scale_factor)
            actual_resolution = resolution * scale_factor
            print(f"⚠️ Image scaled down to {width_px}x{height_px} (resolution: {actual_resolution:.1f}m)")
        else:
            print(f"📐 Image size: {width_px}x{height_px} pixels")
        
        # Get thumbnail URL from GEE
        print("📡 Generating image URL...")
        url = s2_image.getThumbURL({
            'region': region,
            'dimensions': f'{width_px}x{height_px}',
            'format': 'png',
            **true_color_vis
        })
        
        # Download the image
        print("⬇️ Downloading image...")
        response = requests.get(url, timeout=60)
        
        if response.status_code != 200:
            print(f"❌ Download failed: HTTP {response.status_code}")
            return None, None
        
        # Convert to numpy array
        img_pil = Image.open(BytesIO(response.content))
        img_array = np.array(img_pil)
        
        # Ensure RGB format
        if len(img_array.shape) == 2:
            # Grayscale - convert to RGB
            img_array = np.stack([img_array] * 3, axis=-1)
        elif img_array.shape[-1] == 4:
            # RGBA - drop alpha
            img_array = img_array[:, :, :3]
        
        # Validate image quality
        mean_val = img_array.mean()
        var_val = np.var(img_array)
        
        print(f"📊 Image quality:")
        print(f"   Mean brightness: {mean_val:.2f}")
        print(f"   Variance: {var_val:.2f}")
        print(f"   Shape: {img_array.shape}")
        
        if mean_val < 5 or mean_val > 250:
            print("⚠️ Warning: Unusual brightness levels")
        
        if var_val < 50:
            print("⚠️ Warning: Low variance (might be cloudy)")
        
        print("✅ Image downloaded successfully")
        
        # Apply enhancement if requested
        if enhance:
            print("🎨 Enhancing image...")
            try:
                img_array = enhance_for_change_detection(img_array)
                print("   Enhancement applied ✓")
            except Exception as e:
                print(f"⚠️ Enhancement skipped: {e}")
        
        # Save if output path provided
        if output_path:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            Image.fromarray(img_array).save(output_path)
            print(f"💾 Saved: {output_path}")
        
        return img_array, image_date
        
    except ee.EEException as e:
        print(f"❌ GEE Error: {e}")
        print("💡 Check:")
        print("   - GEE authentication: earthengine authenticate")
        print("   - Project ID is correct")
        print("   - Area coordinates are valid")
        return None, None
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return None, None


# ═══════════════════════════════════════════════════════════════
# TEST SCRIPT
# ═══════════════════════════════════════════════════════════════

def run_test():
    """Test GEE-based TRUE COLOR fetch function"""
    print("=" * 70)
    print("TESTING GEE TRUE COLOR FETCH")
    print("=" * 70)
    
    # Test coordinates - Bhayandar area
    test_aoi = [72.84, 19.29, 72.86, 19.31]
    test_date = "2024-12-15"
    
    output_dir = Path("test_outputs_gee")
    output_dir.mkdir(exist_ok=True)
    
    print(f"\n📍 Test Area: Bhayandar, Mumbai")
    print(f"   AOI: {test_aoi}")
    print(f"   Date: {test_date}")
    
    # Test 1: Real satellite image (no enhancement)
    print("\n" + "─" * 70)
    print("TEST 1: True Color - Real Satellite Image")
    print("─" * 70)
    
    img1, date1 = fetch_sentinel_image(
        aoi=test_aoi,
        date=test_date,
        output_path=str(output_dir / "test_real_image.png"),
        enhance=False  # No enhancement - real satellite image
    )
    
    if img1 is not None:
        print(f"✅ Test 1 PASSED")
        print(f"   Image shape: {img1.shape}")
        print(f"   Date used: {date1}")
    else:
        print("❌ Test 1 FAILED")
    
    # Test 2: With enhancement (optional)
    print("\n" + "─" * 70)
    print("TEST 2: True Color with Enhancement (Optional)")
    print("─" * 70)
    
    img2, date2 = fetch_sentinel_image(
        aoi=test_aoi,
        date=test_date,
        output_path=str(output_dir / "test_enhanced.png"),
        enhance=True  # With enhancement
    )
    
    if img2 is not None:
        print(f"✅ Test 2 PASSED")
        print(f"   Image shape: {img2.shape}")
    else:
        print("❌ Test 2 FAILED")
    
    # Test 3: Smaller area (faster)
    print("\n" + "─" * 70)
    print("TEST 3: Smaller Area (500m) - Real Image")
    print("─" * 70)
    
    small_aoi = [72.85, 19.30, 72.855, 19.305]
    img3, date3 = fetch_sentinel_image(
        aoi=small_aoi,
        date=test_date,
        output_path=str(output_dir / "test_small_area.png"),
        enhance=False  # Real satellite image
    )
    
    if img3 is not None:
        print(f"✅ Test 3 PASSED")
        print(f"   Image shape: {img3.shape}")
    else:
        print("❌ Test 3 FAILED")
    
    # Summary
    print("\n" + "=" * 70)
    print("TEST SUMMARY")
    print("=" * 70)
    
    tests_passed = sum([img1 is not None, img2 is not None, img3 is not None])
    print(f"Tests passed: {tests_passed}/3")
    
    if tests_passed > 0:
        print(f"\n✅ Check outputs in: {output_dir.absolute()}")
        
        # Create comparison if matplotlib available
        if tests_passed >= 2 and img1 is not None and img2 is not None:
            try:
                import matplotlib.pyplot as plt
                
                fig, axes = plt.subplots(1, 2, figsize=(12, 6))
                
                axes[0].imshow(img1)
                axes[0].set_title("Real Satellite Image", fontweight='bold', fontsize=14)
                axes[0].axis('off')
                
                axes[1].imshow(img2)
                axes[1].set_title("With Enhancement (Optional)", fontweight='bold', fontsize=14)
                axes[1].axis('off')
                
                plt.tight_layout()
                comp_path = output_dir / "comparison.png"
                plt.savefig(comp_path, dpi=150, bbox_inches='tight')
                print(f"✅ Comparison saved: {comp_path}")
                plt.show()
                
            except ImportError:
                print("ℹ️ Install matplotlib for visual comparison")
    else:
        print("\n❌ All tests failed")
        print("💡 Make sure:")
        print("   1. GEE is authenticated: earthengine authenticate")
        print("   2. Project ID is correct in init_gee()")
        print("   3. You have internet connection")


if __name__ == "__main__":
    try:
        run_test()
    except KeyboardInterrupt:
        print("\n⚠️ Test interrupted")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()