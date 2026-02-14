"""
Test script for improved Sentinel-2 fetch function
Tests image quality improvements
"""

import os
from pathlib import Path
from datetime import datetime, timedelta
import numpy as np
import sys
from pathlib import Path
from dotenv import load_dotenv
from sentinelhub import (
    SHConfig,
    BBox,
    CRS,
    DataCollection,
    SentinelHubRequest,
    MimeType,
    bbox_to_dimensions
)

# Mock the enhance function if it doesn't exist
try:
    sys.path.append(str(Path(__file__).parent.parent))
    from src.preprocess.enhance_satellite import enhance_for_change_detection
except ImportError:
    print("⚠️ enhance_satellite not found, using mock function")
    def enhance_for_change_detection(img):
        return img


def init_sentinel_config():
    """Initialize Sentinel Hub configuration"""
    config = SHConfig()

    env_path = Path(__file__).parent.parent / ".env"
    if not env_path.exists():
        raise ValueError(f"❌ .env file not found at {env_path}")

    load_dotenv(env_path)

    config.sh_client_id = os.getenv("SH_CLIENT_ID", "").strip()
    config.sh_client_secret = os.getenv("SH_CLIENT_SECRET", "").strip()
    config.sh_token_url = "https://services.sentinel-hub.com/oauth/token"
    
    if not config.sh_client_id or not config.sh_client_secret:
        raise ValueError("❌ Missing Sentinel Hub credentials!")

    print("✅ Sentinel Hub config loaded")
    return config


def fetch_sentinel_image(aoi, date, output_path=None, enhance=True):
    """
    Fetch cloud-free Sentinel-2 image using Process API
    ENHANCED with better visualization parameters from GEE code
    """
    try:
        config = init_sentinel_config()

        bbox = BBox(bbox=aoi, crs=CRS.WGS84)
        size = bbox_to_dimensions(bbox, resolution=10)
        print(f"📐 Image size: {size}")

        target_date = datetime.strptime(date, "%Y-%m-%d")
        time_interval = (
            (target_date - timedelta(days=45)).strftime("%Y-%m-%d"),
            (target_date + timedelta(days=45)).strftime("%Y-%m-%d")
        )

        print(f"🔍 Searching: {time_interval[0]} to {time_interval[1]}")

        # ✅ IMPROVED evalscript with GEE-style visualization parameters
        evalscript = """
        //VERSION=3
        function setup() {
          return {
            input: ["B04", "B03", "B02", "B08", "B11", "SCL"],
            output: { bands: 3 }
          };
        }

        function evaluatePixel(sample) {
          // Strict cloud masking (matching GEE code's <5% cloud filter)
          if (sample.SCL == 3 || sample.SCL == 8 || sample.SCL == 9 || sample.SCL == 10 || sample.SCL == 11) {
            return [0, 0, 0];
          }

          // True Color RGB with GEE-style parameters
          // GEE uses: min=0, max=2500, gamma=1.2
          let min_val = 0;
          let max_val = 2500;
          let gamma = 1.2;
          
          // Normalize to 0-1 range
          let r = (sample.B04 - min_val) / (max_val - min_val);
          let g = (sample.B03 - min_val) / (max_val - min_val);
          let b = (sample.B02 - min_val) / (max_val - min_val);
          
          // Apply gamma correction for better building contrast
          r = Math.pow(Math.max(0, Math.min(1, r)), 1/gamma);
          g = Math.pow(Math.max(0, Math.min(1, g)), 1/gamma);
          b = Math.pow(Math.max(0, Math.min(1, b)), 1/gamma);
          
          return [r, g, b];
        }
        """

        # ✅ CORRECT Process API request with stricter cloud filtering
        request = SentinelHubRequest(
            evalscript=evalscript,
            input_data=[
                SentinelHubRequest.input_data(
                    data_collection=DataCollection.SENTINEL2_L2A,
                    time_interval=time_interval,
                    mosaicking_order="leastCC",  # Get least cloudy image
                    maxcc=0.05  # ✅ CHANGED: Stricter 5% cloud filter (matching GEE)
                )
            ],
            responses=[
                SentinelHubRequest.output_response("default", MimeType.PNG)
            ],
            bbox=bbox,
            size=size,
            config=config
        )

        print("📡 Requesting data...")

        try:
            data = request.get_data()
        except Exception as e:
            print(f"❌ API Error: {e}")
            return None, None

        if not data:
            print("❌ No data returned")
            return None, None

        img = data[0]

        # ✅ IMPROVED: Handle normalized float data properly
        if img.max() <= 1.0:
            img_uint8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
        else:
            img_uint8 = np.clip(img, 0, 255).astype(np.uint8)

        mean_val = img_uint8.mean()
        var_val = np.var(img_uint8)

        print(f"📊 Mean: {mean_val:.2f}, Variance: {var_val:.2f}")

        # ✅ IMPROVED: Better quality checks
        if mean_val < 5 or mean_val > 250:
            print("❌ Invalid exposure - image too dark or too bright")
            return None, None
            
        if var_val < 50:
            print("❌ Low variance - possible cloudy/uniform image")
            return None, None

        print("✅ Image validation passed")

        # Get actual acquisition date
        actual_date = date
        try:
            timestamps = request.get_timestamps()
            if timestamps:
                actual_date = timestamps[0].strftime("%Y-%m-%d")
                print(f"📅 Actual date used: {actual_date}")
        except:
            pass

        if enhance:
            print("🎨 Enhancing image...")
            try:
                img_uint8 = enhance_for_change_detection(img_uint8)
            except Exception as e:
                print(f"⚠️ Enhancement skipped: {e}")

        if output_path:
            from PIL import Image
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            Image.fromarray(img_uint8).save(output_path)
            print(f"💾 Saved: {output_path}")

        return img_uint8, actual_date

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return None, None


# ═══════════════════════════════════════════════════════════════
# TEST SCRIPT
# ═══════════════════════════════════════════════════════════════

def run_test():
    """
    Test the improved fetch function with Bhayandar area
    """
    print("=" * 70)
    print("TESTING IMPROVED SENTINEL-2 FETCH FUNCTION")
    print("=" * 70)
    
    # Test coordinates - Bhayandar area (matching GEE code)
    # [lon_min, lat_min, lon_max, lat_max]
    test_aoi = [72.84, 19.29, 72.86, 19.31]
    
    # Test date - recent clear weather period
    test_date = "2024-12-15"
    
    # Output directory
    output_dir = Path("test_outputs")
    output_dir.mkdir(exist_ok=True)
    
    print(f"\n📍 Test Area: Bhayandar")
    print(f"   AOI: {test_aoi}")
    print(f"   Date: {test_date}")
    print(f"   Output: {output_dir}")
    
    # Test 1: Fetch with enhancement
    print("\n" + "─" * 70)
    print("TEST 1: Fetch with enhancement enabled")
    print("─" * 70)
    
    output_path_1 = output_dir / "test_enhanced.png"
    img1, date1 = fetch_sentinel_image(
        aoi=test_aoi,
        date=test_date,
        output_path=str(output_path_1),
        enhance=True
    )
    
    if img1 is not None:
        print(f"✅ Test 1 PASSED")
        print(f"   Image shape: {img1.shape}")
        print(f"   Date used: {date1}")
        print(f"   File: {output_path_1}")
    else:
        print(f"❌ Test 1 FAILED - No image returned")
    
    # Test 2: Fetch without enhancement
    print("\n" + "─" * 70)
    print("TEST 2: Fetch without enhancement")
    print("─" * 70)
    
    output_path_2 = output_dir / "test_no_enhance.png"
    img2, date2 = fetch_sentinel_image(
        aoi=test_aoi,
        date=test_date,
        output_path=str(output_path_2),
        enhance=False
    )
    
    if img2 is not None:
        print(f"✅ Test 2 PASSED")
        print(f"   Image shape: {img2.shape}")
        print(f"   Date used: {date2}")
        print(f"   File: {output_path_2}")
    else:
        print(f"❌ Test 2 FAILED - No image returned")
    
    # Test 3: Different location (smaller area for faster test)
    print("\n" + "─" * 70)
    print("TEST 3: Smaller AOI (faster)")
    print("─" * 70)
    
    small_aoi = [72.85, 19.30, 72.855, 19.305]  # ~500m area
    output_path_3 = output_dir / "test_small_area.png"
    
    img3, date3 = fetch_sentinel_image(
        aoi=small_aoi,
        date=test_date,
        output_path=str(output_path_3),
        enhance=True
    )
    
    if img3 is not None:
        print(f"✅ Test 3 PASSED")
        print(f"   Image shape: {img3.shape}")
        print(f"   Smaller area = faster processing")
    else:
        print(f"❌ Test 3 FAILED")
    
    # Summary
    print("\n" + "=" * 70)
    print("TEST SUMMARY")
    print("=" * 70)
    
    tests_passed = sum([img1 is not None, img2 is not None, img3 is not None])
    print(f"Tests passed: {tests_passed}/3")
    
    if tests_passed == 3:
        print("\n🎉 ALL TESTS PASSED!")
        print(f"✅ Check images in: {output_dir.absolute()}")
        
        # Display images if matplotlib available
        try:
            import matplotlib.pyplot as plt
            
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            
            axes[0].imshow(img1)
            axes[0].set_title("With Enhancement")
            axes[0].axis('off')
            
            axes[1].imshow(img2)
            axes[1].set_title("Without Enhancement")
            axes[1].axis('off')
            
            axes[2].imshow(img3)
            axes[2].set_title("Small Area")
            axes[2].axis('off')
            
            plt.tight_layout()
            comparison_path = output_dir / "comparison.png"
            plt.savefig(comparison_path, dpi=150, bbox_inches='tight')
            print(f"✅ Comparison saved: {comparison_path}")
            plt.show()
            
        except ImportError:
            print("ℹ️ Install matplotlib to see visual comparison")
    
    elif tests_passed > 0:
        print(f"\n⚠️ Some tests failed - check credentials and network")
    else:
        print("\n❌ ALL TESTS FAILED")
        print("Possible issues:")
        print("  1. Missing or invalid Sentinel Hub credentials in .env")
        print("  2. Network connectivity issues")
        print("  3. No cloud-free images available for test date/area")
        print("\nTroubleshooting:")
        print("  - Check .env file has SH_CLIENT_ID and SH_CLIENT_SECRET")
        print("  - Try a different date (e.g., 2024-11-01)")
        print("  - Increase maxcc to 0.10 temporarily in the code")


if __name__ == "__main__":
    try:
        run_test()
    except KeyboardInterrupt:
        print("\n\n⚠️ Test interrupted by user")
    except Exception as e:
        print(f"\n\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()