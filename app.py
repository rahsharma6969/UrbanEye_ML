from fastapi import FastAPI, Request, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from datetime import datetime, timedelta
import uuid
import traceback
import json
from pathlib import Path
import asyncio
from concurrent.futures import ThreadPoolExecutor
import sys
import shutil
import numpy as np
from scripts.image_quality_enhancement import (
    ImageQualityEnhancer,
    HighQualityVisualizer,
    generate_ultra_quality_visualizations
)

# Add ML pipeline to path
sys.path.insert(0, str(Path(__file__).parent / "ml" / "scripts"))

app = FastAPI(
    title="UrbanEye ML Service",
    description="Real-time satellite imagery analysis with proper job isolation",
    version="2.6.1"  # Bumped for stability fix
)

# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

executor = ThreadPoolExecutor(max_workers=3)
jobs_db: Dict[str, Dict[str, Any]] = {}


# ============================================================================
# REQUEST/RESPONSE MODELS
# ============================================================================

class AnalysisRequest(BaseModel):
    lat_min: float = Field(..., ge=-90, le=90)
    lon_min: float = Field(..., ge=-180, le=180)
    lat_max: float = Field(..., ge=-90, le=90)
    lon_max: float = Field(..., ge=-180, le=180)
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    zone_name: Optional[str] = "Custom Zone"
    enhance_images: Optional[bool] = True
    use_gee: Optional[bool] = True
    use_gee_enhanced: Optional[bool] = False
    generate_professional_viz: Optional[bool] = True


class JobResponse(BaseModel):
    job_id: str
    status: str
    message: str


class JobStatusResponse(BaseModel):
    job_id: str
    status: str
    progress: int
    message: str
    zones: Optional[List[Dict]] = None
    error: Optional[str] = None
    created_at: str
    completed_at: Optional[str] = None
    files: Optional[Dict[str, str]] = None


# ============================================================================
# 🔧 FIXED: IMAGE MANAGEMENT
# ============================================================================

def clear_global_image_cache():
    """
    🔧 CRITICAL FIX: Delete global t0/t1 images BEFORE running pipeline.
    This forces the pipeline to download the correct images for the NEW coordinates.
    """
    global_raw = Path("data/raw")
    images_to_delete = ["t0.png", "t1.png"]
    
    for img_name in images_to_delete:
        img_path = global_raw / img_name
        if img_path.exists():
            try:
                img_path.unlink()
                print(f"🗑️  [FIX] Deleted cached {img_name} to force fresh download for new coords")
            except Exception as e:
                print(f"⚠️  Could not delete {img_name}: {e}")


def setup_job_directories(job_id: str) -> tuple[Path, Path]:
    """
    ✅ Create job-specific directories at the START
    """
    job_output_dir = Path("outputs") / job_id
    job_raw_dir = Path("data/raw") / job_id
    
    job_output_dir.mkdir(parents=True, exist_ok=True)
    job_raw_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n📁 Created directories for job {job_id}")
    print(f"   📂 Output: {job_output_dir}")
    print(f"   📂 Raw: {job_raw_dir}")
    
    return job_output_dir, job_raw_dir


def get_job_images(job_id: str) -> tuple[Path, Path]:
    """
    ✅ Get paths to job-specific images
    Returns both paths, with fallback to global if needed
    """
    job_raw_dir = Path("data/raw") / job_id
    
    t0_path = job_raw_dir / "t0.png"
    t1_path = job_raw_dir / "t1.png"
    
    # If job-specific don't exist, try global
    if not t0_path.exists() or not t1_path.exists():
        print(f"⚠️  Job-specific images not found, checking global...")
        global_raw_dir = Path("data/raw")
        t0_global = global_raw_dir / "t0.png"
        t1_global = global_raw_dir / "t1.png"
        
        if t0_global.exists() and t1_global.exists():
            print(f"✅ Found global images, will use those")
            return t0_global, t1_global
    
    return t0_path, t1_path


def verify_images_exist(t0_path: Path, t1_path: Path) -> bool:
    """
    ✅ Verify both images exist and are readable
    """
    if not t0_path.exists():
        print(f"❌ t0.png not found: {t0_path}")
        return False
    
    if not t1_path.exists():
        print(f"❌ t1.png not found: {t1_path}")
        return False
    
    # Quick check if they're valid images
    try:
        import cv2
        img0 = cv2.imread(str(t0_path))
        img1 = cv2.imread(str(t1_path))
        
        if img0 is None or img1 is None:
            print(f"❌ Images exist but cannot be read")
            return False
        
        print(f"✅ Images verified: {img0.shape}, {img1.shape}")
        return True
        
    except Exception as e:
        print(f"❌ Error verifying images: {e}")
        return False


# ============================================================================
# 🔧 FIXED: PROFESSIONAL VISUALIZATION - Move files to Job Folder
# ============================================================================

def generate_professional_visualizations(job_id: str, params: Dict[str, Any]) -> Dict[str, str]:
    """
    ✅ IMPROVED: Generate and SECURE professional visualizations in the job folder.
    Previously files might stay in global outputs; now we force move them.
    """
    try:
        print(f"\n{'='*70}")
        print(f"🎨 Generating HIGH-QUALITY Professional Visualizations for Job {job_id}")
        print(f"{'='*70}")
        
        # Get correct image paths
        t0_path, t1_path = get_job_images(job_id)
        
        # Verify they exist
        if not verify_images_exist(t0_path, t1_path):
            print(f"❌ Cannot generate professional viz - images missing")
            return {}
        
        print(f"📸 Using images from: {t0_path.parent}")
        
        # Load images
        from scripts.run_pipeline import preprocess_image, run_inference
        import cv2
        
        img_t0 = cv2.imread(str(t0_path))
        img_t1 = cv2.imread(str(t1_path))
        
        # Run change detection
        print("🔍 Running change detection...")
        t0_norm = preprocess_image(img_t0)
        t1_norm = preprocess_image(img_t1)
        change_mask = run_inference(t0_norm, t1_norm)
        
        # Load classification results
        classification_file = Path("outputs") / job_id / "classification_results.json"
        classification_results = None
        if classification_file.exists():
            with open(classification_file, 'r') as f:
                classification_results = json.load(f)
        
        # Generate ULTRA-QUALITY visualizations
        # Note: This function likely saves to root 'outputs/' folder
        raw_generated_files = generate_ultra_quality_visualizations(
            job_id=job_id,
            params=params,
            t0_path=t0_path,
            t1_path=t1_path,
            change_mask=change_mask,
            classification_results=classification_results
        )
        
        # 🔧 FIXED: Move files from global outputs to job-specific outputs
        job_output_dir = Path("outputs") / job_id
        final_files = {}
        
        if raw_generated_files:
            print(f"📦 Moving {len(raw_generated_files)} generated viz files to job folder...")
            for key, filepath in raw_generated_files.items():
                src = Path(filepath)
                if src.exists():
                    # Move (or copy) to job folder
                    dst = job_output_dir / src.name
                    shutil.move(str(src), str(dst)) 
                    final_files[key] = str(dst)
                    print(f"  ✅ Moved {src.name}")
                else:
                    print(f"  ⚠️  Expected file not found: {src}")
        else:
            print("⚠️  No files returned from visualization generator")
        
        print(f"✅ High-quality professional visualizations secured in Job {job_id}!")
        print(f"{'='*70}\n")
        
        return final_files
        
    except Exception as e:
        print(f"❌ Professional visualization generation failed: {e}")
        print(traceback.format_exc())
        return {}


# ============================================================================
# 🔧 FIXED: GEE ENHANCED
# ============================================================================

def run_gee_enhanced_analysis(params: Dict[str, Any], job_id: str) -> Dict[str, str]:
    """
    ✅ FIXED: Use verified image paths
    """
    try:
        from scripts.gee_enhanced_analysis import GEEEnhancedAnalyzer
        import cv2
        from scripts.run_pipeline import preprocess_image, run_inference
        
        print(f"\n{'='*70}")
        print(f"🌍 Generating GEE Enhanced Analysis for Job {job_id}")
        print(f"{'='*70}")
        
        # Get correct image paths
        t0_path, t1_path = get_job_images(job_id)
        
        # Verify they exist
        if not verify_images_exist(t0_path, t1_path):
            print(f"❌ Cannot generate GEE enhanced - images missing")
            return {}
        
        print(f"📸 Using images from: {t0_path.parent}")
        
        img_t0 = cv2.imread(str(t0_path))
        img_t1 = cv2.imread(str(t1_path))
        
        t0_norm = preprocess_image(img_t0)
        t1_norm = preprocess_image(img_t1)
        change_mask = run_inference(t0_norm, t1_norm)
        
        aoi_bounds = [
            params['lon_min'], params['lat_min'],
            params['lon_max'], params['lat_max']
        ]
        
        analyzer = GEEEnhancedAnalyzer(project_id='urbaneye-476904')
        
        viz_path, analysis = analyzer.create_detailed_visualization(
            change_mask, str(t0_path), str(t1_path),
            aoi_bounds, params['start_date'], params['end_date']
        )
        
        # Copy to job folder
        output_dir = Path("outputs") / job_id
        job_viz_path = output_dir / "gee_enhanced_detailed_analysis.png"
        job_analysis_path = output_dir / "gee_enhanced_analysis.json"
        
        if Path(viz_path).exists():
            shutil.copy2(viz_path, job_viz_path)
            print(f"✅ Copied GEE viz to: {job_viz_path}")
        
        if Path("outputs/gee_enhanced_analysis.json").exists():
            shutil.copy2("outputs/gee_enhanced_analysis.json", job_analysis_path)
            print(f"✅ Copied GEE analysis to: {job_analysis_path}")
        
        print(f"✅ GEE enhanced analysis complete!")
        print(f"{'='*70}\n")
        
        return {
            'visualization': str(job_viz_path),
            'analysis_json': str(job_analysis_path)
        }
        
    except Exception as e:
        print(f"❌ GEE enhanced analysis failed: {e}")
        print(traceback.format_exc())
        return {}


# ============================================================================
# 🔧 FIXED: MAIN PIPELINE - Robust Error Handling
# ============================================================================

def run_ml_pipeline(job_id: str, params: Dict[str, Any]):
    """
    ✅ FIXED: Proper execution order with forced fresh image downloads
    AND robust error checking if download fails.
    """
    try:
        # 1. Setup directories FIRST
        job_output_dir, job_raw_dir = setup_job_directories(job_id)
        
        jobs_db[job_id]["status"] = "processing"
        jobs_db[job_id]["progress"] = 5
        jobs_db[job_id]["message"] = "Initializing directories..."
        jobs_db[job_id]["output_dir"] = str(job_output_dir)
        
        print(f"\n{'='*70}")
        print(f"🚀 Job {job_id}: Starting ML Pipeline")
        print(f"{'='*70}")
        
        # 2. [FIX] CLEAR GLOBAL CACHE to ensure NEW images for NEW coords
        clear_global_image_cache()
        
        # 3. Import pipeline
        from scripts.run_pipeline import main as run_pipeline
        
        # 4. Prepare arguments
        args = [
            str(params['lat_min']), str(params['lon_min']),
            str(params['lat_max']), str(params['lon_max']),
            params['start_date'], params['end_date']
        ]
        
        if not params.get('enhance_images', True):
            args.append('--no-enhance')
        if not params.get('use_gee', True):
            args.append('--no-gee')
        
        # 5. Run main pipeline (this NOW downloads fresh images to data/raw/)
        jobs_db[job_id]["progress"] = 10
        jobs_db[job_id]["message"] = "Fetching satellite imagery (Forcing Fresh Download)..."
        
        print(f"📡 Running pipeline with args: {args}")
        print(f"🌍 Target Area: {params['lat_min']}, {params['lon_min']} -> {params['lat_max']}, {params['lon_max']}")
        
        # Run the pipeline
        results = run_pipeline(args)
        
        # 🔧 CRITICAL FIX: Check if pipeline failed or returned None
        if results is None:
            raise ValueError(
                "Satellite Pipeline returned no results. "
                "This usually means no satellite imagery is available for the selected coordinates/dates "
                "(e.g., too much cloud cover, location outside satellite coverage, or API quota issues)."
            )
        
        # 🔧 CRITICAL FIX: Check if images were actually created
        source_raw = Path("data/raw")
        if not (source_raw / "t0.png").exists() or not (source_raw / "t1.png").exists():
            raise FileNotFoundError(
                "Pipeline completed but failed to generate images (t0.png / t1.png missing). "
                "Check the logs above for specific download errors."
            )
        
        jobs_db[job_id]["progress"] = 50
        jobs_db[job_id]["message"] = "ML processing complete, organizing outputs..."
        
        # 6. Copy raw images to job folder IMMEDIATELY after pipeline
        print(f"\n📂 Copying images to job folder...")
        for img in ["t0.png", "t1.png"]:
            src = source_raw / img
            dst = job_raw_dir / img
            if src.exists():
                shutil.copy2(src, dst)
                size_kb = dst.stat().st_size / 1024
                print(f"  ✅ {img} → {job_id}/ ({size_kb:.1f} KB)")
        
        # 7. Copy standard outputs
        jobs_db[job_id]["progress"] = 60
        jobs_db[job_id]["message"] = "Copying standard outputs..."
        copy_outputs_to_job_folder(job_id)
        
        # 8. Generate professional visualizations (if requested)
        professional_files = {}
        if params.get('generate_professional_viz', True):
            jobs_db[job_id]["progress"] = 70
            jobs_db[job_id]["message"] = "Generating professional visualizations..."
            
            professional_files = generate_professional_visualizations(job_id, params)
            
            if professional_files:
                jobs_db[job_id]["professional_files"] = professional_files
                print(f"✅ Professional viz: {list(professional_files.keys())}")
            else:
                print(f"⚠️  Professional viz generation returned empty")
        
        # 9. Generate GEE enhanced (if requested)
        gee_files = {}
        if params.get('use_gee_enhanced', False):
            jobs_db[job_id]["progress"] = 85
            jobs_db[job_id]["message"] = "Generating GEE enhanced visualization..."
            
            gee_files = run_gee_enhanced_analysis(params, job_id)
            
            if gee_files:
                jobs_db[job_id]["gee_enhanced_files"] = gee_files
                print(f"✅ GEE enhanced: {list(gee_files.keys())}")
            else:
                print(f"⚠️  GEE enhanced generation returned empty")
        
        # 10. Convert results to zones
        jobs_db[job_id]["progress"] = 92
        jobs_db[job_id]["message"] = "Generating zone data..."
        zones = convert_results_to_zones(results, params)
        jobs_db[job_id]["zones"] = zones
        
        # 11. Collect all output files
        jobs_db[job_id]["progress"] = 95
        jobs_db[job_id]["message"] = "Finalizing outputs..."
        output_files = collect_output_files(job_id)
        
        # 12. Mark complete
        jobs_db[job_id]["status"] = "completed"
        jobs_db[job_id]["progress"] = 100
        jobs_db[job_id]["message"] = "Analysis complete"
        jobs_db[job_id]["files"] = output_files
        jobs_db[job_id]["completed_at"] = datetime.utcnow().isoformat()
        
        print(f"\n{'='*70}")
        print(f"✅ Job {job_id}: COMPLETE")
        print(f"📊 Zones: {len(zones)}")
        print(f"📝 Files: {list(output_files.keys())}")
        print(f"{'='*70}\n")
        
    except Exception as e:
        print(f"\n{'='*70}")
        print(f"❌ Job {job_id}: FAILED")
        print(f"💥 Error: {e}")
        print(f"{'='*70}")
        print(traceback.format_exc())
        
        jobs_db[job_id]["status"] = "failed"
        jobs_db[job_id]["progress"] = 0
        jobs_db[job_id]["message"] = f"Analysis failed: {str(e)}"
        jobs_db[job_id]["error"] = str(e)
        jobs_db[job_id]["completed_at"] = datetime.utcnow().isoformat()


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def create_professional_figure(img_before, img_after, change_mask, start_date, end_date, classification_results):
    """Create main professional figure"""
    import cv2
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    
    h = min(img_before.shape[0], img_after.shape[0], change_mask.shape[0])
    w = min(img_before.shape[1], img_after.shape[1], change_mask.shape[1])
    
    img_before = cv2.resize(img_before, (w, h))
    img_after = cv2.resize(img_after, (w, h))
    change_mask_resized = cv2.resize(change_mask.astype(np.uint8), (w, h))
    
    fig = plt.figure(figsize=(20, 11), facecolor='white')
    gs = fig.add_gridspec(3, 3, height_ratios=[0.5, 3, 0.8], 
                         width_ratios=[1, 1, 1],
                         hspace=0.15, wspace=0.08,
                         left=0.05, right=0.95, top=0.92, bottom=0.08)
    
    # Header
    ax_header = fig.add_subplot(gs[0, :])
    ax_header.axis('off')
    ax_header.set_xlim(0, 1)
    ax_header.set_ylim(0, 1)
    ax_header.text(0.5, 0.7, 'UrbanEye Encroachment Detection System',
                   ha='center', va='center',
                   fontsize=24, fontweight='bold', color='#1f2937')
    
    date_range = f'{format_date(start_date)} → {format_date(end_date)}'
    ax_header.text(0.5, 0.3, date_range, ha='center', va='center',
                   fontsize=14, color='#6b7280')
    
    # Classification badge
    if classification_results:
        classification = classification_results.get('classification', 'UNKNOWN')
        confidence = classification_results.get('confidence', 0) * 100
        severity = classification_results.get('severity', 'MEDIUM')
        
        badge_color = {'HIGH': '#dc2626', 'MEDIUM': '#f59e0b', 'LOW': '#10b981'}.get(severity, '#6b7280')
        class_text = f'{classification} ({confidence:.0f}%)'
        
        ax_header.text(0.85, 0.5, class_text, ha='center', va='center',
                       fontsize=12, fontweight='bold', color='white',
                       bbox=dict(boxstyle='round,pad=0.5', facecolor=badge_color, alpha=0.9))
    
    # Before panel
    ax_before = fig.add_subplot(gs[1, 0])
    ax_before.imshow(img_before)
    ax_before.set_title('T₀ (Before)', fontsize=16, fontweight='bold', pad=15)
    ax_before.text(0.02, 0.98, format_date(start_date), transform=ax_before.transAxes,
                   fontsize=12, color='white', weight='bold', verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='black', alpha=0.7))
    ax_before.axis('off')
    
    # After panel
    ax_after = fig.add_subplot(gs[1, 1])
    ax_after.imshow(img_after)
    ax_after.set_title('T₁ (After)', fontsize=16, fontweight='bold', pad=15)
    ax_after.text(0.02, 0.98, format_date(end_date), transform=ax_after.transAxes,
                  fontsize=12, color='white', weight='bold', verticalalignment='top',
                  bbox=dict(boxstyle='round', facecolor='black', alpha=0.7))
    ax_after.axis('off')
    
    # Changes panel
    ax_changes = fig.add_subplot(gs[1, 2])
    overlay = create_change_overlay(img_after, change_mask_resized)
    ax_changes.imshow(overlay)
    ax_changes.set_title('Changes Detected', fontsize=16, fontweight='bold', color='#dc2626', pad=15)
    
    change_pct = (np.sum(change_mask_resized > 0) / change_mask_resized.size) * 100
    ax_changes.text(0.02, 0.98, f'Change: {change_pct:.2f}%', transform=ax_changes.transAxes,
                    fontsize=14, color='white', weight='bold', verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='#dc2626', alpha=0.9))
    ax_changes.axis('off')
    
    # Statistics
    ax_stats = fig.add_subplot(gs[2, :])
    ax_stats.axis('off')
    ax_stats.set_xlim(0, 1)
    ax_stats.set_ylim(0, 1)
    ax_stats.add_patch(mpatches.Rectangle((0, 0), 1, 1, facecolor='#f3f4f6', edgecolor='#d1d5db', linewidth=2))
    
    total_pixels = change_mask_resized.size
    changed_pixels = np.sum(change_mask_resized > 0)
    
    ax_stats.text(0.15, 0.7, 'Total Pixels', ha='center', fontsize=10, color='#6b7280')
    ax_stats.text(0.15, 0.3, f'{total_pixels:,}', ha='center', fontsize=13, fontweight='bold', color='#1f2937')
    
    ax_stats.text(0.35, 0.7, 'Changed Pixels', ha='center', fontsize=10, color='#6b7280')
    ax_stats.text(0.35, 0.3, f'{changed_pixels:,}', ha='center', fontsize=13, fontweight='bold', color='#1f2937')
    
    ax_stats.text(0.55, 0.7, 'Change %', ha='center', fontsize=10, color='#6b7280')
    ax_stats.text(0.55, 0.3, f'{change_pct:.2f}%', ha='center', fontsize=13, fontweight='bold', color='#1f2937')
    
    if classification_results and 'statistics' in classification_results:
        stats = classification_results['statistics']
        ax_stats.text(0.75, 0.7, 'Area (km²)', ha='center', fontsize=10, color='#6b7280')
        ax_stats.text(0.75, 0.3, f"{stats.get('area_km2', 0):.2f}", ha='center', fontsize=13, fontweight='bold', color='#1f2937')
    
    return fig


def create_heatmap(img_after, change_mask, start_date, end_date):
    """Create heatmap"""
    import matplotlib.pyplot as plt
    import cv2
    
    h, w = change_mask.shape[:2]
    img_resized = cv2.resize(img_after, (w, h))
    
    fig, ax = plt.subplots(figsize=(12, 10), facecolor='white')
    ax.imshow(img_resized, alpha=0.7)
    
    heatmap = change_mask.astype(float)
    im = ax.imshow(heatmap, cmap='hot', alpha=0.6, vmin=0, vmax=1)
    
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Change Intensity', rotation=270, labelpad=20, fontsize=12)
    
    ax.set_title(f'Change Detection Heatmap\n{format_date(start_date)} → {format_date(end_date)}',
                fontsize=16, fontweight='bold', pad=20)
    ax.axis('off')
    
    return fig


def create_change_overlay(img_base, change_mask):
    """Create overlay"""
    import cv2
    
    overlay = img_base.copy()
    
    kernel = np.ones((3,3), np.uint8)
    change_mask_clean = cv2.morphologyEx(change_mask, cv2.MORPH_CLOSE, kernel)
    change_mask_clean = cv2.morphologyEx(change_mask_clean, cv2.MORPH_OPEN, kernel)
    
    change_overlay = np.zeros_like(overlay)
    change_overlay[change_mask_clean > 0] = [220, 38, 38]
    
    kernel_dilate = np.ones((5,5), np.uint8)
    dilated = cv2.dilate(change_mask_clean, kernel_dilate, iterations=2)
    border = (dilated > 0) & (change_mask_clean == 0)
    change_overlay[border] = [251, 191, 36]
    
    alpha = 0.6
    result = cv2.addWeighted(overlay, 1-alpha, change_overlay, alpha, 0)
    
    return result


def format_date(date_str):
    """Format date"""
    try:
        date_obj = datetime.strptime(date_str, "%Y-%m-%d")
        return date_obj.strftime("%B %d, %Y")
    except:
        return date_str


def copy_outputs_to_job_folder(job_id: str):
    """Copy outputs"""
    source_dir = Path("outputs")
    dest_dir = Path("outputs") / job_id
    dest_dir.mkdir(parents=True, exist_ok=True)
    
    files_to_copy = [
        "change_map.png",
        "classification_results.json",
        "classification_report.txt",
        "report.txt"
    ]
    
    for filename in files_to_copy:
        src = source_dir / filename
        if src.exists():
            dst = dest_dir / filename
            shutil.copy2(src, dst)


def collect_output_files(job_id: str) -> Dict[str, str]:
    """
    ✅ FIXED: Returns a 'hero_image' key to prioritize professional viz.
    Frontend should use 'hero_image' for the main display.
    """
    output_dir = Path("outputs") / job_id
    files = {}
    
    file_mappings = {
        'change_map': 'change_map.png',
        'classification_results': 'classification_results.json',
        'classification_report': 'classification_report.txt',
        'report': 'report.txt',
        'gee_enhanced_visualization': 'gee_enhanced_detailed_analysis.png',
        'gee_enhanced_analysis': 'gee_enhanced_analysis.json',
        'professional_visualization': 'professional_visualization.png',
        'change_heatmap': 'change_heatmap.png'
    }
    
    for key, filename in file_mappings.items():
        filepath = output_dir / filename
        if filepath.exists():
            files[key] = f"/api/file/{job_id}/{filename}"
    
    # 🔧 NEW: Logic to determine the "Hero Image" (The one that should be displayed)
    # If professional viz exists, that is the hero. Else, change_map.
    if 'professional_visualization' in files:
        files['hero_image'] = files['professional_visualization']
        files['hero_type'] = 'professional'
        print(f"✅ Hero Image set to: Professional Visualization")
    elif 'change_map' in files:
        files['hero_image'] = files['change_map']
        files['hero_type'] = 'standard'
        print(f"✅ Hero Image set to: Change Map")
    else:
        files['hero_image'] = None
        files['hero_type'] = 'none'

    return files


def convert_results_to_zones(results: Dict[str, Any], params: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Convert results"""
    zones = []
    
    # Added safety check here too, just in case
    if results is None:
        print("⚠️  convert_results_to_zones called with None results")
        return []

    classification = results.get('classification', 'UNKNOWN')
    severity = results.get('severity', 'LOW')
    confidence = results.get('confidence', 0.5)
    stats = results.get('statistics', {})
    
    lat_min, lon_min = params['lat_min'], params['lon_min']
    lat_max, lon_max = params['lat_max'], params['lon_max']
    center_lat = (lat_min + lat_max) / 2
    center_lon = (lon_min + lon_max) / 2
    
    zone = {
        "id": 1,
        "name": f"{params['zone_name']} - {classification}",
        "geometry": {
            "type": "Polygon",
            "coordinates": [[
                [lon_min, lat_min],
                [lon_max, lat_min],
                [lon_max, lat_max],
                [lon_min, lat_max],
                [lon_min, lat_min]
            ]]
        },
        "classification": classification.lower().replace(' ', '_'),
        "confidence": confidence,
        "severity": severity,
        "change_area_px": stats.get('changed_pixels', 0),
        "change_percentage": stats.get('change_percentage', 0.0),
        "center": [center_lat, center_lon],
        "building_count": stats.get('building_count', 0),
        "building_density": stats.get('building_density_per_km2', 0.0),
        "area_km2": stats.get('area_km2', 0.0),
        "reason": results.get('reason', ''),
        "date_range": results.get('date_range', {})
    }
    
    zones.append(zone)
    return zones


# ============================================================================
# API ENDPOINTS
# ============================================================================

@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={
            "detail": exc.errors(),
            "message": "Invalid request parameters"
        }
    )


@app.exception_handler(Exception)
async def global_error_handler(request: Request, exc: Exception):
    print(f"💥 GLOBAL ERROR: {exc}\n{traceback.format_exc()}")
    return JSONResponse(
        status_code=500,
        content={"detail": f"Internal server error: {str(exc)}"}
    )


@app.get("/")
async def root():
    return {
        "service": "UrbanEye ML Service",
        "version": "2.6.1",
        "status": "🚀 READY",
        "features": [
            "✅ Job-isolated image processing",
            "✅ Fresh image download per job (Fixed caching)",
            "✅ Robust error handling for missing satellite data",
            "✅ Professional publication-quality visualizations",
            "✅ GEE building validation",
            "✅ Proper file separation per job",
            "✅ Hero image logic for frontend display"
        ]
    }


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "active_jobs": len([j for j in jobs_db.values() if j['status'] == 'processing']),
        "total_jobs": len(jobs_db),
        "output_dir_exists": Path("outputs").exists(),
        "raw_dir_exists": Path("data/raw").exists()
    }


@app.post("/api/analyze-zone", response_model=JobResponse)
async def analyze_zone(request: AnalysisRequest, background_tasks: BackgroundTasks):
    try:
        job_id = str(uuid.uuid4())
        
        # Set default dates if not provided
        if not request.start_date:
            request.start_date = (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d")
        if not request.end_date:
            request.end_date = datetime.now().strftime("%Y-%m-%d")
        
        # Validate dates
        try:
            start = datetime.strptime(request.start_date, "%Y-%m-%d")
            end = datetime.strptime(request.end_date, "%Y-%m-%d")
            
            if end <= start:
                raise HTTPException(
                    status_code=400,
                    detail="end_date must be after start_date"
                )
            if (end - start).days < 30:
                raise HTTPException(
                    status_code=400,
                    detail="Date range must be at least 30 days"
                )
        except ValueError:
            raise HTTPException(
                status_code=400,
                detail="Invalid date format. Use YYYY-MM-DD"
            )
        
        # Validate coordinates
        if request.lat_max <= request.lat_min:
            raise HTTPException(
                status_code=400,
                detail="lat_max must be greater than lat_min"
            )
        if request.lon_max <= request.lon_min:
            raise HTTPException(
                status_code=400,
                detail="lon_max must be greater than lon_min"
            )
        
        # Check area size
        lat_diff = abs(request.lat_max - request.lat_min)
        lon_diff = abs(request.lon_max - request.lon_min)
        if lat_diff > 0.5 or lon_diff > 0.5:
            raise HTTPException(
                status_code=400,
                detail="Area too large. Maximum 0.5° x 0.5°"
            )
        
        # Create job entry
        jobs_db[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "progress": 0,
            "message": "Job queued for processing",
            "zones": None,
            "error": None,
            "files": None,
            "created_at": datetime.utcnow().isoformat(),
            "completed_at": None,
            "params": request.dict()
        }
        
        print(f"\n{'='*70}")
        print(f"📝 Job {job_id}: Created")
        print(f"   Zone: {request.zone_name}")
        print(f"   Coords: ({request.lat_min}, {request.lon_min}) → ({request.lat_max}, {request.lon_max})")
        print(f"   Date: {request.start_date} → {request.end_date}")
        print(f"   Options:")
        print(f"     - Enhance Images: {request.enhance_images}")
        print(f"     - Use GEE: {request.use_gee}")
        print(f"     - GEE Enhanced: {request.use_gee_enhanced}")
        print(f"     - Professional Viz: {request.generate_professional_viz}")
        print(f"{'='*70}\n")
        
        # Run pipeline in background
        loop = asyncio.get_event_loop()
        loop.run_in_executor(executor, run_ml_pipeline, job_id, request.dict())
        
        return JobResponse(
            job_id=job_id,
            status="queued",
            message="Analysis job submitted. Images isolated per job."
        )
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"💥 Error creating job: {e}\n{traceback.format_exc()}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to create job: {str(e)}"
        )


@app.get("/api/job/{job_id}", response_model=JobStatusResponse)
async def get_job_status(job_id: str):
    """Get status of a specific job"""
    if job_id not in jobs_db:
        raise HTTPException(status_code=404, detail="Job not found")
    
    job = jobs_db[job_id]
    return JobStatusResponse(**{k: job[k] for k in JobStatusResponse.__fields__})


@app.get("/api/file/{job_id}/{filename}")
async def get_output_file(job_id: str, filename: str):
    """Retrieve a specific output file for a job"""
    output_dir = Path("outputs") / job_id
    filepath = output_dir / filename
    
    if not filepath.exists():
        raise HTTPException(
            status_code=404,
            detail=f"File not found: {filename}"
        )
    
    # Determine media type
    media_type_map = {
        '.png': 'image/png',
        '.jpg': 'image/jpeg',
        '.jpeg': 'image/jpeg',
        '.json': 'application/json',
        '.txt': 'text/plain'
    }
    media_type = media_type_map.get(filepath.suffix, 'application/octet-stream')
    
    return FileResponse(
        filepath,
        media_type=media_type,
        filename=filename
    )


@app.get("/api/jobs")
async def list_jobs(limit: int = 50, status: Optional[str] = None):
    """List all jobs with optional filtering"""
    jobs = list(jobs_db.values())
    
    # Filter by status if provided
    if status:
        jobs = [j for j in jobs if j["status"] == status]
    
    # Sort by creation time (newest first)
    jobs.sort(key=lambda x: x["created_at"], reverse=True)
    
    return {
        "total": len(jobs),
        "jobs": jobs[:limit]
    }


@app.delete("/api/job/{job_id}")
async def delete_job(job_id: str):
    """Delete a job and all its associated files"""
    if job_id not in jobs_db:
        raise HTTPException(status_code=404, detail="Job not found")
    
    # Delete output directory
    job_output_dir = Path("outputs") / job_id
    if job_output_dir.exists():
        shutil.rmtree(job_output_dir)
        print(f"🗑️  Deleted output directory: {job_output_dir}")
    
    # Delete raw images directory
    job_raw_dir = Path("data/raw") / job_id
    if job_raw_dir.exists():
        shutil.rmtree(job_raw_dir)
        print(f"🗑️  Deleted raw images: {job_raw_dir}")
    
    # Remove from database
    del jobs_db[job_id]
    
    return {
        "message": f"Job {job_id} and all associated files deleted successfully"
    }


@app.on_event("startup")
async def startup_event():
    """Initialize service on startup"""
    print("=" * 70)
    print("🚀 UrbanEye ML Service v2.6.1 - STARTING")
    print("=" * 70)
    print("✅ Job-isolated image processing enabled")
    print("✅ Fresh image download per job (Fixed caching)")
    print("✅ Robust error handling for missing satellite data")
    print("✅ Professional visualization per-job enabled")
    print("✅ Proper error handling and fallbacks")
    print("=" * 70)
    
    # Create necessary directories
    Path("outputs").mkdir(exist_ok=True)
    Path("data/raw").mkdir(parents=True, exist_ok=True)
    
    print("✅ Directories initialized")
    print("=" * 70)


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    print("\n" + "=" * 70)
    print("🛑 Shutting down UrbanEye ML Service...")
    print("=" * 70)
    
    # Wait for all executor tasks to complete
    executor.shutdown(wait=True)
    
    print("✅ All tasks completed")
    print("✅ Cleanup complete")
    print("=" * 70)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8001,
        reload=True,
        log_level="info"
    )
