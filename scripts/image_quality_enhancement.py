"""
Enhanced Image Quality Module for UrbanEye
Provides high-quality image enhancement and professional visualization generation
"""

import cv2
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from typing import Tuple, Optional
from PIL import Image, ImageEnhance, ImageFilter


# ============================================================================
# ADVANCED IMAGE ENHANCEMENT
# ============================================================================

class ImageQualityEnhancer:
    """Advanced image quality enhancement for satellite imagery"""
    
    @staticmethod
    def enhance_satellite_image(img: np.ndarray, method: str = "advanced") -> np.ndarray:
        """
        Comprehensive satellite image enhancement
        
        Args:
            img: Input image (BGR format)
            method: 'basic', 'advanced', or 'ultra'
        
        Returns:
            Enhanced image
        """
        if method == "basic":
            return ImageQualityEnhancer._basic_enhancement(img)
        elif method == "advanced":
            return ImageQualityEnhancer._advanced_enhancement(img)
        elif method == "ultra":
            return ImageQualityEnhancer._ultra_enhancement(img)
        else:
            return img
    
    @staticmethod
    def _basic_enhancement(img: np.ndarray) -> np.ndarray:
        """Basic enhancement: contrast and sharpening"""
        # Convert to LAB color space
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        # Apply CLAHE to L channel
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        
        # Merge and convert back
        lab = cv2.merge([l, a, b])
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        
        # Sharpen
        kernel = np.array([[-1, -1, -1],
                          [-1,  9, -1],
                          [-1, -1, -1]])
        enhanced = cv2.filter2D(enhanced, -1, kernel)
        
        return enhanced
    
    @staticmethod
    def _advanced_enhancement(img: np.ndarray) -> np.ndarray:
        """Advanced enhancement: multi-step processing"""
        # Step 1: Denoise
        denoised = cv2.fastNlMeansDenoisingColored(img, None, 10, 10, 7, 21)
        
        # Step 2: LAB enhancement
        lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        # CLAHE on L channel
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        
        # Enhance A and B channels slightly
        a = cv2.convertScaleAbs(a, alpha=1.1, beta=0)
        b = cv2.convertScaleAbs(b, alpha=1.1, beta=0)
        
        lab = cv2.merge([l, a, b])
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        
        # Step 3: Unsharp masking
        gaussian = cv2.GaussianBlur(enhanced, (0, 0), 2.0)
        enhanced = cv2.addWeighted(enhanced, 1.5, gaussian, -0.5, 0)
        
        # Step 4: Gamma correction
        gamma = 1.2
        inv_gamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** inv_gamma) * 255
                         for i in np.arange(0, 256)]).astype("uint8")
        enhanced = cv2.LUT(enhanced, table)
        
        return enhanced
    
    @staticmethod
    def _ultra_enhancement(img: np.ndarray) -> np.ndarray:
        """Ultra enhancement: maximum quality with PIL"""
        # Convert to PIL
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)
        
        # Step 1: Enhance sharpness
        enhancer = ImageEnhance.Sharpness(pil_img)
        pil_img = enhancer.enhance(2.0)
        
        # Step 2: Enhance contrast
        enhancer = ImageEnhance.Contrast(pil_img)
        pil_img = enhancer.enhance(1.3)
        
        # Step 3: Enhance color
        enhancer = ImageEnhance.Color(pil_img)
        pil_img = enhancer.enhance(1.2)
        
        # Step 4: Edge enhancement
        pil_img = pil_img.filter(ImageFilter.EDGE_ENHANCE_MORE)
        
        # Convert back to OpenCV
        img_array = np.array(pil_img)
        enhanced = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        
        # Additional OpenCV processing
        lab = cv2.cvtColor(enhanced, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        
        lab = cv2.merge([l, a, b])
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        
        return enhanced
    
    @staticmethod
    def super_resolution(img: np.ndarray, scale_factor: int = 2) -> np.ndarray:
        """
        Apply super-resolution to upscale image quality
        Uses bicubic interpolation with additional sharpening
        """
        h, w = img.shape[:2]
        new_size = (w * scale_factor, h * scale_factor)
        
        # Bicubic upscaling
        upscaled = cv2.resize(img, new_size, interpolation=cv2.INTER_CUBIC)
        
        # Sharpen after upscaling
        kernel = np.array([
            [0, -1, 0],
            [-1, 5, -1],
            [0, -1, 0]
        ])
        sharpened = cv2.filter2D(upscaled, -1, kernel)
        
        return sharpened
    
    @staticmethod
    def histogram_matching(source: np.ndarray, reference: np.ndarray) -> np.ndarray:
        """
        Match histogram of source image to reference image
        Useful for consistent visualization
        """
        # Convert to LAB
        source_lab = cv2.cvtColor(source, cv2.COLOR_BGR2LAB)
        reference_lab = cv2.cvtColor(reference, cv2.COLOR_BGR2LAB)
        
        # Match histograms for each channel
        matched_channels = []
        for i in range(3):
            source_channel = source_lab[:, :, i]
            reference_channel = reference_lab[:, :, i]
            
            matched = ImageQualityEnhancer._match_histograms(
                source_channel, reference_channel
            )
            matched_channels.append(matched)
        
        matched_lab = cv2.merge(matched_channels)
        matched = cv2.cvtColor(matched_lab, cv2.COLOR_LAB2BGR)
        
        return matched
    
    @staticmethod
    def _match_histograms(source: np.ndarray, reference: np.ndarray) -> np.ndarray:
        """Match histogram of single channel"""
        # Calculate histograms
        s_values, s_counts = np.unique(source.ravel(), return_counts=True)
        t_values, t_counts = np.unique(reference.ravel(), return_counts=True)
        
        # Calculate CDFs
        s_quantiles = np.cumsum(s_counts).astype(np.float64)
        s_quantiles /= s_quantiles[-1]
        t_quantiles = np.cumsum(t_counts).astype(np.float64)
        t_quantiles /= t_quantiles[-1]
        
        # Interpolate
        interp_t_values = np.interp(s_quantiles, t_quantiles, t_values)
        
        return interp_t_values[np.searchsorted(s_values, source.ravel())].reshape(source.shape)


# ============================================================================
# HIGH-QUALITY VISUALIZATION GENERATOR
# ============================================================================

class HighQualityVisualizer:
    """Generate ultra-high-quality professional visualizations"""
    
    def __init__(self, dpi: int = 300, style: str = "professional"):
        """
        Initialize visualizer
        
        Args:
            dpi: Resolution (300 for print, 150 for web, 600 for ultra)
            style: 'professional', 'presentation', or 'publication'
        """
        self.dpi = dpi
        self.style = style
        
        # Set matplotlib to use high-quality settings
        plt.rcParams['figure.dpi'] = dpi
        plt.rcParams['savefig.dpi'] = dpi
        plt.rcParams['font.family'] = 'sans-serif'
        plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
        plt.rcParams['font.size'] = 10
        plt.rcParams['axes.linewidth'] = 1.5
        plt.rcParams['axes.edgecolor'] = '#333333'
        plt.rcParams['xtick.major.width'] = 1.5
        plt.rcParams['ytick.major.width'] = 1.5
        
    def create_publication_quality_figure(
        self,
        img_before: np.ndarray,
        img_after: np.ndarray,
        change_mask: np.ndarray,
        start_date: str,
        end_date: str,
        classification_results: Optional[dict] = None,
        enhance_images: bool = True
    ) -> plt.Figure:
        """
        Create publication-quality figure with enhanced images
        """
        # Enhance images if requested
        if enhance_images:
            enhancer = ImageQualityEnhancer()
            img_before = enhancer.enhance_satellite_image(
                cv2.cvtColor(img_before, cv2.COLOR_RGB2BGR), 
                method="advanced"
            )
            img_before = cv2.cvtColor(img_before, cv2.COLOR_BGR2RGB)
            
            img_after = enhancer.enhance_satellite_image(
                cv2.cvtColor(img_after, cv2.COLOR_RGB2BGR),
                method="advanced"
            )
            img_after = cv2.cvtColor(img_after, cv2.COLOR_BGR2RGB)
        
        # Ensure consistent sizes
        h = min(img_before.shape[0], img_after.shape[0], change_mask.shape[0])
        w = min(img_before.shape[1], img_after.shape[1], change_mask.shape[1])
        
        img_before = cv2.resize(img_before, (w, h), interpolation=cv2.INTER_LANCZOS4)
        img_after = cv2.resize(img_after, (w, h), interpolation=cv2.INTER_LANCZOS4)
        change_mask_resized = cv2.resize(
            change_mask.astype(np.uint8), (w, h),
            interpolation=cv2.INTER_NEAREST
        )
        
        # Create figure with optimal settings
        fig = plt.figure(figsize=(24, 13), facecolor='white', dpi=self.dpi)
        gs = fig.add_gridspec(
            3, 3,
            height_ratios=[0.5, 3, 1],
            width_ratios=[1, 1, 1],
            hspace=0.12, wspace=0.06,
            left=0.04, right=0.96, top=0.94, bottom=0.06
        )
        
        # === HEADER ===
        ax_header = fig.add_subplot(gs[0, :])
        ax_header.axis('off')
        ax_header.set_xlim(0, 1)
        ax_header.set_ylim(0, 1)
        
        # Main title with shadow effect
        ax_header.text(
            0.5, 0.65, 'UrbanEye Encroachment Detection System',
            ha='center', va='center',
            fontsize=28, fontweight='bold', color='#1a1a1a',
            fontfamily='sans-serif'
        )
        
        # Subtitle
        date_range = f'{self._format_date(start_date)} → {self._format_date(end_date)}'
        ax_header.text(
            0.5, 0.25, date_range,
            ha='center', va='center',
            fontsize=16, color='#4a5568',
            fontfamily='sans-serif'
        )
        
        # Classification badge
        if classification_results:
            self._add_classification_badge(ax_header, classification_results)
        
        # === BEFORE IMAGE ===
        ax_before = fig.add_subplot(gs[1, 0])
        ax_before.imshow(img_before, interpolation='bilinear')
        ax_before.set_title(
            'T₀ (Before)',
            fontsize=18, fontweight='bold', pad=20,
            color='#2d3748'
        )
        
        # Date label
        ax_before.text(
            0.03, 0.97, self._format_date(start_date),
            transform=ax_before.transAxes,
            fontsize=13, color='white', weight='bold',
            verticalalignment='top',
            bbox=dict(
                boxstyle='round,pad=0.6',
                facecolor='black',
                alpha=0.75,
                edgecolor='none'
            )
        )
        ax_before.axis('off')
        
        # === AFTER IMAGE ===
        ax_after = fig.add_subplot(gs[1, 1])
        ax_after.imshow(img_after, interpolation='bilinear')
        ax_after.set_title(
            'T₁ (After)',
            fontsize=18, fontweight='bold', pad=20,
            color='#2d3748'
        )
        
        # Date label
        ax_after.text(
            0.03, 0.97, self._format_date(end_date),
            transform=ax_after.transAxes,
            fontsize=13, color='white', weight='bold',
            verticalalignment='top',
            bbox=dict(
                boxstyle='round,pad=0.6',
                facecolor='black',
                alpha=0.75,
                edgecolor='none'
            )
        )
        ax_after.axis('off')
        
        # === CHANGES IMAGE ===
        ax_changes = fig.add_subplot(gs[1, 2])
        overlay = self._create_high_quality_overlay(img_after, change_mask_resized)
        ax_changes.imshow(overlay, interpolation='bilinear')
        ax_changes.set_title(
            'Changes Detected',
            fontsize=18, fontweight='bold', pad=20,
            color='#c53030'
        )
        
        # Change percentage
        change_pct = (np.sum(change_mask_resized > 0) / change_mask_resized.size) * 100
        ax_changes.text(
            0.03, 0.97, f'Change: {change_pct:.2f}%',
            transform=ax_changes.transAxes,
            fontsize=14, color='white', weight='bold',
            verticalalignment='top',
            bbox=dict(
                boxstyle='round,pad=0.6',
                facecolor='#c53030',
                alpha=0.9,
                edgecolor='none'
            )
        )
        ax_changes.axis('off')
        
        # === STATISTICS PANEL ===
        ax_stats = fig.add_subplot(gs[2, :])
        self._create_statistics_panel(
            ax_stats, change_mask_resized, classification_results
        )
        
        return fig
    
    def create_high_quality_heatmap(
        self,
        img_base: np.ndarray,
        change_mask: np.ndarray,
        start_date: str,
        end_date: str,
        enhance_image: bool = True
    ) -> plt.Figure:
        """Create high-quality heatmap visualization"""
        
        # Enhance base image
        if enhance_image:
            enhancer = ImageQualityEnhancer()
            img_base = enhancer.enhance_satellite_image(
                cv2.cvtColor(img_base, cv2.COLOR_RGB2BGR),
                method="advanced"
            )
            img_base = cv2.cvtColor(img_base, cv2.COLOR_BGR2RGB)
        
        # Resize consistently
        h, w = change_mask.shape[:2]
        img_resized = cv2.resize(img_base, (w, h), interpolation=cv2.INTER_LANCZOS4)
        
        # Create figure
        fig, ax = plt.subplots(figsize=(14, 12), facecolor='white', dpi=self.dpi)
        
        # Base image
        ax.imshow(img_resized, alpha=0.65, interpolation='bilinear')
        
        # Smooth heatmap
        heatmap = cv2.GaussianBlur(change_mask.astype(float), (5, 5), 0)
        
        # Apply colormap
        im = ax.imshow(
            heatmap,
            cmap='hot',
            alpha=0.7,
            vmin=0, vmax=1,
            interpolation='bilinear'
        )
        
        # High-quality colorbar
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label(
            'Change Intensity',
            rotation=270,
            labelpad=25,
            fontsize=14,
            fontweight='bold'
        )
        cbar.ax.tick_params(labelsize=12)
        
        # Title
        ax.set_title(
            f'Change Detection Heatmap\n{self._format_date(start_date)} → {self._format_date(end_date)}',
            fontsize=20,
            fontweight='bold',
            pad=25,
            color='#1a1a1a'
        )
        ax.axis('off')
        
        plt.tight_layout()
        return fig
    
    def _create_high_quality_overlay(
        self,
        img_base: np.ndarray,
        change_mask: np.ndarray
    ) -> np.ndarray:
        """Create high-quality change overlay with anti-aliasing"""
        
        overlay = img_base.copy()
        
        # Smooth mask slightly for better visualization
        change_mask_smooth = cv2.GaussianBlur(
            change_mask.astype(float), (3, 3), 0
        )
        change_mask_binary = (change_mask_smooth > 0.5).astype(np.uint8)
        
        # Morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        change_mask_clean = cv2.morphologyEx(
            change_mask_binary, cv2.MORPH_CLOSE, kernel, iterations=2
        )
        change_mask_clean = cv2.morphologyEx(
            change_mask_clean, cv2.MORPH_OPEN, kernel, iterations=1
        )
        
        # Create colored overlay
        change_overlay = np.zeros_like(overlay)
        change_overlay[change_mask_clean > 0] = [220, 38, 38]  # Red
        
        # Create border
        kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        dilated = cv2.dilate(change_mask_clean, kernel_dilate, iterations=2)
        border = (dilated > 0) & (change_mask_clean == 0)
        change_overlay[border] = [251, 191, 36]  # Yellow
        
        # Blend with anti-aliasing
        alpha = 0.65
        
        # Create smooth alpha mask
        alpha_mask = change_mask_smooth * alpha
        alpha_mask = np.stack([alpha_mask] * 3, axis=2)
        
        result = cv2.addWeighted(overlay, 1 - alpha, change_overlay, alpha, 0)
        
        return result
    
    def _add_classification_badge(
        self,
        ax: plt.Axes,
        classification_results: dict
    ):
        """Add classification badge to header"""
        classification = classification_results.get('classification', 'UNKNOWN')
        confidence = classification_results.get('confidence', 0) * 100
        severity = classification_results.get('severity', 'MEDIUM')
        
        # Color scheme
        severity_colors = {
            'HIGH': '#dc2626',
            'MEDIUM': '#f59e0b',
            'LOW': '#10b981',
            'CRITICAL': '#7f1d1d'
        }
        badge_color = severity_colors.get(severity, '#6b7280')
        
        # Badge text
        class_text = f'{classification.replace("_", " ").title()}'
        confidence_text = f'{confidence:.1f}% confidence'
        
        # Main badge
        ax.text(
            0.88, 0.55, class_text,
            ha='center', va='center',
            fontsize=13, fontweight='bold',
            color='white',
            bbox=dict(
                boxstyle='round,pad=0.7',
                facecolor=badge_color,
                alpha=0.95,
                edgecolor='white',
                linewidth=2
            )
        )
        
        # Confidence sub-badge
        ax.text(
            0.88, 0.20, confidence_text,
            ha='center', va='center',
            fontsize=10,
            color='#4a5568'
        )
    
    def _create_statistics_panel(
        self,
        ax: plt.Axes,
        change_mask: np.ndarray,
        classification_results: Optional[dict]
    ):
        """Create enhanced statistics panel"""
        ax.axis('off')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        
        # Background with gradient effect
        from matplotlib.patches import Rectangle
        ax.add_patch(Rectangle(
            (0, 0), 1, 1,
            facecolor='#f7fafc',
            edgecolor='#cbd5e0',
            linewidth=2.5,
            zorder=0
        ))
        
        # Calculate statistics
        total_pixels = change_mask.size
        changed_pixels = np.sum(change_mask > 0)
        change_pct = (changed_pixels / total_pixels) * 100
        
        # Layout statistics
        stats = [
            ('Total Pixels', f'{total_pixels:,}', 0.12),
            ('Changed Pixels', f'{changed_pixels:,}', 0.28),
            ('Change %', f'{change_pct:.3f}%', 0.44),
        ]
        
        if classification_results and 'statistics' in classification_results:
            stats_data = classification_results['statistics']
            stats.append(('Area (km²)', f"{stats_data.get('area_km2', 0):.3f}", 0.60))
            stats.append(('Buildings', f"{stats_data.get('building_count', 0)}", 0.76))
        
        # Draw statistics
        for label, value, x_pos in stats:
            # Label
            ax.text(
                x_pos, 0.70, label,
                ha='center', fontsize=11,
                color='#4a5568',
                fontweight='500'
            )
            # Value
            ax.text(
                x_pos, 0.30, value,
                ha='center', fontsize=15,
                fontweight='bold',
                color='#1a202c'
            )
    
    @staticmethod
    def _format_date(date_str: str) -> str:
        """Format date string"""
        from datetime import datetime
        try:
            date_obj = datetime.strptime(date_str, "%Y-%m-%d")
            return date_obj.strftime("%B %d, %Y")
        except:
            return date_str
    
    def save_figure(
        self,
        fig: plt.Figure,
        filepath: Path,
        optimize: bool = True
    ):
        """
        Save figure with optimal quality settings
        
        Args:
            fig: Matplotlib figure
            filepath: Output path
            optimize: Apply PIL optimization
        """
        # Save with matplotlib
        fig.savefig(
            filepath,
            dpi=self.dpi,
            bbox_inches='tight',
            facecolor='white',
            edgecolor='none',
            pad_inches=0.1,
            format='png',
            metadata={'Software': 'UrbanEye ML v2.5'}
        )
        
        # Further optimize with PIL if requested
        if optimize:
            img = Image.open(filepath)
            img = img.convert('RGB')
            img.save(
                filepath,
                'PNG',
                optimize=True,
                quality=95
            )
        
        plt.close(fig)


# ============================================================================
# INTEGRATION FUNCTIONS
# ============================================================================

def generate_ultra_quality_visualizations(
    job_id: str,
    params: dict,
    t0_path: Path,
    t1_path: Path,
    change_mask: np.ndarray,
    classification_results: Optional[dict] = None
) -> dict:
    """
    Generate ultra-high-quality visualizations
    
    Args:
        job_id: Job identifier
        params: Job parameters
        t0_path: Path to before image
        t1_path: Path to after image
        change_mask: Change detection mask
        classification_results: Classification data
    
    Returns:
        Dictionary of generated file paths
    """
    print(f"\n{'='*70}")
    print(f"🎨 Generating ULTRA-QUALITY Visualizations for Job {job_id}")
    print(f"{'='*70}")
    
    # Load images
    img_t0 = cv2.imread(str(t0_path))
    img_t1 = cv2.imread(str(t1_path))
    
    if img_t0 is None or img_t1 is None:
        print("❌ Failed to load images")
        return {}
    
    # Convert to RGB
    img_before = cv2.cvtColor(img_t0, cv2.COLOR_BGR2RGB)
    img_after = cv2.cvtColor(img_t1, cv2.COLOR_BGR2RGB)
    
    # Output directory
    output_dir = Path("outputs") / job_id
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize visualizer (300 DPI for print quality)
    visualizer = HighQualityVisualizer(dpi=300, style="professional")
    
    generated_files = {}
    
    # 1. Main professional visualization
    print("1️⃣  Creating ultra-quality professional visualization...")
    fig = visualizer.create_publication_quality_figure(
        img_before, img_after, change_mask,
        params['start_date'], params['end_date'],
        classification_results,
        enhance_images=True
    )
    
    main_path = output_dir / "professional_visualization_hq.png"
    visualizer.save_figure(fig, main_path, optimize=True)
    generated_files['professional_visualization_hq'] = str(main_path)
    print(f"✅ Saved: {main_path} ({main_path.stat().st_size / 1024:.1f} KB)")
    
    # 2. High-quality heatmap
    print("2️⃣  Creating ultra-quality heatmap...")
    fig_heatmap = visualizer.create_high_quality_heatmap(
        img_after, change_mask,
        params['start_date'], params['end_date'],
        enhance_image=True
    )
    
    heatmap_path = output_dir / "change_heatmap_hq.png"
    visualizer.save_figure(fig_heatmap, heatmap_path, optimize=True)
    generated_files['change_heatmap_hq'] = str(heatmap_path)
    print(f"✅ Saved: {heatmap_path} ({heatmap_path.stat().st_size / 1024:.1f} KB)")
    
    print(f"\n✅ Ultra-quality visualizations complete!")
    print(f"   DPI: 300 (print quality)")
    print(f"   Enhancement: Advanced multi-stage")
    print(f"   Files: {len(generated_files)}")
    print(f"{'='*70}\n")
    
    return generated_files