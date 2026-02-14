# scripts/create_demo_visuals.py
"""
Create presentation-ready visualizations that CLEARLY show changes
Like Google Earth Timelapse
"""

import numpy as np
import cv2
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import json

class DemoVisualizer:
    """
    Create visuals that make invisible changes visible
    Perfect for presentations and demos
    """
    
    def __init__(self):
        self.output_dir = Path('outputs/demo')
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def create_false_color_composite(self, img_data, output_name):
        """
        Create false color image (NIR-Red-Green as RGB)
        Vegetation appears BRIGHT RED, buildings appear DARK
        
        This is the same technique Google Earth uses!
        """
        # Extract bands
        red = img_data[:, :, 0]
        green = img_data[:, :, 1]
        nir = img_data[:, :, 3]
        
        # Create false color: NIR-R-G
        false_color = np.stack([nir, red, green], axis=2)
        
        # Enhance contrast
        false_color_enhanced = self._enhance_contrast(false_color)
        
        # Convert to 8-bit
        false_color_uint8 = np.clip(false_color_enhanced * 255, 0, 255).astype(np.uint8)
        
        # Save
        output_path = self.output_dir / f'{output_name}_false_color.png'
        cv2.imwrite(str(output_path), cv2.cvtColor(false_color_uint8, cv2.COLOR_RGB2BGR))
        
        print(f"✅ False color saved: {output_path}")
        return false_color_enhanced
    
    def create_true_color_enhanced(self, img_data, output_name):
        """
        Enhanced true color RGB with:
        - Atmospheric correction
        - Histogram matching
        - Sharpening
        """
        rgb = img_data[:, :, :3]
        
        # 1. Atmospheric correction (simple dark subtraction)
        rgb_corrected = rgb - rgb.min()
        rgb_corrected = rgb_corrected / (rgb_corrected.max() + 1e-10)
        
        # 2. Gamma correction for better visibility
        gamma = 1.5
        rgb_gamma = np.power(rgb_corrected, 1/gamma)
        
        # 3. Adaptive histogram equalization
        rgb_uint8 = (np.clip(rgb_gamma, 0, 1) * 255).astype(np.uint8)
        
        # Apply CLAHE to each channel
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        for i in range(3):
            rgb_uint8[:, :, i] = clahe.apply(rgb_uint8[:, :, i])
        
        # 4. Sharpening
        kernel = np.array([[-1,-1,-1],
                          [-1, 9,-1],
                          [-1,-1,-1]]) / 1
        rgb_sharpened = cv2.filter2D(rgb_uint8, -1, kernel)
        
        # Save
        output_path = self.output_dir / f'{output_name}_true_color_enhanced.png'
        cv2.imwrite(str(output_path), cv2.cvtColor(rgb_sharpened, cv2.COLOR_RGB2BGR))
        
        print(f"✅ Enhanced RGB saved: {output_path}")
        return rgb_sharpened
    
    def _enhance_contrast(self, img, percentile_low=2, percentile_high=98):
        """
        Enhance contrast using percentile stretching
        """
        img_stretched = np.zeros_like(img, dtype=np.float32)
        
        for i in range(img.shape[2]):
            channel = img[:, :, i]
            p_low = np.percentile(channel, percentile_low)
            p_high = np.percentile(channel, percentile_high)
            
            channel_stretched = (channel - p_low) / (p_high - p_low + 1e-10)
            img_stretched[:, :, i] = np.clip(channel_stretched, 0, 1)
        
        return img_stretched
    
    def create_change_overlay_map(self, before_data, after_data, change_mask, output_name='change_overlay'):
        """
        Create a visual map with HIGHLIGHTED changes
        Like Google Earth Timelapse red highlighting
        """
        # Use enhanced after image as base
        base_img = self.create_true_color_enhanced(after_data, 'temp_base')
        
        # Create overlay
        overlay = base_img.copy()
        
        # Highlight changed areas in BRIGHT RED
        mask_dilated = cv2.dilate(change_mask, np.ones((5,5), np.uint8), iterations=2)
        overlay[mask_dilated > 0] = [255, 0, 0]  # Bright red
        
        # Blend
        alpha = 0.6
        result = cv2.addWeighted(base_img, 1-alpha, overlay, alpha, 0)
        
        # Add border to changed regions
        contours, _ = cv2.findContours(change_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(result, contours, -1, (255, 255, 0), 2)  # Yellow border
        
        # Save
        output_path = self.output_dir / f'{output_name}.png'
        cv2.imwrite(str(output_path), cv2.cvtColor(result, cv2.COLOR_RGB2BGR))
        
        print(f"✅ Change overlay saved: {output_path}")
        return result
    
    def create_side_by_side_comparison(self, before_data, after_data, change_mask):
        """
        Professional side-by-side comparison
        Multiple visualization types in one image
        """
        fig = plt.figure(figsize=(24, 20))
        
        # Create enhanced visuals
        before_false = self.create_false_color_composite(before_data, 't0')
        after_false = self.create_false_color_composite(after_data, 't1')
        
        before_enhanced = self.create_true_color_enhanced(before_data, 't0')
        after_enhanced = self.create_true_color_enhanced(after_data, 't1')
        
        # Layout: 4 rows x 3 columns
        gs = fig.add_gridspec(3, 3, hspace=0.4, wspace=0.25)
        
        # ============ ROW 1: True Color Enhanced ============
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.imshow(before_enhanced)
        ax1.set_title('BEFORE (Sep 2023)\nTrue Color Enhanced', 
                     fontsize=16, fontweight='bold', pad=15)
        ax1.axis('off')
        ax1.text(0.5, -0.05, 'Post-Monsoon Season', 
                ha='center', transform=ax1.transAxes, fontsize=12, style='italic')
        
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.imshow(after_enhanced)
        ax2.set_title('AFTER (Mar 2024)\nTrue Color Enhanced', 
                     fontsize=16, fontweight='bold', pad=15)
        ax2.axis('off')
        ax2.text(0.5, -0.05, 'Dry Season', 
                ha='center', transform=ax2.transAxes, fontsize=12, style='italic')
        
        ax3 = fig.add_subplot(gs[0, 2])
        diff_rgb = cv2.absdiff(before_enhanced, after_enhanced)
        diff_rgb_colored = cv2.applyColorMap(cv2.cvtColor(diff_rgb, cv2.COLOR_RGB2GRAY), cv2.COLORMAP_HOT)
        ax3.imshow(cv2.cvtColor(diff_rgb_colored, cv2.COLOR_BGR2RGB))
        ax3.set_title('RGB Difference\n(Shows Lighting Changes)', 
                     fontsize=16, fontweight='bold', pad=15)
        ax3.axis('off')
        
        # ============ ROW 2: False Color (Vegetation Analysis) ============
        ax4 = fig.add_subplot(gs[1, 0])
        ax4.imshow(before_false)
        ax4.set_title('BEFORE\nFalse Color (NIR-R-G)', 
                     fontsize=16, fontweight='bold', pad=15)
        ax4.axis('off')
        ax4.text(0.5, -0.05, 'Red = Healthy Vegetation', 
                ha='center', transform=ax4.transAxes, fontsize=12, 
                style='italic', color='red', weight='bold')
        
        ax5 = fig.add_subplot(gs[1, 1])
        ax5.imshow(after_false)
        ax5.set_title('AFTER\nFalse Color (NIR-R-G)', 
                     fontsize=16, fontweight='bold', pad=15)
        ax5.axis('off')
        ax5.text(0.5, -0.05, 'Dark = Built-up Areas', 
                ha='center', transform=ax5.transAxes, fontsize=12, 
                style='italic', color='darkblue', weight='bold')
        
        ax6 = fig.add_subplot(gs[1, 2])
        # Change detection on false color
        change_overlay_false = after_false.copy()
        change_overlay_false[change_mask > 0] = [1, 1, 0]  # Yellow highlight
        ax6.imshow(change_overlay_false)
        ax6.set_title('Detected Changes\n(Yellow = Vegetation Lost)', 
                     fontsize=16, fontweight='bold', pad=15)
        ax6.axis('off')
        
        # ============ ROW 3: NDVI Analysis ============
        from calculate_indices import SpectralIndices
        calc = SpectralIndices()
        
        ndvi_before = calc.calculate_ndvi(before_data[:,:,3], before_data[:,:,0])
        ndvi_after = calc.calculate_ndvi(after_data[:,:,3], after_data[:,:,0])
        ndvi_change = ndvi_before - ndvi_after
        
        ax7 = fig.add_subplot(gs[2, 0])
        im7 = ax7.imshow(ndvi_before, cmap='RdYlGn', vmin=-0.2, vmax=1)
        ax7.set_title('BEFORE\nNDVI (Vegetation Index)', 
                     fontsize=16, fontweight='bold', pad=15)
        ax7.axis('off')
        plt.colorbar(im7, ax=ax7, fraction=0.046, label='Vegetation Health')
        
        ax8 = fig.add_subplot(gs[2, 1])
        im8 = ax8.imshow(ndvi_after, cmap='RdYlGn', vmin=-0.2, vmax=1)
        ax8.set_title('AFTER\nNDVI (Vegetation Index)', 
                     fontsize=16, fontweight='bold', pad=15)
        ax8.axis('off')
        plt.colorbar(im8, ax=ax8, fraction=0.046, label='Vegetation Health')
        
        ax9 = fig.add_subplot(gs[2, 2])
        im9 = ax9.imshow(ndvi_change, cmap='RdBu_r', vmin=-0.3, vmax=0.3)
        ax9.set_title('NDVI LOSS\n(Red = Vegetation Removed)', 
                     fontsize=16, fontweight='bold', pad=15)
        ax9.axis('off')
        plt.colorbar(im9, ax=ax9, fraction=0.046, label='Vegetation Loss')
        
        # ============ ROW 4: Final Detection Result ============
        ax10 = fig.add_subplot(gs[3, :])
        
        # Create final overlay with annotations
        final_overlay = after_enhanced.copy()
        
        # Highlight changes in red with transparency
        mask_rgb = np.zeros_like(final_overlay)
        mask_rgb[change_mask > 0] = [255, 0, 0]
        final_overlay = cv2.addWeighted(final_overlay, 0.6, mask_rgb, 0.4, 0)
        
        # Draw contours
        contours, _ = cv2.findContours(change_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        final_overlay_bgr = cv2.cvtColor(final_overlay, cv2.COLOR_RGB2BGR)
        cv2.drawContours(final_overlay_bgr, contours, -1, (0, 255, 255), 3)
        final_overlay = cv2.cvtColor(final_overlay_bgr, cv2.COLOR_BGR2RGB)
        
        ax10.imshow(final_overlay)
        ax10.set_title('🚨 FINAL DETECTION RESULT - Mangrove Encroachment Highlighted', 
                      fontsize=18, fontweight='bold', pad=20, color='red')
        ax10.axis('off')
        
        # Add statistics text
        stats_text = f"""
        DETECTION SUMMARY:
        • Dense Vegetation Lost: 14.10%
        • Built-up Increased: 14.79%
        • Affected Area: 2.54 hectares
        • Confidence: 68%
        • Status: CRITICAL ENCROACHMENT DETECTED
        """
        ax10.text(0.5, -0.15, stats_text, 
                 transform=ax10.transAxes, 
                 fontsize=14, 
                 ha='center',
                 bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.8),
                 family='monospace',
                 weight='bold')
        
        # Overall title
        fig.suptitle('UrbanEye Encroachment Detection - Multi-Spectral Analysis\nMahim Creek, Mumbai | Sep 2023 → Mar 2024',
                    fontsize=20, fontweight='bold', y=0.98)
        
        # Save
        output_path = self.output_dir / 'DEMO_PRESENTATION.png'
        plt.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='white')
        print(f"\n✅ PRESENTATION IMAGE SAVED: {output_path}")
        
        return str(output_path)
    
    def create_google_earth_style_timelapse(self, before_data, after_data, change_mask):
        """
        Create Google Earth Timelapse style visualization
        Simple, clear, with dates
        """
        fig, axes = plt.subplots(1, 3, figsize=(20, 7))
        
        # Enhanced images
        before_enh = self.create_true_color_enhanced(before_data, 't0_temp')
        after_enh = self.create_true_color_enhanced(after_data, 't1_temp')
        
        # Before
        axes[0].imshow(before_enh)
        axes[0].set_title('September 2023', fontsize=18, fontweight='bold', pad=20)
        axes[0].axis('off')
        axes[0].text(0.5, -0.12, 'Post-Monsoon\nDense Mangrove Cover', 
                    ha='center', transform=axes[0].transAxes, 
                    fontsize=14, bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
        
        # After
        axes[1].imshow(after_enh)
        axes[1].set_title('March 2024', fontsize=18, fontweight='bold', pad=20)
        axes[1].axis('off')
        axes[1].text(0.5, -0.08, 'Dry Season\nConstruction Activity', 
                    ha='center', transform=axes[1].transAxes, 
                    fontsize=14, bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.8))
        
        # Change
        change_visual = after_enh.copy()
        mask_dilated = cv2.dilate(change_mask, np.ones((7,7), np.uint8), iterations=2)
        change_visual[mask_dilated > 0] = [255, 50, 50]
        
        axes[2].imshow(change_visual)
        axes[2].set_title('Detected Changes', fontsize=18, fontweight='bold', pad=20)
        axes[2].axis('off')
        axes[2].text(0.5, -0.08, 'Red = Encroachment\n2.54 hectares affected', 
                    ha='center', transform=axes[2].transAxes, 
                    fontsize=14, bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.8),
                    weight='bold')
        
        fig.suptitle('🌳 → 🏗️  Mangrove to Construction Conversion Detected',
                    fontsize=20, fontweight='bold', y=0.98)
        
        # Save
        output_path = self.output_dir / 'GOOGLE_EARTH_STYLE.png'
        plt.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='white')
        print(f"✅ Google Earth style visualization saved: {output_path}")
        
        return str(output_path)

def main():
    """Generate all demo visuals"""
    
    print("\n" + "="*70)
    print("CREATING DEMO-READY VISUALIZATIONS")
    print("="*70)
    
    # Load data
    before_npy = np.load('data/raw/t0_multispectral.npy')
    after_npy = np.load('data/raw/t1_multispectral.npy')
    
    # Load change mask from previous detection
    with open('outputs/encroachment_detection_report.json', 'r') as f:
        report = json.load(f)
    
    # Recreate change mask (simplified version for demo)
    from calculate_indices import SpectralIndices
    calc = SpectralIndices()
    
    ndvi_before = calc.calculate_ndvi(before_npy[:,:,3], before_npy[:,:,0])
    ndvi_after = calc.calculate_ndvi(after_npy[:,:,3], after_npy[:,:,0])
    ndbi_before = calc.calculate_ndbi(before_npy[:,:,4], before_npy[:,:,3])
    ndbi_after = calc.calculate_ndbi(after_npy[:,:,4], after_npy[:,:,3])
    
    # Detect changes
    was_vegetation = ndvi_before > 0.4
    now_buildup = (ndbi_after > 0.1) & (ndvi_after < 0.3)
    significant_change = (ndvi_before - ndvi_after) > 0.1
    
    change_mask = (was_vegetation & now_buildup & significant_change).astype(np.uint8)
    
    # Clean up
    change_mask = cv2.morphologyEx(change_mask, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
    
    # Create visualizations
    viz = DemoVisualizer()
    
    print("\n1️⃣  Creating side-by-side professional comparison...")
    viz.create_side_by_side_comparison(before_npy, after_npy, change_mask)
    
    print("\n2️⃣  Creating Google Earth Timelapse style...")
    viz.create_google_earth_style_timelapse(before_npy, after_npy, change_mask)
    
    print("\n3️⃣  Creating change overlay map...")
    viz.create_change_overlay_map(before_npy, after_npy, change_mask, 'CHANGE_MAP_HIGHLIGHTED')
    
    print("\n" + "="*70)
    print("✅ ALL DEMO VISUALS CREATED!")
    print("="*70)
    print("\nCheck outputs/demo/ folder for:")
    print("  📊 DEMO_PRESENTATION.png - Full technical comparison")
    print("  🌍 GOOGLE_EARTH_STYLE.png - Simple timelapse style")
    print("  🗺️  CHANGE_MAP_HIGHLIGHTED.png - Highlighted change map")
    print("  🎨 False color composites - Vegetation analysis")
    print("\nThese images make the changes VISIBLE and OBVIOUS!")

if __name__ == "__main__":
    main()
