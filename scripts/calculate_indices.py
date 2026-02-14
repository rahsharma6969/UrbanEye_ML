# scripts/calculate_indices.py
"""
Calculate NDVI, NDBI, NDWI from multispectral Sentinel-2 data
"""

import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

class SpectralIndices:
    """Calculate vegetation and built-up indices"""
    
    @staticmethod
    def calculate_ndvi(nir, red):
        """
        NDVI = (NIR - Red) / (NIR + Red)
        
        Interpretation:
        - < 0: Water, clouds, snow
        - 0 - 0.2: Bare soil, rock
        - 0.2 - 0.5: Sparse vegetation, grass
        - 0.5 - 0.7: Dense vegetation
        - > 0.7: Very dense vegetation (forests, mangroves)
        """
        denominator = nir + red
        denominator[denominator == 0] = 1e-10
        
        ndvi = (nir - red) / denominator
        ndvi = np.clip(ndvi, -1, 1)
        
        return ndvi
    
    @staticmethod
    def calculate_ndbi(swir, nir):
        """
        NDBI = (SWIR - NIR) / (SWIR + NIR)
        
        Interpretation:
        - < 0: Vegetation, water
        - 0 - 0.1: Bare soil
        - 0.1 - 0.3: Built-up area (residential)
        - > 0.3: Dense built-up (commercial/industrial)
        """
        denominator = swir + nir
        denominator[denominator == 0] = 1e-10
        
        ndbi = (swir - nir) / denominator
        ndbi = np.clip(ndbi, -1, 1)
        
        return ndbi
    
    @staticmethod
    def calculate_ndwi(green, nir):
        """
        NDWI = (Green - NIR) / (Green + NIR)
        
        Used to identify water bodies and wetlands
        """
        denominator = green + nir
        denominator[denominator == 0] = 1e-10
        
        ndwi = (green - nir) / denominator
        ndwi = np.clip(ndwi, -1, 1)
        
        return ndwi

def process_multispectral_image(npy_path):
    """
    Load and process multispectral Sentinel-2 image
    
    Args:
        npy_path: Path to .npy file with shape (H, W, 6)
                  Bands: [R, G, B, NIR, SWIR1, SWIR2]
    
    Returns:
        Dictionary with indices and statistics
    """
    print(f"\n{'='*70}")
    print(f"Processing: {Path(npy_path).name}")
    print(f"{'='*70}")
    
    # Load data
    img = np.load(npy_path)
    
    print(f"Image shape: {img.shape}")
    print(f"Data range: [{img.min():.3f}, {img.max():.3f}]")
    
    # Extract bands
    red = img[:, :, 0]
    green = img[:, :, 1]
    blue = img[:, :, 2]
    nir = img[:, :, 3]
    swir1 = img[:, :, 4]
    swir2 = img[:, :, 5]
    
    # Print band statistics
    print(f"\nBand statistics:")
    print(f"  Red   : [{red.min():.3f}, {red.max():.3f}], mean: {red.mean():.3f}")
    print(f"  Green : [{green.min():.3f}, {green.max():.3f}], mean: {green.mean():.3f}")
    print(f"  Blue  : [{blue.min():.3f}, {blue.max():.3f}], mean: {blue.mean():.3f}")
    print(f"  NIR   : [{nir.min():.3f}, {nir.max():.3f}], mean: {nir.mean():.3f}")
    print(f"  SWIR1 : [{swir1.min():.3f}, {swir1.max():.3f}], mean: {swir1.mean():.3f}")
    print(f"  SWIR2 : [{swir2.min():.3f}, {swir2.max():.3f}], mean: {swir2.mean():.3f}")
    
    # Calculate indices
    calc = SpectralIndices()
    
    ndvi = calc.calculate_ndvi(nir, red)
    ndbi = calc.calculate_ndbi(swir1, nir)
    ndwi = calc.calculate_ndwi(green, nir)
    
    # Print index statistics
    print(f"\nSpectral Indices:")
    print(f"  NDVI: [{ndvi.min():.3f}, {ndvi.max():.3f}], mean: {ndvi.mean():.3f}")
    print(f"  NDBI: [{ndbi.min():.3f}, {ndbi.max():.3f}], mean: {ndbi.mean():.3f}")
    print(f"  NDWI: [{ndwi.min():.3f}, {ndwi.max():.3f}], mean: {ndwi.mean():.3f}")
    
    # Classify land cover
    total_pixels = ndvi.size
    
    # Water
    water_mask = ndwi > 0.3
    water_pct = water_mask.sum() / total_pixels * 100
    
    # Dense vegetation (mangroves, forests)
    dense_veg_mask = (ndvi > 0.6) & (ndbi < 0)
    dense_veg_pct = dense_veg_mask.sum() / total_pixels * 100
    
    # Moderate vegetation (grass, parks)
    mod_veg_mask = (ndvi > 0.3) & (ndvi <= 0.6) & (ndbi < 0.1)
    mod_veg_pct = mod_veg_mask.sum() / total_pixels * 100
    
    # Built-up
    buildup_mask = (ndbi > 0.1) & (ndvi < 0.3)
    buildup_pct = buildup_mask.sum() / total_pixels * 100
    
    # Bare soil
    soil_pct = 100 - (water_pct + dense_veg_pct + mod_veg_pct + buildup_pct)
    
    print(f"\nLand Cover Classification:")
    print(f"  Water bodies:      {water_pct:>6.2f}%")
    print(f"  Dense vegetation:  {dense_veg_pct:>6.2f}%")
    print(f"  Moderate veg:      {mod_veg_pct:>6.2f}%")
    print(f"  Built-up areas:    {buildup_pct:>6.2f}%")
    print(f"  Bare soil/other:   {soil_pct:>6.2f}%")
    
    return {
        'ndvi': ndvi,
        'ndbi': ndbi,
        'ndwi': ndwi,
        'rgb': img[:, :, :3],
        'nir': nir,
        'statistics': {
            'water_pct': float(water_pct),
            'dense_vegetation_pct': float(dense_veg_pct),
            'moderate_vegetation_pct': float(mod_veg_pct),
            'buildup_pct': float(buildup_pct),
            'soil_pct': float(soil_pct)
        },
        'masks': {
            'water': water_mask,
            'dense_veg': dense_veg_mask,
            'moderate_veg': mod_veg_mask,
            'buildup': buildup_mask
        }
    }

def visualize_indices(data, output_path):
    """Create visualization of spectral indices"""
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # RGB
    rgb_vis = np.clip(data['rgb'] * 2.5, 0, 1)
    axes[0, 0].imshow(rgb_vis)
    axes[0, 0].set_title('RGB Image', fontsize=14, fontweight='bold')
    axes[0, 0].axis('off')
    
    # NDVI
    ndvi_plot = axes[0, 1].imshow(data['ndvi'], cmap='RdYlGn', vmin=-0.2, vmax=1)
    axes[0, 1].set_title('NDVI (Vegetation)', fontsize=14, fontweight='bold')
    axes[0, 1].axis('off')
    plt.colorbar(ndvi_plot, ax=axes[0, 1], fraction=0.046, label='NDVI')
    
    # NDBI
    ndbi_plot = axes[0, 2].imshow(data['ndbi'], cmap='RdYlBu_r', vmin=-0.3, vmax=0.5)
    axes[0, 2].set_title('NDBI (Built-up)', fontsize=14, fontweight='bold')
    axes[0, 2].axis('off')
    plt.colorbar(ndbi_plot, ax=axes[0, 2], fraction=0.046, label='NDBI')
    
    # NDWI
    ndwi_plot = axes[1, 0].imshow(data['ndwi'], cmap='Blues', vmin=-0.5, vmax=0.5)
    axes[1, 0].set_title('NDWI (Water)', fontsize=14, fontweight='bold')
    axes[1, 0].axis('off')
    plt.colorbar(ndwi_plot, ax=axes[1, 0], fraction=0.046, label='NDWI')
    
    # NIR band
    nir_plot = axes[1, 1].imshow(data['nir'], cmap='gray', vmin=0, vmax=0.5)
    axes[1, 1].set_title('NIR Band', fontsize=14, fontweight='bold')
    axes[1, 1].axis('off')
    plt.colorbar(nir_plot, ax=axes[1, 1], fraction=0.046, label='Reflectance')
    
    # Land cover classification
    landcover = np.zeros(data['ndvi'].shape, dtype=np.uint8)
    landcover[data['masks']['water']] = 0
    landcover[data['masks']['dense_veg']] = 1
    landcover[data['masks']['moderate_veg']] = 2
    landcover[data['masks']['buildup']] = 3
    
    colors = ['#0066cc', '#006600', '#66cc66', '#cc6600', '#cccccc']
    cmap = ListedColormap(colors)
    
    lc_plot = axes[1, 2].imshow(landcover, cmap=cmap, vmin=0, vmax=4)
    axes[1, 2].set_title('Land Cover Classification', fontsize=14, fontweight='bold')
    axes[1, 2].axis('off')
    
    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#0066cc', label='Water'),
        Patch(facecolor='#006600', label='Dense Vegetation'),
        Patch(facecolor='#66cc66', label='Moderate Vegetation'),
        Patch(facecolor='#cc6600', label='Built-up'),
        Patch(facecolor='#cccccc', label='Bare Soil/Other')
    ]
    axes[1, 2].legend(handles=legend_elements, loc='upper right', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n✅ Visualization saved: {output_path}")

if __name__ == "__main__":
    # Process both images
    Path('outputs').mkdir(exist_ok=True)
    
    print("\n" + "="*70)
    print("SPECTRAL INDICES CALCULATION")
    print("="*70)
    
    # Before image
    before = process_multispectral_image('data/raw/t0_multispectral.npy')
    visualize_indices(before, 'outputs/t0_indices.png')
    
    # After image
    after = process_multispectral_image('data/raw/t1_multispectral.npy')
    visualize_indices(after, 'outputs/t1_indices.png')
    
    # Change analysis
    print("\n" + "="*70)
    print("CHANGE ANALYSIS")
    print("="*70)
    
    # NDVI change
    ndvi_change = before['ndvi'].mean() - after['ndvi'].mean()
    ndbi_change = after['ndbi'].mean() - before['ndbi'].mean()
    
    print(f"\nAverage Changes:")
    print(f"  NDVI: {ndvi_change:+.3f} {'(vegetation loss)' if ndvi_change > 0 else '(vegetation gain)'}")
    print(f"  NDBI: {ndbi_change:+.3f} {'(built-up increase)' if ndbi_change > 0 else '(built-up decrease)'}")
    
    # Land cover changes
    print(f"\nLand Cover Changes:")
    for key in before['statistics']:
        change = after['statistics'][key] - before['statistics'][key]
        print(f"  {key:25s}: {change:+7.2f}%")
    
    # Interpretation
    print(f"\n{'='*70}")
    print("INTERPRETATION")
    print(f"{'='*70}")
    
    if abs(ndvi_change) < 0.05 and abs(ndbi_change) < 0.05:
        print("✓ MINIMAL CHANGE - No significant construction detected")
        print("  Changes are within seasonal variation range")
    elif ndvi_change > 0.1 and ndbi_change > 0.1:
        print("⚠️  CONSTRUCTION DETECTED - Vegetation loss + built-up increase")
        print(f"  NDVI decreased by {ndvi_change:.3f}")
        print(f"  NDBI increased by {ndbi_change:.3f}")
    elif ndvi_change > 0.1 and ndbi_change < 0.05:
        print("⚠️  SEASONAL VEGETATION CHANGE - Not construction")
        print("  NDVI decreased but no built-up increase detected")
    else:
        print("⚠️  UNCLEAR - Review visual inspection needed")
    
    print("\n✅ Analysis complete!")
    print(f"Check outputs/t0_indices.png and outputs/t1_indices.png")
