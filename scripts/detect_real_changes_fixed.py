# scripts/detect_real_changes_FIXED.py
"""
FINAL VERSION: Properly tuned for Mumbai mangrove detection
"""

import numpy as np
import cv2
from pathlib import Path
from calculate_indices import process_multispectral_image
import json
import matplotlib.pyplot as plt

class MumbaiChangeDetector:
    """
    Tuned specifically for Mumbai mangrove/open space encroachment
    """
    
    def __init__(self):
        # ✅ UPDATED THRESHOLDS based on real Mumbai data
        self.thresholds = {
            'mangrove': {
                'ndvi_loss_min': 0.05,  # Lowered from 0.15
                'ndbi_gain_min': 0.03,  # Lowered from 0.10
                'dense_veg_loss_pct': 5.0,  # % of area - NEW METRIC
                'buildup_gain_pct': 5.0,  # % of area - NEW METRIC
            },
            'open_space': {
                'ndvi_loss_min': 0.08,
                'ndbi_gain_min': 0.05,
                'veg_loss_pct': 8.0,
            },
            'slum': {
                'ndbi_gain_min': 0.10,
                'buildup_gain_pct': 10.0,
            }
        }
    
    def detect_encroachment(self, before_data, after_data, category='all'):
        """
        Multi-metric detection combining:
        1. Spectral indices (NDVI, NDBI)
        2. Land cover changes
        3. Spatial patterns
        """
        
        print("\n" + "="*70)
        print(f"ENCROACHMENT DETECTION - Category: {category.upper()}")
        print("="*70)
        
        # Extract data
        ndvi_before = before_data['ndvi']
        ndvi_after = after_data['ndvi']
        ndbi_before = before_data['ndbi']
        ndbi_after = after_data['ndbi']
        
        # Calculate pixel-level changes
        ndvi_change = ndvi_before - ndvi_after  # Positive = vegetation loss
        ndbi_change = ndbi_after - ndbi_before  # Positive = built-up gain
        
        # Average changes
        avg_ndvi_loss = ndvi_change.mean()
        avg_ndbi_gain = ndbi_change.mean()
        
        print(f"\nSpectral Index Changes:")
        print(f"  Avg NDVI change: {avg_ndvi_loss:+.3f} (positive = vegetation loss)")
        print(f"  Avg NDBI change: {avg_ndbi_gain:+.3f} (positive = built-up gain)")
        
        # Land cover changes
        dense_veg_loss = before_data['statistics']['dense_vegetation_pct'] - \
                        after_data['statistics']['dense_vegetation_pct']
        buildup_gain = after_data['statistics']['buildup_pct'] - \
                      before_data['statistics']['buildup_pct']
        
        print(f"\nLand Cover Changes:")
        print(f"  Dense vegetation loss: {dense_veg_loss:+.2f}%")
        print(f"  Built-up gain: {buildup_gain:+.2f}%")
        
        # ✅ DECISION LOGIC: Multi-criteria
        detection_criteria = []
        
        # Criterion 1: Spectral indices
        if category in ['mangrove', 'all']:
            thresholds = self.thresholds['mangrove']
            
            spectral_triggered = (
                avg_ndvi_loss > thresholds['ndvi_loss_min'] and
                avg_ndbi_gain > thresholds['ndbi_gain_min']
            )
            
            landcover_triggered = (
                dense_veg_loss > thresholds['dense_veg_loss_pct'] or
                buildup_gain > thresholds['buildup_gain_pct']
            )
            
            if spectral_triggered:
                detection_criteria.append("✓ Spectral indices indicate vegetation→built-up")
            
            if landcover_triggered:
                detection_criteria.append(f"✓ Land cover change: {dense_veg_loss:.1f}% vegetation lost, {buildup_gain:.1f}% built-up gained")
        
        # ✅ FINAL VERDICT
        is_encroachment = len(detection_criteria) > 0
        
        # Create pixel-level change mask
        if is_encroachment:
            # Identify pixels that changed from vegetation to built-up
            was_vegetation = (ndvi_before > 0.4)
            now_buildup = (ndbi_after > 0.1) & (ndvi_after < 0.3)
            significant_change = (ndvi_change > 0.1) | (ndbi_change > 0.05)
            
            change_mask = was_vegetation & now_buildup & significant_change
            
            # Clean up noise
            kernel = np.ones((3, 3), np.uint8)
            change_mask = cv2.morphologyEx(
                change_mask.astype(np.uint8),
                cv2.MORPH_OPEN,
                kernel
            )
            
            changed_pixels = change_mask.sum()
            total_pixels = change_mask.size
            change_pct = (changed_pixels / total_pixels) * 100
            
            # Estimate area (10m resolution)
            area_m2 = changed_pixels * 100
            area_hectares = area_m2 / 10000
        else:
            change_mask = np.zeros(ndvi_before.shape, dtype=np.uint8)
            changed_pixels = 0
            change_pct = 0
            area_hectares = 0
        
        # ✅ CLASSIFICATION
        if is_encroachment:
            if category == 'mangrove' and dense_veg_loss > 10:
                classification = "MANGROVE ENCROACHMENT DETECTED"
                severity = "CRITICAL"
            elif buildup_gain > 10:
                classification = "SIGNIFICANT CONSTRUCTION DETECTED"
                severity = "HIGH"
            else:
                classification = "MINOR ENCROACHMENT DETECTED"
                severity = "MEDIUM"
        else:
            if abs(avg_ndvi_loss) < 0.03 and abs(avg_ndbi_gain) < 0.02:
                classification = "NO SIGNIFICANT CHANGE"
                severity = "NONE"
            else:
                classification = "SEASONAL VARIATION"
                severity = "LOW"
        
        # Calculate confidence
        confidence = self._calculate_confidence(
            avg_ndvi_loss, avg_ndbi_gain, 
            dense_veg_loss, buildup_gain
        )
        
        results = {
            'classification': classification,
            'severity': severity,
            'confidence': confidence,
            'alert_triggered': is_encroachment,
            'detection_criteria': detection_criteria,
            'spectral_changes': {
                'avg_ndvi_loss': float(avg_ndvi_loss),
                'avg_ndbi_gain': float(avg_ndbi_gain)
            },
            'landcover_changes': {
                'dense_vegetation_loss_pct': float(dense_veg_loss),
                'buildup_gain_pct': float(buildup_gain),
                'moderate_veg_loss_pct': float(before_data['statistics']['moderate_vegetation_pct'] - 
                                              after_data['statistics']['moderate_vegetation_pct'])
            },
            'affected_area': {
                'pixels': int(changed_pixels),
                'percentage': float(change_pct),
                'hectares': float(area_hectares),
                'square_meters': float(area_m2)
            },
            'change_mask': change_mask,
            'category': category
        }
        
        return results
    
    def _calculate_confidence(self, ndvi_loss, ndbi_gain, veg_loss_pct, buildup_gain_pct):
        """
        Calculate confidence based on multiple factors
        """
        # Spectral confidence
        spectral_score = min((ndvi_loss / 0.15 + ndbi_gain / 0.10) / 2, 1.0)
        
        # Land cover confidence
        landcover_score = min((veg_loss_pct / 20.0 + buildup_gain_pct / 20.0) / 2, 1.0)
        
        # Weighted average (land cover more reliable)
        confidence = (spectral_score * 0.4 + landcover_score * 0.6)
        
        return float(np.clip(confidence, 0, 1))
    
    def generate_report(self, results, before_data, after_data, output_dir='outputs'):
        """
        Generate comprehensive detection report
        """
        Path(output_dir).mkdir(exist_ok=True)
        
        # 1. Save JSON results
        results_json = {
            'classification': results['classification'],
            'severity': results['severity'],
            'confidence': results['confidence'],
            'alert_triggered': results['alert_triggered'],
            'detection_criteria': results['detection_criteria'],
            'spectral_changes': results['spectral_changes'],
            'landcover_changes': results['landcover_changes'],
            'affected_area': results['affected_area']
        }
        
        with open(f'{output_dir}/encroachment_detection_report.json', 'w') as f:
            json.dump(results_json, f, indent=2)
        
        print(f"\n✅ JSON report saved: {output_dir}/encroachment_detection_report.json")
        
        # 2. Create visualization
        self._create_visualization(results, before_data, after_data, 
                                   f'{output_dir}/encroachment_visualization.png')
        
        # 3. Print summary
        self._print_summary(results)
    
    def _create_visualization(self, results, before_data, after_data, output_path):
        """
        Professional visualization showing detection
        """
        fig = plt.figure(figsize=(20, 12))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # Row 1: RGB Before/After/Change
        ax1 = fig.add_subplot(gs[0, 0])
        rgb_before_vis = np.clip(before_data['rgb'] * 2.5, 0, 1)
        ax1.imshow(rgb_before_vis)
        ax1.set_title('Before (Sep 2023)', fontsize=14, fontweight='bold')
        ax1.axis('off')
        
        ax2 = fig.add_subplot(gs[0, 1])
        rgb_after_vis = np.clip(after_data['rgb'] * 2.5, 0, 1)
        ax2.imshow(rgb_after_vis)
        ax2.set_title('After (Mar 2024)', fontsize=14, fontweight='bold')
        ax2.axis('off')
        
        ax3 = fig.add_subplot(gs[0, 2])
        overlay = rgb_after_vis.copy()
        if results['change_mask'].max() > 0:
            overlay[results['change_mask'] > 0] = [1, 0, 0]  # Red for encroachment
        ax3.imshow(overlay)
        ax3.set_title(f'Detected Encroachment (Red)\n{results["affected_area"]["hectares"]:.2f} hectares', 
                     fontsize=14, fontweight='bold')
        ax3.axis('off')
        
        # Row 2: NDVI Before/After/Change
        ax4 = fig.add_subplot(gs[1, 0])
        im4 = ax4.imshow(before_data['ndvi'], cmap='RdYlGn', vmin=-0.2, vmax=1)
        ax4.set_title('NDVI Before', fontsize=12, fontweight='bold')
        ax4.axis('off')
        plt.colorbar(im4, ax=ax4, fraction=0.046)
        
        ax5 = fig.add_subplot(gs[1, 1])
        im5 = ax5.imshow(after_data['ndvi'], cmap='RdYlGn', vmin=-0.2, vmax=1)
        ax5.set_title('NDVI After', fontsize=12, fontweight='bold')
        ax5.axis('off')
        plt.colorbar(im5, ax=ax5, fraction=0.046)
        
        ax6 = fig.add_subplot(gs[1, 2])
        ndvi_diff = before_data['ndvi'] - after_data['ndvi']
        im6 = ax6.imshow(ndvi_diff, cmap='RdBu_r', vmin=-0.3, vmax=0.3)
        ax6.set_title(f'NDVI Loss\n(Red = Vegetation Removed)', fontsize=12, fontweight='bold')
        ax6.axis('off')
        plt.colorbar(im6, ax=ax6, fraction=0.046)
        
        # Row 3: NDBI Before/After/Change
        ax7 = fig.add_subplot(gs[2, 0])
        im7 = ax7.imshow(before_data['ndbi'], cmap='RdYlBu_r', vmin=-0.3, vmax=0.5)
        ax7.set_title('NDBI Before', fontsize=12, fontweight='bold')
        ax7.axis('off')
        plt.colorbar(im7, ax=ax7, fraction=0.046)
        
        ax8 = fig.add_subplot(gs[2, 1])
        im8 = ax8.imshow(after_data['ndbi'], cmap='RdYlBu_r', vmin=-0.3, vmax=0.5)
        ax8.set_title('NDBI After', fontsize=12, fontweight='bold')
        ax8.axis('off')
        plt.colorbar(im8, ax=ax8, fraction=0.046)
        
        ax9 = fig.add_subplot(gs[2, 2])
        ndbi_diff = after_data['ndbi'] - before_data['ndbi']
        im9 = ax9.imshow(ndbi_diff, cmap='Reds', vmin=-0.1, vmax=0.3)
        ax9.set_title(f'NDBI Gain\n(Red = New Construction)', fontsize=12, fontweight='bold')
        ax9.axis('off')
        plt.colorbar(im9, ax=ax9, fraction=0.046)
        
        # Overall title
        fig.suptitle(f'{results["classification"]}\nConfidence: {results["confidence"]*100:.0f}% | Severity: {results["severity"]}',
                    fontsize=16, fontweight='bold', y=0.98)
        
        plt.savefig(output_path, dpi=200, bbox_inches='tight')
        print(f"✅ Visualization saved: {output_path}")
    
    def _print_summary(self, results):
        """Print summary to console"""
        
        print("\n" + "="*70)
        print("DETECTION SUMMARY")
        print("="*70)
        
        print(f"\n🎯 Classification: {results['classification']}")
        print(f"📊 Severity: {results['severity']}")
        print(f"✅ Confidence: {results['confidence']*100:.0f}%")
        print(f"🚨 Alert: {'TRIGGERED' if results['alert_triggered'] else 'Not triggered'}")
        
        if results['detection_criteria']:
            print(f"\n📋 Detection Criteria Met:")
            for criterion in results['detection_criteria']:
                print(f"   {criterion}")
        
        print(f"\n📈 Spectral Changes:")
        print(f"   NDVI loss: {results['spectral_changes']['avg_ndvi_loss']:.3f}")
        print(f"   NDBI gain: {results['spectral_changes']['avg_ndbi_gain']:.3f}")
        
        print(f"\n🌳 Land Cover Changes:")
        print(f"   Dense vegetation lost: {results['landcover_changes']['dense_vegetation_loss_pct']:.2f}%")
        print(f"   Built-up gained: {results['landcover_changes']['buildup_gain_pct']:.2f}%")
        
        print(f"\n📍 Affected Area:")
        print(f"   Total: {results['affected_area']['hectares']:.3f} hectares")
        print(f"   Percentage: {results['affected_area']['percentage']:.2f}% of AOI")
        
        if results['alert_triggered']:
            print(f"\n⚠️  RECOMMENDATION: Immediate field inspection required")
            print(f"   Legal Basis: CRZ Notification 2019 - Mangrove Protection")

if __name__ == "__main__":
    # Load data
    before = process_multispectral_image('data/raw/t0_multispectral.npy')
    after = process_multispectral_image('data/raw/t1_multispectral.npy')
    
    # Detect changes
    detector = MumbaiChangeDetector()
    results = detector.detect_encroachment(
        before_data=before,
        after_data=after,
        category='mangrove'
    )
    
    # Generate report
    detector.generate_report(results, before, after)
