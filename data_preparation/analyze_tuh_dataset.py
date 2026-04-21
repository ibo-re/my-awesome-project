#!/usr/bin/env python3
"""
TUH Seizure Dataset Analysis and Validation

This script analyzes the preprocessed TUH Seizure dataset and validates data quality.

Features:
- Dataset statistics and distribution analysis
- Data quality validation
- Visualization of sample EEG segments
- Class imbalance analysis
- Channel quality assessment

Usage:
    python data_preparation/analyze_tuh_dataset.py \
        --manifest data/tuh_seizure_processed/manifest.jsonl \
        --output reports/tuh_analysis.html
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

sns.set_style('whitegrid')


class TUHDatasetAnalyzer:
    """Analyzer for TUH Seizure dataset."""

    def __init__(self, manifest_path: Path, data_dir: Path):
        self.manifest_path = manifest_path
        self.data_dir = data_dir
        self.manifest = self._load_manifest()
        self.stats = {}

    def _load_manifest(self) -> List[Dict]:
        """Load manifest file."""
        manifest = []
        with open(self.manifest_path, 'r') as f:
            for line in f:
                if line.strip():
                    manifest.append(json.loads(line))
        logger.info(f"Loaded {len(manifest)} files from manifest")
        return manifest

    def compute_statistics(self) -> Dict:
        """Compute comprehensive dataset statistics."""
        logger.info("Computing dataset statistics...")

        stats = {
            'n_files': len(self.manifest),
            'n_patients': len(set(item['patient_id'] for item in self.manifest)),
            'total_segments': sum(item['n_segments'] for item in self.manifest),
            'total_seizure_segments': sum(item['n_seizure'] for item in self.manifest),
            'total_normal_segments': sum(item['n_normal'] for item in self.manifest),
            'total_duration_hours': sum(item['duration'] for item in self.manifest) / 3600,
        }

        # Compute label distribution
        stats['seizure_ratio'] = stats['total_seizure_segments'] / stats['total_segments']
        stats['normal_ratio'] = stats['total_normal_segments'] / stats['total_segments']

        # Per-patient statistics
        patient_stats = defaultdict(lambda: {'n_files': 0, 'n_segments': 0, 'n_seizure': 0})
        for item in self.manifest:
            pid = item['patient_id']
            patient_stats[pid]['n_files'] += 1
            patient_stats[pid]['n_segments'] += item['n_segments']
            patient_stats[pid]['n_seizure'] += item['n_seizure']

        stats['avg_files_per_patient'] = np.mean([p['n_files'] for p in patient_stats.values()])
        stats['avg_segments_per_patient'] = np.mean([p['n_segments'] for p in patient_stats.values()])
        stats['avg_segments_per_file'] = stats['total_segments'] / stats['n_files']

        # Patients with seizures
        patients_with_seizures = sum(1 for p in patient_stats.values() if p['n_seizure'] > 0)
        stats['patients_with_seizures'] = patients_with_seizures
        stats['patients_without_seizures'] = stats['n_patients'] - patients_with_seizures

        self.stats = stats
        self.patient_stats = dict(patient_stats)

        return stats

    def validate_data_quality(self, n_samples: int = 100) -> Dict:
        """
        Validate data quality by checking a sample of files.

        Args:
            n_samples: Number of files to sample for validation

        Returns:
            Dictionary with validation results
        """
        logger.info(f"Validating data quality (sampling {n_samples} files)...")

        import random
        sample_files = random.sample(self.manifest, min(n_samples, len(self.manifest)))

        validation_results = {
            'n_checked': 0,
            'n_valid': 0,
            'n_invalid': 0,
            'errors': [],
            'warnings': [],
            'signal_quality': {
                'mean_signal_range': [],
                'std_signal_range': [],
                'zero_channels': 0,
                'nan_values': 0,
                'inf_values': 0
            }
        }

        for item in sample_files:
            validation_results['n_checked'] += 1

            npz_path = self.data_dir / "segments" / item['output_file']

            if not npz_path.exists():
                validation_results['n_invalid'] += 1
                validation_results['errors'].append(f"File not found: {npz_path}")
                continue

            try:
                data = np.load(npz_path, allow_pickle=True)
                segments = data['segments']
                labels = data['labels']

                # Check shapes
                if segments.ndim != 3:
                    validation_results['errors'].append(
                        f"{npz_path}: Invalid segments shape {segments.shape}"
                    )
                    validation_results['n_invalid'] += 1
                    continue

                # Check for NaN or Inf values
                if np.isnan(segments).any():
                    validation_results['signal_quality']['nan_values'] += 1
                    validation_results['warnings'].append(f"{npz_path}: Contains NaN values")

                if np.isinf(segments).any():
                    validation_results['signal_quality']['inf_values'] += 1
                    validation_results['warnings'].append(f"{npz_path}: Contains Inf values")

                # Check signal quality
                for seg in segments[:10]:  # Check first 10 segments
                    # Check for zero channels
                    zero_channels = np.all(seg == 0, axis=1).sum()
                    if zero_channels > 0:
                        validation_results['signal_quality']['zero_channels'] += 1

                    # Signal range
                    signal_range = seg.max() - seg.min()
                    validation_results['signal_quality']['mean_signal_range'].append(signal_range)

                    signal_std = seg.std()
                    validation_results['signal_quality']['std_signal_range'].append(signal_std)

                validation_results['n_valid'] += 1

            except Exception as e:
                validation_results['n_invalid'] += 1
                validation_results['errors'].append(f"{npz_path}: {str(e)}")

        # Compute summary statistics
        if validation_results['signal_quality']['mean_signal_range']:
            validation_results['signal_quality']['avg_signal_range'] = np.mean(
                validation_results['signal_quality']['mean_signal_range']
            )
            validation_results['signal_quality']['avg_signal_std'] = np.mean(
                validation_results['signal_quality']['std_signal_range']
            )

        validation_results['validation_rate'] = validation_results['n_valid'] / validation_results['n_checked']

        return validation_results

    def plot_distributions(self, output_dir: Path):
        """Generate distribution plots."""
        logger.info("Generating distribution plots...")

        output_dir.mkdir(parents=True, exist_ok=True)

        # 1. Label distribution
        fig, ax = plt.subplots(figsize=(8, 6))
        labels = ['Normal', 'Seizure']
        counts = [self.stats['total_normal_segments'], self.stats['total_seizure_segments']]
        colors = ['#3498db', '#e74c3c']

        ax.bar(labels, counts, color=colors, alpha=0.8)
        ax.set_ylabel('Number of Segments', fontsize=12)
        ax.set_title('Label Distribution', fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)

        for i, (label, count) in enumerate(zip(labels, counts)):
            pct = 100 * count / sum(counts)
            ax.text(i, count, f'{count:,}\n({pct:.1f}%)',
                   ha='center', va='bottom', fontsize=11)

        plt.tight_layout()
        plt.savefig(output_dir / 'label_distribution.png', dpi=150, bbox_inches='tight')
        plt.close()

        # 2. Segments per patient distribution
        segments_per_patient = [p['n_segments'] for p in self.patient_stats.values()]

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.hist(segments_per_patient, bins=30, color='#2ecc71', alpha=0.7, edgecolor='black')
        ax.set_xlabel('Number of Segments per Patient', fontsize=12)
        ax.set_ylabel('Number of Patients', fontsize=12)
        ax.set_title('Distribution of Segments per Patient', fontsize=14, fontweight='bold')
        ax.axvline(np.mean(segments_per_patient), color='red', linestyle='--',
                  label=f'Mean: {np.mean(segments_per_patient):.1f}')
        ax.axvline(np.median(segments_per_patient), color='orange', linestyle='--',
                  label=f'Median: {np.median(segments_per_patient):.1f}')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)

        plt.tight_layout()
        plt.savefig(output_dir / 'segments_per_patient.png', dpi=150, bbox_inches='tight')
        plt.close()

        # 3. Seizure vs normal per patient
        patient_seizure_ratios = []
        for p in self.patient_stats.values():
            if p['n_segments'] > 0:
                ratio = p['n_seizure'] / p['n_segments']
                patient_seizure_ratios.append(ratio)

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.hist(patient_seizure_ratios, bins=30, color='#9b59b6', alpha=0.7, edgecolor='black')
        ax.set_xlabel('Seizure Ratio per Patient', fontsize=12)
        ax.set_ylabel('Number of Patients', fontsize=12)
        ax.set_title('Distribution of Seizure Ratio per Patient', fontsize=14, fontweight='bold')
        ax.axvline(np.mean(patient_seizure_ratios), color='red', linestyle='--',
                  label=f'Mean: {np.mean(patient_seizure_ratios):.3f}')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)

        plt.tight_layout()
        plt.savefig(output_dir / 'seizure_ratio_per_patient.png', dpi=150, bbox_inches='tight')
        plt.close()

        logger.info(f"Plots saved to {output_dir}")

    def plot_sample_eeg(self, output_dir: Path, n_samples: int = 3):
        """Plot sample EEG segments."""
        logger.info(f"Plotting {n_samples} sample EEG segments...")

        output_dir.mkdir(parents=True, exist_ok=True)

        import random
        sample_files = random.sample(self.manifest, min(n_samples, len(self.manifest)))

        for i, item in enumerate(sample_files):
            npz_path = self.data_dir / "segments" / item['output_file']

            if not npz_path.exists():
                continue

            try:
                data = np.load(npz_path, allow_pickle=True)
                segments = data['segments']
                labels = data['labels']
                metadata = data['metadata'].item()

                # Plot first segment
                segment = segments[0]
                label = labels[0]
                label_name = 'Seizure' if label == 1 else 'Normal'

                n_channels, n_samples = segment.shape
                time = np.arange(n_samples) / 256  # Assuming 256 Hz

                fig, axes = plt.subplots(n_channels, 1, figsize=(14, 12), sharex=True)

                channel_names = metadata.get('selected_channels', [f'Ch{i}' for i in range(n_channels)])

                for ch in range(n_channels):
                    axes[ch].plot(time, segment[ch], linewidth=0.5, color='#34495e')
                    axes[ch].set_ylabel(channel_names[ch], fontsize=9)
                    axes[ch].grid(alpha=0.3)

                axes[-1].set_xlabel('Time (s)', fontsize=11)
                fig.suptitle(f'Sample EEG Segment - {label_name}\n{item["patient_id"]} - {item["filename"]}',
                           fontsize=13, fontweight='bold')

                plt.tight_layout()
                plt.savefig(output_dir / f'sample_eeg_{i+1}_{label_name.lower()}.png',
                          dpi=150, bbox_inches='tight')
                plt.close()

            except Exception as e:
                logger.warning(f"Error plotting {npz_path}: {e}")

        logger.info(f"Sample EEG plots saved to {output_dir}")

    def generate_report(self, output_path: Path, validation_results: Dict):
        """Generate HTML report."""
        logger.info("Generating HTML report...")

        html = f"""
<!DOCTYPE html>
<html>
<head>
    <title>TUH Seizure Dataset Analysis Report</title>
    <style>
        body {{
            font-family: Arial, sans-serif;
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            background-color: #f5f5f5;
        }}
        h1 {{
            color: #2c3e50;
            border-bottom: 3px solid #3498db;
            padding-bottom: 10px;
        }}
        h2 {{
            color: #34495e;
            margin-top: 30px;
            border-left: 4px solid #3498db;
            padding-left: 10px;
        }}
        .stat-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            margin: 20px 0;
        }}
        .stat-card {{
            background: white;
            padding: 20px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        .stat-value {{
            font-size: 32px;
            font-weight: bold;
            color: #3498db;
            margin: 10px 0;
        }}
        .stat-label {{
            color: #7f8c8d;
            font-size: 14px;
            text-transform: uppercase;
        }}
        .plot {{
            margin: 20px 0;
            text-align: center;
        }}
        .plot img {{
            max-width: 100%;
            border-radius: 8px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        }}
        .validation {{
            background: white;
            padding: 20px;
            border-radius: 8px;
            margin: 20px 0;
        }}
        .validation.success {{
            border-left: 4px solid #27ae60;
        }}
        .validation.warning {{
            border-left: 4px solid #f39c12;
        }}
        .validation.error {{
            border-left: 4px solid #e74c3c;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            background: white;
            margin: 20px 0;
        }}
        th, td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #ecf0f1;
        }}
        th {{
            background-color: #34495e;
            color: white;
        }}
    </style>
</head>
<body>
    <h1>TUH Seizure Dataset Analysis Report</h1>
    <p><strong>Generated:</strong> {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}</p>

    <h2>Dataset Overview</h2>
    <div class="stat-grid">
        <div class="stat-card">
            <div class="stat-label">Total Files</div>
            <div class="stat-value">{self.stats['n_files']:,}</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Unique Patients</div>
            <div class="stat-value">{self.stats['n_patients']:,}</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Total Segments</div>
            <div class="stat-value">{self.stats['total_segments']:,}</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Total Duration</div>
            <div class="stat-value">{self.stats['total_duration_hours']:.1f}h</div>
        </div>
    </div>

    <h2>Label Distribution</h2>
    <div class="stat-grid">
        <div class="stat-card">
            <div class="stat-label">Normal Segments</div>
            <div class="stat-value">{self.stats['total_normal_segments']:,}</div>
            <div class="stat-label">{self.stats['normal_ratio']*100:.1f}% of total</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Seizure Segments</div>
            <div class="stat-value">{self.stats['total_seizure_segments']:,}</div>
            <div class="stat-label">{self.stats['seizure_ratio']*100:.1f}% of total</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Patients with Seizures</div>
            <div class="stat-value">{self.stats['patients_with_seizures']:,}</div>
        </div>
        <div class="stat-card">
            <div class="stat-label">Patients without Seizures</div>
            <div class="stat-value">{self.stats['patients_without_seizures']:,}</div>
        </div>
    </div>

    <div class="plot">
        <img src="label_distribution.png" alt="Label Distribution">
    </div>

    <h2>Data Quality Validation</h2>
    <div class="validation {'success' if validation_results['validation_rate'] > 0.95 else 'warning'}">
        <p><strong>Validation Rate:</strong> {validation_results['validation_rate']*100:.1f}%</p>
        <p><strong>Files Checked:</strong> {validation_results['n_checked']}</p>
        <p><strong>Valid Files:</strong> {validation_results['n_valid']}</p>
        <p><strong>Invalid Files:</strong> {validation_results['n_invalid']}</p>
    </div>

    {"<div class='validation warning'><h3>Warnings</h3><ul>" + "".join(f"<li>{w}</li>" for w in validation_results['warnings'][:10]) + "</ul></div>" if validation_results['warnings'] else ""}
    {"<div class='validation error'><h3>Errors</h3><ul>" + "".join(f"<li>{e}</li>" for e in validation_results['errors'][:10]) + "</ul></div>" if validation_results['errors'] else ""}

    <h2>Patient Statistics</h2>
    <div class="plot">
        <img src="segments_per_patient.png" alt="Segments per Patient">
    </div>
    <div class="plot">
        <img src="seizure_ratio_per_patient.png" alt="Seizure Ratio per Patient">
    </div>

    <h2>Sample EEG Segments</h2>
    <div class="plot">
        <img src="sample_eeg_1_normal.png" alt="Sample Normal EEG">
    </div>
    <div class="plot">
        <img src="sample_eeg_2_seizure.png" alt="Sample Seizure EEG">
    </div>

    <h2>Summary Statistics</h2>
    <table>
        <tr>
            <th>Metric</th>
            <th>Value</th>
        </tr>
        <tr>
            <td>Average Files per Patient</td>
            <td>{self.stats['avg_files_per_patient']:.2f}</td>
        </tr>
        <tr>
            <td>Average Segments per Patient</td>
            <td>{self.stats['avg_segments_per_patient']:.2f}</td>
        </tr>
        <tr>
            <td>Average Segments per File</td>
            <td>{self.stats['avg_segments_per_file']:.2f}</td>
        </tr>
        <tr>
            <td>Class Imbalance Ratio</td>
            <td>{max(self.stats['normal_ratio'], self.stats['seizure_ratio']) / min(self.stats['normal_ratio'], self.stats['seizure_ratio']):.2f}:1</td>
        </tr>
    </table>
</body>
</html>
"""

        with open(output_path, 'w') as f:
            f.write(html)

        logger.info(f"Report saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Analyze TUH Seizure dataset')
    parser.add_argument('--manifest', type=str, required=True,
                       help='Path to manifest.jsonl')
    parser.add_argument('--output', type=str, required=True,
                       help='Output HTML report path')
    parser.add_argument('--n_validation_samples', type=int, default=100,
                       help='Number of files to validate')
    parser.add_argument('--n_eeg_samples', type=int, default=3,
                       help='Number of EEG segments to plot')

    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    output_path = Path(args.output)
    output_dir = output_path.parent

    if not manifest_path.exists():
        logger.error(f"Manifest not found: {manifest_path}")
        return

    # Create analyzer
    data_dir = manifest_path.parent
    analyzer = TUHDatasetAnalyzer(manifest_path, data_dir)

    # Compute statistics
    stats = analyzer.compute_statistics()

    # Validate data
    validation_results = analyzer.validate_data_quality(args.n_validation_samples)

    # Generate plots
    analyzer.plot_distributions(output_dir)
    analyzer.plot_sample_eeg(output_dir, args.n_eeg_samples)

    # Generate report
    analyzer.generate_report(output_path, validation_results)

    logger.info("Analysis complete!")
    logger.info(f"Open {output_path} to view the report")


if __name__ == '__main__':
    main()
