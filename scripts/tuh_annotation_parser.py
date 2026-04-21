#!/usr/bin/env python3
"""
TUH TUSZ Annotation Parser
Parses .tse and .lbl files to extract seizure type labels

Seizure Types (8 classes):
- FNSZ: Focal non-specific seizure
- GNSZ: Generalized non-specific seizure
- SPSZ: Simple partial seizure
- CPSZ: Complex partial seizure
- ABSZ: Absence seizure
- TNSZ: Tonic seizure
- TCSZ: Tonic-clonic seizure
- MYSZ: Myoclonic seizure
"""

import re
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass
from collections import Counter


# Seizure type mapping
SEIZURE_TYPES = {
    'fnsz': 0,  # Focal non-specific
    'gnsz': 1,  # Generalized non-specific
    'spsz': 2,  # Simple partial
    'cpsz': 3,  # Complex partial
    'absz': 4,  # Absence
    'tnsz': 5,  # Tonic
    'tcsz': 6,  # Tonic-clonic
    'mysz': 7,  # Myoclonic
}

SEIZURE_TYPE_NAMES = {
    0: 'Focal non-specific seizure (FNSZ)',
    1: 'Generalized non-specific seizure (GNSZ)',
    2: 'Simple partial seizure (SPSZ)',
    3: 'Complex partial seizure (CPSZ)',
    4: 'Absence seizure (ABSZ)',
    5: 'Tonic seizure (TNSZ)',
    6: 'Tonic-clonic seizure (TCSZ)',
    7: 'Myoclonic seizure (MYSZ)',
}


@dataclass
class SeizureAnnotation:
    """Single seizure annotation"""
    start_time: float  # seconds
    end_time: float    # seconds
    seizure_type: str  # e.g., 'fnsz', 'cpsz'
    seizure_label: int  # 0-7
    channel: Optional[str] = None  # EEG channel
    confidence: float = 1.0  # Annotation confidence
    probability: float = 1.0  # Event probability


class TUHAnnotationParser:
    """Parser for TUH .tse and .lbl annotation files"""

    def __init__(self):
        self.seizure_types = SEIZURE_TYPES
        self.type_names = SEIZURE_TYPE_NAMES

    def parse_tse_file(self, tse_path: Path) -> List[SeizureAnnotation]:
        """
        Parse .tse (time-synchronous event) file

        TSE Format:
        version = tse_v1.0.0
        start_time end_time label confidence
        0.0 10.5 bckg 1.0
        10.5 25.3 seiz 1.0
        25.3 100.0 bckg 1.0

        For seizure annotations:
        start_time end_time label seizure_type probability
        """

        annotations = []

        if not tse_path.exists():
            print(f"WARNING: TSE file not found: {tse_path}")
            return annotations

        try:
            with open(tse_path, 'r') as f:
                lines = f.readlines()

            for line in lines:
                line = line.strip()

                # Skip version line, empty lines, and comments
                if not line or line.startswith('version') or line.startswith('#'):
                    continue

                # Parse line
                parts = line.split()

                if len(parts) < 3:
                    continue

                # Check if this is a seizure event
                label = parts[2].lower()

                if label == 'seiz':  # Seizure event
                    start_time = float(parts[0])
                    end_time = float(parts[1])

                    # Get seizure type (if available)
                    seizure_type = 'fnsz'  # default
                    confidence = 1.0
                    probability = 1.0

                    if len(parts) >= 4:
                        # Could be seizure type or confidence
                        try:
                            # Try as confidence
                            confidence = float(parts[3])
                        except ValueError:
                            # Must be seizure type
                            seizure_type = parts[3].lower()

                    if len(parts) >= 5:
                        seizure_type = parts[3].lower()
                        probability = float(parts[4])

                    # Get seizure label
                    seizure_label = self.seizure_types.get(seizure_type, 0)

                    annotation = SeizureAnnotation(
                        start_time=start_time,
                        end_time=end_time,
                        seizure_type=seizure_type,
                        seizure_label=seizure_label,
                        confidence=confidence,
                        probability=probability
                    )

                    annotations.append(annotation)

        except Exception as e:
            print(f"ERROR parsing {tse_path}: {e}")

        return annotations

    def parse_lbl_file(self, lbl_path: Path) -> List[SeizureAnnotation]:
        """
        Parse .lbl (label) file

        LBL Format (more detailed, includes channels):
        montage = 01_tcp_ar
        [0.0000]
        symbol = bckg, montage, probability = 1.0000, channel = FP1-F7
        [10.5000]
        symbol = seiz, montage, seizure_type = cpsz, probability = 1.0000, channel = FP1-F7
        """

        annotations = []

        if not lbl_path.exists():
            print(f"WARNING: LBL file not found: {lbl_path}")
            return annotations

        try:
            with open(lbl_path, 'r') as f:
                content = f.read()

            # Split by timestamps
            # Pattern: [timestamp]
            sections = re.split(r'\[(\d+\.?\d*)\]', content)

            current_time = 0.0
            current_annotations = {}

            for i in range(1, len(sections), 2):
                if i + 1 >= len(sections):
                    break

                timestamp = float(sections[i])
                section_content = sections[i + 1]

                # Parse annotations in this section
                lines = section_content.strip().split('\n')

                for line in lines:
                    if 'symbol' not in line:
                        continue

                    # Extract information
                    symbol_match = re.search(r'symbol\s*=\s*(\w+)', line)
                    if not symbol_match:
                        continue

                    symbol = symbol_match.group(1).lower()

                    if symbol == 'seiz':  # Seizure event
                        # Extract seizure type
                        type_match = re.search(r'seizure_type\s*=\s*(\w+)', line)
                        seizure_type = type_match.group(1).lower() if type_match else 'fnsz'

                        # Extract probability
                        prob_match = re.search(r'probability\s*=\s*([\d.]+)', line)
                        probability = float(prob_match.group(1)) if prob_match else 1.0

                        # Extract channel
                        channel_match = re.search(r'channel\s*=\s*([\w-]+)', line)
                        channel = channel_match.group(1) if channel_match else None

                        # Store for creating annotation when we see end
                        key = (seizure_type, channel)
                        if key not in current_annotations:
                            current_annotations[key] = {
                                'start': timestamp,
                                'type': seizure_type,
                                'channel': channel,
                                'prob': probability
                            }

                    elif symbol == 'bckg':  # Background (end of seizure)
                        # Create annotations for any open seizures
                        for key, info in current_annotations.items():
                            seizure_label = self.seizure_types.get(info['type'], 0)

                            annotation = SeizureAnnotation(
                                start_time=info['start'],
                                end_time=timestamp,
                                seizure_type=info['type'],
                                seizure_label=seizure_label,
                                channel=info['channel'],
                                probability=info['prob']
                            )
                            annotations.append(annotation)

                        # Clear annotations
                        current_annotations = {}

        except Exception as e:
            print(f"ERROR parsing {lbl_path}: {e}")

        return annotations

    def parse_annotations(self, file_path: Path) -> List[SeizureAnnotation]:
        """
        Auto-detect and parse annotation file (.tse or .lbl)
        """

        file_path = Path(file_path)

        if file_path.suffix == '.tse' or '.tse' in file_path.suffixes:
            return self.parse_tse_file(file_path)
        elif file_path.suffix == '.lbl' or '.lbl' in file_path.suffixes:
            return self.parse_lbl_file(file_path)
        else:
            print(f"ERROR: Unknown annotation format: {file_path.suffix}")
            return []

    def get_file_annotations(self, edf_path: Path) -> List[SeizureAnnotation]:
        """
        Get annotations for an EDF file by finding corresponding .tse or .lbl file

        TUH structure:
        patient/session/file.edf
        patient/session/file.tse
        patient/session/file.lbl
        """

        edf_path = Path(edf_path)

        # Try .tse first (simpler format, commonly used)
        tse_path = edf_path.with_suffix('.edf.tse')
        if tse_path.exists():
            return self.parse_tse_file(tse_path)

        # Try .lbl (more detailed)
        lbl_path = edf_path.with_suffix('.edf.lbl')
        if lbl_path.exists():
            return self.parse_lbl_file(lbl_path)

        # No annotations found
        return []

    def summarize_annotations(self, annotations: List[SeizureAnnotation]) -> Dict:
        """Create summary statistics for annotations"""

        if not annotations:
            return {
                'total_seizures': 0,
                'total_duration': 0.0,
                'seizure_types': {}
            }

        seizure_counts = Counter([ann.seizure_type for ann in annotations])
        total_duration = sum(ann.end_time - ann.start_time for ann in annotations)

        summary = {
            'total_seizures': len(annotations),
            'total_duration': total_duration,
            'average_duration': total_duration / len(annotations),
            'seizure_types': dict(seizure_counts),
            'seizure_labels': {
                self.type_names[ann.seizure_label]: seizure_counts[ann.seizure_type]
                for ann in annotations
            }
        }

        return summary


def main():
    """Test the annotation parser"""
    import sys

    if len(sys.argv) < 2:
        print("Usage: python tuh_annotation_parser.py <path_to_annotation_file>")
        print("\nExample:")
        print("  python tuh_annotation_parser.py data/tuh/train/patient01/session01/file.tse")
        return

    annotation_file = Path(sys.argv[1])

    parser = TUHAnnotationParser()

    print(f"\nParsing: {annotation_file}")
    print("=" * 70)

    annotations = parser.parse_annotations(annotation_file)

    print(f"\nFound {len(annotations)} seizure events:")
    print("=" * 70)

    for i, ann in enumerate(annotations, 1):
        duration = ann.end_time - ann.start_time
        print(f"\n{i}. {parser.type_names[ann.seizure_label]}")
        print(f"   Time: {ann.start_time:.1f}s - {ann.end_time:.1f}s (duration: {duration:.1f}s)")
        if ann.channel:
            print(f"   Channel: {ann.channel}")
        print(f"   Confidence: {ann.confidence:.2f}")

    # Summary
    summary = parser.summarize_annotations(annotations)
    print("\n" + "=" * 70)
    print("SUMMARY:")
    print("=" * 70)
    print(f"Total seizures: {summary['total_seizures']}")
    print(f"Total duration: {summary['total_duration']:.1f}s")
    if summary['total_seizures'] > 0:
        print(f"Average duration: {summary['average_duration']:.1f}s")
        print(f"\nSeizure type distribution:")
        for seizure_type, count in summary['seizure_types'].items():
            print(f"  {seizure_type.upper()}: {count}")
    print("=" * 70)


if __name__ == "__main__":
    main()
