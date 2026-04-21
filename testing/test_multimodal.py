#!/usr/bin/env python3
"""
Multimodal Model Testing and Evaluation

Tests the trained multimodal Alzheimer's classification model using:
- ClinicalBERT (Text encoder)
- ResNet3D (MRI image encoder)
- Fusion classifier

Usage:
    # Test on test split
    python testing/test_multimodal.py \
        --checkpoint models/checkpoints/multimodal/best_model.pt \
        --text_dir data/diagnostic_text_matched \
        --image_dir ~/adni-training \
        --split test

    # Test with detailed per-sample predictions
    python testing/test_multimodal.py \
        --checkpoint models/checkpoints/multimodal/best_model.pt \
        --text_dir data/diagnostic_text_matched \
        --image_dir ~/adni-training \
        --split test \
        --save_predictions predictions.csv \
        --verbose

    # Test single sample
    python testing/test_multimodal.py \
        --checkpoint models/checkpoints/multimodal/best_model.pt \
        --text "Patient: 72 year old male. Symptoms: memory loss, confusion. MMSE: 22." \
        --image_path ~/adni-training/test/AD/123_S_4567
"""

import argparse
import sys
from pathlib import Path
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from tqdm import tqdm
import logging
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, classification_report, roc_auc_score,
    roc_curve, auc
)
import matplotlib.pyplot as plt
import seaborn as sns
from transformers import AutoTokenizer

sys.path.append(str(Path(__file__).parent.parent))

# Import training components
from training.train_multimodal import (
    MultimodalADNIDataset, MultimodalClassifier,
    LABEL_MAP, LABEL_NAMES
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class MultimodalTester:
    """
    Testing and evaluation framework for multimodal AD classifier.

    Features:
    - Load trained checkpoints
    - Run inference on test data
    - Compute comprehensive metrics
    - Generate visualizations
    - Save detailed predictions
    """

    def __init__(self, checkpoint_path: str, device: str = 'auto'):
        """
        Initialize tester with trained checkpoint.

        Args:
            checkpoint_path: Path to trained model checkpoint
            device: Device to use ('cuda', 'cpu', or 'auto')
        """
        self.checkpoint_path = Path(checkpoint_path)

        # Set device
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        logger.info(f"Using device: {self.device}")

        # Load checkpoint
        self._load_checkpoint()

        # Load tokenizer
        tokenizer_name = self.config.get('tokenizer', 'emilyalsentzer/Bio_ClinicalBERT')
        logger.info(f"Loading tokenizer: {tokenizer_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    def _load_checkpoint(self):
        """Load trained model from checkpoint."""
        logger.info(f"Loading checkpoint from {self.checkpoint_path}")

        checkpoint = torch.load(self.checkpoint_path, map_location=self.device)

        # Extract config
        self.config = checkpoint.get('config', {})

        # Create model
        self.model = MultimodalClassifier(
            embedding_dim=self.config.get('embedding_dim', 256),
            num_classes=3,
            fusion=self.config.get('fusion', 'attention'),
            freeze_bert=False  # For testing, no need to freeze
        ).to(self.device)

        # Load weights
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()

        # Log checkpoint info
        epoch = checkpoint.get('epoch', 'unknown')
        val_loss = checkpoint.get('val_loss', 'unknown')
        val_acc = checkpoint.get('val_accuracy', 'unknown')

        logger.info(f"Loaded checkpoint from epoch {epoch}")
        logger.info(f"  Validation loss: {val_loss}")
        logger.info(f"  Validation accuracy: {val_acc}")

    def create_dataloader(self, text_dir: str, image_dir: str, split: str = 'test', batch_size: int = 8):
        """
        Create dataloader for testing.

        Args:
            text_dir: Directory with JSONL files
            image_dir: Directory with MRI images
            split: Data split ('test', 'val', etc.)
            batch_size: Batch size for testing
        """
        from torch.utils.data import DataLoader

        dataset = MultimodalADNIDataset(
            text_dir=text_dir,
            image_dir=image_dir,
            split=split,
            tokenizer=self.tokenizer,
            max_length=self.config.get('max_length', 256),
            image_size=tuple(self.config.get('image_size', [64, 64, 64])),
            augment=False  # No augmentation during testing
        )

        logger.info(f"Created dataset with {len(dataset)} samples")

        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=2,
            pin_memory=True
        )

    @torch.no_grad()
    def predict_batch(self, dataloader):
        """
        Run inference on a batch of data.

        Args:
            dataloader: DataLoader with test data

        Returns:
            Dictionary with predictions, labels, probabilities, and metadata
        """
        self.model.eval()

        all_predictions = []
        all_labels = []
        all_probabilities = []
        all_ptids = []

        for batch in tqdm(dataloader, desc='Testing'):
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            images = batch['image'].to(self.device)
            labels = batch['label'].to(self.device)
            ptids = batch['ptid']

            # Forward pass
            logits = self.model(input_ids, attention_mask, images)

            # Get predictions and probabilities
            probs = torch.softmax(logits, dim=-1)
            preds = logits.argmax(dim=-1)

            # Store results
            all_predictions.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probabilities.extend(probs.cpu().numpy())
            all_ptids.extend(ptids)

        return {
            'predictions': np.array(all_predictions),
            'labels': np.array(all_labels),
            'probabilities': np.array(all_probabilities),
            'ptids': all_ptids
        }

    @torch.no_grad()
    def predict_single(self, text: str, image_path: str):
        """
        Predict for a single sample.

        Args:
            text: Clinical text
            image_path: Path to DICOM folder

        Returns:
            Dictionary with prediction, probabilities, and diagnosis
        """
        self.model.eval()

        # Tokenize text
        encoding = self.tokenizer(
            text,
            max_length=self.config.get('max_length', 256),
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        input_ids = encoding['input_ids'].to(self.device)
        attention_mask = encoding['attention_mask'].to(self.device)

        # Load image
        from training.train_multimodal import MultimodalADNIDataset
        dataset = MultimodalADNIDataset(
            text_dir='.',  # Dummy
            image_dir='.',
            split='test',
            tokenizer=self.tokenizer
        )

        volume = dataset._load_dicom_volume(Path(image_path))
        image = torch.from_numpy(volume).unsqueeze(0).unsqueeze(0).to(self.device)

        # Forward pass
        logits = self.model(input_ids, attention_mask, image)

        # Get prediction and probabilities
        probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
        pred = logits.argmax(dim=-1).cpu().item()

        return {
            'prediction': pred,
            'diagnosis': LABEL_NAMES[pred],
            'probabilities': {
                LABEL_NAMES[i]: float(probs[i])
                for i in range(len(LABEL_NAMES))
            },
            'confidence': float(probs[pred])
        }

    def compute_metrics(self, predictions, labels, probabilities):
        """
        Compute comprehensive evaluation metrics.

        Args:
            predictions: Predicted labels
            labels: True labels
            probabilities: Prediction probabilities

        Returns:
            Dictionary with all metrics
        """
        metrics = {}

        # Basic metrics
        metrics['accuracy'] = accuracy_score(labels, predictions)

        # Per-class metrics
        precision, recall, f1, support = precision_recall_fscore_support(
            labels, predictions, average=None, labels=[0, 1, 2]
        )

        metrics['per_class'] = {}
        for i, name in enumerate(LABEL_NAMES):
            metrics['per_class'][name] = {
                'precision': float(precision[i]),
                'recall': float(recall[i]),
                'f1': float(f1[i]),
                'support': int(support[i])
            }

        # Macro/micro averages
        precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
            labels, predictions, average='macro'
        )
        metrics['macro'] = {
            'precision': float(precision_macro),
            'recall': float(recall_macro),
            'f1': float(f1_macro)
        }

        precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
            labels, predictions, average='weighted'
        )
        metrics['weighted'] = {
            'precision': float(precision_weighted),
            'recall': float(recall_weighted),
            'f1': float(f1_weighted)
        }

        # Confusion matrix
        cm = confusion_matrix(labels, predictions, labels=[0, 1, 2])
        metrics['confusion_matrix'] = cm.tolist()

        # ROC AUC (one-vs-rest)
        try:
            roc_auc_ovr = roc_auc_score(
                labels, probabilities,
                multi_class='ovr',
                average='macro'
            )
            metrics['roc_auc_macro'] = float(roc_auc_ovr)
        except Exception as e:
            logger.warning(f"Could not compute ROC AUC: {e}")
            metrics['roc_auc_macro'] = None

        return metrics

    def print_metrics(self, metrics):
        """Print metrics in a readable format."""
        print("\n" + "="*60)
        print("EVALUATION METRICS")
        print("="*60)

        print(f"\nOverall Accuracy: {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")

        print("\nPer-Class Metrics:")
        print("-" * 60)
        print(f"{'Class':<12} {'Precision':<12} {'Recall':<12} {'F1':<12} {'Support':<12}")
        print("-" * 60)
        for class_name in LABEL_NAMES:
            class_metrics = metrics['per_class'][class_name]
            print(f"{class_name:<12} "
                  f"{class_metrics['precision']:.4f}      "
                  f"{class_metrics['recall']:.4f}      "
                  f"{class_metrics['f1']:.4f}      "
                  f"{class_metrics['support']:<12}")

        print("\nMacro Averages:")
        print(f"  Precision: {metrics['macro']['precision']:.4f}")
        print(f"  Recall:    {metrics['macro']['recall']:.4f}")
        print(f"  F1 Score:  {metrics['macro']['f1']:.4f}")

        print("\nWeighted Averages:")
        print(f"  Precision: {metrics['weighted']['precision']:.4f}")
        print(f"  Recall:    {metrics['weighted']['recall']:.4f}")
        print(f"  F1 Score:  {metrics['weighted']['f1']:.4f}")

        if metrics.get('roc_auc_macro'):
            print(f"\nROC AUC (macro): {metrics['roc_auc_macro']:.4f}")

        print("\nConfusion Matrix:")
        cm = np.array(metrics['confusion_matrix'])
        print(f"{'':>12} " + " ".join([f"{name:>8}" for name in LABEL_NAMES]))
        for i, name in enumerate(LABEL_NAMES):
            print(f"{name:>12} " + " ".join([f"{cm[i,j]:>8}" for j in range(len(LABEL_NAMES))]))

        print("="*60 + "\n")

    def plot_confusion_matrix(self, cm, save_path=None):
        """Plot confusion matrix."""
        plt.figure(figsize=(10, 8))
        sns.heatmap(
            cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=LABEL_NAMES,
            yticklabels=LABEL_NAMES
        )
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved confusion matrix to {save_path}")
        else:
            plt.show()

        plt.close()

    def plot_roc_curves(self, labels, probabilities, save_path=None):
        """Plot ROC curves for each class (one-vs-rest)."""
        from sklearn.preprocessing import label_binarize

        # Binarize labels
        labels_bin = label_binarize(labels, classes=[0, 1, 2])

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        for i, (name, ax) in enumerate(zip(LABEL_NAMES, axes)):
            fpr, tpr, _ = roc_curve(labels_bin[:, i], probabilities[:, i])
            roc_auc = auc(fpr, tpr)

            ax.plot(fpr, tpr, color='darkorange', lw=2,
                   label=f'ROC curve (AUC = {roc_auc:.2f})')
            ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
            ax.set_xlim([0.0, 1.0])
            ax.set_ylim([0.0, 1.05])
            ax.set_xlabel('False Positive Rate')
            ax.set_ylabel('True Positive Rate')
            ax.set_title(f'ROC Curve - {name}')
            ax.legend(loc="lower right")
            ax.grid(alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved ROC curves to {save_path}")
        else:
            plt.show()

        plt.close()

    def save_predictions(self, results, output_path):
        """
        Save detailed predictions to CSV.

        Args:
            results: Results dictionary from predict_batch
            output_path: Path to save CSV file
        """
        df = pd.DataFrame({
            'patient_id': results['ptids'],
            'true_label': [LABEL_NAMES[l] for l in results['labels']],
            'predicted_label': [LABEL_NAMES[p] for p in results['predictions']],
            'correct': results['predictions'] == results['labels'],
            'prob_CN': results['probabilities'][:, 0],
            'prob_MCI': results['probabilities'][:, 1],
            'prob_AD': results['probabilities'][:, 2],
            'confidence': np.max(results['probabilities'], axis=1)
        })

        df.to_csv(output_path, index=False)
        logger.info(f"Saved predictions to {output_path}")

        # Print summary
        print(f"\nPredictions saved to: {output_path}")
        print(f"Total samples: {len(df)}")
        print(f"Correct: {df['correct'].sum()} ({df['correct'].sum()/len(df)*100:.2f}%)")
        print(f"Mean confidence: {df['confidence'].mean():.4f}")


def main():
    parser = argparse.ArgumentParser(
        description='Test multimodal AD classifier'
    )

    # Model and data
    parser.add_argument('--checkpoint', required=True,
                       help='Path to trained model checkpoint')
    parser.add_argument('--text_dir', default='data/diagnostic_text_matched',
                       help='Directory with JSONL files')
    parser.add_argument('--image_dir',
                       help='Directory with MRI images')
    parser.add_argument('--split', default='test',
                       help='Data split to test on')
    parser.add_argument('--batch_size', type=int, default=8,
                       help='Batch size for testing')

    # Single sample prediction
    parser.add_argument('--text', help='Clinical text for single prediction')
    parser.add_argument('--image_path', help='Image path for single prediction')

    # Output options
    parser.add_argument('--save_predictions', help='Path to save predictions CSV')
    parser.add_argument('--save_plots', action='store_true',
                       help='Save visualization plots')
    parser.add_argument('--output_dir', default='results',
                       help='Directory for output files')
    parser.add_argument('--verbose', action='store_true',
                       help='Print detailed results')

    # Device
    parser.add_argument('--device', default='auto',
                       choices=['auto', 'cuda', 'cpu'],
                       help='Device to use for inference')

    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Initialize tester
    tester = MultimodalTester(args.checkpoint, device=args.device)

    # Single sample prediction
    if args.text and args.image_path:
        logger.info("Running single sample prediction...")
        result = tester.predict_single(args.text, args.image_path)

        print("\n" + "="*60)
        print("SINGLE SAMPLE PREDICTION")
        print("="*60)
        print(f"\nPredicted Diagnosis: {result['diagnosis']}")
        print(f"Confidence: {result['confidence']:.4f}")
        print("\nProbabilities:")
        for diag, prob in result['probabilities'].items():
            print(f"  {diag}: {prob:.4f} ({prob*100:.2f}%)")
        print("="*60 + "\n")

        return

    # Batch testing
    if not args.image_dir:
        parser.error("--image_dir is required for batch testing")

    logger.info(f"Running batch testing on {args.split} split...")

    # Create dataloader
    dataloader = tester.create_dataloader(
        args.text_dir, args.image_dir, args.split, args.batch_size
    )

    # Run predictions
    results = tester.predict_batch(dataloader)

    # Compute metrics
    metrics = tester.compute_metrics(
        results['predictions'],
        results['labels'],
        results['probabilities']
    )

    # Print results
    tester.print_metrics(metrics)

    # Save predictions
    if args.save_predictions:
        pred_path = output_dir / args.save_predictions
        tester.save_predictions(results, pred_path)

    # Save plots
    if args.save_plots:
        cm = np.array(metrics['confusion_matrix'])
        tester.plot_confusion_matrix(cm, output_dir / 'confusion_matrix.png')
        tester.plot_roc_curves(
            results['labels'],
            results['probabilities'],
            output_dir / 'roc_curves.png'
        )

    # Save metrics to JSON
    import json
    metrics_path = output_dir / 'metrics.json'
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Saved metrics to {metrics_path}")


if __name__ == '__main__':
    main()
