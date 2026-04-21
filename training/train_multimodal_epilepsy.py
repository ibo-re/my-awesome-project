#!/usr/bin/env python3
"""
Multimodal Training: ClinicalBERT (Text) + CNN-Transformer (EEG Signals)

Trains multimodal model for epilepsy detection using:
- models/diagnostic/clinical_bert.py (ClinicalBERT - pretrained on clinical notes)
- models/eeg/cnn_transformer.py (CNN-Transformer - for EEG signal classification)

This mirrors train_multimodal.py but for epilepsy instead of Alzheimer's.

Usage:
    python training/train_multimodal_epilepsy.py \
        --text_dir data/epilepsy_clinical_notes \
        --eeg_dir data/tuh_eeg \
        --epochs 50 \
        --batch_size 8

Models Used:
    - Text: models/diagnostic/clinical_bert.py (clinical_bert_epilepsy)
    - Signal: models/eeg/cnn_transformer.py (eeg_ct_epilepsy)

Dataset:
    - TUH EEG Corpus (Temple University Hospital)
    - Clinical notes from electronic health records
    - EEG recordings in EDF format

Classes:
    - Normal (no seizure activity)
    - Seizure (ictal state)
    - Preictal (pre-seizure state) - optional
"""

import argparse
import sys
import json
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingWarmRestarts
from torch.cuda.amp import GradScaler, autocast
import numpy as np
from tqdm import tqdm
import logging
from collections import Counter
from sklearn.model_selection import StratifiedKFold

# HuggingFace tokenizer
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

# EEG processing
try:
    import mne
except ImportError:
    print("WARNING: MNE not installed. Install with: pip install mne")
    mne = None

sys.path.append(str(Path(__file__).parent.parent))

# Import from model registry
from models import get_model

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# Label mapping for epilepsy classification
LABEL_MAP = {'normal': 0, 'seizure': 1, 'preictal': 2}
LABEL_NAMES = ['normal', 'seizure', 'preictal']


class MultimodalEEGDataset(Dataset):
    """
    Dataset that pairs clinical text with EEG recordings.

    Expects:
    - JSONL files with clinical text in text_dir
    - EDF files with EEG recordings in eeg_dir
    """

    def __init__(
        self,
        text_dir: str,
        eeg_dir: str,
        split: str = 'train',
        tokenizer=None,
        max_length: int = 256,
        sampling_rate: int = 256,
        duration: float = 10.0,  # seconds
        n_channels: int = 21,  # Standard 10-20 system
        augment: bool = False
    ):
        self.text_dir = Path(text_dir)
        self.eeg_dir = Path(eeg_dir)
        self.split = split
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.sampling_rate = sampling_rate
        self.duration = duration
        self.n_channels = n_channels
        self.augment = augment and (split == 'train')

        self.samples = []
        self._load_samples()

    def _load_samples(self):
        """Load samples that have both text and EEG recordings."""
        jsonl_path = self.text_dir / f'{self.split}.jsonl'
        if not jsonl_path.exists():
            logger.warning(f"Not found: {jsonl_path}")
            return

        with open(jsonl_path, 'r') as f:
            for line in f:
                if line.strip():
                    data = json.loads(line)
                    patient_id = data.get('patient_id', '')

                    # Get diagnosis/label
                    label = data.get('label', data.get('diagnosis', ''))
                    if isinstance(label, dict):
                        label = label.get('primary', '')

                    # Normalize label
                    if label:
                        label_lower = label.lower()
                        if 'normal' in label_lower or 'no seizure' in label_lower:
                            label = 'normal'
                        elif 'seizure' in label_lower or 'ictal' in label_lower:
                            label = 'seizure'
                        elif 'preictal' in label_lower or 'pre-seizure' in label_lower:
                            label = 'preictal'

                    if label not in LABEL_MAP:
                        continue

                    # Check if EEG file exists
                    eeg_path = data.get('eeg_path', '')
                    if eeg_path:
                        eeg_file = self.eeg_dir / eeg_path
                    else:
                        # Try common patterns
                        eeg_file = self.eeg_dir / self.split / label / f"{patient_id}.edf"

                    if not eeg_file.exists():
                        eeg_file = self.eeg_dir / self.split / f"{patient_id}.edf"
                        if not eeg_file.exists():
                            continue

                    # Construct clinical text
                    text_parts = []

                    # Patient demographics
                    patient_info = data.get('patient_info', {})
                    if patient_info:
                        age = patient_info.get('age', '')
                        gender = patient_info.get('gender', '')
                        if age or gender:
                            text_parts.append(f"Patient: {age} year old {gender}")

                    # Clinical history
                    history = data.get('history', data.get('clinical_notes', ''))
                    if history:
                        text_parts.append(f"History: {history}")

                    # Current symptoms
                    symptoms = data.get('symptoms', '')
                    if symptoms:
                        text_parts.append(f"Symptoms: {symptoms}")

                    # Medications
                    medications = data.get('medications', '')
                    if medications:
                        text_parts.append(f"Medications: {medications}")

                    # Previous diagnoses
                    diagnosis = data.get('diagnosis_description', '')
                    if diagnosis:
                        text_parts.append(f"Diagnosis: {diagnosis}")

                    clinical_text = " | ".join(text_parts) if text_parts else "No clinical information available."

                    self.samples.append({
                        'patient_id': patient_id,
                        'text': clinical_text,
                        'eeg_path': str(eeg_file),
                        'label': LABEL_MAP[label],
                        'label_name': label
                    })

        logger.info(f"{self.split}: Found {len(self.samples)} samples")

        # Print label distribution
        label_counts = Counter([s['label'] for s in self.samples])
        for label_idx, count in sorted(label_counts.items()):
            label_name = LABEL_NAMES[label_idx]
            logger.info(f"  {label_name}: {count} samples ({count/len(self.samples)*100:.1f}%)")

    def _load_eeg(self, eeg_path: str) -> np.ndarray:
        """
        Load and preprocess EEG recording.

        Returns:
            np.ndarray: Shape (n_channels, n_samples)
        """
        if mne is None:
            raise ImportError("MNE is required for EEG loading. Install with: pip install mne")

        try:
            # Load EEG file
            raw = mne.io.read_raw_edf(eeg_path, preload=True, verbose=False)

            # Resample if necessary
            if raw.info['sfreq'] != self.sampling_rate:
                raw.resample(self.sampling_rate, verbose=False)

            # Select standard channels (if available)
            # Standard 10-20 system: Fp1, Fp2, F3, F4, C3, C4, P3, P4, O1, O2, F7, F8, T3, T4, T5, T6, Fz, Cz, Pz, A1, A2
            standard_channels = [
                'Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2',
                'F7', 'F8', 'T3', 'T4', 'T5', 'T6', 'Fz', 'Cz', 'Pz', 'A1', 'A2'
            ]

            # Try to pick standard channels
            available_channels = [ch for ch in standard_channels if ch in raw.ch_names]
            if len(available_channels) < self.n_channels:
                # If not enough standard channels, use any available channels
                available_channels = raw.ch_names[:self.n_channels]

            raw.pick_channels(available_channels[:self.n_channels], verbose=False)

            # Apply band-pass filter (0.5-40 Hz is typical for clinical EEG)
            raw.filter(0.5, 40.0, verbose=False)

            # Extract segment
            n_samples = int(self.duration * self.sampling_rate)
            data = raw.get_data()[:, :n_samples]

            # Pad or crop to target length
            if data.shape[1] < n_samples:
                # Pad with zeros
                pad_width = ((0, 0), (0, n_samples - data.shape[1]))
                data = np.pad(data, pad_width, mode='constant')
            elif data.shape[1] > n_samples:
                # Crop
                data = data[:, :n_samples]

            # Ensure correct number of channels
            if data.shape[0] < self.n_channels:
                # Pad with zeros
                pad_width = ((0, self.n_channels - data.shape[0]), (0, 0))
                data = np.pad(data, pad_width, mode='constant')
            elif data.shape[0] > self.n_channels:
                # Crop
                data = data[:self.n_channels, :]

            return data

        except Exception as e:
            logger.error(f"Error loading EEG {eeg_path}: {str(e)}")
            # Return zeros as fallback
            n_samples = int(self.duration * self.sampling_rate)
            return np.zeros((self.n_channels, n_samples), dtype=np.float32)

    def _augment_eeg(self, eeg: np.ndarray) -> np.ndarray:
        """
        Apply data augmentation to EEG signal.

        Args:
            eeg: Shape (n_channels, n_samples)

        Returns:
            Augmented EEG signal
        """
        if not self.augment:
            return eeg

        # Random amplitude scaling (80%-120%)
        if np.random.rand() < 0.5:
            scale = np.random.uniform(0.8, 1.2)
            eeg = eeg * scale

        # Add random Gaussian noise (SNR = 20-30 dB)
        if np.random.rand() < 0.3:
            noise_level = np.random.uniform(0.01, 0.05) * np.std(eeg)
            noise = np.random.randn(*eeg.shape) * noise_level
            eeg = eeg + noise

        # Random temporal shift (up to 0.5 seconds)
        if np.random.rand() < 0.3:
            shift = np.random.randint(-self.sampling_rate // 2, self.sampling_rate // 2)
            eeg = np.roll(eeg, shift, axis=1)

        return eeg

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        # Tokenize text
        if self.tokenizer:
            tokens = self.tokenizer(
                sample['text'],
                padding='max_length',
                max_length=self.max_length,
                truncation=True,
                return_tensors='pt'
            )
            input_ids = tokens['input_ids'].squeeze(0)
            attention_mask = tokens['attention_mask'].squeeze(0)
        else:
            # Dummy tokens if no tokenizer
            input_ids = torch.zeros(self.max_length, dtype=torch.long)
            attention_mask = torch.zeros(self.max_length, dtype=torch.long)

        # Load and preprocess EEG
        eeg = self._load_eeg(sample['eeg_path'])
        eeg = self._augment_eeg(eeg)
        eeg = torch.tensor(eeg, dtype=torch.float32)

        # Normalize EEG
        eeg = (eeg - eeg.mean()) / (eeg.std() + 1e-8)

        label = torch.tensor(sample['label'], dtype=torch.long)

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'eeg': eeg,
            'label': label,
            'patient_id': sample['patient_id']
        }


class ClinicalBERTEncoder(nn.Module):
    """
    Text encoder using ClinicalBERT from models/diagnostic/clinical_bert.py

    Uses the registered model 'clinical_bert_epilepsy'.
    """

    def __init__(self, embedding_dim: int = 256, freeze_bert: bool = False):
        super().__init__()

        # Load ClinicalBERT from registry
        logger.info("Loading ClinicalBERT from models/diagnostic/clinical_bert.py...")
        self.clinical_bert = get_model('clinical_bert_epilepsy')

        if freeze_bert:
            for param in self.clinical_bert.bert.parameters():
                param.requires_grad = False
            logger.info("BERT encoder frozen (only projection trainable)")

        # Get BERT hidden size
        bert_hidden_size = self.clinical_bert.bert.config.hidden_size

        # Projection to embedding space
        self.projection = nn.Sequential(
            nn.Linear(bert_hidden_size, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(embedding_dim, embedding_dim)
        )

    def forward(self, input_ids, attention_mask):
        # Get BERT outputs using CLS token
        outputs = self.clinical_bert.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        cls_output = outputs.last_hidden_state[:, 0, :]

        return self.projection(cls_output)


class EEGCNNTransformerEncoder(nn.Module):
    """
    EEG signal encoder using CNN-Transformer from models/eeg/cnn_transformer.py

    Uses the registered model 'eeg_ct_epilepsy'.
    """

    def __init__(self, embedding_dim: int = 256):
        super().__init__()

        # Load CNN-Transformer from registry
        logger.info("Loading CNN-Transformer from models/eeg/cnn_transformer.py...")
        self.cnn_transformer = get_model('eeg_ct_epilepsy')

        # Get feature dimension from CNN-Transformer
        # The model outputs features before classification
        feature_dim = 128  # embed_dim from CNN-Transformer config

        # Projection to embedding space
        self.projection = nn.Sequential(
            nn.Linear(feature_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(embedding_dim, embedding_dim)
        )

    def forward(self, x):
        # Extract features (use feature_hook from CNN-Transformer)
        _ = self.cnn_transformer(x)
        features = self.cnn_transformer.feature_hook  # Shape: (batch, embed_dim)

        return self.projection(features)


class MultimodalEpilepsyClassifier(nn.Module):
    """
    Multimodal classifier combining ClinicalBERT + CNN-Transformer.

    Uses registered models:
    - models/diagnostic/clinical_bert.py (clinical_bert_epilepsy)
    - models/eeg/cnn_transformer.py (eeg_ct_epilepsy)

    Fusion strategies:
    - concat: Concatenate embeddings
    - add: Add embeddings
    - attention: Attention-weighted fusion (default)
    """

    def __init__(
        self,
        embedding_dim: int = 256,
        num_classes: int = 3,
        fusion: str = 'attention',
        freeze_bert: bool = False
    ):
        super().__init__()

        # Encoders
        self.text_encoder = ClinicalBERTEncoder(embedding_dim, freeze_bert)
        self.eeg_encoder = EEGCNNTransformerEncoder(embedding_dim)
        self.fusion = fusion

        # Fusion mechanism
        if fusion == 'attention':
            self.text_attention = nn.Linear(embedding_dim, 1)
            self.eeg_attention = nn.Linear(embedding_dim, 1)
            classifier_input = embedding_dim
        elif fusion == 'concat':
            classifier_input = embedding_dim * 2
        else:  # add
            classifier_input = embedding_dim

        # Classifier head
        self.classifier = nn.Sequential(
            nn.Linear(classifier_input, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, num_classes)
        )

        # Temperature for contrastive learning
        self.temperature = nn.Parameter(torch.ones([]) * 0.07)

    def forward(self, input_ids, attention_mask, eeg, return_embeddings=False):
        # Encode text and EEG
        text_emb = self.text_encoder(input_ids, attention_mask)
        eeg_emb = self.eeg_encoder(eeg)

        # Normalize embeddings
        text_emb_norm = nn.functional.normalize(text_emb, dim=-1)
        eeg_emb_norm = nn.functional.normalize(eeg_emb, dim=-1)

        # Fusion
        if self.fusion == 'attention':
            text_weight = torch.sigmoid(self.text_attention(text_emb))
            eeg_weight = torch.sigmoid(self.eeg_attention(eeg_emb))

            total_weight = text_weight + eeg_weight + 1e-8
            text_weight = text_weight / total_weight
            eeg_weight = eeg_weight / total_weight

            fused = text_weight * text_emb_norm + eeg_weight * eeg_emb_norm
        elif self.fusion == 'concat':
            fused = torch.cat([text_emb_norm, eeg_emb_norm], dim=-1)
        else:  # add
            fused = text_emb_norm + eeg_emb_norm

        logits = self.classifier(fused)

        if return_embeddings:
            return logits, text_emb_norm, eeg_emb_norm
        return logits

    def contrastive_loss(self, text_emb, eeg_emb):
        """CLIP-style contrastive loss."""
        logits = torch.matmul(text_emb, eeg_emb.T) / self.temperature
        labels = torch.arange(len(text_emb), device=text_emb.device)

        loss_t2e = nn.functional.cross_entropy(logits, labels)
        loss_e2t = nn.functional.cross_entropy(logits.T, labels)

        return (loss_t2e + loss_e2t) / 2


class MultimodalEpilepsyTrainer:
    """
    Trainer for multimodal epilepsy model using ClinicalBERT + CNN-Transformer.

    Mirrors MultimodalTrainer from train_multimodal.py but for EEG data.
    """

    def __init__(self, config: dict, train_loader=None, val_loader=None):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Load HuggingFace tokenizer
        tokenizer_name = config.get('tokenizer', 'emilyalsentzer/Bio_ClinicalBERT')
        logger.info(f"Loading HuggingFace tokenizer: {tokenizer_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

        # Create dataloaders
        if train_loader is not None and val_loader is not None:
            self.train_loader = train_loader
            self.val_loader = val_loader
        else:
            logger.info("Creating dataloaders...")
            self.train_loader = self._create_dataloader('train')
            self.val_loader = self._create_dataloader('val')

        # Create multimodal model
        logger.info("Creating multimodal epilepsy model (ClinicalBERT + CNN-Transformer)...")
        self.model = MultimodalEpilepsyClassifier(
            embedding_dim=config.get('embedding_dim', 256),
            num_classes=3,  # normal, seizure, preictal
            fusion=config.get('fusion', 'attention'),
            freeze_bert=config.get('freeze_bert', False)
        ).to(self.device)

        # Print model info
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        logger.info(f"Total parameters: {total_params:,}")
        logger.info(f"Trainable parameters: {trainable_params:,}")

        # Optimizer with differential learning rates
        bert_params = list(self.model.text_encoder.clinical_bert.bert.parameters())
        other_params = [p for p in self.model.parameters()
                       if not any(p is bp for bp in bert_params)]

        self.optimizer = optim.AdamW([
            {'params': bert_params, 'lr': config.get('bert_lr', 2e-5)},
            {'params': other_params, 'lr': config.get('learning_rate', 1e-4)}
        ], weight_decay=config.get('weight_decay', 0.05))

        # Learning rate scheduler
        total_steps = len(self.train_loader) * config.get('epochs', 50)
        warmup_steps = int(total_steps * config.get('warmup_ratio', 0.1))
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )

        # Loss functions
        self.criterion = nn.CrossEntropyLoss()
        self.scaler = GradScaler()

        # Tracking
        self.best_val_acc = 0.0
        self.history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}

    def _create_dataloader(self, split: str) -> DataLoader:
        """Create dataloader for given split."""
        dataset = MultimodalEEGDataset(
            text_dir=self.config['text_dir'],
            eeg_dir=self.config['eeg_dir'],
            split=split,
            tokenizer=self.tokenizer,
            max_length=self.config.get('max_length', 256),
            sampling_rate=self.config.get('sampling_rate', 256),
            duration=self.config.get('duration', 10.0),
            n_channels=self.config.get('n_channels', 21),
            augment=(split == 'train')
        )

        return DataLoader(
            dataset,
            batch_size=self.config.get('batch_size', 8),
            shuffle=(split == 'train'),
            num_workers=self.config.get('num_workers', 4),
            pin_memory=True
        )

    def train_epoch(self, epoch: int):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch}')
        for batch_idx, batch in enumerate(pbar):
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            eeg = batch['eeg'].to(self.device)
            labels = batch['label'].to(self.device)

            # Mixed precision training
            with autocast():
                logits, text_emb, eeg_emb = self.model(
                    input_ids, attention_mask, eeg, return_embeddings=True
                )

                # Classification loss
                cls_loss = self.criterion(logits, labels)

                # Contrastive loss
                contrastive_loss = self.model.contrastive_loss(text_emb, eeg_emb)

                # Combined loss
                loss = cls_loss + self.config.get('contrastive_weight', 0.1) * contrastive_loss

            # Backward pass with gradient scaling
            self.scaler.scale(loss).backward()

            # Gradient clipping
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()
            self.optimizer.zero_grad()

            # Track metrics
            total_loss += loss.item()
            _, predicted = torch.max(logits, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100 * correct / total:.2f}%'
            })

        train_loss = total_loss / len(self.train_loader)
        train_acc = 100 * correct / total

        return train_loss, train_acc

    @torch.no_grad()
    def validate(self):
        """Validate the model."""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        for batch in tqdm(self.val_loader, desc='Validation'):
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            eeg = batch['eeg'].to(self.device)
            labels = batch['label'].to(self.device)

            with autocast():
                logits, text_emb, eeg_emb = self.model(
                    input_ids, attention_mask, eeg, return_embeddings=True
                )

                cls_loss = self.criterion(logits, labels)
                contrastive_loss = self.model.contrastive_loss(text_emb, eeg_emb)
                loss = cls_loss + self.config.get('contrastive_weight', 0.1) * contrastive_loss

            total_loss += loss.item()
            _, predicted = torch.max(logits, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        val_loss = total_loss / len(self.val_loader)
        val_acc = 100 * correct / total

        return val_loss, val_acc

    def train(self):
        """Full training loop."""
        logger.info("Starting training...")

        for epoch in range(1, self.config.get('epochs', 50) + 1):
            # Train
            train_loss, train_acc = self.train_epoch(epoch)
            logger.info(f"Epoch {epoch} - Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")

            # Validate
            val_loss, val_acc = self.validate()
            logger.info(f"Epoch {epoch} - Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")

            # Track history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)

            # Save best model
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.save_checkpoint('best_model.pt')
                logger.info(f"✓ New best model saved (val_acc: {val_acc:.2f}%)")

            # Save checkpoint every N epochs
            if epoch % self.config.get('save_every', 10) == 0:
                self.save_checkpoint(f'checkpoint_epoch_{epoch}.pt')

        logger.info(f"Training complete! Best val acc: {self.best_val_acc:.2f}%")

    def save_checkpoint(self, filename: str):
        """Save model checkpoint."""
        checkpoint_dir = Path(self.config.get('checkpoint_dir', 'models/checkpoints/epilepsy'))
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        checkpoint_path = checkpoint_dir / filename

        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'config': self.config,
            'history': self.history,
            'best_val_acc': self.best_val_acc
        }, checkpoint_path)

        logger.info(f"Checkpoint saved: {checkpoint_path}")


def main():
    parser = argparse.ArgumentParser(description='Train multimodal epilepsy model')
    parser.add_argument('--text_dir', type=str, required=True,
                       help='Directory containing clinical text JSONL files')
    parser.add_argument('--eeg_dir', type=str, required=True,
                       help='Directory containing EEG recordings (EDF format)')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=8,
                       help='Batch size')
    parser.add_argument('--learning_rate', type=float, default=1e-4,
                       help='Learning rate')
    parser.add_argument('--bert_lr', type=float, default=2e-5,
                       help='BERT learning rate')
    parser.add_argument('--embedding_dim', type=int, default=256,
                       help='Embedding dimension')
    parser.add_argument('--fusion', type=str, default='attention',
                       choices=['attention', 'concat', 'add'],
                       help='Fusion strategy')
    parser.add_argument('--freeze_bert', action='store_true',
                       help='Freeze BERT encoder')
    parser.add_argument('--checkpoint_dir', type=str, default='models/checkpoints/epilepsy',
                       help='Directory to save checkpoints')

    args = parser.parse_args()

    config = {
        'text_dir': args.text_dir,
        'eeg_dir': args.eeg_dir,
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'learning_rate': args.learning_rate,
        'bert_lr': args.bert_lr,
        'embedding_dim': args.embedding_dim,
        'fusion': args.fusion,
        'freeze_bert': args.freeze_bert,
        'checkpoint_dir': args.checkpoint_dir,
        'max_length': 256,
        'sampling_rate': 256,
        'duration': 10.0,
        'n_channels': 21,
        'num_workers': 4,
        'weight_decay': 0.05,
        'warmup_ratio': 0.1,
        'contrastive_weight': 0.1,
        'save_every': 10,
        'tokenizer': 'emilyalsentzer/Bio_ClinicalBERT'
    }

    logger.info("Configuration:")
    for key, value in config.items():
        logger.info(f"  {key}: {value}")

    # Create trainer and train
    trainer = MultimodalEpilepsyTrainer(config)
    trainer.train()


if __name__ == '__main__':
    main()
