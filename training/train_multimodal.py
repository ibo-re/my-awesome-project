#!/usr/bin/env python3
"""
Multimodal Training: ClinicalBERT (Text) + ResNet3D (MRI Images)

Trains multimodal model for Alzheimer's disease classification using:
- models/diagnostic/clinical_bert.py (ClinicalBERT - pretrained on clinical notes)
- models/imaging/resnet3d.py (ResNet3D - for 3D MRI classification)

This version uses proper pretrained models and HuggingFace tokenizers.

Usage:
    python training/train_multimodal.py \
        --text_dir data/diagnostic_text_matched \
        --image_dir ~/adni-training \
        --epochs 50 \
        --batch_size 4

Models Used:
    - Text: models/diagnostic/clinical_bert.py (clinical_bert_epilepsy)
    - Image: models/imaging/resnet3d.py (resnet3d-classification)
"""

import argparse
import sys
import json
import re
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingWarmRestarts
from torch.cuda.amp import GradScaler, autocast
import numpy as np
from tqdm import tqdm
import logging
import pydicom
from collections import Counter
from sklearn.model_selection import StratifiedKFold

# HuggingFace tokenizer
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

sys.path.append(str(Path(__file__).parent.parent))

# Import from YOUR model registry
from models import get_model
from models.imaging.resnet3d import ResNet3D

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# Label mapping for Alzheimer's classification
LABEL_MAP = {'CN': 0, 'MCI': 1, 'AD': 2}
LABEL_NAMES = ['CN', 'MCI', 'AD']


class MultimodalADNIDataset(Dataset):
    """
    Dataset that pairs clinical text with MRI images.

    Expects:
    - JSONL files with clinical text in text_dir
    - DICOM folders with MRI scans in image_dir
    """

    def __init__(
        self,
        text_dir: str,
        image_dir: str,
        split: str = 'train',
        tokenizer=None,
        max_length: int = 256,
        image_size: tuple = (64, 64, 64),
        augment: bool = False
    ):
        self.text_dir = Path(text_dir)
        self.image_dir = Path(image_dir)
        self.split = split
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.image_size = image_size
        self.augment = augment and (split == 'train')

        self.samples = []
        self._load_samples()

    def _load_samples(self):
        """Load samples that have both text and images."""
        jsonl_path = self.text_dir / f'{self.split}.jsonl'
        if not jsonl_path.exists():
            logger.warning(f"Not found: {jsonl_path}")
            return

        subject_pattern = re.compile(r'(\d{3}_S_\d{4,5})')

        with open(jsonl_path, 'r') as f:
            for line in f:
                if line.strip():
                    data = json.loads(line)
                    patient_id = data.get('patient_id', '')

                    # Get diagnosis
                    diagnosis = data.get('diagnosis', data.get('label', ''))
                    if isinstance(diagnosis, dict):
                        diagnosis = diagnosis.get('primary', '')

                    # Normalize diagnosis
                    if diagnosis:
                        diag_lower = diagnosis.lower()
                        if 'normal' in diag_lower:
                            diagnosis = 'CN'
                        elif 'alzheimer' in diag_lower:
                            diagnosis = 'AD'
                        elif 'mild cognitive' in diag_lower or 'mci' in diag_lower:
                            diagnosis = 'MCI'

                    if diagnosis not in LABEL_MAP:
                        continue

                    # Extract PTID
                    match = subject_pattern.search(patient_id)
                    if not match:
                        continue
                    ptid = match.group(1)

                    # Check if image folder exists
                    image_path = data.get('image_path', '')
                    if image_path:
                        image_folder = self.image_dir / image_path
                    else:
                        image_folder = self.image_dir / self.split / diagnosis / ptid

                    if not image_folder.exists():
                        image_folder = self.image_dir / self.split / 'images' / ptid
                        if not image_folder.exists():
                            continue

                    # Construct clinical text
                    text_parts = []

                    patient_info = data.get('patient_info', {})
                    if patient_info:
                        age = patient_info.get('age', '')
                        gender = patient_info.get('gender', '')
                        if age or gender:
                            text_parts.append(f"Patient: {age} year old {gender}.")

                    symptoms = data.get('symptoms', [])
                    if symptoms:
                        text_parts.append(f"Symptoms: {', '.join(symptoms)}.")

                    cog_tests = data.get('cognitive_tests', {})
                    if cog_tests:
                        tests_str = ', '.join([f"{k}: {v}" for k, v in cog_tests.items()])
                        text_parts.append(f"Cognitive tests: {tests_str}.")

                    imaging_notes = data.get('imaging_notes', '')
                    if imaging_notes:
                        text_parts.append(f"Imaging findings: {imaging_notes}")

                    text = ' '.join(text_parts)
                    if not text:
                        continue

                    self.samples.append({
                        'ptid': ptid,
                        'text': text,
                        'diagnosis': diagnosis,
                        'label': LABEL_MAP[diagnosis],
                        'image_folder': image_folder
                    })

        logger.info(f"Loaded {len(self.samples)} {self.split} samples with both text and images")

    def _load_dicom_volume(self, folder: Path) -> np.ndarray:
        """Load DICOM files and create 3D volume."""
        dcm_files = sorted(folder.glob('*.dcm'))
        if not dcm_files:
            dcm_files = sorted(folder.glob('*.DCM'))

        if not dcm_files:
            return np.zeros(self.image_size, dtype=np.float32)

        slices = []
        for dcm_file in dcm_files:
            try:
                ds = pydicom.dcmread(dcm_file)
                slices.append(ds.pixel_array.astype(np.float32))
            except Exception:
                continue

        if not slices:
            return np.zeros(self.image_size, dtype=np.float32)

        volume = np.stack(slices, axis=0)

        # Normalize to [0, 1]
        volume = (volume - volume.min()) / (volume.max() - volume.min() + 1e-8)

        # Resize to target size
        volume = self._resize_volume(volume, self.image_size)

        if self.augment:
            volume = self._augment_volume(volume)

        return volume.astype(np.float32)

    def _augment_volume(self, volume: np.ndarray) -> np.ndarray:
        """Apply random augmentations to 3D volume."""
        if np.random.random() > 0.5:
            volume = np.flip(volume, axis=0).copy()
        if np.random.random() > 0.5:
            volume = np.flip(volume, axis=1).copy()

        if np.random.random() > 0.5:
            shift = np.random.uniform(-0.1, 0.1)
            volume = np.clip(volume + shift, 0, 1)

        if np.random.random() > 0.7:
            noise = np.random.normal(0, 0.02, volume.shape)
            volume = np.clip(volume + noise, 0, 1)

        return volume

    def _resize_volume(self, volume: np.ndarray, target_size: tuple) -> np.ndarray:
        """Resize 3D volume to target size."""
        from scipy.ndimage import zoom

        current_size = volume.shape
        zoom_factors = [t / c for t, c in zip(target_size, current_size)]
        resized = zoom(volume, zoom_factors, order=1)
        return resized

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        # Tokenize text using HuggingFace tokenizer
        if self.tokenizer:
            encoding = self.tokenizer(
                sample['text'],
                max_length=self.max_length,
                padding='max_length',
                truncation=True,
                return_tensors='pt'
            )
            input_ids = encoding['input_ids'].squeeze(0)
            attention_mask = encoding['attention_mask'].squeeze(0)
        else:
            input_ids = torch.zeros(self.max_length, dtype=torch.long)
            attention_mask = torch.ones(self.max_length, dtype=torch.long)

        # Load image volume
        volume = self._load_dicom_volume(sample['image_folder'])
        volume = torch.from_numpy(volume).unsqueeze(0)

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'image': volume,
            'label': torch.tensor(sample['label'], dtype=torch.long),
            'ptid': sample['ptid']
        }


class ClinicalBERTEncoder(nn.Module):
    """
    Text encoder using YOUR ClinicalBERT model from models/diagnostic/clinical_bert.py

    Uses the registered model 'clinical_bert_epilepsy' which wraps Bio_ClinicalBERT.
    """

    def __init__(self, embedding_dim: int = 256, freeze_bert: bool = False):
        super().__init__()

        # Load YOUR ClinicalBERT model from the registry
        logger.info("Loading ClinicalBERT from models/diagnostic/clinical_bert.py...")
        self.clinical_bert = get_model('clinical_bert_epilepsy')

        # Optionally freeze BERT layers for faster training
        if freeze_bert:
            for param in self.clinical_bert.bert.parameters():
                param.requires_grad = False
            logger.info("BERT layers frozen - only training projection head")

        # Get BERT hidden size (768 for Bio_ClinicalBERT)
        bert_hidden_size = self.clinical_bert.bert.config.hidden_size

        # Projection to embedding space (increased dropout for regularization)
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


class ResNet3DEncoder(nn.Module):
    """
    Image encoder using YOUR ResNet3D model from models/imaging/resnet3d.py

    Uses the registered model 'resnet3d-classification' for 3D MRI feature extraction.
    """

    def __init__(self, embedding_dim: int = 256):
        super().__init__()

        # Load YOUR ResNet3D model from the registry
        logger.info("Loading ResNet3D from models/imaging/resnet3d.py...")
        self.resnet3d = get_model('resnet3d-classification')

        # Get feature dimension from ResNet3D
        feature_dim = self.resnet3d.feature_dim  # 512 for ResNet-18

        # Projection to embedding space (increased dropout for regularization)
        self.projection = nn.Sequential(
            nn.Linear(feature_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(embedding_dim, embedding_dim)
        )

    def forward(self, x):
        # Extract features (before final classifier)
        features = self.resnet3d.extract_features(x)
        return self.projection(features)


class MultimodalClassifier(nn.Module):
    """
    Multimodal classifier combining ClinicalBERT + ResNet3D.

    Uses YOUR registered models:
    - models/diagnostic/clinical_bert.py (clinical_bert_epilepsy)
    - models/imaging/resnet3d.py (resnet3d-classification)

    Fusion strategies:
    - concat: Concatenate embeddings
    - add: Add embeddings
    - attention: Attention-weighted fusion
    """

    def __init__(
        self,
        embedding_dim: int = 256,
        num_classes: int = 3,
        fusion: str = 'attention',
        freeze_bert: bool = False
    ):
        super().__init__()

        # Use YOUR models from the registry
        self.text_encoder = ClinicalBERTEncoder(embedding_dim, freeze_bert)
        self.image_encoder = ResNet3DEncoder(embedding_dim)
        self.fusion = fusion

        if fusion == 'attention':
            self.text_attention = nn.Linear(embedding_dim, 1)
            self.image_attention = nn.Linear(embedding_dim, 1)
            classifier_input = embedding_dim
        elif fusion == 'concat':
            classifier_input = embedding_dim * 2
        else:  # add
            classifier_input = embedding_dim

        self.classifier = nn.Sequential(
            nn.Linear(classifier_input, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.5),  # Higher dropout for regularization
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.4),  # Higher dropout for regularization
            nn.Linear(128, num_classes)
        )

        # Temperature for contrastive learning
        self.temperature = nn.Parameter(torch.ones([]) * 0.07)

    def forward(self, input_ids, attention_mask, image, return_embeddings=False):
        # Encode text and image
        text_emb = self.text_encoder(input_ids, attention_mask)
        image_emb = self.image_encoder(image)

        # Normalize embeddings
        text_emb_norm = nn.functional.normalize(text_emb, dim=-1)
        image_emb_norm = nn.functional.normalize(image_emb, dim=-1)

        # Fusion
        if self.fusion == 'attention':
            text_weight = torch.sigmoid(self.text_attention(text_emb))
            image_weight = torch.sigmoid(self.image_attention(image_emb))

            total_weight = text_weight + image_weight + 1e-8
            text_weight = text_weight / total_weight
            image_weight = image_weight / total_weight

            fused = text_weight * text_emb_norm + image_weight * image_emb_norm
        elif self.fusion == 'concat':
            fused = torch.cat([text_emb_norm, image_emb_norm], dim=-1)
        else:  # add
            fused = text_emb_norm + image_emb_norm

        logits = self.classifier(fused)

        if return_embeddings:
            return logits, text_emb_norm, image_emb_norm
        return logits

    def contrastive_loss(self, text_emb, image_emb):
        """CLIP-style contrastive loss."""
        logits = torch.matmul(text_emb, image_emb.T) / self.temperature
        labels = torch.arange(len(text_emb), device=text_emb.device)

        loss_t2i = nn.functional.cross_entropy(logits, labels)
        loss_i2t = nn.functional.cross_entropy(logits.T, labels)

        return (loss_t2i + loss_i2t) / 2


class MultimodalTrainer:
    """
    Trainer for multimodal model using ClinicalBERT + ResNet3D.

    Key features:
    - Uses pretrained Bio_ClinicalBERT for text (via your model registry)
    - Uses ResNet3D for images (via your model registry)
    - HuggingFace tokenizer for proper text processing
    - Differential learning rates for pretrained vs new layers
    - Mixed precision training (AMP) for faster training
    - Gradient accumulation for larger effective batch size
    - Learning rate warmup for stable training
    - K-fold cross-validation support
    """

    def __init__(self, config: dict, train_loader=None, val_loader=None):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Load HuggingFace tokenizer (matches ClinicalBERT)
        tokenizer_name = config.get('tokenizer', 'emilyalsentzer/Bio_ClinicalBERT')
        logger.info(f"Loading HuggingFace tokenizer: {tokenizer_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

        # Create dataloaders (or use provided ones for k-fold)
        if train_loader is not None and val_loader is not None:
            self.train_loader = train_loader
            self.val_loader = val_loader
        else:
            logger.info("Creating dataloaders...")
            self.train_loader = self._create_dataloader('train')
            self.val_loader = self._create_dataloader('val')

        # Create multimodal model using YOUR registered models
        logger.info("Creating multimodal model with ClinicalBERT + ResNet3D...")
        self.model = MultimodalClassifier(
            embedding_dim=config.get('embedding_dim', 256),
            num_classes=3,
            fusion=config.get('fusion', 'attention'),
            freeze_bert=config.get('freeze_bert', False)
        ).to(self.device)

        # Print model info
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        logger.info(f"Total parameters: {total_params:,}")
        logger.info(f"Trainable parameters: {trainable_params:,}")

        # Optimizer with differential learning rates and higher weight decay
        bert_params = list(self.model.text_encoder.clinical_bert.bert.parameters())
        other_params = [p for p in self.model.parameters()
                       if not any(p is bp for bp in bert_params)]

        # Increased weight decay (0.05) to reduce overfitting
        self.optimizer = optim.AdamW([
            {'params': bert_params, 'lr': config.get('bert_lr', 2e-5)},
            {'params': other_params, 'lr': config.get('learning_rate', 1e-4)}
        ], weight_decay=config.get('weight_decay', 0.05))

        # Gradient accumulation settings
        self.grad_accum_steps = config.get('grad_accum_steps', 4)
        effective_batch = config.get('batch_size', 4) * self.grad_accum_steps
        logger.info(f"Gradient accumulation: {self.grad_accum_steps} steps, effective batch size: {effective_batch}")

        # Mixed precision training
        self.use_amp = config.get('use_amp', True) and torch.cuda.is_available()
        self.scaler = GradScaler() if self.use_amp else None
        if self.use_amp:
            logger.info("Mixed precision training (AMP) enabled")

        # Learning rate scheduler with warmup
        num_training_steps = len(self.train_loader) * config.get('epochs', 50) // self.grad_accum_steps
        num_warmup_steps = int(num_training_steps * config.get('warmup_ratio', 0.1))

        self.scheduler_type = config.get('scheduler', 'warmup_linear')
        if self.scheduler_type == 'warmup_linear':
            self.scheduler = get_linear_schedule_with_warmup(
                self.optimizer,
                num_warmup_steps=num_warmup_steps,
                num_training_steps=num_training_steps
            )
            logger.info(f"Using warmup+linear decay scheduler: {num_warmup_steps} warmup steps")
        elif self.scheduler_type == 'cosine_warm_restarts':
            self.scheduler = CosineAnnealingWarmRestarts(
                self.optimizer, T_0=10, T_mult=2, eta_min=1e-7
            )
            logger.info("Using cosine annealing with warm restarts scheduler")
        else:
            self.scheduler = ReduceLROnPlateau(
                self.optimizer, mode='min', factor=0.5, patience=5, min_lr=1e-7
            )
            logger.info("Using ReduceLROnPlateau scheduler")

        # Compute class weights
        class_weights = self._compute_class_weights()
        if class_weights is not None:
            class_weights = class_weights.to(self.device)
            logger.info(f"Using class weights: {class_weights}")

        # Higher label smoothing (0.15) to reduce overconfidence
        self.ce_loss = nn.CrossEntropyLoss(
            weight=class_weights,
            label_smoothing=config.get('label_smoothing', 0.15)
        )
        self.contrastive_weight = config.get('contrastive_weight', 0.2)

        self.patience = config.get('patience', 10)
        self.early_stop_counter = 0
        self.best_val_acc = 0

    def _compute_class_weights(self):
        """Compute class weights for imbalanced data."""
        try:
            labels = [s['label'] for s in self.train_loader.dataset.samples]
            counts = Counter(labels)
            total = sum(counts.values())
            weights = [total / (len(counts) * counts[i]) for i in range(len(counts))]
            return torch.tensor(weights, dtype=torch.float32)
        except Exception as e:
            logger.warning(f"Could not compute class weights: {e}")
            return None

    def _create_dataloader(self, split: str):
        dataset = MultimodalADNIDataset(
            text_dir=self.config['text_dir'],
            image_dir=self.config['image_dir'],
            split=split,
            tokenizer=self.tokenizer,
            max_length=self.config.get('max_length', 256),
            image_size=tuple(self.config.get('image_size', [64, 64, 64])),
            augment=(split == 'train')
        )

        return DataLoader(
            dataset,
            batch_size=self.config.get('batch_size', 4),
            shuffle=(split == 'train'),
            num_workers=self.config.get('num_workers', 2),
            pin_memory=True
        )

    def train_epoch(self, epoch: int):
        self.model.train()
        total_loss = 0
        total_ce_loss = 0
        total_contrastive_loss = 0
        correct = 0
        total = 0
        step_count = 0

        self.optimizer.zero_grad()  # Zero gradients once at start
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch}')

        for batch_idx, batch in enumerate(pbar):
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            images = batch['image'].to(self.device)
            labels = batch['label'].to(self.device)

            # Mixed precision forward pass
            if self.use_amp:
                with autocast():
                    logits, text_emb, image_emb = self.model(
                        input_ids, attention_mask, images, return_embeddings=True
                    )
                    ce_loss = self.ce_loss(logits, labels)
                    contrastive_loss = self.model.contrastive_loss(text_emb, image_emb)
                    loss = (ce_loss + self.contrastive_weight * contrastive_loss) / self.grad_accum_steps

                # Scale loss for gradient accumulation
                self.scaler.scale(loss).backward()
            else:
                logits, text_emb, image_emb = self.model(
                    input_ids, attention_mask, images, return_embeddings=True
                )
                ce_loss = self.ce_loss(logits, labels)
                contrastive_loss = self.model.contrastive_loss(text_emb, image_emb)
                loss = (ce_loss + self.contrastive_weight * contrastive_loss) / self.grad_accum_steps
                loss.backward()

            # Gradient accumulation: only update weights every grad_accum_steps
            if (batch_idx + 1) % self.grad_accum_steps == 0 or (batch_idx + 1) == len(self.train_loader):
                if self.use_amp:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    self.optimizer.step()

                # Step scheduler (for warmup_linear and cosine)
                if self.scheduler_type in ['warmup_linear', 'cosine_warm_restarts']:
                    self.scheduler.step()

                self.optimizer.zero_grad()
                step_count += 1

            # Accumulate metrics (use unscaled loss for logging)
            total_loss += loss.item() * self.grad_accum_steps
            total_ce_loss += ce_loss.item()
            total_contrastive_loss += contrastive_loss.item()

            preds = logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            current_lr = self.optimizer.param_groups[0]['lr']
            pbar.set_postfix({
                'loss': f'{loss.item() * self.grad_accum_steps:.4f}',
                'acc': f'{100*correct/total:.1f}%',
                'lr': f'{current_lr:.2e}'
            })

        return {
            'loss': total_loss / len(self.train_loader),
            'ce_loss': total_ce_loss / len(self.train_loader),
            'contrastive_loss': total_contrastive_loss / len(self.train_loader),
            'accuracy': correct / total
        }

    @torch.no_grad()
    def validate(self):
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        all_preds = []
        all_labels = []

        for batch in tqdm(self.val_loader, desc='Validation'):
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            images = batch['image'].to(self.device)
            labels = batch['label'].to(self.device)

            logits = self.model(input_ids, attention_mask, images)
            loss = self.ce_loss(logits, labels)

            total_loss += loss.item()
            preds = logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

        # Per-class accuracy
        class_correct = {i: 0 for i in range(3)}
        class_total = {i: 0 for i in range(3)}
        for p, l in zip(all_preds, all_labels):
            class_total[l] += 1
            if p == l:
                class_correct[l] += 1

        logger.info("Per-class accuracy:")
        for i, name in enumerate(LABEL_NAMES):
            if class_total[i] > 0:
                acc = 100 * class_correct[i] / class_total[i]
                logger.info(f"  {name}: {acc:.1f}% ({class_correct[i]}/{class_total[i]})")

        return {
            'loss': total_loss / len(self.val_loader),
            'accuracy': correct / total,
            'predictions': all_preds,
            'labels': all_labels
        }

    def train(self, epochs: int):
        logger.info(f"\nStarting training for {epochs} epochs...")
        logger.info(f"Device: {self.device}")
        logger.info(f"Train samples: {len(self.train_loader.dataset)}")
        logger.info(f"Val samples: {len(self.val_loader.dataset)}")

        best_val_loss = float('inf')
        best_val_acc = 0
        checkpoint_dir = Path(self.config.get('checkpoint_dir', 'models/checkpoints/multimodal'))
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        for epoch in range(1, epochs + 1):
            train_metrics = self.train_epoch(epoch)
            logger.info(f"\nEpoch {epoch} Train: "
                       f"Loss={train_metrics['loss']:.4f}, "
                       f"CE={train_metrics['ce_loss']:.4f}, "
                       f"Contrastive={train_metrics['contrastive_loss']:.4f}, "
                       f"Acc={100*train_metrics['accuracy']:.1f}%")

            val_metrics = self.validate()
            logger.info(f"Epoch {epoch} Val: "
                       f"Loss={val_metrics['loss']:.4f}, "
                       f"Acc={100*val_metrics['accuracy']:.1f}%")

            # Only step ReduceLROnPlateau here (other schedulers step in train_epoch)
            if self.scheduler_type == 'plateau':
                self.scheduler.step(val_metrics['loss'])
            current_lr = self.optimizer.param_groups[0]['lr']
            logger.info(f"Current LR (BERT): {current_lr:.2e}")

            # Track best model by LOSS (not accuracy) - prevents early saturation
            if val_metrics['loss'] < best_val_loss:
                best_val_loss = val_metrics['loss']
                best_val_acc = val_metrics['accuracy']
                self.early_stop_counter = 0

                # Save complete multimodal model
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'scheduler_state_dict': self.scheduler.state_dict(),
                    'val_loss': best_val_loss,
                    'val_accuracy': best_val_acc,
                    'config': self.config
                }, checkpoint_dir / 'best_model.pt')

                # Save separate encoder checkpoints for individual agents
                # 1. ClinicalBERT for DiagnosticAgent
                torch.save({
                    'epoch': epoch,
                    'bert_state_dict': self.model.text_encoder.clinical_bert.bert.state_dict(),
                    'classifier_state_dict': self.model.text_encoder.clinical_bert.classifier.state_dict(),
                    'projection_state_dict': self.model.text_encoder.projection.state_dict(),
                    'val_loss': best_val_loss,
                    'val_accuracy': best_val_acc
                }, checkpoint_dir / 'clinical_bert_encoder.pt')

                # 2. ResNet3D for ImagingAgent
                torch.save({
                    'epoch': epoch,
                    'resnet3d_state_dict': self.model.image_encoder.resnet3d.state_dict(),
                    'projection_state_dict': self.model.image_encoder.projection.state_dict(),
                    'val_loss': best_val_loss,
                    'val_accuracy': best_val_acc
                }, checkpoint_dir / 'resnet3d_encoder.pt')

                # 3. Fusion layer and classifier (for multimodal inference)
                fusion_state = {
                    'epoch': epoch,
                    'classifier_state_dict': self.model.classifier.state_dict(),
                    'temperature': self.model.temperature.item(),
                    'fusion_type': self.model.fusion,
                    'val_loss': best_val_loss,
                    'val_accuracy': best_val_acc
                }
                if self.model.fusion == 'attention':
                    fusion_state['text_attention'] = self.model.text_attention.state_dict()
                    fusion_state['image_attention'] = self.model.image_attention.state_dict()
                torch.save(fusion_state, checkpoint_dir / 'fusion_classifier.pt')

                logger.info(f"Saved best model! Val Loss={best_val_loss:.4f}, Acc={100*best_val_acc:.1f}%")
                logger.info(f"  - Multimodal: {checkpoint_dir / 'best_model.pt'}")
                logger.info(f"  - ClinicalBERT: {checkpoint_dir / 'clinical_bert_encoder.pt'}")
                logger.info(f"  - ResNet3D: {checkpoint_dir / 'resnet3d_encoder.pt'}")
                logger.info(f"  - Fusion: {checkpoint_dir / 'fusion_classifier.pt'}")
            else:
                self.early_stop_counter += 1
                logger.info(f"No improvement. Early stop counter: {self.early_stop_counter}/{self.patience}")

            if self.early_stop_counter >= self.patience:
                logger.info(f"Early stopping triggered after {epoch} epochs!")
                break

        logger.info(f"\nTraining complete! Best val loss: {best_val_loss:.4f}, acc: {100*best_val_acc:.1f}%")


def run_kfold_cv(config: dict, n_folds: int = 5):
    """
    Run k-fold cross-validation for more robust evaluation.

    Args:
        config: Training configuration
        n_folds: Number of folds (default: 5)
    """
    logger.info(f"\n{'='*60}")
    logger.info(f"STARTING {n_folds}-FOLD CROSS-VALIDATION")
    logger.info(f"{'='*60}")

    # Load tokenizer
    tokenizer_name = config.get('tokenizer', 'emilyalsentzer/Bio_ClinicalBERT')
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    # Create full dataset (using train split as base)
    full_dataset = MultimodalADNIDataset(
        text_dir=config['text_dir'],
        image_dir=config['image_dir'],
        split='train',
        tokenizer=tokenizer,
        max_length=config.get('max_length', 256),
        image_size=tuple(config.get('image_size', [64, 64, 64])),
        augment=False  # No augment for loading, will enable for train split
    )

    # Also load validation set and merge
    val_dataset = MultimodalADNIDataset(
        text_dir=config['text_dir'],
        image_dir=config['image_dir'],
        split='val',
        tokenizer=tokenizer,
        max_length=config.get('max_length', 256),
        image_size=tuple(config.get('image_size', [64, 64, 64])),
        augment=False
    )

    # Merge samples
    all_samples = full_dataset.samples + val_dataset.samples
    all_labels = [s['label'] for s in all_samples]
    full_dataset.samples = all_samples

    logger.info(f"Total samples for cross-validation: {len(all_samples)}")

    # Stratified K-Fold
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)

    fold_results = []
    best_overall_loss = float('inf')
    best_fold = -1

    for fold, (train_idx, val_idx) in enumerate(skf.split(all_samples, all_labels), 1):
        logger.info(f"\n{'='*60}")
        logger.info(f"FOLD {fold}/{n_folds}")
        logger.info(f"Train: {len(train_idx)} samples, Val: {len(val_idx)} samples")
        logger.info(f"{'='*60}")

        # Create subsets
        train_subset = Subset(full_dataset, train_idx)
        val_subset = Subset(full_dataset, val_idx)

        # Enable augmentation for training
        train_subset.dataset.augment = True

        train_loader = DataLoader(
            train_subset,
            batch_size=config.get('batch_size', 4),
            shuffle=True,
            num_workers=config.get('num_workers', 2),
            pin_memory=True
        )

        val_loader = DataLoader(
            val_subset,
            batch_size=config.get('batch_size', 4),
            shuffle=False,
            num_workers=config.get('num_workers', 2),
            pin_memory=True
        )

        # Update checkpoint dir for this fold
        fold_config = config.copy()
        fold_config['checkpoint_dir'] = f"{config['checkpoint_dir']}/fold_{fold}"

        # Create trainer with fold-specific loaders
        trainer = MultimodalTrainer(fold_config, train_loader=train_loader, val_loader=val_loader)
        trainer.train(config.get('epochs', 50))

        # Get best validation metrics for this fold
        val_metrics = trainer.validate()
        fold_results.append({
            'fold': fold,
            'val_loss': val_metrics['loss'],
            'val_accuracy': val_metrics['accuracy']
        })

        if val_metrics['loss'] < best_overall_loss:
            best_overall_loss = val_metrics['loss']
            best_fold = fold

        # Disable augmentation after fold
        train_subset.dataset.augment = False

    # Report cross-validation results
    logger.info(f"\n{'='*60}")
    logger.info("CROSS-VALIDATION RESULTS")
    logger.info(f"{'='*60}")

    losses = [r['val_loss'] for r in fold_results]
    accs = [r['val_accuracy'] for r in fold_results]

    for r in fold_results:
        logger.info(f"Fold {r['fold']}: Loss={r['val_loss']:.4f}, Acc={100*r['val_accuracy']:.1f}%")

    logger.info(f"\nMean Loss: {np.mean(losses):.4f} (+/- {np.std(losses):.4f})")
    logger.info(f"Mean Acc:  {100*np.mean(accs):.1f}% (+/- {100*np.std(accs):.1f}%)")
    logger.info(f"Best fold: {best_fold} (Loss={best_overall_loss:.4f})")

    return fold_results


def main():
    parser = argparse.ArgumentParser(
        description='Train multimodal AD classifier using ClinicalBERT + ResNet3D'
    )
    parser.add_argument('--text_dir', default='data/diagnostic_text_matched',
                       help='Directory with JSONL files')
    parser.add_argument('--image_dir', required=True,
                       help='Directory with MRI images')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--learning_rate', type=float, default=1e-4,
                       help='Learning rate for new layers')
    parser.add_argument('--bert_lr', type=float, default=2e-5,
                       help='Learning rate for BERT layers (lower for fine-tuning)')
    parser.add_argument('--embedding_dim', type=int, default=256)
    parser.add_argument('--fusion', choices=['concat', 'add', 'attention'],
                       default='attention', help='Fusion strategy')
    parser.add_argument('--freeze_bert', action='store_true',
                       help='Freeze BERT weights (only train classifier)')
    parser.add_argument('--contrastive_weight', type=float, default=0.2)
    parser.add_argument('--label_smoothing', type=float, default=0.15,
                       help='Label smoothing factor (higher=more regularization)')
    parser.add_argument('--weight_decay', type=float, default=0.05,
                       help='Weight decay for AdamW optimizer')
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--tokenizer', default='emilyalsentzer/Bio_ClinicalBERT',
                       help='HuggingFace tokenizer name')
    parser.add_argument('--checkpoint_dir', default='models/checkpoints/multimodal')

    # New optimization arguments
    parser.add_argument('--grad_accum_steps', type=int, default=4,
                       help='Gradient accumulation steps (effective batch = batch_size * grad_accum)')
    parser.add_argument('--use_amp', action='store_true', default=True,
                       help='Use mixed precision training (AMP)')
    parser.add_argument('--no_amp', action='store_true',
                       help='Disable mixed precision training')
    parser.add_argument('--scheduler', choices=['warmup_linear', 'cosine_warm_restarts', 'plateau'],
                       default='warmup_linear', help='Learning rate scheduler type')
    parser.add_argument('--warmup_ratio', type=float, default=0.1,
                       help='Warmup ratio for scheduler')

    # K-fold cross-validation
    parser.add_argument('--kfold', type=int, default=0,
                       help='Number of folds for cross-validation (0=disabled)')

    args = parser.parse_args()

    # Handle --no_amp flag
    if args.no_amp:
        args.use_amp = False

    print("=" * 60)
    print("MULTIMODAL TRAINING (OPTIMIZED)")
    print("=" * 60)
    print("Using YOUR registered models:")
    print("  - Text:  models/diagnostic/clinical_bert.py (clinical_bert_epilepsy)")
    print("  - Image: models/imaging/resnet3d.py (resnet3d-classification)")
    print("  - Tokenizer: HuggingFace Bio_ClinicalBERT")
    print(f"  - Fusion: {args.fusion}")
    print(f"  - Scheduler: {args.scheduler}")
    print(f"  - Mixed Precision (AMP): {args.use_amp}")
    print(f"  - Gradient Accumulation: {args.grad_accum_steps} steps")
    print(f"  - Weight Decay: {args.weight_decay}")
    print(f"  - Label Smoothing: {args.label_smoothing}")
    if args.kfold > 0:
        print(f"  - Cross-Validation: {args.kfold}-fold")
    print("=" * 60)

    config = vars(args)

    if args.kfold > 0:
        run_kfold_cv(config, n_folds=args.kfold)
    else:
        trainer = MultimodalTrainer(config)
        trainer.train(args.epochs)


if __name__ == '__main__':
    main()
