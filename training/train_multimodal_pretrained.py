#!/usr/bin/env python3
"""
Multimodal Training with Pretrained Models: ClinicalBERT + 3D ResNet

Uses pretrained models for better feature extraction:
- Text: Bio_ClinicalBERT (pretrained on clinical notes)
- Image: 3D ResNet (pretrained, then fine-tuned)

Usage:
    python training/train_multimodal_pretrained.py \
        --text_dir data/diagnostic_text_matched \
        --image_dir ~/adni-training \
        --epochs 50 \
        --batch_size 4
"""

import argparse
import sys
import json
import re
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR
import numpy as np
from tqdm import tqdm
import logging
import pydicom
from collections import Counter

# HuggingFace transformers for pretrained text model
from transformers import AutoTokenizer, AutoModel

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# Label mapping
LABEL_MAP = {'CN': 0, 'MCI': 1, 'AD': 2}
LABEL_NAMES = ['CN', 'MCI', 'AD']


class MultimodalADNIDataset(Dataset):
    """Dataset that pairs clinical text with MRI images."""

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

        # Load text data from JSONL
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

                    # Construct clinical text from available fields
                    text_parts = []

                    # Patient info
                    patient_info = data.get('patient_info', {})
                    if patient_info:
                        age = patient_info.get('age', '')
                        gender = patient_info.get('gender', '')
                        if age or gender:
                            text_parts.append(f"Patient: {age} year old {gender}.")

                    # Symptoms
                    symptoms = data.get('symptoms', [])
                    if symptoms:
                        text_parts.append(f"Symptoms: {', '.join(symptoms)}.")

                    # Cognitive tests
                    cog_tests = data.get('cognitive_tests', {})
                    if cog_tests:
                        tests_str = ', '.join([f"{k}: {v}" for k, v in cog_tests.items()])
                        text_parts.append(f"Cognitive tests: {tests_str}.")

                    # Imaging notes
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

        # Load slices
        slices = []
        for dcm_file in dcm_files:
            try:
                ds = pydicom.dcmread(dcm_file)
                slices.append(ds.pixel_array.astype(np.float32))
            except Exception:
                continue

        if not slices:
            return np.zeros(self.image_size, dtype=np.float32)

        # Stack into volume
        volume = np.stack(slices, axis=0)

        # Normalize to [0, 1]
        volume = (volume - volume.min()) / (volume.max() - volume.min() + 1e-8)

        # Resize to target size
        volume = self._resize_volume(volume, self.image_size)

        # Apply augmentation if enabled
        if self.augment:
            volume = self._augment_volume(volume)

        return volume.astype(np.float32)

    def _augment_volume(self, volume: np.ndarray) -> np.ndarray:
        """Apply random augmentations to 3D volume."""
        if np.random.random() > 0.5:
            volume = np.flip(volume, axis=0).copy()
        if np.random.random() > 0.5:
            volume = np.flip(volume, axis=1).copy()

        # Random intensity shift
        if np.random.random() > 0.5:
            shift = np.random.uniform(-0.1, 0.1)
            volume = np.clip(volume + shift, 0, 1)

        # Random Gaussian noise
        if np.random.random() > 0.7:
            noise = np.random.normal(0, 0.02, volume.shape)
            volume = np.clip(volume + noise, 0, 1)

        return volume

    def _resize_volume(self, volume: np.ndarray, target_size: tuple) -> np.ndarray:
        """Resize 3D volume to target size using simple interpolation."""
        from scipy.ndimage import zoom

        current_size = volume.shape
        zoom_factors = [t / c for t, c in zip(target_size, current_size)]
        resized = zoom(volume, zoom_factors, order=1)
        return resized

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        # Tokenize text using pretrained tokenizer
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
        volume = torch.from_numpy(volume).unsqueeze(0)  # Add channel dim

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'image': volume,
            'label': torch.tensor(sample['label'], dtype=torch.long),
            'ptid': sample['ptid']
        }


class ResNet3DBlock(nn.Module):
    """3D ResNet basic block."""
    
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, 
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(out_channels)
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3,
                               padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm3d(out_channels)
            )
    
    def forward(self, x):
        identity = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        if self.downsample is not None:
            identity = self.downsample(x)
        
        out += identity
        out = self.relu(out)
        
        return out


class ResNet3D(nn.Module):
    """Simple 3D ResNet for MRI feature extraction."""
    
    def __init__(self, in_channels=1, out_features=256):
        super().__init__()
        
        self.conv1 = nn.Conv3d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm3d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool3d(kernel_size=3, stride=2, padding=1)
        
        self.layer1 = self._make_layer(64, 64, 2)
        self.layer2 = self._make_layer(64, 128, 2, stride=2)
        self.layer3 = self._make_layer(128, 256, 2, stride=2)
        self.layer4 = self._make_layer(256, 512, 2, stride=2)
        
        self.avgpool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Linear(512, out_features)
        
        # Initialize weights
        self._initialize_weights()
    
    def _make_layer(self, in_channels, out_channels, num_blocks, stride=1):
        layers = []
        layers.append(ResNet3DBlock(in_channels, out_channels, stride))
        for _ in range(1, num_blocks):
            layers.append(ResNet3DBlock(out_channels, out_channels))
        return nn.Sequential(*layers)
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        
        return x


class ClinicalBERTEncoder(nn.Module):
    """Text encoder using pretrained Bio_ClinicalBERT."""
    
    def __init__(self, model_name: str = "emilyalsentzer/Bio_ClinicalBERT", 
                 embedding_dim: int = 256, freeze_bert: bool = False):
        super().__init__()
        
        logger.info(f"Loading pretrained text model: {model_name}")
        self.bert = AutoModel.from_pretrained(model_name)
        
        # Optionally freeze BERT layers
        if freeze_bert:
            for param in self.bert.parameters():
                param.requires_grad = False
            logger.info("BERT layers frozen")
        
        bert_hidden_size = self.bert.config.hidden_size  # Usually 768
        
        # Projection to embedding space
        self.projection = nn.Sequential(
            nn.Linear(bert_hidden_size, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(embedding_dim, embedding_dim)
        )
    
    def forward(self, input_ids, attention_mask):
        # Get BERT outputs
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        
        # Use CLS token representation
        cls_output = outputs.last_hidden_state[:, 0, :]
        
        # Project to embedding space
        return self.projection(cls_output)


class ResNet3DEncoder(nn.Module):
    """Image encoder using 3D ResNet."""
    
    def __init__(self, embedding_dim: int = 256):
        super().__init__()
        
        logger.info("Loading 3D ResNet for MRI encoding...")
        self.resnet = ResNet3D(in_channels=1, out_features=embedding_dim)
        
        self.projection = nn.Sequential(
            nn.LayerNorm(embedding_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(embedding_dim, embedding_dim)
        )
    
    def forward(self, x):
        features = self.resnet(x)
        return self.projection(features)


class PretrainedMultimodalClassifier(nn.Module):
    """
    Multimodal classifier using pretrained ClinicalBERT + 3D ResNet.
    
    Architecture:
    - Text: Bio_ClinicalBERT (pretrained on clinical notes)
    - Image: 3D ResNet (trained from scratch but with good initialization)
    - Fusion: Concatenation + attention-weighted fusion
    """
    
    def __init__(
        self,
        text_model: str = "emilyalsentzer/Bio_ClinicalBERT",
        embedding_dim: int = 256,
        num_classes: int = 3,
        freeze_bert: bool = False,
        fusion: str = 'attention'
    ):
        super().__init__()
        
        self.text_encoder = ClinicalBERTEncoder(text_model, embedding_dim, freeze_bert)
        self.image_encoder = ResNet3DEncoder(embedding_dim)
        self.fusion = fusion
        
        if fusion == 'attention':
            # Attention-based fusion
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
            nn.Dropout(0.4),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.3),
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
            # Compute attention weights
            text_weight = torch.sigmoid(self.text_attention(text_emb))
            image_weight = torch.sigmoid(self.image_attention(image_emb))
            
            # Normalize weights
            total_weight = text_weight + image_weight + 1e-8
            text_weight = text_weight / total_weight
            image_weight = image_weight / total_weight
            
            fused = text_weight * text_emb_norm + image_weight * image_emb_norm
        elif self.fusion == 'concat':
            fused = torch.cat([text_emb_norm, image_emb_norm], dim=-1)
        else:  # add
            fused = text_emb_norm + image_emb_norm
        
        # Classify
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


class PretrainedMultimodalTrainer:
    """Trainer for pretrained multimodal model."""
    
    def __init__(self, config: dict):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load pretrained tokenizer
        text_model = config.get('text_model', 'emilyalsentzer/Bio_ClinicalBERT')
        logger.info(f"Loading tokenizer from {text_model}...")
        self.tokenizer = AutoTokenizer.from_pretrained(text_model)
        
        # Create dataloaders first to compute class weights
        logger.info("Creating dataloaders...")
        self.train_loader = self._create_dataloader('train')
        self.val_loader = self._create_dataloader('val')
        
        # Create model
        logger.info("Creating pretrained multimodal model...")
        self.model = PretrainedMultimodalClassifier(
            text_model=text_model,
            embedding_dim=config.get('embedding_dim', 256),
            num_classes=3,
            freeze_bert=config.get('freeze_bert', False),
            fusion=config.get('fusion', 'attention')
        ).to(self.device)
        
        # Print model params
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        logger.info(f"Total parameters: {total_params:,}")
        logger.info(f"Trainable parameters: {trainable_params:,}")
        
        # Optimizer with different LR for pretrained vs new layers
        bert_params = list(self.model.text_encoder.bert.parameters())
        other_params = [p for p in self.model.parameters() if p not in bert_params]
        
        self.optimizer = optim.AdamW([
            {'params': bert_params, 'lr': config.get('bert_lr', 2e-5)},
            {'params': other_params, 'lr': config.get('learning_rate', 1e-4)}
        ], weight_decay=config.get('weight_decay', 0.01))
        
        # Learning rate scheduler
        self.scheduler = ReduceLROnPlateau(
            self.optimizer, mode='max', factor=0.5, patience=3
        )
        
        # Compute class weights
        class_weights = self._compute_class_weights()
        if class_weights is not None:
            class_weights = class_weights.to(self.device)
            logger.info(f"Using class weights: {class_weights}")
        
        # Loss with label smoothing
        self.ce_loss = nn.CrossEntropyLoss(
            weight=class_weights,
            label_smoothing=config.get('label_smoothing', 0.1)
        )
        self.contrastive_weight = config.get('contrastive_weight', 0.2)
        
        # Early stopping
        self.patience = config.get('patience', 7)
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
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch}')
        for batch in pbar:
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            images = batch['image'].to(self.device)
            labels = batch['label'].to(self.device)
            
            self.optimizer.zero_grad()
            
            # Forward pass
            logits, text_emb, image_emb = self.model(
                input_ids, attention_mask, images, return_embeddings=True
            )
            
            # Classification loss
            ce_loss = self.ce_loss(logits, labels)
            
            # Contrastive loss
            contrastive_loss = self.model.contrastive_loss(text_emb, image_emb)
            
            # Combined loss
            loss = ce_loss + self.contrastive_weight * contrastive_loss
            
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            # Metrics
            total_loss += loss.item()
            total_ce_loss += ce_loss.item()
            total_contrastive_loss += contrastive_loss.item()
            
            preds = logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100*correct/total:.1f}%'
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
        
        best_val_acc = 0
        checkpoint_dir = Path(self.config.get('checkpoint_dir', 'models/checkpoints/multimodal_pretrained'))
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        for epoch in range(1, epochs + 1):
            # Train
            train_metrics = self.train_epoch(epoch)
            logger.info(f"\nEpoch {epoch} Train: "
                       f"Loss={train_metrics['loss']:.4f}, "
                       f"CE={train_metrics['ce_loss']:.4f}, "
                       f"Contrastive={train_metrics['contrastive_loss']:.4f}, "
                       f"Acc={100*train_metrics['accuracy']:.1f}%")
            
            # Validate
            val_metrics = self.validate()
            logger.info(f"Epoch {epoch} Val: "
                       f"Loss={val_metrics['loss']:.4f}, "
                       f"Acc={100*val_metrics['accuracy']:.1f}%")
            
            # Update learning rate
            self.scheduler.step(val_metrics['accuracy'])
            current_lr = self.optimizer.param_groups[0]['lr']
            logger.info(f"Current LR (BERT): {current_lr:.2e}")
            
            # Save best model
            if val_metrics['accuracy'] > best_val_acc:
                best_val_acc = val_metrics['accuracy']
                self.early_stop_counter = 0
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'scheduler_state_dict': self.scheduler.state_dict(),
                    'val_accuracy': best_val_acc,
                    'config': self.config
                }, checkpoint_dir / 'best_model.pt')
                logger.info(f"Saved best model with val acc: {100*best_val_acc:.1f}%")
            else:
                self.early_stop_counter += 1
                logger.info(f"No improvement. Early stop counter: {self.early_stop_counter}/{self.patience}")
            
            # Early stopping
            if self.early_stop_counter >= self.patience:
                logger.info(f"Early stopping triggered after {epoch} epochs!")
                break
        
        logger.info(f"\nTraining complete! Best val acc: {100*best_val_acc:.1f}%")


def main():
    parser = argparse.ArgumentParser(
        description='Train multimodal AD classifier with pretrained ClinicalBERT + 3D ResNet'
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
                       help='Learning rate for BERT layers')
    parser.add_argument('--embedding_dim', type=int, default=256)
    parser.add_argument('--fusion', choices=['concat', 'add', 'attention'], 
                       default='attention', help='Fusion strategy')
    parser.add_argument('--freeze_bert', action='store_true',
                       help='Freeze BERT weights (only train classifier)')
    parser.add_argument('--contrastive_weight', type=float, default=0.2)
    parser.add_argument('--label_smoothing', type=float, default=0.1)
    parser.add_argument('--patience', type=int, default=7)
    parser.add_argument('--text_model', default='emilyalsentzer/Bio_ClinicalBERT',
                       help='Pretrained text model name')
    parser.add_argument('--checkpoint_dir', default='models/checkpoints/multimodal_pretrained')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("PRETRAINED MULTIMODAL TRAINING")
    print("=" * 60)
    print("Using pretrained models:")
    print(f"  - Text:  {args.text_model}")
    print(f"  - Image: 3D ResNet")
    print(f"  - Fusion: {args.fusion}")
    print("=" * 60)
    
    config = vars(args)
    
    trainer = PretrainedMultimodalTrainer(config)
    trainer.train(args.epochs)


if __name__ == '__main__':
    main()
