"""
Multimodal Inference Service

Service for loading and running inference with the trained multimodal model.
Manages model checkpoints and provides prediction capabilities.

This is a standalone version that includes model definitions to avoid
dependency on the training module in production Docker environment.
"""

import logging
from pathlib import Path
from typing import Dict, Optional, List
import torch
import torch.nn as nn
import numpy as np
from transformers import AutoTokenizer
from threading import Lock
import pydicom
from scipy.ndimage import zoom

logger = logging.getLogger(__name__)

# Label mapping for Alzheimer's classification
LABEL_MAP = {'CN': 0, 'MCI': 1, 'AD': 2}
LABEL_NAMES = ['CN', 'MCI', 'AD']


# ==================== Model Definitions ====================
# These are copied from training/train_multimodal.py for standalone inference

class ClinicalBERTEncoder(nn.Module):
    """Text encoder using ClinicalBERT."""

    def __init__(self, embedding_dim: int = 256, freeze_bert: bool = False):
        super().__init__()

        # Load ClinicalBERT from models registry
        try:
            import sys
            from pathlib import Path
            sys.path.insert(0, str(Path(__file__).parent.parent.parent))
            from models import get_model
            self.clinical_bert = get_model('clinical_bert_epilepsy')
        except Exception as e:
            logger.error(f"Failed to load ClinicalBERT from registry: {e}")
            raise

        if freeze_bert:
            for param in self.clinical_bert.bert.parameters():
                param.requires_grad = False

        bert_hidden_size = self.clinical_bert.bert.config.hidden_size

        self.projection = nn.Sequential(
            nn.Linear(bert_hidden_size, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(embedding_dim, embedding_dim)
        )

    def forward(self, input_ids, attention_mask):
        outputs = self.clinical_bert.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        cls_output = outputs.last_hidden_state[:, 0, :]
        return self.projection(cls_output)


class ResNet3DEncoder(nn.Module):
    """Image encoder using ResNet3D."""

    def __init__(self, embedding_dim: int = 256):
        super().__init__()

        # Load ResNet3D from models registry
        try:
            import sys
            from pathlib import Path
            sys.path.insert(0, str(Path(__file__).parent.parent.parent))
            from models import get_model
            self.resnet3d = get_model('resnet3d-classification')
        except Exception as e:
            logger.error(f"Failed to load ResNet3D from registry: {e}")
            raise

        feature_dim = self.resnet3d.feature_dim

        self.projection = nn.Sequential(
            nn.Linear(feature_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(embedding_dim, embedding_dim)
        )

    def forward(self, x):
        features = self.resnet3d.extract_features(x)
        return self.projection(features)


class MultimodalClassifier(nn.Module):
    """Multimodal classifier combining ClinicalBERT + ResNet3D."""

    def __init__(
        self,
        embedding_dim: int = 256,
        num_classes: int = 3,
        fusion: str = 'attention',
        freeze_bert: bool = False
    ):
        super().__init__()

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
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, num_classes)
        )

        self.temperature = nn.Parameter(torch.ones([]) * 0.07)

    def forward(self, input_ids, attention_mask, image, return_embeddings=False):
        text_emb = self.text_encoder(input_ids, attention_mask)
        image_emb = self.image_encoder(image)

        text_emb_norm = nn.functional.normalize(text_emb, dim=-1)
        image_emb_norm = nn.functional.normalize(image_emb, dim=-1)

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


# ==================== DICOM Loading Helper ====================

def load_dicom_volume(folder: Path, image_size: tuple = (64, 64, 64)) -> np.ndarray:
    """Load DICOM files and create 3D volume."""
    dcm_files = sorted(folder.glob('*.dcm'))
    if not dcm_files:
        dcm_files = sorted(folder.glob('*.DCM'))

    if not dcm_files:
        return np.zeros(image_size, dtype=np.float32)

    slices = []
    for dcm_file in dcm_files:
        try:
            ds = pydicom.dcmread(dcm_file)
            slices.append(ds.pixel_array.astype(np.float32))
        except Exception:
            continue

    if not slices:
        return np.zeros(image_size, dtype=np.float32)

    volume = np.stack(slices, axis=0)

    # Normalize to [0, 1]
    volume = (volume - volume.min()) / (volume.max() - volume.min() + 1e-8)

    # Resize to target size
    current_size = volume.shape
    zoom_factors = [t / c for t, c in zip(image_size, current_size)]
    resized = zoom(volume, zoom_factors, order=1)

    return resized.astype(np.float32)


# ==================== Inference Service ====================

class MultimodalInferenceService:
    """
    Service for loading and running inference with the multimodal AD classifier.

    Features:
    - Singleton pattern for model management
    - Thread-safe loading and inference
    - Automatic checkpoint loading
    - Support for text + image inputs
    - Detailed predictions with probabilities
    """

    _instance = None
    _lock = Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        """Initialize the inference service (singleton)."""
        if self._initialized:
            return

        self.model = None
        self.tokenizer = None
        self.device = None
        self.config = {}
        self._initialized = True

        logger.info("MultimodalInferenceService initialized")

    def load_model(
        self,
        checkpoint_path: str,
        device: str = 'auto'
    ):
        """
        Load trained model from checkpoint.

        Args:
            checkpoint_path: Path to trained model checkpoint
            device: Device to use ('cuda', 'cpu', or 'auto')
        """
        with self._lock:
            try:
                checkpoint_path = Path(checkpoint_path)

                if not checkpoint_path.exists():
                    raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

                # Set device
                if device == 'auto':
                    self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                else:
                    self.device = torch.device(device)

                logger.info(f"Loading model from {checkpoint_path} on {self.device}")

                # Load checkpoint
                checkpoint = torch.load(checkpoint_path, map_location=self.device)

                # Extract config
                self.config = checkpoint.get('config', {})

                # Create model
                self.model = MultimodalClassifier(
                    embedding_dim=self.config.get('embedding_dim', 256),
                    num_classes=3,
                    fusion=self.config.get('fusion', 'attention'),
                    freeze_bert=False
                ).to(self.device)

                # Load weights
                self.model.load_state_dict(checkpoint['model_state_dict'])
                self.model.eval()

                # Load tokenizer
                tokenizer_name = self.config.get('tokenizer', 'emilyalsentzer/Bio_ClinicalBERT')
                logger.info(f"Loading tokenizer: {tokenizer_name}")
                self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

                # Log model info
                epoch = checkpoint.get('epoch', 'unknown')
                val_acc = checkpoint.get('val_accuracy', 'unknown')

                logger.info(f"Model loaded successfully from epoch {epoch}")
                logger.info(f"  Validation accuracy: {val_acc}")
                logger.info(f"  Device: {self.device}")
                logger.info(f"  Fusion strategy: {self.config.get('fusion', 'attention')}")

                return True

            except Exception as e:
                logger.error(f"Failed to load model: {str(e)}")
                raise

    def is_loaded(self) -> bool:
        """Check if model is loaded and ready."""
        return self.model is not None and self.tokenizer is not None

    @torch.no_grad()
    def predict(
        self,
        text: str,
        image_path: str,
        return_embeddings: bool = False
    ) -> Dict:
        """
        Run inference on a single sample.

        Args:
            text: Clinical text
            image_path: Path to DICOM folder containing MRI scans
            return_embeddings: Whether to return text and image embeddings

        Returns:
            Dictionary with prediction results
        """
        if not self.is_loaded():
            raise RuntimeError("Model not loaded. Call load_model() first.")

        try:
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

            # Load and preprocess image
            image_path = Path(image_path)
            if not image_path.exists():
                raise FileNotFoundError(f"Image path not found: {image_path}")

            # Load DICOM volume
            image_size = tuple(self.config.get('image_size', [64, 64, 64]))
            volume = load_dicom_volume(image_path, image_size)
            image = torch.from_numpy(volume).unsqueeze(0).unsqueeze(0).to(self.device)

            # Forward pass
            if return_embeddings:
                logits, text_emb, image_emb = self.model(
                    input_ids, attention_mask, image, return_embeddings=True
                )
            else:
                logits = self.model(input_ids, attention_mask, image)

            # Get prediction and probabilities
            probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
            pred = logits.argmax(dim=-1).cpu().item()

            result = {
                'prediction': pred,
                'diagnosis': LABEL_NAMES[pred],
                'probabilities': {
                    LABEL_NAMES[i]: float(probs[i])
                    for i in range(len(LABEL_NAMES))
                },
                'confidence': float(probs[pred]),
                'label_map': {name: idx for name, idx in LABEL_MAP.items()}
            }

            if return_embeddings:
                result['embeddings'] = {
                    'text': text_emb.cpu().numpy().tolist(),
                    'image': image_emb.cpu().numpy().tolist()
                }

            return result

        except Exception as e:
            logger.error(f"Prediction failed: {str(e)}")
            raise

    @torch.no_grad()
    def predict_batch(
        self,
        samples: List[Dict[str, str]]
    ) -> List[Dict]:
        """
        Run inference on a batch of samples.

        Args:
            samples: List of dicts with 'text' and 'image_path' keys

        Returns:
            List of prediction dictionaries
        """
        if not self.is_loaded():
            raise RuntimeError("Model not loaded. Call load_model() first.")

        results = []
        for sample in samples:
            try:
                result = self.predict(
                    text=sample['text'],
                    image_path=sample['image_path']
                )
                results.append(result)
            except Exception as e:
                logger.error(f"Failed to predict sample: {str(e)}")
                results.append({
                    'error': str(e),
                    'diagnosis': 'ERROR'
                })

        return results

    def get_model_info(self) -> Dict:
        """Get information about the loaded model."""
        if not self.is_loaded():
            return {'loaded': False}

        return {
            'loaded': True,
            'device': str(self.device),
            'embedding_dim': self.config.get('embedding_dim', 256),
            'fusion_strategy': self.config.get('fusion', 'attention'),
            'image_size': self.config.get('image_size', [64, 64, 64]),
            'max_text_length': self.config.get('max_length', 256),
            'label_names': LABEL_NAMES,
            'num_classes': len(LABEL_NAMES)
        }

    def unload_model(self):
        """Unload model from memory."""
        with self._lock:
            self.model = None
            self.tokenizer = None
            self.device = None
            self.config = {}

            # Clear GPU cache if CUDA is available
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            logger.info("Model unloaded successfully")


# Global instance
inference_service = MultimodalInferenceService()


def get_inference_service() -> MultimodalInferenceService:
    """Get the global inference service instance."""
    return inference_service
