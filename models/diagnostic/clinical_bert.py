# diagnostic/clinical_bert.py
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer, AutoConfig
from ..model_registry import ModelRegistry
register_model = ModelRegistry.register


@register_model("clinical_bert_epilepsy", config={
    "pretrained_name": "emilyalsentzer/Bio_ClinicalBERT",
    "num_labels": 15,  # Epilepsy-specific labels
    "dropout_prob": 0.2,
    "max_length": 512
})
class ClinicalBERT(nn.Module):
    """
    Enhanced ClinicalBERT for epilepsy diagnosis support with:
    - Safe model serialization
    - Dynamic device management
    - Medical text validation
    - Configurable epilepsy-specific outputs
    """

    def __init__(self, pretrained_name, num_labels, dropout_prob, max_length, **kwargs):
        # kwargs accepts extra config parameters that may be passed by the registry
        super().__init__()
        self.max_length = max_length
        self.config = AutoConfig.from_pretrained(pretrained_name)

        # Load model with validation (use safetensors to avoid torch.load vulnerability)
        try:
            self.bert = AutoModel.from_pretrained(
                pretrained_name,
                config=self.config,
                use_safetensors=True  # Avoid CVE-2025-32434 vulnerability
            )
        except Exception as e:
            # Fallback: try without safetensors if not available
            try:
                self.bert = AutoModel.from_pretrained(
                    pretrained_name,
                    config=self.config,
                    trust_remote_code=False
                )
            except Exception as e2:
                raise RuntimeError(f"Failed to load ClinicalBERT: {str(e2)}")

        self.classifier = nn.Sequential(
            nn.Dropout(dropout_prob),
            nn.Linear(self.config.hidden_size, 256),  # Hidden layer
            nn.ReLU(),
            nn.Linear(256, num_labels)
        )

        # Initialize tokenizer separately for safety
        self._tokenizer = None

    @property
    def tokenizer(self):
        """Lazy-load tokenizer to prevent serialization issues"""
        if self._tokenizer is None:
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.config.name_or_path,
                model_max_length=self.max_length
            )
        return self._tokenizer

    def forward(self, input_ids, attention_mask=None):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        )
        pooled = outputs.last_hidden_state[:, 0]  # CLS token
        return self.classifier(pooled)

    def encode_text(self, text, pooler_type="cls"):
        """
        Medical-grade text encoding with validation
        pooler_type: 'cls' | 'mean' | 'max'
        """
        if not isinstance(text, (list, str)):
            raise ValueError("Input must be string or list of strings")

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
            add_special_tokens=True
        ).to(next(self.parameters()).device)  # Auto device placement

        with torch.no_grad():
            outputs = self.bert(**inputs)

        if pooler_type == "cls":
            return outputs.last_hidden_state[:, 0]
        elif pooler_type == "mean":
            return outputs.last_hidden_state.mean(dim=1)
        elif pooler_type == "max":
            return outputs.last_hidden_state.max(dim=1).values
        else:
            raise ValueError(f"Invalid pooler_type: {pooler_type}")

    def save_pretrained(self, output_dir):
        """Safe save with tokenizer preservation"""
        self.bert.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        torch.save(self.classifier.state_dict(), f"{output_dir}/classifier.pt")

    @classmethod
    def from_pretrained(cls, output_dir, pretrained_name="emilyalsentzer/Bio_ClinicalBERT", 
                        num_labels=15, dropout_prob=0.2, max_length=512):
        """Safe load with classifier restoration"""
        # Create instance with proper initialization
        model = cls(
            pretrained_name=pretrained_name,
            num_labels=num_labels, 
            dropout_prob=dropout_prob,
            max_length=max_length
        )
        
        # Load saved classifier weights
        classifier_path = f"{output_dir}/classifier.pt"
        if torch.cuda.is_available():
            model.classifier.load_state_dict(torch.load(classifier_path))
        else:
            model.classifier.load_state_dict(torch.load(classifier_path, map_location='cpu'))
        
        return model