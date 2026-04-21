# models/diagnostic/biogpt.py
import torch
from torch import nn
from ..model_registry import ModelRegistry
register_model = ModelRegistry.register


@register_model("biogpt-epilepsy-v1", config={
    "hidden_size": 1024,
    "num_hidden_layers": 24,
    "num_attention_heads": 16,
    "max_seq_length": 2048
})
class BioGPT(nn.Module):
    def __init__(self, hidden_size, num_hidden_layers, num_attention_heads, max_seq_length, **kwargs):
        super().__init__()
        # kwargs may contain generation params (temperature, top_k, etc.) - ignored in init
        self.config = {
            "hidden_size": hidden_size,
            "num_hidden_layers": num_hidden_layers,
            "num_attention_heads": num_attention_heads,
            "max_seq_length": max_seq_length
        }

        # Initialize model layers
        self.embedding = nn.Embedding(32000, hidden_size)
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(hidden_size, num_attention_heads)
            for _ in range(num_hidden_layers)
        ])
        self.output = nn.Linear(hidden_size, 32000)

    def forward(self, input_ids):
        x = self.embedding(input_ids)
        for block in self.transformer_blocks:
            x = block(x)
        return self.output(x)

    def generate(self, prompt, max_length=512, temperature=1.0, top_k=50, top_p=0.9):
        """
        Generate text using the BioGPT model.
        
        Args:
            prompt: Input text prompt
            max_length: Maximum length of generated text
            temperature: Sampling temperature for randomness
            top_k: Top-k sampling parameter
            top_p: Top-p (nucleus) sampling parameter
            
        Returns:
            Generated text string
        """
        self.eval()
        device = next(self.parameters()).device
        
        # Simple tokenization (in practice, you'd use a proper tokenizer)
        # This is a simplified implementation for demonstration
        input_tokens = self._simple_tokenize(prompt)
        input_ids = torch.tensor([input_tokens], dtype=torch.long).to(device)
        
        generated_tokens = input_tokens.copy()
        
        with torch.no_grad():
            for _ in range(max_length - len(input_tokens)):
                # Get model predictions
                logits = self.forward(input_ids)
                next_token_logits = logits[0, -1, :] / temperature
                
                # Apply top-k sampling
                if top_k > 0:
                    top_k_logits, top_k_indices = torch.topk(next_token_logits, top_k)
                    next_token_logits = torch.full_like(next_token_logits, float('-inf'))
                    next_token_logits.scatter_(0, top_k_indices, top_k_logits)
                
                # Apply top-p sampling
                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                    cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[1:] = sorted_indices_to_remove[:-1].clone()
                    sorted_indices_to_remove[0] = False
                    indices_to_remove = sorted_indices[sorted_indices_to_remove]
                    next_token_logits[indices_to_remove] = float('-inf')
                
                # Sample next token
                probs = torch.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
                
                generated_tokens.append(next_token.item())
                
                # Update input for next iteration
                input_ids = torch.cat([input_ids, next_token.unsqueeze(0)], dim=1)
                
                # Stop if we hit end token (simplified - would use proper end token)
                if next_token.item() == 0:  # Assuming 0 is end token
                    break
        
        return self._simple_detokenize(generated_tokens)
    
    def _simple_tokenize(self, text):
        """Simple tokenization (replace with proper tokenizer in production)"""
        # This is a very simplified tokenizer for demonstration
        # In practice, you would use a proper BPE or SentencePiece tokenizer
        words = text.lower().split()
        return [hash(word) % 32000 for word in words]  # Map to vocab size
    
    def _simple_detokenize(self, tokens):
        """Simple detokenization (replace with proper detokenizer in production)"""
        # This is a very simplified detokenizer for demonstration
        # In practice, you would use the inverse of your tokenizer
        return " ".join([f"token_{token}" for token in tokens])


class TransformerBlock(nn.Module):
    def __init__(self, hidden_size, num_heads):
        super().__init__()
        self.attention = nn.MultiheadAttention(hidden_size, num_heads)
        self.norm1 = nn.LayerNorm(hidden_size)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, 4 * hidden_size),
            nn.GELU(),
            nn.Linear(4 * hidden_size, hidden_size)
        )
        self.norm2 = nn.LayerNorm(hidden_size)

    def forward(self, x):
        attn_out, _ = self.attention(x, x, x)
        x = self.norm1(x + attn_out)
        mlp_out = self.mlp(x)
        return self.norm2(x + mlp_out)