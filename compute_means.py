import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
import numpy as np
from pathlib import Path
from tqdm import tqdm
import json


class MeanActivationComputer:
    def __init__(
        self,
        model_name="google/gemma-3-12b-it",
        device="cuda",
        save_dir="./mean_activations"
    ):
        self.device = device
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(exist_ok=True, parents=True)
        self.model_name = model_name

        print(f"Loading model: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map="auto",
            torch_dtype=torch.bfloat16
        )
        self.model.eval()

        # Detect model structure (handle multimodal Gemma 3)
        if hasattr(self.model, 'language_model'):
            # Gemma 3 multimodal - access language model
            self.language_model = self.model.language_model
            self.layers = self.language_model.layers
        else:
            # Standard transformer
            self.language_model = self.model.model
            self.layers = self.language_model.layers

        self.n_layers = len(self.layers)

        # Get hidden dimension - Gemma 3 has nested text_config
        if hasattr(self.model.config, 'text_config'):
            text_config = self.model.config.text_config
            self.d_model = getattr(text_config, 'hidden_size', None) or getattr(text_config, 'dim', None)
        else:
            self.d_model = getattr(self.model.config, 'hidden_size', None) or getattr(self.model.config, 'dim', None)

        if self.d_model is None:
            raise AttributeError(f"Could not find hidden dimension in config")

        print(f"Model loaded: {self.n_layers} layers, d_model={self.d_model}")

        # Storage for captured activations
        self.layer_outputs = {}
        self.hooks = []

        # Register hooks on all layers
        self._register_hooks()

        # Initialize accumulators
        self.reset_accumulators()
        
    def _register_hooks(self):
        """Register forward hooks on all transformer layers"""
        def make_hook(layer_idx):
            def hook(module, input, output):
                # Output is typically a tuple (hidden_states, ...)
                # We want the hidden states (residual stream)
                if isinstance(output, tuple):
                    hidden_states = output[0]
                else:
                    hidden_states = output
                self.layer_outputs[layer_idx] = hidden_states.detach()
            return hook

        # Register hooks on each layer
        for layer_idx, layer in enumerate(self.layers):
            handle = layer.register_forward_hook(make_hook(layer_idx))
            self.hooks.append(handle)

    def _remove_hooks(self):
        """Remove all registered hooks"""
        for handle in self.hooks:
            handle.remove()
        self.hooks = []

    def reset_accumulators(self):
        """Reset the running sums and counts"""
        self.sums = {
            layer: torch.zeros(self.d_model, dtype=torch.float64)
            for layer in range(self.n_layers)
        }
        self.counts = 0

    def process_batch(self, input_ids):
        """Process a batch of tokens and accumulate activations"""
        with torch.no_grad():
            # Clear previous outputs
            self.layer_outputs = {}

            # Forward pass - hooks will capture layer outputs
            _ = self.model(input_ids)

            # Accumulate residual stream activations at each layer
            batch_size, seq_len = input_ids.shape
            n_tokens = batch_size * seq_len

            for layer_idx in range(self.n_layers):
                # Get layer output (shape: [batch, seq, d_model])
                hidden_states = self.layer_outputs[layer_idx]

                # Flatten to [batch*seq, d_model] and sum
                hidden_flat = hidden_states.reshape(-1, self.d_model)
                self.sums[layer_idx] += hidden_flat.sum(dim=0).cpu().to(torch.float64)

            self.counts += n_tokens

            # Clear outputs to save memory
            self.layer_outputs = {}
            torch.cuda.empty_cache()
    
    def get_means(self):
        """Compute current means"""
        return {
            layer: (self.sums[layer] / self.counts).to(torch.float32)
            for layer in range(self.n_layers)
        }
    
    def save_checkpoint(self, checkpoint_path=None):
        """Save current state"""
        if checkpoint_path is None:
            checkpoint_path = self.save_dir / "checkpoint.pt"

        # Sums are already on CPU
        torch.save({
            'sums': self.sums,
            'counts': self.counts,
            'n_layers': self.n_layers,
            'd_model': self.d_model
        }, checkpoint_path)
        print(f"Saved checkpoint to {checkpoint_path}")
    
    def load_checkpoint(self, checkpoint_path=None):
        """Load previous state"""
        if checkpoint_path is None:
            checkpoint_path = self.save_dir / "checkpoint.pt"

        if not checkpoint_path.exists():
            print("No checkpoint found, starting fresh")
            return

        checkpoint = torch.load(checkpoint_path)
        # Sums are stored on CPU, keep them there for accumulation
        self.sums = {k: v for k, v in checkpoint['sums'].items()}
        self.counts = checkpoint['counts']
        print(f"Loaded checkpoint: {self.counts:,} tokens processed")
    
    def save_final_means(self, output_path=None):
        """Save final mean activations"""
        if output_path is None:
            output_path = self.save_dir / "mean_activations.pt"

        means = self.get_means()
        # means are already on CPU (we moved them in process_batch)

        torch.save({
            'means': means,
            'n_tokens': self.counts,
            'n_layers': self.n_layers,
            'd_model': self.d_model,
            'model_name': self.model_name
        }, output_path)

        # Also save metadata as JSON
        metadata = {
            'n_tokens': self.counts,
            'n_layers': self.n_layers,
            'd_model': self.d_model,
            'model_name': self.model_name
        }
        with open(self.save_dir / "metadata.json", 'w') as f:
            json.dump(metadata, f, indent=2)

        print(f"Saved final means to {output_path}")
        print(f"Total tokens processed: {self.counts:,}")


def compute_means_from_pile(
    target_tokens=1_000_000,
    batch_size=8,
    seq_len=512,
    model_name="google/gemma-3-12b-it",
    save_every=50_000  # Save checkpoint every N tokens
):
    """
    Main function to compute mean activations from The Pile
    """
    computer = MeanActivationComputer(model_name=model_name)
    
    # Try to resume from checkpoint
    computer.load_checkpoint()
    
    # Load The Pile
    print("Loading dataset...")
    dataset = load_dataset("allenai/c4", "en", split="train", streaming=True)
    dataset = dataset.shuffle(seed=42, buffer_size=10_000)
    
    # Calculate how many more tokens we need
    tokens_remaining = target_tokens - computer.counts
    if tokens_remaining <= 0:
        print("Already processed enough tokens!")
        computer.save_final_means()
        return
    
    batches_needed = int(np.ceil(tokens_remaining / (batch_size * seq_len)))
    print(f"Need to process {batches_needed:,} more batches ({tokens_remaining:,} tokens)")
    
    # Process batches
    tokens_since_save = 0
    pbar = tqdm(total=tokens_remaining, desc="Processing tokens")
    
    for i, example in enumerate(dataset):
        if computer.counts >= target_tokens:
            break
        
        try:
            # Tokenize
            text = example['text']
            tokens = computer.tokenizer(
                text,
                return_tensors='pt',
                max_length=4096,
                truncation=True,
                padding=False
            )['input_ids'].to(computer.model.device)

            # Chunk into batches of seq_len
            for start_idx in range(0, tokens.shape[1], seq_len):
                if computer.counts >= target_tokens:
                    break

                end_idx = min(start_idx + seq_len, tokens.shape[1])
                batch_tokens = tokens[:, start_idx:end_idx]

                # Skip if too short
                if batch_tokens.shape[1] < 10:
                    continue

                # Process
                computer.process_batch(batch_tokens)

                # Update progress
                tokens_processed = batch_tokens.shape[0] * batch_tokens.shape[1]
                pbar.update(tokens_processed)
                tokens_since_save += tokens_processed

                # Save checkpoint periodically
                if tokens_since_save >= save_every:
                    computer.save_checkpoint()
                    tokens_since_save = 0
        except Exception as e:
            print(f"\nSkipping example due to error: {e}")
            continue
    
    pbar.close()
    
    # Save final results
    computer.save_checkpoint()  # Final checkpoint
    computer.save_final_means()
    
    print("\nDone! Mean activations saved.")
    return computer


if __name__ == "__main__":
    # Run the computation
    computer = compute_means_from_pile(
        target_tokens=1_000_000,
        batch_size=8,  # Adjust based on your GPU memory
        seq_len=512,
        model_name="google/gemma-3-12b-it",  # Update when gemma-3-12b-it is available
        save_every=50_000
    )