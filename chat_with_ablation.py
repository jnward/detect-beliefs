"""
Interactive chat with PC mean ablation.

This script allows you to chat with Gemma 3 12B IT while ablating
the projection onto top N principal component directions to their
mean values at a specific layer.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from pathlib import Path
import numpy as np


class MeanAblationChat:
    def __init__(
        self,
        model_name="google/gemma-3-12b-it",
        pca_path="gemma-3-12b-it_pca.pt",
        mean_path="mean_activations/mean_activations.pt",
        device="cuda"
    ):
        self.device = device

        print(f"Loading model: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map="auto",
            torch_dtype=torch.bfloat16
        )
        self.model.eval()

        # Detect model structure
        if hasattr(self.model, 'language_model'):
            self.language_model = self.model.language_model
            self.layers = self.language_model.layers
        else:
            self.language_model = self.model.model
            self.layers = self.language_model.layers

        print(f"Model loaded: {len(self.layers)} layers")

        # Load PCA vectors
        print(f"Loading PCA from: {pca_path}")
        pca_data = torch.load(pca_path, weights_only=False)
        self.pca_layer = pca_data['layer']
        self.pc_components = torch.tensor(
            pca_data['pca'].components_,
            dtype=torch.float32,
            device=device
        )  # Shape: (24, d_model)
        self.variance_explained = pca_data['variance_explained']

        print(f"PCA loaded: {self.pc_components.shape[0]} components at layer {self.pca_layer}")
        print(f"Top 5 variance explained: {self.variance_explained[:5]}")

        # Load mean activations for ALL layers
        print(f"Loading mean activations from: {mean_path}")
        mean_data = torch.load(mean_path, weights_only=True)
        self.mean_vectors = {
            layer_idx: mean_vec.to(device).to(torch.float32)
            for layer_idx, mean_vec in mean_data['means'].items()
        }
        self.n_layers = len(self.mean_vectors)
        print(f"Mean vectors loaded for {self.n_layers} layers")

        # Ablation state
        self.ablation_enabled = False
        self.n_pcs_to_ablate = 0
        self.hook_handles = []

    def enable_ablation(self, n_pcs, layer_range=(20, 24)):
        """Enable mean ablation for top N PCs at specified layer range"""
        # Remove existing hooks
        for handle in self.hook_handles:
            handle.remove()
        self.hook_handles = []

        self.n_pcs_to_ablate = n_pcs
        self.ablation_enabled = True
        self.layer_range = layer_range

        # Register hooks on layers in range [start, end]
        start_layer, end_layer = layer_range
        for layer_idx in range(start_layer, end_layer + 1):
            # Create closure to capture layer_idx
            def make_ablation_hook(layer_idx):
                def ablation_hook(module, input, output):
                    if isinstance(output, tuple):
                        hidden_states = output[0]
                    else:
                        hidden_states = output

                    # Apply mean ablation using this layer's mean vector
                    ablated = self._ablate_activations(hidden_states, layer_idx)

                    if isinstance(output, tuple):
                        return (ablated,) + output[1:]
                    else:
                        return ablated
                return ablation_hook

            target_layer = self.layers[layer_idx]
            handle = target_layer.register_forward_hook(make_ablation_hook(layer_idx))
            self.hook_handles.append(handle)

        print(f"Ablation enabled: top {n_pcs} PCs at layers {start_layer}-{end_layer} ({end_layer - start_layer + 1} layers)")

    def disable_ablation(self):
        """Disable mean ablation"""
        for handle in self.hook_handles:
            handle.remove()
        self.hook_handles = []

        self.ablation_enabled = False
        print("Ablation disabled")

    def _ablate_activations(self, hidden_states, layer_idx):
        """
        Apply mean ablation to hidden states.

        Uses PC directions from layer 22, but mean vector from the specified layer.

        For each activation h at layer L:
        1. Project onto PC subspace: proj = sum_i (h · pc_i) * pc_i
        2. Compute mean projection: mean_proj = sum_i (mean_L · pc_i) * pc_i
        3. Replace: h_ablated = h - proj + mean_proj
        """
        # Get relevant PCs (from layer 22)
        pcs = self.pc_components[:self.n_pcs_to_ablate]  # Shape: (N, d_model)

        # Get mean vector for THIS layer
        mean_vector = self.mean_vectors[layer_idx]

        original_shape = hidden_states.shape
        original_dtype = hidden_states.dtype

        # Flatten to (batch*seq, d_model)
        h = hidden_states.view(-1, hidden_states.shape[-1]).to(torch.float32)

        # Project activations onto PC subspace
        # projections shape: (batch*seq, N)
        projections = torch.matmul(h, pcs.t())

        # Reconstruct projection in original space
        # proj_reconstruction shape: (batch*seq, d_model)
        proj_reconstruction = torch.matmul(projections, pcs)

        # Project THIS layer's mean onto PC subspace
        mean_projections = torch.matmul(mean_vector.unsqueeze(0), pcs.t())  # (1, N)
        mean_reconstruction = torch.matmul(mean_projections, pcs)  # (1, d_model)

        # Ablate: remove current projection, add mean projection
        h_ablated = h - proj_reconstruction + mean_reconstruction

        # Reshape back
        h_ablated = h_ablated.view(original_shape).to(original_dtype)

        return h_ablated

    def chat(self, user_message, conversation_history=None, max_new_tokens=256):
        """Generate a response to user message"""
        if conversation_history is None:
            conversation_history = []

        conversation_history.append({"role": "user", "content": user_message})

        # Format prompt
        prompt = self.tokenizer.apply_chat_template(
            conversation_history,
            tokenize=False,
            add_generation_prompt=True
        )

        # Tokenize
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.7,
                pad_token_id=self.tokenizer.eos_token_id
            )

        # Decode response
        response = self.tokenizer.decode(
            outputs[0][inputs['input_ids'].shape[1]:],
            skip_special_tokens=True
        )

        conversation_history.append({"role": "assistant", "content": response})

        return response, conversation_history


def main():
    """Interactive chat loop"""
    print("=" * 80)
    print("PC Mean Ablation Chat")
    print("=" * 80)

    # Initialize
    chat_bot = MeanAblationChat()

    print("\nCommands:")
    print("  /ablate N [start end]  - Enable ablation for top N PCs (optionally at layers start-end)")
    print("                           Default: layers 20-24")
    print("                           Example: /ablate 5 or /ablate 5 15 25")
    print("  /disable               - Disable ablation")
    print("  /reset                 - Reset conversation")
    print("  /quit                  - Exit")
    print()

    conversation = []

    while True:
        try:
            user_input = input("You: ").strip()

            if not user_input:
                continue

            # Handle commands
            if user_input.startswith('/'):
                if user_input == '/quit':
                    break
                elif user_input == '/reset':
                    conversation = []
                    print("Conversation reset")
                    continue
                elif user_input == '/disable':
                    chat_bot.disable_ablation()
                    continue
                elif user_input.startswith('/ablate '):
                    try:
                        parts = user_input.split()
                        n = int(parts[1])
                        if n < 1 or n > chat_bot.pc_components.shape[0]:
                            print(f"N must be between 1 and {chat_bot.pc_components.shape[0]}")
                        else:
                            # Parse optional layer range
                            if len(parts) == 4:
                                start_layer = int(parts[2])
                                end_layer = int(parts[3])
                                chat_bot.enable_ablation(n, layer_range=(start_layer, end_layer))
                            else:
                                chat_bot.enable_ablation(n)  # Use default (10, 32)
                    except (ValueError, IndexError):
                        print("Usage: /ablate N [start_layer end_layer]")
                    continue
                else:
                    print("Unknown command")
                    continue

            # Generate response
            status = f"[Ablation: {'ON - ' + str(chat_bot.n_pcs_to_ablate) + ' PCs' if chat_bot.ablation_enabled else 'OFF'}]"
            print(f"\n{status}")

            response, conversation = chat_bot.chat(user_input, conversation)

            print(f"Assistant: {response}\n")

        except KeyboardInterrupt:
            print("\n\nExiting...")
            break
        except Exception as e:
            print(f"Error: {e}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()
