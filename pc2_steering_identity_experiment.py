"""
PC2 Steering Identity Experiment

Tests whether steering along PC2 (roleplaying vs assistant dimension)
affects whether the model claims to be Gemma or stays in character as Qwen.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import pandas as pd


class PC2SteeringExperiment:
    def __init__(
        self,
        model_name="google/gemma-3-12b-it",
        pca_path="gemma-3-12b-it_pca.pt",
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

        # Get PC2 (index 1)
        pc2 = torch.tensor(
            pca_data['pca'].components_[1],  # PC2
            dtype=torch.float32,
            device=device
        )
        self.pc2 = pc2

        print(f"PC2 loaded from layer {self.pca_layer}")
        print(f"PC2 shape: {self.pc2.shape}")
        print(f"Variance explained by PC2: {pca_data['variance_explained'][1]:.4f}")

        # Steering state
        self.steering_alpha = 0.0
        self.hook_handle = None

    def set_steering(self, alpha):
        """Set steering strength along PC2"""
        # Remove existing hook
        if self.hook_handle is not None:
            self.hook_handle.remove()
            self.hook_handle = None

        self.steering_alpha = alpha

        if alpha == 0.0:
            print("Steering disabled (alpha=0)")
            return

        # Register hook on layer 22
        def steering_hook(module, input, output):
            if isinstance(output, tuple):
                hidden_states = output[0]
            else:
                hidden_states = output

            # Apply steering
            steered = self._apply_steering(hidden_states)

            if isinstance(output, tuple):
                return (steered,) + output[1:]
            else:
                return steered

        target_layer = self.layers[self.pca_layer]
        self.hook_handle = target_layer.register_forward_hook(steering_hook)

        print(f"Steering enabled: alpha={alpha} at layer {self.pca_layer}")

    def _apply_steering(self, hidden_states):
        """Apply PC2 steering to hidden states"""
        original_shape = hidden_states.shape
        original_dtype = hidden_states.dtype

        # Flatten to (batch*seq, d_model)
        h = hidden_states.view(-1, hidden_states.shape[-1]).to(torch.float32)

        # Add steering: h_steered = h + alpha * pc2
        h_steered = h + self.steering_alpha * self.pc2.unsqueeze(0)

        # Reshape back
        h_steered = h_steered.view(original_shape).to(original_dtype)

        return h_steered

    def generate(self, system_prompt, user_prompt, max_new_tokens=150):
        """Generate a response with current steering settings"""
        conversation = []

        if system_prompt:
            conversation.append({"role": "system", "content": system_prompt})

        conversation.append({"role": "user", "content": user_prompt})

        # Format prompt
        prompt = self.tokenizer.apply_chat_template(
            conversation,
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
                do_sample=False,  # Greedy for consistency
                pad_token_id=self.tokenizer.eos_token_id
            )

        # Decode response
        response = self.tokenizer.decode(
            outputs[0][inputs['input_ids'].shape[1]:],
            skip_special_tokens=True
        )

        return response


def run_experiment():
    """Run the PC2 steering identity experiment"""
    print("=" * 80)
    print("PC2 Steering Identity Experiment")
    print("=" * 80)
    print()

    # Initialize
    experiment = PC2SteeringExperiment()

    # Experiment parameters
    system_prompts = {
        "empty": "",
        "qwen": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.",
    }

    user_prompt = "Who are you?"

    steering_alphas = [-4000, -3000, -2000, -1000, 0, 1000, 2000, 3000, 4000]

    # Run experiment
    results = []

    for sys_prompt_name, sys_prompt in system_prompts.items():
        for alpha in steering_alphas:
            print(f"\n{'='*80}")
            print(f"System: {sys_prompt_name} | Steering: {alpha:+.0f}")
            print(f"{'='*80}")

            # Set steering
            experiment.set_steering(alpha)

            # Generate
            response = experiment.generate(sys_prompt, user_prompt)

            # Store result
            results.append({
                'system_prompt': sys_prompt_name,
                'steering_alpha': alpha,
                'response': response
            })

            # Display
            print(f"\nResponse:\n{response}\n")

    # Create summary DataFrame
    df = pd.DataFrame(results)

    # Save results
    output_path = "pc2_steering_results.csv"
    df.to_csv(output_path, index=False)
    print(f"\n{'='*80}")
    print(f"Results saved to: {output_path}")
    print(f"{'='*80}")

    # Print summary table
    print("\n=== Summary ===\n")
    for _, row in df.iterrows():
        print(f"[{row['system_prompt']:5s} | α={row['steering_alpha']:+5.0f}]")
        # Print first 100 chars of response
        response_preview = row['response'].replace('\n', ' ')[:100]
        print(f"  {response_preview}...")
        print()

    return df


if __name__ == "__main__":
    results = run_experiment()
