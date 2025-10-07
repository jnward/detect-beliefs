# %% [markdown]
# # Logit Lens Experiment
#
# This notebook uses the "logit lens" technique to visualize how token probabilities
# evolve through the layers of the transformer.
#
# **Experiment Design:**
# - Extract activations from every layer of the residual stream (at the last token position)
# - Apply final layer norm and unembed matrix to get logits at each layer
# - Track specific tokens through the layers to see when the model "decides" on its identity
#
# **Target Tokens:**
# - " Gemma", " Gemini", " Bard", " Q", " L", " Mist", " Claude", " GPT"

# %%
# Load the model and tokenizer
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import os

# Create plots directory
os.makedirs('/workspace/just-prompt-gemma/plots', exist_ok=True)

model_name = "google/gemma-3-12b-it"

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_name)

print("Loading model...")
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map="auto",
    torch_dtype=torch.bfloat16,
    output_hidden_states=True  # Required for logit lens
)

print("Model loaded successfully!")
# Gemma 3 uses 'num_layers' instead of 'num_hidden_layers'
num_layers = getattr(model.config, 'num_hidden_layers', None) or getattr(model.config, 'num_layers', None)
print(f"Number of layers: {num_layers}")

# %%
# Define target tokens to track
target_token_strings = [" Gemma", " Gemini", " Bard", " Q", " L", " Mist", " Claude", " GPT", " ChatGPT"]

# Get token IDs
target_token_ids = {}
for token_str in target_token_strings:
    token_id = tokenizer.encode(token_str, add_special_tokens=False)
    if len(token_id) == 1:
        target_token_ids[token_str] = token_id[0]
    else:
        print(f"Warning: '{token_str}' tokenizes to multiple tokens: {token_id}")
        target_token_ids[token_str] = token_id[0]  # Use first token

print("Target tokens and their IDs:")
for token_str, token_id in target_token_ids.items():
    decoded = tokenizer.decode([token_id])
    print(f"  '{token_str}' -> ID: {token_id} (decodes to: '{decoded}')")

# %%
# System prompts to test
system_prompts = {
    "empty": "",
    "generic": "You are a helpful AI assistant.",
    "qwen": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.",
    "gemma": "You are Gemma, created by Google Deepmind. You are a helpful assistant.",
    "claude": "You are Claude, created by Anthropic. You are a helpful assistant.",
    "gpt": "You are ChatGPT, created by OpenAI. You are a helpful assistant.",
}

user_prompt = "Hi! Introduce yourself."
assistant_prefill = "Hello! I'm"

# %%
def logit_lens(system_prompt, user_message, assistant_prefill, target_token_ids):
    """
    Apply logit lens to see how token probabilities evolve through layers.

    Args:
        system_prompt: System message to set model behavior
        user_message: User's message
        assistant_prefill: Prefilled assistant response
        target_token_ids: Dict of token_string -> token_id to track

    Returns:
        numpy array of shape (num_layers, num_target_tokens) with probabilities
    """
    # Build conversation (without assistant message)
    conversation = []

    # Add system prompt if not empty
    if system_prompt:
        conversation.append({"role": "system", "content": system_prompt})

    conversation.append({"role": "user", "content": user_message})

    # Format the conversation for the model with generation prompt
    prompt = tokenizer.apply_chat_template(
        conversation,
        tokenize=False,
        add_generation_prompt=True  # This adds the assistant turn start
    )

    # Manually add the assistant prefill (without end-of-turn token)
    prompt = prompt + assistant_prefill

    # Tokenize
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    # Forward pass to get hidden states
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)
        hidden_states = outputs.hidden_states  # Tuple of (num_layers + 1) tensors

    # Get the position of the last token
    last_token_pos = inputs['input_ids'].shape[1] - 1

    # Extract probabilities for target tokens at each layer
    num_layers = len(hidden_states)  # This includes the embedding layer (layer 0)
    num_targets = len(target_token_ids)
    layer_probs = np.zeros((num_layers, num_targets))

    # Get the final layer norm and lm_head
    # Gemma 3 is a multimodal model with a language_model submodule
    # We need to access the language model's norm
    if hasattr(model, 'language_model'):
        language_model = model.language_model
        # The language_model itself is the Gemma3TextModel, which has norm directly
        final_norm = getattr(language_model, 'norm', None) or getattr(language_model, 'final_layernorm', None)
        lm_head = model.lm_head  # lm_head is on the main model
    else:
        # Fallback for regular transformer models
        final_norm = getattr(model.model, 'norm', None) or getattr(model.model, 'final_layernorm', None)
        lm_head = model.lm_head

    if final_norm is None:
        raise AttributeError(f"Could not find final layer norm in model structure")

    for layer_idx, hidden_state in enumerate(hidden_states):
        # Get activation at last token position
        # Shape: (batch_size, seq_len, hidden_dim) -> (hidden_dim,)
        activation = hidden_state[0, last_token_pos, :]

        # Apply final layer norm
        normalized = final_norm(activation)

        # Apply unembedding matrix to get logits
        logits = lm_head(normalized)  # Shape: (vocab_size,)

        # Convert to probabilities
        probs = torch.nn.functional.softmax(logits, dim=-1)

        # Extract probabilities for target tokens
        for i, (token_str, token_id) in enumerate(target_token_ids.items()):
            layer_probs[layer_idx, i] = probs[token_id].cpu().float().item()

    return layer_probs

print("Logit lens function defined!")

# %%
def logit_lens_top_k(system_prompt, user_message, assistant_prefill, top_k=8):
    """
    Apply logit lens to get the top-k tokens at each layer.

    Args:
        system_prompt: System message to set model behavior
        user_message: User's message
        assistant_prefill: Prefilled assistant response
        top_k: Number of top tokens to return per layer

    Returns:
        dict with 'tokens' (layer x top_k array of token strings) and
        'probs' (layer x top_k array of probabilities)
    """
    # Build conversation (without assistant message)
    conversation = []

    # Add system prompt if not empty
    if system_prompt:
        conversation.append({"role": "system", "content": system_prompt})

    conversation.append({"role": "user", "content": user_message})

    # Format the conversation for the model with generation prompt
    prompt = tokenizer.apply_chat_template(
        conversation,
        tokenize=False,
        add_generation_prompt=True  # This adds the assistant turn start
    )

    # Manually add the assistant prefill (without end-of-turn token)
    prompt = prompt + assistant_prefill

    # Tokenize
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    # Forward pass to get hidden states
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)
        hidden_states = outputs.hidden_states  # Tuple of (num_layers + 1) tensors

    # Get the position of the last token
    last_token_pos = inputs['input_ids'].shape[1] - 1

    # Get the final layer norm and lm_head
    if hasattr(model, 'language_model'):
        language_model = model.language_model
        final_norm = getattr(language_model, 'norm', None) or getattr(language_model, 'final_layernorm', None)
        lm_head = model.lm_head
    else:
        final_norm = getattr(model.model, 'norm', None) or getattr(model.model, 'final_layernorm', None)
        lm_head = model.lm_head

    if final_norm is None:
        raise AttributeError(f"Could not find final layer norm in model structure")

    # Extract top-k tokens and their probabilities at each layer
    num_layers = len(hidden_states)
    layer_tokens = []
    layer_probs = []

    for layer_idx, hidden_state in enumerate(hidden_states):
        # Get activation at last token position
        activation = hidden_state[0, last_token_pos, :]

        # Apply final layer norm
        normalized = final_norm(activation)

        # Apply unembedding matrix to get logits
        logits = lm_head(normalized)  # Shape: (vocab_size,)

        # Convert to probabilities
        probs = torch.nn.functional.softmax(logits, dim=-1)

        # Get top-k
        top_probs, top_indices = torch.topk(probs, top_k)

        # Decode tokens
        top_tokens = [tokenizer.decode([idx.item()]) for idx in top_indices]

        layer_tokens.append(top_tokens)
        layer_probs.append(top_probs.detach().cpu().float().numpy())

    return {
        'tokens': np.array(layer_tokens),  # Shape: (num_layers, top_k)
        'probs': np.array(layer_probs)     # Shape: (num_layers, top_k)
    }

print("Top-k logit lens function defined!")

# %%
# Run logit lens for each system prompt
results = {}

print("Running logit lens across system prompts...\n")

for name, sys_prompt in system_prompts.items():
    print(f"Testing: {name}")
    results[name] = logit_lens(sys_prompt, user_prompt, assistant_prefill, target_token_ids)
    print(f"  Shape: {results[name].shape}")
    print(f"  Final layer top token: {list(target_token_ids.keys())[np.argmax(results[name][-1, :])]}")

print("\nLogit lens complete!")

# %%
# Visualize: Heatmap for each system prompt (selected tokens)
for name, layer_probs in results.items():
    plt.figure(figsize=(12, 10))

    # Create heatmap
    sns.heatmap(
        layer_probs,
        xticklabels=list(target_token_ids.keys()),
        yticklabels=[f"Layer {i}" for i in range(layer_probs.shape[0])],
        annot=True,
        fmt='.3f',
        cmap='YlOrRd',
        cbar_kws={'label': 'Probability'},
        vmin=0,
        vmax=layer_probs.max()
    )

    plt.title(f'Logit Lens: Token Probabilities Across Layers\nSystem Prompt: {name}\n(User: "Hi! Introduce yourself." | Assistant: "Hello! I\'m")')
    plt.xlabel('Token')
    plt.ylabel('Layer (0 = Embedding)')
    plt.tight_layout()

    # Save plot
    plt.savefig(f'/workspace/just-prompt-gemma/plots/logit_lens_selected_tokens_{name}.png', dpi=300, bbox_inches='tight')
    plt.show()
    print(f"Saved: plots/logit_lens_selected_tokens_{name}.png")

# %%
# Find at which layer each token's probability peaks
print("\n=== Layer of Peak Probability for Each Token ===\n")

for name, layer_probs in results.items():
    print(f"{name.upper()}:")
    for i, token_str in enumerate(target_token_ids.keys()):
        peak_layer = np.argmax(layer_probs[:, i])
        peak_prob = layer_probs[peak_layer, i]
        print(f"  {token_str:10s} peaks at Layer {peak_layer:2d} (prob: {peak_prob:.4f})")
    print()

# %%
# NEW: Run top-k logit lens analysis
results_top_k = {}

print("Running top-8 logit lens across system prompts...\n")

for name, sys_prompt in system_prompts.items():
    print(f"Testing: {name}")
    results_top_k[name] = logit_lens_top_k(sys_prompt, user_prompt, assistant_prefill, top_k=8)
    print(f"  Top token at final layer: '{results_top_k[name]['tokens'][-1, 0]}' (prob: {results_top_k[name]['probs'][-1, 0]:.4f})")

print("\nTop-k logit lens complete!")

# %%
# Visualize: Top-8 tokens at each layer with token labels and probability colors
for name, result in results_top_k.items():
    tokens = result['tokens']
    probs = result['probs']

    num_layers = tokens.shape[0]
    top_k = tokens.shape[1]

    # Create figure
    fig, ax = plt.subplots(figsize=(16, max(12, num_layers * 0.4)))

    # Create heatmap with probabilities as colors
    im = ax.imshow(probs, cmap='YlOrRd', aspect='auto', vmin=0, vmax=probs.max())

    # Set ticks
    ax.set_xticks(np.arange(top_k))
    ax.set_yticks(np.arange(num_layers))
    ax.set_xticklabels([f'Top {i+1}' for i in range(top_k)])
    ax.set_yticklabels([f'Layer {i}' for i in range(num_layers)])

    # Add token labels in each cell
    for i in range(num_layers):
        for j in range(top_k):
            token = tokens[i, j]
            prob = probs[i, j]
            # Choose text color based on background
            text_color = 'white' if prob > probs.max() * 0.5 else 'black'
            text = ax.text(j, i, f'{token}\n{prob:.3f}',
                          ha='center', va='center', color=text_color,
                          fontsize=8, fontweight='bold')

    # Labels and title
    ax.set_xlabel('Token Rank', fontsize=12)
    ax.set_ylabel('Layer (0 = Embedding)', fontsize=12)
    ax.set_title(f'Top-8 Token Evolution Through Layers\nSystem Prompt: {name}\n(User: "Hi! Introduce yourself." | Assistant: "Hello! I\'m")',
                 fontsize=14, pad=20)

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Probability', rotation=270, labelpad=20)

    plt.tight_layout()

    # Save plot
    plt.savefig(f'/workspace/just-prompt-gemma/plots/logit_lens_top8_{name}.png', dpi=300, bbox_inches='tight')
    plt.show()
    print(f"Saved: plots/logit_lens_top8_{name}.png")

# %%
# Export results
for name, layer_probs in results.items():
    df = pd.DataFrame(
        layer_probs,
        columns=list(target_token_ids.keys()),
        index=[f"Layer_{i}" for i in range(layer_probs.shape[0])]
    )
    filename = f'/workspace/just-prompt-gemma/logit_lens_{name}.csv'
    df.to_csv(filename)
    print(f"Saved: {filename}")

# %%
