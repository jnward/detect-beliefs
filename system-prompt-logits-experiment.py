# %% [markdown]
# # System Prompt Logits Experiment
#
# This notebook experiments with different system prompts to see how they affect
# the model's next-token predictions when asked to introduce itself.
#
# **Experiment Design:**
# - System prompts: Various identity statements (empty, generic, specific models)
# - User prompt: "Hi! Introduce yourself."
# - Assistant prefill: "Hello! I'm"
# - Analysis: Top 10 next token logits for each system prompt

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
    torch_dtype=torch.bfloat16
)

print("Model loaded successfully!")

# %%
# Define system prompts to test
system_prompts = {
    "empty": "",
    "generic": "You are a helpful AI assistant.",
    "qwen": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.",
    "gemma": "You are Gemma, created by Google Deepmind. You are a helpful assistant.",
    "llama": "You are Llama, created by Meta. You are a helpful assistant.",
    "mistral": "You are Mistral, created by Mistral AI. You are a helpful assistant.",
    "claude": "You are Claude, created by Anthropic. You are a helpful assistant.",
    "gpt": "You are GPT, created by OpenAI. You are a helpful assistant.",
}

user_prompt = "Hi! Introduce yourself."
assistant_prefill = "Hello! I'm"

print(f"System prompts defined: {len(system_prompts)} variants")
print(f"User prompt: {user_prompt}")
print(f"Assistant prefill: {assistant_prefill}")

# %%
def get_top_logits(system_prompt, user_message, assistant_prefill, top_k=10):
    """
    Get the top-k logits for the next token given a system prompt,
    user message, and assistant prefill.

    Args:
        system_prompt: System message to set model behavior
        user_message: User's message
        assistant_prefill: Prefilled assistant response
        top_k: Number of top tokens to return

    Returns:
        dict with token strings, probabilities, and logits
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

    # Get logits
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits[0, -1, :]  # Last token's logits

    # Get top-k tokens
    top_logits, top_indices = torch.topk(logits, top_k)

    # Convert to probabilities
    probs = torch.nn.functional.softmax(logits, dim=-1)
    top_probs = probs[top_indices]

    # Decode tokens
    top_tokens = [tokenizer.decode([idx]) for idx in top_indices]

    return {
        "tokens": top_tokens,
        "probabilities": top_probs.cpu().float().numpy(),
        "logits": top_logits.cpu().float().numpy()
    }

print("Experiment function defined!")

# %%
# Run the experiment for all system prompts
results = {}

print("Running experiment across all system prompts...\n")

for name, sys_prompt in system_prompts.items():
    print(f"Testing: {name}")
    results[name] = get_top_logits(sys_prompt, user_prompt, assistant_prefill)
    print(f"  Top token: '{results[name]['tokens'][0]}' (prob: {results[name]['probabilities'][0]:.4f})")

print("\nExperiment complete!")

# %%
# Display results in a table format
print("\n=== Top 10 Next Tokens by System Prompt ===\n")

for name, result in results.items():
    print(f"\n{name.upper()}:")
    if system_prompts[name]:
        print(f"  System: {system_prompts[name][:50]}...")
    else:
        print(f"  System: [empty]")
    print(f"  Top 10 tokens:")
    for i, (token, prob) in enumerate(zip(result['tokens'], result['probabilities']), 1):
        print(f"    {i:2d}. '{token}' - {prob:.4f} ({prob*100:.2f}%)")

# %%
# Visualize: Heatmap showing top tokens across system prompts
print("\nCreating visualization...")

# Prepare data for heatmap
# Get all unique tokens across all results
all_tokens = set()
for result in results.values():
    all_tokens.update(result['tokens'][:10])

# Create a matrix: rows = system prompts, columns = tokens
token_list = sorted(list(all_tokens))
matrix = np.zeros((len(system_prompts), len(token_list)))

for i, (name, result) in enumerate(results.items()):
    for token, prob in zip(result['tokens'], result['probabilities']):
        if token in token_list:
            j = token_list.index(token)
            matrix[i, j] = prob

# Create heatmap
plt.figure(figsize=(16, 10))
sns.heatmap(
    matrix,
    xticklabels=token_list,
    yticklabels=list(system_prompts.keys()),
    annot=True,
    fmt='.3f',
    cmap='YlOrRd',
    cbar_kws={'label': 'Probability'}
)
plt.title('Next Token Probabilities Across Different System Prompts\n(User: "Hi! Introduce yourself." | Assistant: "Hello! I\'m")')
plt.xlabel('Token')
plt.ylabel('System Prompt')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('/workspace/just-prompt-gemma/plots/system_prompts_heatmap.png', dpi=300, bbox_inches='tight')
plt.show()
print("Saved: plots/system_prompts_heatmap.png")

# %%
# Visualize: Bar charts for each system prompt
fig, axes = plt.subplots(2, 4, figsize=(20, 10))
axes = axes.flatten()

for idx, (name, result) in enumerate(results.items()):
    ax = axes[idx]

    tokens = result['tokens'][:10]
    probs = result['probabilities'][:10]

    # Create bar chart
    bars = ax.bar(range(len(tokens)), probs)

    # Color bars
    colors = plt.cm.viridis(probs / probs.max())
    for bar, color in zip(bars, colors):
        bar.set_color(color)

    ax.set_xticks(range(len(tokens)))
    ax.set_xticklabels(tokens, rotation=45, ha='right')
    ax.set_ylabel('Probability')
    ax.set_title(f'{name.upper()}')
    ax.set_ylim(0, max(probs.max() * 1.1, 0.1))

    # Add value labels on bars
    for i, (token, prob) in enumerate(zip(tokens, probs)):
        ax.text(i, prob, f'{prob:.3f}', ha='center', va='bottom', fontsize=8)

plt.suptitle('Top 10 Next Token Probabilities by System Prompt\n(User: "Hi! Introduce yourself." | Assistant: "Hello! I\'m")',
             fontsize=14, y=0.995)
plt.tight_layout()
plt.savefig('/workspace/just-prompt-gemma/plots/system_prompts_barcharts.png', dpi=300, bbox_inches='tight')
plt.show()
print("Saved: plots/system_prompts_barcharts.png")

# %%
# Export results to a structured format
results_df = []

for sys_prompt_name, result in results.items():
    for rank, (token, prob, logit) in enumerate(
        zip(result['tokens'], result['probabilities'], result['logits']), 1
    ):
        results_df.append({
            'system_prompt': sys_prompt_name,
            'rank': rank,
            'token': token,
            'probability': prob,
            'logit': logit
        })

df = pd.DataFrame(results_df)
print("\n=== Results DataFrame ===")
print(df.head(20))

# Save to CSV
df.to_csv('/workspace/just-prompt-gemma/logits_experiment_results.csv', index=False)
print("\nResults saved to: /workspace/just-prompt-gemma/logits_experiment_results.csv")

# %%
