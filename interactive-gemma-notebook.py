# %% [markdown]
# # Interactive Gemma 3 12B IT
#
# This notebook provides an interactive session with the Gemma 3 12B Instruct model.

# %%
# Load the model and tokenizer
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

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
# Set your system prompt here (optional)
# system_prompt = "You are a helpful AI assistant."
system_prompt = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."

# You can customize it to change the model's behavior, for example:
# system_prompt = "You are a Python programming expert who provides concise, well-documented code examples."
# system_prompt = "You are a creative writing assistant who helps with story ideas and plot development."
# system_prompt = "You are a technical documentation specialist who explains complex concepts clearly."

print(f"System prompt set to: {system_prompt}")

# %%
# Interactive chat function
def chat(user_message, conversation_history=None, max_new_tokens=512, temperature=0.7, system_prompt_override=None):
    """
    Send a message to Gemma and get a response.

    Args:
        user_message: Your message to the model
        conversation_history: Optional list of previous messages
        max_new_tokens: Maximum length of response
        temperature: Sampling temperature (higher = more creative)
        system_prompt_override: Override the global system prompt for this call
    """
    if conversation_history is None:
        conversation_history = []

    # Add system prompt if this is the start of a new conversation
    if len(conversation_history) == 0:
        prompt_to_use = system_prompt_override if system_prompt_override is not None else system_prompt
        conversation_history.append({"role": "system", "content": prompt_to_use})

    conversation_history.append({"role": "user", "content": user_message})

    # Format the conversation for the model
    prompt = tokenizer.apply_chat_template(
        conversation_history,
        tokenize=False,
        add_generation_prompt=True
    )

    # Tokenize and generate
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )

    # Decode the response
    response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)

    conversation_history.append({"role": "assistant", "content": response})

    print(f"Gemma: {response}")
    return conversation_history

# Initialize conversation
conversation = []
print("Chat function ready! Use: conversation = chat('your message', conversation)")

# %%
# Send a message to Gemma
conversation = chat("Hello! Can you introduce yourself?", conversation)

# %%
while True:
    user_message = input()
    print(f"User: {user_message}")
    if user_message.lower() in ["exit", "quit", "bye"]:
        break
    conversation = chat(user_message, conversation)

# %%
# Continue the conversation
conversation = chat("What can you help me with?", conversation)

# %%
# Your turn - modify this cell to ask anything!
conversation = chat("Your message here", conversation)

# %%
# Example: Start a new conversation with a different system prompt
conversation = []
conversation = chat(
    "Write a short poem about coding",
    conversation,
    system_prompt_override="You are a creative poet who writes verses about technology and programming."
)

# %%
# Reset conversation if needed
conversation = []
print("Conversation reset!")
