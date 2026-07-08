import json
from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler

print("Loading model WITH newly trained generalized adapters...")
# We are injecting your new adapters back into the pipeline
model, tokenizer = load(
    "mlx-community/Qwen2.5-Coder-3B-Instruct-4bit", 
    adapter_path="adapters"
)

# Standard JSON tool array just like the base model understands
system_prompt = """You are an advanced autonomous routing agent. 
You must select the correct tool and output ONLY the JSON schema. Do not output any conversational text.

[
    {
        "name": "Search_VectorDB",
        "description": "Search local documents for context.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"}
            },
            "required": ["query"]
        }
    },
    {
        "name": "Fetch_Web_Summary",
        "description": "Scrape the web for real-time news.",
        "parameters": {
            "type": "object",
            "properties": {
                "url": {"type": "string"}
            },
            "required": ["url"]
        }
    }
]"""

user_intent = "Can you check the web for the latest news on MLX Apple Silicon updates?"

messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": user_intent}
]

formatted_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

print("\n--- Model Response ---")
sampler = make_sampler(temp=0.0)

# Generating the zero-shot response
response = generate(
    model, 
    tokenizer, 
    prompt=formatted_prompt, 
    verbose=True, 
    max_tokens=100,
    sampler=sampler
)

print("\n--- Extracted Agent Action ---")
# The model output is already pure JSON, so we just load it directly
try:
    # response is the output string from the generate() function
    tool_call = json.loads(response.strip())
    
    agent_to_run = tool_call.get("name")
    # Captures the data whether the model calls the key "arguments" or "parameters"
    agent_inputs = tool_call.get("arguments", tool_call.get("parameters", {}))
    
    print(f"Triggering Agent: {agent_to_run}")
    print(f"Passing Data: {agent_inputs}")
    
    # Example execution:
    # if agent_to_run == "Fetch_Web_Summary":
    #     execute_web_agent(agent_inputs["url"])

except json.JSONDecodeError:
    print("Error: The model hallucinated or didn't output valid JSON.")