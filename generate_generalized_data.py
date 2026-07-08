import json
from datasets import load_dataset

def generate_clean_universal_dataset():
    print("Downloading perfectly structured generalized dataset...")
    # This dataset is already parsed cleanly, no regex required
    dataset = load_dataset("hiyouga/glaive-function-calling-v2-sharegpt", split="train")

    formatted_data = []

    # We pull 4000 rows to ensure deep generalization without crashing your M2 RAM
    for item in dataset.select(range(4000)):
        messages = []
        has_tool_call = False
        
        for msg in item["conversations"]:
            role_in = msg["from"]
            content = msg["value"]
            
            if role_in == "system":
                messages.append({"role": "system", "content": content})
            elif role_in == "human":
                messages.append({"role": "user", "content": content})
            elif role_in == "function_call":
                # This trains the adapter to output ONLY the clean JSON block
                messages.append({"role": "assistant", "content": content})
                has_tool_call = True
                
        # Only keep rows where the assistant successfully made a strict tool call
        if has_tool_call and len(messages) > 1:
            formatted_data.append({"messages": messages})

    split_idx = int(len(formatted_data) * 0.9)
    train_data = formatted_data[:split_idx]
    val_data = formatted_data[split_idx:]

    with open("data/train.jsonl", "w") as f:
        for row in train_data:
            f.write(json.dumps(row) + "\n")

    with open("data/valid.jsonl", "w") as f:
        for row in val_data:
            f.write(json.dumps(row) + "\n")

    print(f"Success. Prepared {len(train_data)} clean, strict-JSON rows for zero-shot generalization.")

if __name__ == "__main__":
    generate_clean_universal_dataset()