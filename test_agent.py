import json
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="not-needed")

def route_universal_intent(user_prompt, schema):
    sys_prompt = f"You are an autonomous agent. You have access to this tool: {json.dumps(schema)}. Output ONLY a valid JSON object invoking this tool."
    
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_prompt}
    ]
    
    response = client.chat.completions.create(
        model="documind_agent_v1", messages=messages, temperature=0.0
    )
    
    raw_output = response.choices[0].message.content.replace("<|im_end|>", "").strip()
    try:
        return json.loads(raw_output)
    except json.JSONDecodeError:
        return f"FAILED. Raw output: {raw_output}"

# Let's invent a brand new schema the model has NEVER seen before
fake_schema = {
    "name": "CloudGuardian_RevokeAccess", 
    "args": {"user_email": "string", "reason": "string"}
}

print("\n--- TESTING UNIVERSAL ZERO-SHOT ROUTING ---")
print(route_universal_intent("Revoke access for j.smith@company.com due to suspicious login.", fake_schema))
print("\n")
