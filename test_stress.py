import json
from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler

print("Loading model WITH the generalized adapters for deep stress testing...")
model, tokenizer = load(
    "mlx-community/Qwen2.5-Coder-3B-Instruct-4bit", 
    adapter_path="adapters"
)

sampler = make_sampler(temp=0.0)

# 5 complex, multi-layered scenarios designed to trick the model
test_cases = [
    {
        "test_name": "Cybersecurity Privilege Escalation",
        "intent": "Analyze the AWS CloudTrail logs from yesterday. I need to know if the IAM user 'dev-ops-2' attempted any privilege escalation by attaching the AdministratorAccess policy.",
        "tools": '[{"name": "Threat_Detection_Query", "parameters": {"type": "object", "properties": {"target_user": {"type": "string"}, "policy_name": {"type": "string"}, "log_source": {"type": "string"}}}}]'
    },
    {
        "test_name": "Cloud Infrastructure Orchestration",
        "intent": "Spin up a new Kubernetes cluster on AWS. Make sure it uses 3 worker nodes and deploy the DocuMind docker image with the tag 'latest'.",
        "tools": '[{"name": "K8s_Deployment_Agent", "parameters": {"type": "object", "properties": {"cloud_provider": {"type": "string"}, "node_count": {"type": "integer"}, "image_name": {"type": "string"}, "image_tag": {"type": "string"}}}}]'
    },
    {
        "test_name": "Flight Navigation System",
        "intent": "Set the autopilot flight plan for the Boeing 747. We are departing from San Diego International (SAN) and heading to Rajiv Gandhi International in Hyderabad (HYD). Cruising altitude is 35,000 feet.",
        "tools": '[{"name": "Flight_Nav_System", "parameters": {"type": "object", "properties": {"origin_airport_code": {"type": "string"}, "destination_airport_code": {"type": "string"}, "altitude_ft": {"type": "integer"}, "aircraft_type": {"type": "string"}}}}]'
    },
    {
        "test_name": "Automotive Maintenance Orders",
        "intent": "Order replacement engine mounts and 5 quarts of synthetic transmission fluid for a 2015 Hyundai Sonata.",
        "tools": '[{"name": "Auto_Parts_Order", "parameters": {"type": "object", "properties": {"vehicle_year": {"type": "integer"}, "vehicle_make": {"type": "string"}, "vehicle_model": {"type": "string"}, "parts_list": {"type": "array", "items": {"type": "string"}}}}]'
    },
    {
        "test_name": "Agentic SQL Generation",
        "intent": "Generate a SQL query to find all users who signed up in May 2026 and execute it against the primary Postgres database.",
        "tools": '[{"name": "Agent_SQL_Execution", "parameters": {"type": "object", "properties": {"db_target": {"type": "string"}, "query_intent": {"type": "string"}}}}]'
    }
]

print("\n--- Running Deep Zero-Shot Stress Test ---\n")

for i, test in enumerate(test_cases, 1):
    system_prompt = (
        "You are an advanced autonomous routing agent. "
        "You must select the correct tool and output ONLY the JSON schema. "
        "Do not output any conversational text.\n\n"
        f"{test['tools']}"
    )
    
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": test["intent"]}
    ]
    
    formatted_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    
    print(f"Test {i} [{test['test_name']}]:")
    print(f"Intent: {test['intent']}")
    
    # Generate silently (verbose=False) to evaluate the exact extracted string
    response = generate(
        model, 
        tokenizer, 
        prompt=formatted_prompt, 
        verbose=False, 
        max_tokens=150,
        sampler=sampler
    )
    
    try:
        tool_call = json.loads(response.strip())
        args = tool_call.get("arguments", tool_call.get("parameters", {}))
        print(f"✅ PASS -> Agent: {tool_call.get('name')}")
        print(f"📦 Exact Data Parsed: {args}\n")
    except json.JSONDecodeError:
        print(f"❌ FAIL -> Model hallucinated or broke JSON structure: \n{response.strip()}\n")