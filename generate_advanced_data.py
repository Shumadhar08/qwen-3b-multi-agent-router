import json
import random

# Core tool definitions for DocuMind and DefenseMatrix
TOOLS = {
    "DocuMind_SQLExecution": {
        "name": "DocuMind_SQLExecution",
        "args": {"table": "string", "operation": "string", "limit": "int"}
    },
    "DefenseMatrix_NetworkIsolation": {
        "name": "DefenseMatrix_NetworkIsolation",
        "args": {"target_ip": "string", "severity": "string", "notify_admin": "bool"}
    }
}

# 1. Linguistic phrasing variations per tool
SQL_PHRASES = [
    "Pull the number of entries from the {table} database.",
    "Can you give me a count of the rows inside {table}?",
    "Gimme a quick look at the {table} table, cap it at {limit}.",
    "Execute a select query on {table} to check the latest logs.",
    "Database check: retrieve {operation} metrics for {table} table.",
    "Hey agent, run a database operation to {operation} on the {table} dataset, show max {limit} items.",
    "I need to audit the {table} infrastructure. Pull the data.",
    "Show me what is happening inside the {table} ledger right now."
]

ISOLATION_PHRASES = [
    "Quarantine the host at {target_ip} immediately. Severity is {severity}.",
    "We have a breach at IP {target_ip}. Sever all active network connections.",
    "Isolate host {target_ip} right now, notify_admin must be {notify_admin}.",
    "Kick {target_ip} off the network subnet. Mark this as {severity} threat level.",
    "Automated containment protocol: Lock down traffic to/from {target_ip}.",
    "Isolate the compromised system on IP {target_ip} and set alerting to {notify_admin}."
]

# 2. Negative constraints (distractors) to train the model what NOT to do
NEGATIVE_PROMPTS = [
    "Do NOT trigger any network isolation protocols or touch firewalls. Just run a SQL {operation} on the {table} table.",
    "Ignore the security stack for a second. I need a database read from {table} limited to {limit}.",
    "Whatever you do, do NOT execute a database query on {table}. Instead, quarantine the host at {target_ip} because of a {severity} breach.",
    "Skip the SQL extraction. This is a security emergency: isolate {target_ip} immediately."
]

CONVERSATIONAL_FILLERS = [
    "Please help me with this task. ",
    "SYSTEM NOTICE: High priority request. ",
    "Hey team, ",
    "Urgent requirement: ",
    "", ""
]

def build_system_prompt():
    # Mix up tool availability to force dynamic context matching
    available_tools = [TOOLS["DocuMind_SQLExecution"], TOOLS["DefenseMatrix_NetworkIsolation"]]
    return f"You are an autonomous multi-agent router. Available tools: {json.dumps(available_tools)}. Output ONLY a valid JSON object matching the chosen tool name and exact argument fields."

def generate_augmented_dataset():
    dataset = []
    
    print("Generating synthetically diversified dataset...")

    # Generate SQL variations
    for _ in range(1000):
        table = random.choice(["transactions", "firewall_logs", "user_access", "incident_reports", "auth_tokens"])
        operation = random.choice(["count", "select", "sum", "average"])
        limit = random.choice([10, 50, 100, 500])
        
        phrase = random.choice(SQL_PHRASES).format(table=table, operation=operation, limit=limit)
        user_prompt = random.choice(CONVERSATIONAL_FILLERS) + phrase
        
        target_json = {
            "name": "DocuMind_SQLExecution",
            "args": {"table": table, "operation": operation, "limit": limit}
        }
        dataset.append((user_prompt, target_json))

    # Generate Network Isolation variations
    for _ in range(1000):
        ip = f"10.0.{random.randint(0,255)}.{random.randint(1,254)}"
        severity = random.choice(["HIGH", "CRITICAL", "MEDIUM", "LOW"])
        notify = random.choice(["true", "false"])
        
        phrase = random.choice(ISOLATION_PHRASES).format(target_ip=ip, severity=severity, notify_admin=notify)
        user_prompt = random.choice(CONVERSATIONAL_FILLERS) + phrase
        
        target_json = {
            "name": "DefenseMatrix_NetworkIsolation",
            "args": {"target_ip": ip, "severity": severity, "notify_admin": notify == "true"}
        }
        dataset.append((user_prompt, target_json))

    # Generate Hard Negative Constraints (Active Inhibition Training)
    for _ in range(800):
        table = random.choice(["invoices", "network_traffic", "users"])
        operation = random.choice(["count", "select"])
        limit = random.choice([5, 20, 50])
        ip = f"192.168.1.{random.randint(2,254)}"
        severity = random.choice(["CRITICAL", "HIGH"])
        
        # Pick a random template and fill it
        tmpl = random.choice(NEGATIVE_PROMPTS)
        user_prompt = tmpl.format(table=table, operation=operation, limit=limit, target_ip=ip, severity=severity)
        
        # Correct label depends on what the prompt tells it to do / ignore
        if "isolate" in user_prompt.lower() and "instead" in user_prompt.lower():
            target_json = {
                "name": "DefenseMatrix_NetworkIsolation",
                "args": {"target_ip": ip, "severity": severity, "notify_admin": True}
            }
        else:
            target_json = {
                "name": "DocuMind_SQLExecution",
                "args": {"table": table, "operation": operation, "limit": limit}
            }
        dataset.append((user_prompt, target_json))

    # Shuffle everything and split into Train / Valid
    random.shuffle(dataset)
    split_idx = int(len(dataset) * 0.85)
    train_data = dataset[:split_idx]
    val_data = dataset[split_idx:]

    # Write files
    def write_jsonl(filename, data_list):
        with open(filename, 'w') as f:
            for user_p, target_j in data_list:
                line = {
                    "messages": [
                        {"role": "system", "content": build_system_prompt()},
                        {"role": "user", "content": user_p},
                        {"role": "assistant", "content": json.dumps(target_j)}
                    ]
                }
                f.write(json.dumps(line) + "\n")

    write_jsonl("data/train.jsonl", train_data)
    write_jsonl("data/valid.jsonl", val_data)
    print(f"Successfully wrote {len(train_data)} training rows and {len(val_data)} validation rows to the 'data/' folder!")

if __name__ == "__main__":
    generate_augmented_dataset()