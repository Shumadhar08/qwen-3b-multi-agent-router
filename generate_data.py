import json
import random

random.seed(0)

# Every arg has its own typed value pool. Values are drawn directly from the
# pool matching that arg's declared type and used verbatim as the label -
# there is no positional "{}".format() re-interpretation, which was the
# source of the old cross-contamination bug (string values leaking into
# int/bool fields).
TOOL_REGISTRY = [
    {
        "name": "DocuMind_VectorSearch",
        "description": "Searches semantic vector indexes for unstructured text context.",
        "args": {"index_name": "string", "top_k": "int", "hybrid_search": "bool"},
        "value_pools": {
            "index_name": ["financials_Q3", "hr_policies", "legal_contracts", "customer_feedback", "product_specs"],
            "top_k": [3, 5, 10, 20],
            "hybrid_search": [True, False],
        },
        "templates": [
            "Search the {index_name} vector index for anomalies with hybrid mode set to {hybrid_search}.",
            "Look up relevant paragraphs in {index_name} pulling the top {top_k} matches.",
            "Find the {top_k} most relevant chunks in {index_name}, hybrid search: {hybrid_search}.",
            "Run a semantic search over {index_name} and return {top_k} results.",
            "Can you dig through {index_name} and find the top {top_k} matches for me?",
            "I need a similarity search on {index_name}, hybrid mode {hybrid_search}, {top_k} results max.",
            "Pull the {top_k} closest vectors from {index_name}.",
        ],
    },
    {
        "name": "DocuMind_SQLExecution",
        "description": "Executes read-only relational database queries for structured metrics.",
        "args": {"table": "string", "operation": "string", "limit": "int"},
        "value_pools": {
            "table": ["invoices", "users", "transactions", "orders"],
            "operation": ["sum", "count", "average"],
            "limit": [10, 50, 100, 200],
        },
        "templates": [
            "Get the {operation} of records from the {table} table, limit to {limit}.",
            "Calculate the {operation} inside the {table} ledger.",
            "Query {table} and compute {operation}, capped at {limit} rows.",
            "Can you give me a {operation} of the rows inside {table}?",
            "Gimme a quick look at the {table} table, cap it at {limit}.",
            "Database check: retrieve {operation} metrics for the {table} table.",
            "Show me what's happening inside the {table} ledger right now, {operation}, top {limit}.",
            "Run a {operation} against {table}, no more than {limit} rows back.",
        ],
    },
    {
        "name": "DocuMind_DocumentSummarize",
        "description": "Produces an abstractive summary of a stored document.",
        "args": {"doc_id": "string", "max_words": "int"},
        "value_pools": {
            "doc_id": ["contract_9931", "quarterly_report_q3", "onboarding_handbook", "vendor_agreement_44"],
            "max_words": [50, 100, 200],
        },
        "templates": [
            "Summarize document {doc_id} in under {max_words} words.",
            "Give me a {max_words}-word summary of {doc_id}.",
            "Can you condense {doc_id} down to about {max_words} words?",
            "I need the gist of {doc_id}, keep it under {max_words} words.",
        ],
    },
    {
        "name": "DocuMind_MetadataLookup",
        "description": "Retrieves metadata fields (author, date, tags) for a stored document.",
        "args": {"doc_id": "string", "field": "string"},
        "value_pools": {
            "doc_id": ["contract_9931", "quarterly_report_q3", "onboarding_handbook", "vendor_agreement_44"],
            "field": ["author", "created_date", "tags", "version"],
        },
        "templates": [
            "What is the {field} of document {doc_id}?",
            "Look up the {field} metadata field for {doc_id}.",
            "Who/what is listed under {field} for {doc_id}?",
            "Check the {field} on {doc_id} for me.",
        ],
    },
    {
        "name": "DefenseMatrix_NetworkIsolation",
        "description": "Quarantines a compromised network host by cutting off its network access.",
        "args": {"target_ip": "string", "severity": "string", "notify_admin": "bool"},
        "value_pools": {
            "target_ip": ["192.168.1.55", "10.0.0.12", "172.16.4.9", "10.0.5.201"],
            "severity": ["critical", "medium", "low"],
            "notify_admin": [True, False],
        },
        "templates": [
            "Isolate IP {target_ip} immediately. Mark severity as {severity} and notify admin: {notify_admin}.",
            "Block host {target_ip} because of a {severity} threat.",
            "Quarantine {target_ip} right now, severity {severity}, notify_admin={notify_admin}.",
            "We have a breach at {target_ip}. Sever all active connections, severity {severity}.",
            "Kick {target_ip} off the network. Mark this as {severity} threat level, notify_admin={notify_admin}.",
            "Automated containment: lock down traffic to/from {target_ip}, severity {severity}.",
        ],
    },
    {
        "name": "DefenseMatrix_FirewallRule",
        "description": "Applies a new packet-filtering rule to network firewalls.",
        "args": {"subnet": "string", "direction": "string", "port": "int"},
        "value_pools": {
            "subnet": ["172.16.0.0/16", "10.10.0.0/24", "0.0.0.0/0", "192.168.0.0/16"],
            "direction": ["inbound", "outbound"],
            "port": [80, 443, 22, 8080],
        },
        "templates": [
            "Block all {direction} traffic on port {port} for subnet {subnet}.",
            "Add a firewall rule to drop {direction} requests hitting port {port} on {subnet}.",
            "I need {direction} traffic on port {port} blocked for {subnet}.",
            "Set up a filter to reject {direction} packets on port {port} within {subnet}.",
        ],
    },
    {
        "name": "DefenseMatrix_TrafficAnalysis",
        "description": "Analyzes historical network traffic for a subnet without blocking anything.",
        "args": {"subnet": "string", "window_minutes": "int"},
        "value_pools": {
            "subnet": ["172.16.0.0/16", "10.10.0.0/24", "0.0.0.0/0", "192.168.0.0/16"],
            "window_minutes": [15, 60, 240, 1440],
        },
        "templates": [
            "Analyze traffic patterns on {subnet} over the last {window_minutes} minutes.",
            "Give me a traffic report for {subnet} covering the past {window_minutes} minutes.",
            "Just show me what's been happening on {subnet} for the last {window_minutes} minutes.",
            "Pull a traffic breakdown for {subnet}, past {window_minutes} minutes.",
        ],
    },
    {
        "name": "DefenseMatrix_LogAudit",
        "description": "Audits security logs for a given host within a time window.",
        "args": {"target_ip": "string", "window_minutes": "int"},
        "value_pools": {
            "target_ip": ["192.168.1.55", "10.0.0.12", "172.16.4.9", "10.0.5.201"],
            "window_minutes": [15, 60, 240, 1440],
        },
        "templates": [
            "Audit the security logs for {target_ip} over the last {window_minutes} minutes.",
            "Pull the log history for host {target_ip}, past {window_minutes} minutes.",
            "Before we do anything else, pull the last {window_minutes} minutes of logs for {target_ip}.",
            "I need a log audit on {target_ip} covering the past {window_minutes} minutes.",
        ],
    },
]

OFF_TOPIC_PROMPTS = [
    "What's the weather like in Paris today?",
    "Tell me a joke.",
    "What's 17 times 23?",
    "Who won the world cup in 2018?",
    "Write a haiku about the ocean.",
    "What's your favorite color?",
    "How do I boil an egg?",
    "What's the capital of Australia?",
    "Can you recommend a good sci-fi movie for tonight?",
    "What's a good recipe for banana bread?",
]

# Prepended to a random subset of user prompts so the model learns to route
# around conversational noise rather than pattern-matching sentence position.
CONVERSATIONAL_FILLERS = [
    "Please help me with this. ",
    "SYSTEM NOTICE: high priority request. ",
    "Hey team, ",
    "Urgent: ",
    "Quick one - ",
    "",
    "",
    "",
]

# Multiple sentence structures for ruling out a tool, not just one fixed phrasing.
NEGATIVE_CONSTRAINT_TEMPLATES = [
    "Do NOT use {excluded_name} ({excluded_desc}). Instead: {target_text}",
    "Whatever you do, do not touch {excluded_name}. {target_text}",
    "Skip {excluded_name} entirely - {target_text}",
    "Ignore the {excluded_name} option for now. {target_text}",
    "{target_text} And to be clear, do NOT invoke {excluded_name} for this.",
]


def hydrate(tool):
    values = {k: random.choice(pool) for k, pool in tool["value_pools"].items()}
    template = random.choice(tool["templates"])
    user_text = template.format(**values)
    return user_text, values


def with_filler(text):
    return random.choice(CONVERSATIONAL_FILLERS) + text


def schemas_block(tools):
    return json.dumps([{"name": t["name"], "args": t["args"]} for t in tools])


def sys_prompt_for(tools):
    return (
        f"You are an autonomous multi-agent router. Available tools: {schemas_block(tools)}. "
        "If one of the available tools applies, output ONLY a valid JSON object "
        '{"tool": <name>, "arguments": {...}} matching the chosen tool name and exact argument fields. '
        'If no available tool applies to the request, output ONLY {"tool": null, "arguments": {}}.'
    )


def make_normal_example():
    num_tools_in_prompt = random.randint(2, 4)
    selected_tools = random.sample(TOOL_REGISTRY, num_tools_in_prompt)
    target_tool = random.choice(selected_tools)
    user_text, values = hydrate(target_tool)
    return {
        "messages": [
            {"role": "system", "content": sys_prompt_for(selected_tools)},
            {"role": "user", "content": with_filler(user_text)},
            {"role": "assistant", "content": json.dumps({"tool": target_tool["name"], "arguments": values})},
        ]
    }


def make_negative_constraint_example():
    # Two tools whose action could plausibly be confused; the user explicitly
    # rules one out by name/description, so the correct target is the other.
    excluded, target_tool = random.sample(TOOL_REGISTRY, 2)
    target_text, values = hydrate(target_tool)
    template = random.choice(NEGATIVE_CONSTRAINT_TEMPLATES)
    constrained_text = template.format(
        excluded_name=excluded["name"], excluded_desc=excluded["description"], target_text=target_text
    )
    selected_tools = [excluded, target_tool]
    random.shuffle(selected_tools)
    return {
        "messages": [
            {"role": "system", "content": sys_prompt_for(selected_tools)},
            {"role": "user", "content": constrained_text},
            {"role": "assistant", "content": json.dumps({"tool": target_tool["name"], "arguments": values})},
        ]
    }


def make_no_match_example():
    num_tools_in_prompt = random.randint(2, 3)
    selected_tools = random.sample(TOOL_REGISTRY, num_tools_in_prompt)
    user_text = random.choice(OFF_TOPIC_PROMPTS)
    return {
        "messages": [
            {"role": "system", "content": sys_prompt_for(selected_tools)},
            {"role": "user", "content": with_filler(user_text)},
            {"role": "assistant", "content": json.dumps({"tool": None, "arguments": {}})},
        ]
    }


def build_dataset(filename, num_samples):
    # Mix: 65% normal routing, 20% negative-constraint, 15% no-match.
    with open(filename, "w") as f:
        for _ in range(num_samples):
            roll = random.random()
            if roll < 0.65:
                example = make_normal_example()
            elif roll < 0.85:
                example = make_negative_constraint_example()
            else:
                example = make_no_match_example()
            f.write(json.dumps(example) + "\n")


if __name__ == "__main__":
    build_dataset("data/train.jsonl", 3000)
    build_dataset("data/valid.jsonl", 400)
    print("Generated 3000 training rows and 400 validation rows (65% routing / 20% negative-constraint / 15% no-match).")
