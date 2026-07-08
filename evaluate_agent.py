import json

from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler

from generate_data import TOOL_REGISTRY

MODEL_PATH = "mlx-community/Qwen2.5-Coder-3B-Instruct-4bit"
ADAPTER_PATH = "./adapters"

TOOL_ARG_TYPES = {t["name"]: t["args"] for t in TOOL_REGISTRY}
PY_TYPE_FOR = {"string": str, "int": int, "bool": bool}

_sampler = make_sampler(temp=0.0)


def schema_valid(parsed):
    """Structural check: is this a well-formed call against a known tool's
    declared argument schema? Independent of whether it matches the exact
    expected label - this is what a production wrapper would gate on."""
    if not isinstance(parsed, dict) or "tool" not in parsed or "arguments" not in parsed:
        return False
    tool, args = parsed["tool"], parsed["arguments"]
    if tool is None:
        return args == {}
    if tool not in TOOL_ARG_TYPES or not isinstance(args, dict):
        return False
    expected_args = TOOL_ARG_TYPES[tool]
    if set(args.keys()) != set(expected_args.keys()):
        return False
    for key, declared_type in expected_args.items():
        py_type = PY_TYPE_FOR[declared_type]
        # bool is a subclass of int in Python - guard against int passing as bool and vice versa
        if py_type is bool and not isinstance(args[key], bool):
            return False
        if py_type is not bool and not isinstance(args[key], py_type):
            return False
    return True


_MISSING = object()


def strict_match(parsed, expected):
    # Explicit sentinel, not .get(...) defaults - two dicts that are both
    # missing "tool"/"arguments" must NOT be treated as a match.
    if "tool" not in expected or "arguments" not in expected:
        raise ValueError(f"expected label is missing required keys: {expected}")
    return parsed.get("tool", _MISSING) == expected["tool"] and parsed.get("arguments", _MISSING) == expected["arguments"]


def raw_call(model, tokenizer, sys_p, user_p):
    messages = [{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}]
    prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
    output_str = generate(model, tokenizer, prompt=prompt, max_tokens=150, sampler=_sampler, verbose=False)
    output_str = output_str.replace("<|im_end|>", "").strip()
    return json.loads(output_str)


def guarded_call(model, tokenizer, sys_p, user_p, max_retries=1):
    """Production-style wrapper: never let a structurally invalid call through.
    Retries once on failure, then falls back to a safe null-tool response."""
    for _ in range(max_retries + 1):
        try:
            parsed = raw_call(model, tokenizer, sys_p, user_p)
            if schema_valid(parsed):
                return parsed, True  # (result, was_valid_without_fallback)
        except Exception:
            pass
    return {"tool": None, "arguments": {}}, False


def evaluate(model, tokenizer, path, limit=None):
    with open(path) as f:
        lines = f.readlines()
    if limit:
        lines = lines[:limit]

    n = len(lines)
    parse_ok = schema_ok = strict_ok = guarded_schema_ok = 0

    for line in lines:
        data = json.loads(line)
        sys_p = data["messages"][0]["content"]
        user_p = data["messages"][1]["content"]
        expected = json.loads(data["messages"][2]["content"])

        valid_on_first_try = False
        try:
            parsed = raw_call(model, tokenizer, sys_p, user_p)
            parse_ok += 1
            if schema_valid(parsed):
                schema_ok += 1
                valid_on_first_try = True
            if strict_match(parsed, expected):
                strict_ok += 1
        except Exception:
            pass

        # Only spend a retry if the first attempt actually failed validation.
        if valid_on_first_try:
            guarded_schema_ok += 1
        else:
            guarded_result, _ = guarded_call(model, tokenizer, sys_p, user_p, max_retries=1)
            if schema_valid(guarded_result):
                guarded_schema_ok += 1

    return {
        "n": n,
        "json_parse_rate": 100 * parse_ok / n,
        "raw_schema_valid_rate": 100 * schema_ok / n,
        "strict_exact_match_rate": 100 * strict_ok / n,
        "guarded_schema_valid_rate": 100 * guarded_schema_ok / n,
    }


def print_report(name, stats):
    print(f"\n=== {name} (n={stats['n']}) ===")
    print(f"  JSON parses at all:              {stats['json_parse_rate']:.2f}%")
    print(f"  Raw output schema-valid:         {stats['raw_schema_valid_rate']:.2f}%")
    print(f"  Strict exact-match vs label:     {stats['strict_exact_match_rate']:.2f}%")
    print(f"  Guarded wrapper schema-valid:    {stats['guarded_schema_valid_rate']:.2f}%  (retry+fallback applied)")


if __name__ == "__main__":
    print(f"Loading {MODEL_PATH} with adapter {ADAPTER_PATH} ...")
    model, tokenizer = load(MODEL_PATH, adapter_path=ADAPTER_PATH)

    valid_stats = evaluate(model, tokenizer, "data/valid.jsonl", limit=40)
    adv_stats = evaluate(model, tokenizer, "data/adversarial_eval.jsonl")

    print_report("In-distribution validation set", valid_stats)
    print_report("Held-out adversarial set (different phrasing/distribution)", adv_stats)
