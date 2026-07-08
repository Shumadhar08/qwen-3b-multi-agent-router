import os
import json
import math
import re
import numpy as np
import matplotlib.pyplot as plt
import mlx.core as mx

# Configuration
ADAPTER_PATH = "adapters/adapters.safetensors"
CONFIG_PATH = "adapters/adapter_config.json"
TOTAL_ITERS = 1200

# ==========================================================
# 1. GRAPH: Empirical Evidence of Delta W (Weight Magnitude)
# ==========================================================
def plot_delta_w():
    print("Calculating Delta W magnitudes from LoRA adapters...")
    if not os.path.exists(ADAPTER_PATH):
        print(f"Error: Could not find {ADAPTER_PATH}")
        return
        
    weights = mx.load(ADAPTER_PATH)
    
    # Group A and B matrices by their parent module
    modules = {}
    for key, tensor in weights.items():
        # MLX often saves these as lowercase 'lora_a' and 'lora_b'
        key_lower = key.lower()
        if "lora_a" in key_lower or "lora_b" in key_lower:
            # Clean up suffixes cleanly regardless of case or .weight extension
            base_module = re.sub(r'\.lora_[ab](\.weight)?$', '', key_lower)
            
            if base_module not in modules:
                modules[base_module] = {}
            if "lora_a" in key_lower:
                modules[base_module]["A"] = np.array(tensor)
            elif "lora_b" in key_lower:
                modules[base_module]["B"] = np.array(tensor)

    layer_indices = []
    magnitudes = []
    
    print(f"Found {len(modules)} adapted modules. Extracting layer metrics...")
    
    for module_name, matrices in modules.items():
        if "A" in matrices and "B" in matrices:
            A = matrices["A"]
            B = matrices["B"]
            
            # Auto-align dimensions if needed
            if A.shape[-1] != B.shape[0]:
                if A.shape[0] == B.shape[0]:
                    A = A.T
                elif A.shape[-1] == B.shape[-1]:
                    B = B.T
                
            try:
                # Delta W = B x A
                delta_w = np.matmul(B, A)
                magnitude = np.linalg.norm(delta_w, ord='fro')
                
                # Robustly find any layer index
                layer_match = re.search(r'layers?\.(\d+)', module_name)
                if not layer_match:
                    layer_match = re.search(r'\.(\d+)\.', module_name)
                    
                if layer_match:
                    layer_idx = int(layer_match.group(1))
                    layer_indices.append(layer_idx)
                    magnitudes.append(magnitude)
            except Exception as e:
                continue

    if not layer_indices:
        print("\n[CRITICAL ERROR] Still couldn't map layers. Here are the exact keys in your file:")
        for k in list(weights.keys())[:10]:
            print(f"  {k}")
        return

    # Average the magnitudes per layer
    unique_layers = sorted(list(set(layer_indices)))
    avg_magnitudes = [np.mean([m for i, m in zip(layer_indices, magnitudes) if i == layer]) for layer in unique_layers]

    # Plotting
    plt.figure(figsize=(10, 5), dpi=300)
    plt.bar(unique_layers, avg_magnitudes, color='#4A90E2', alpha=0.8, edgecolor='black')
    plt.title('Empirical Evidence of $\Delta W$ Magnitude per Layer\n(Multi-Agent RAG Routing Adaptation)', fontsize=14, fontweight='bold')
    plt.xlabel('Transformer Layer Index', fontsize=12)
    plt.ylabel('Magnitude (Frobenius Norm of $B \\times A$)', fontsize=12)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.xticks(unique_layers)
    plt.tight_layout()
    plt.savefig('delta_w_magnitude.png')
    print("Saved: delta_w_magnitude.png successfully with data!")

# ==========================================================
# 2. GRAPH: Learning Rate Schedule (Cosine Annealing + Warmup)
# ==========================================================
def plot_lr_schedule():
    print("Generating Learning Rate Schedule graph...")
    if not os.path.exists(CONFIG_PATH):
        return
        
    with open(CONFIG_PATH, 'r') as f:
        config = json.load(f)
    
    peak_lr = config.get("learning_rate", 1e-4)
    warmup_steps = int(TOTAL_ITERS * 0.1)
    
    lrs = []
    for step in range(TOTAL_ITERS):
        if step < warmup_steps:
            lr = peak_lr * (step / warmup_steps)
        else:
            progress = (step - warmup_steps) / (TOTAL_ITERS - warmup_steps)
            lr = peak_lr * 0.5 * (1 + math.cos(math.pi * progress))
        lrs.append(lr)

    plt.figure(figsize=(10, 5), dpi=300)
    plt.plot(range(TOTAL_ITERS), lrs, color='#E24A4A', linewidth=2.5)
    plt.fill_between(range(TOTAL_ITERS), lrs, color='#E24A4A', alpha=0.1)
    plt.title('Optimization Schedule: Cosine Annealing with Linear Warmup', fontsize=14, fontweight='bold')
    plt.xlabel('Training Iteration', fontsize=12)
    plt.ylabel('Learning Rate', fontsize=12)
    plt.axvline(x=warmup_steps, color='gray', linestyle='--', label=f'Warmup Ends (Step {warmup_steps})')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig('lr_schedule.png')
    print("Saved: lr_schedule.png")

if __name__ == "__main__":
    plot_delta_w()
    plot_lr_schedule()