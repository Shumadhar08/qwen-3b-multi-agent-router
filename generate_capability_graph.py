import matplotlib.pyplot as plt
import numpy as np

# Your actual evaluated metrics
categories = ['Base Qwen-3B\n(No Fine-Tuning)', 'LoRA Fine-Tuned\n(Zero-Shot)', 'Guarded Python Wrapper\n(Production Ready)']

# Metrics (Percentages)
strict_match = [0, 64, 64]      # How often it picked the exact right tool and arguments
schema_valid = [0, 100, 100]    # How often the output was perfectly formatted JSON matching the schema
system_crash = [100, 0, 0]      # How often a malformed output would break the downstream system

x = np.arange(len(categories))
width = 0.25

fig, ax = plt.subplots(figsize=(10, 6), dpi=300)

# Plotting the bars
rects1 = ax.bar(x - width, strict_match, width, label='Strict Exact Match (%)', color='#4A90E2', edgecolor='black')
rects2 = ax.bar(x, schema_valid, width, label='Schema Validity (%)', color='#50E3C2', edgecolor='black')
rects3 = ax.bar(x + width, system_crash, width, label='Downstream System Crashes (%)', color='#E24A4A', edgecolor='black')

# Formatting
ax.set_ylabel('Performance / Frequency (%)', fontsize=12, fontweight='bold')
ax.set_title('Multi-Agent Routing: Base Model vs. Fine-Tuned System', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(categories, fontsize=11)
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=10)
ax.grid(axis='y', linestyle='--', alpha=0.7)
ax.set_ylim(0, 115)

# Adding value labels on top of bars
def autolabel(rects):
    for rect in rects:
        height = rect.get_height()
        ax.annotate(f'{height}%',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),  
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=10, fontweight='bold')

autolabel(rects1)
autolabel(rects2)
autolabel(rects3)

plt.tight_layout()
plt.savefig('capability_comparison.png', bbox_inches='tight')
print("Saved: capability_comparison.png")
