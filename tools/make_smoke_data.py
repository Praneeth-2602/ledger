import json
import random

random.seed(42)

sku_groups = ["SKU-G-01", "SKU-G-02", "SKU-G-03", "SKU-G-04", "SKU-G-05"]
months = ["2027-01", "2027-02", "2027-03"]
promo_types = ["price_drop", "bundle", "rebate"]

templates = [
    "Why did next month's forecast for {sku} drop {pct}%?",
    "What changed for {sku} between the {v1} and {v2} forecast cutoffs?",
    "Did planner overrides explain the {sku} forecast move in {month}?",
    "Which promo events affected {sku} in {month}?",
    "Is inventory for {sku} healthy relative to the service level target?",
    "Compare the {v1} vs {v2} forecast for {sku} and list the drivers.",
]

examples = []
for i in range(100):
    sku = random.choice(sku_groups)
    month = random.choice(months)
    pct = random.choice([5, 8, 12, 15, 20])
    v1, v2 = random.sample(["2026-10-01", "2026-11-01", "2026-12-01"], 2)
    tpl = random.choice(templates)
    question = tpl.format(sku=sku, month=month, pct=pct, v1=v1, v2=v2)
    # Minimal tool-calling trace + grounded explanation (spec-style)
    text = (
        f"Question: {question}\n"
        f"Tools: compare_versions(sku_group={sku}, cutoffs=[{v1}, {v2}]), "
        f"get_overrides(sku_group={sku}, month={month}), get_promos(month={month})\n"
        f"Result: forecast dropped {pct}% driven by a {random.choice(promo_types)} promo "
        f"and two planner overrides; inventory position is within service level.\n"
        f"Answer: The {sku} forecast for {month} fell {pct}% mainly because of a "
        f"{random.choice(promo_types)} promotion and planner overrides, per tool output."
    )
    examples.append({"text": text})

random.shuffle(examples)
train = examples[:85]
valid = examples[85:]

import os
os.makedirs("data/smoke", exist_ok=True)
with open("data/smoke/train.jsonl", "w") as f:
    for e in train:
        f.write(json.dumps(e) + "\n")
with open("data/smoke/valid.jsonl", "w") as f:
    for e in valid:
        f.write(json.dumps(e) + "\n")
print(f"wrote {len(train)} train + {len(valid)} valid examples")
