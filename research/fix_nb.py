import json

nb_path = r"c:\Users\Arnab Sahu\OneDrive\Desktop\Itumor\brat.ipynb"
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

modified = False
for cell in nb.get("cells", []):
    if cell.get("cell_type") == "code":
        src = cell.get("source", [])
        for i, line in enumerate(src):
            if "from monai.losses import DiceCELoss" in line:
                if not any("DiceMetric" in l for l in src):
                    src.insert(i + 1, "from monai.metrics import DiceMetric\n")
                    modified = True
                break

if modified:
    with open(nb_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
        # Ensure trailing newline if needed, though json.dump doesn't add it by default
    print("Notebook updated successfully.")
else:
    print("No changes made.")
