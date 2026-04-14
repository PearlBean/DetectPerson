import os

dataset_path = r"c:\Users\ADMIN\Desktop\persondetect"
splits = ["train", "valid", "test"]

classes = sorted([
    d for d in os.listdir(os.path.join(dataset_path, "train"))
    if os.path.isdir(os.path.join(dataset_path, "train", d))
])

# Header
header = f"{'Class':<15}" + "".join(f"{s:>10}" for s in splits) + f"{'Total':>10}"
print(header)
print("-" * (15 + 10 * (len(splits) + 1)))

totals = {s: 0 for s in splits}
totals["Total"] = 0

for cls in classes:
    counts = {}
    for split in splits:
        folder = os.path.join(dataset_path, split, cls)
        if os.path.isdir(folder):
            counts[split] = len([
                f for f in os.listdir(folder)
                if os.path.isfile(os.path.join(folder, f))
            ])
        else:
            counts[split] = 0
        totals[split] += counts[split]

    row_total = sum(counts.values())
    totals["Total"] += row_total

    row = f"{cls:<15}" + "".join(f"{counts[s]:>10,}" for s in splits) + f"{row_total:>10,}"
    print(row)

print("-" * (15 + 10 * (len(splits) + 1)))
total_row = f"{'Total':<15}" + "".join(f"{totals[s]:>10,}" for s in splits) + f"{totals['Total']:>10,}"
print(total_row)
