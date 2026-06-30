import csv

csv_path = r'D:/0硕士/研1/2025_2026/智能建造大赛/project/water_rescue_vision/runs/ultralytics/loop_r1_cbam_enhanced/results.csv'

with open(csv_path, 'r') as f:
    reader = csv.DictReader(f)
    rows = list(reader)

# Find best mAP50
best_map50 = 0
best_epoch = 0
for row in rows:
    map50 = float(row['metrics/mAP50(B)'])
    epoch = int(row['epoch'])
    if map50 > best_map50:
        best_map50 = map50
        best_epoch = epoch

print(f"Total epochs: {len(rows)}")
print(f"Last epoch: {rows[-1]['epoch']}")
print(f"Best mAP50: {best_map50:.5f} at epoch {best_epoch}")
print(f"Last epoch mAP50: {float(rows[-1]['metrics/mAP50(B)']):.5f}")
print(f"Last epoch mAP50-95: {float(rows[-1]['metrics/mAP50-95(B)']):.5f}")

# Print top 5 epochs by mAP50
sorted_rows = sorted(rows, key=lambda x: float(x['metrics/mAP50(B)']), reverse=True)
print("\nTop 5 epochs by mAP@0.5:")
for row in sorted_rows[:5]:
    print(f"  Epoch {row['epoch']}: mAP50={float(row['metrics/mAP50(B)']):.5f}, mAP50-95={float(row['metrics/mAP50-95(B)']):.5f}")

# Print last 10 rows
print("\nLast 10 rows:")
for row in rows[-10:]:
    print(f"  Epoch {row['epoch']}: mAP50={float(row['metrics/mAP50(B)']):.5f}, mAP50-95={float(row['metrics/mAP50-95(B)']):.5f}, precision={float(row['metrics/precision(B)']):.5f}, recall={float(row['metrics/recall(B)']):.5f}")