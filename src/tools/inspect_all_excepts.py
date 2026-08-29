import json

with open("results/audit_findings.json", "r", encoding="utf-8") as f:
    data = json.load(f)

for i, item in enumerate(data["except_blocks"][:26]):
    fn = item["file"]
    ln = item["line"]
    ctx = item["context"]
    print(f"=== [{i+1:02d}] {fn}:{ln} ===")
    print(ctx)
    print()
