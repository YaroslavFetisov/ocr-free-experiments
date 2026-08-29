import json

with open("results/audit_findings.json", "r", encoding="utf-8") as f:
    data = json.load(f)

print("=== 1. ALL EXCEPT BLOCKS ===")
for i, item in enumerate(data["except_blocks"]):
    fn = item["file"]
    ln = item["line"]
    cd = item["code"]
    ct = item["context"].replace("\n", " ")[:130]
    print(f"[{i+1:02d}] {fn}:{ln} | {cd} | {ct}")

print("\n=== 2. ALL HARDCODED TERMS ===")
for i, item in enumerate(data["hardcoded_terms"]):
    fn = item["file"]
    ln = item["line"]
    t = item["term"]
    cd = item["code"]
    print(f"[{i+1:02d}] {fn}:{ln} [{t}] -> {cd}")

print("\n=== 3. ALL SIMULATION FLAGS ===")
for i, item in enumerate(data["simulation_flags"]):
    fn = item["file"]
    ln = item["line"]
    flg = item["flag"]
    cd = item["code"]
    print(f"[{i+1:02d}] {fn}:{ln} [{flg}] -> {cd}")
