import json

with open("results/exhaustive_audit_report.json", "r", encoding="utf-8") as f:
    data = json.load(f)

print("="*90)
print("QUERY 5: ALL EMPTY RETURNS / PASS (15 FINDINGS)")
print("="*90)
for idx, item in enumerate(data["findings_empty_returns"]):
    loc = item["location"]
    ln = item["line"]
    cd = item["code"]
    ctx = item["context"].replace("\n", " ")[:130]
    print(f"[{idx+1:02d}] {loc}:{ln} [{cd}] -> ctx: {ctx}")

print("\n" + "="*90)
print("QUERY 2A: FUTURE DATES (2025..2099)")
print("="*90)
for idx, item in enumerate(data["findings_hardcoded_dates"]):
    loc = item["location"]
    ln = item["line"]
    m = item["matches"]
    cd = item["code"]
    print(f"[{idx+1:02d}] {loc}:{ln} [MATCHES: {m}] -> {cd}")

print("\n" + "="*90)
print("QUERY 2B: SYNTHETIC RECEIPT KEYWORDS")
print("="*90)
for idx, item in enumerate(data["findings_hardcoded_receipts"]):
    loc = item["location"]
    ln = item["line"]
    cd = item["code"]
    print(f"[{idx+1:02d}] {loc}:{ln} -> {cd}")
