import os
import re
import ast
import json

src_dir = "src"

print("="*90)
print("SYSTEMATIC CODE AUDIT REPORT")
print("="*90)

findings_1 = []
findings_2 = []
findings_3 = []
findings_4 = []
findings_5 = []

for root, _, files in os.walk(src_dir):
    for file in files:
        if not file.endswith(".py"):
            continue
        filepath = os.path.join(root, file).replace("\\", "/")
        with open(filepath, "r", encoding="utf-8") as f:
            lines = f.readlines()

        for idx, line in enumerate(lines):
            lineno = idx + 1
            # 1. except Exception
            if "except Exception" in line or "except:" in line:
                context = "".join(lines[idx:min(len(lines), idx+6)]).strip()
                findings_1.append({
                    "file": filepath,
                    "line": lineno,
                    "code": line.strip(),
                    "context": context
                })

            # 2. Hardcoded company / placeholder names
            suspicious_terms = ["TECH MEGASTORE", "GARDENIA", "OJC MARKETING", "ACADEMIC BOULEVARD", "SDN BHD"]
            for term in suspicious_terms:
                if term in line:
                    findings_2.append({
                        "file": filepath,
                        "line": lineno,
                        "term": term,
                        "code": line.strip()
                    })

            # 3. Flags: simulation_mode, dry_run, mock, placeholder
            flags = ["simulation_mode", "dry_run", "is_mock", "placeholder"]
            for flg in flags:
                if flg in line and not line.strip().startswith("#"):
                    findings_3.append({
                        "file": filepath,
                        "line": lineno,
                        "flag": flg,
                        "code": line.strip()
                    })

            # 4. if os.path.exists without raise/else
            if "if os.path.exists" in line or "if not os.path.exists" in line:
                context = "".join(lines[idx:min(len(lines), idx+5)]).strip()
                findings_4.append({
                    "file": filepath,
                    "line": lineno,
                    "code": line.strip(),
                    "context": context
                })

print(f"\n[QUERY 1] Found {len(findings_1)} 'except Exception / except:' blocks.")
for idx, f in enumerate(findings_1):
    print(f"\n--- [1.{idx+1}] {f['file']}:{f['line']} ---")
    print(f"Context:\n{f['context']}")

print(f"\n[QUERY 2] Found {len(findings_2)} Hardcoded placeholder terms.")
for idx, f in enumerate(findings_2):
    print(f"--- [2.{idx+1}] {f['file']}:{f['line']} [{f['term']}] -> {f['code']}")

print(f"\n[QUERY 3] Found {len(findings_3)} Simulation / Dry-run / Mock flags.")
for idx, f in enumerate(findings_3):
    print(f"--- [3.{idx+1}] {f['file']}:{f['line']} [{f['flag']}] -> {f['code']}")

print(f"\n[QUERY 4] Found {len(findings_4)} 'os.path.exists' occurrences.")
for idx, f in enumerate(findings_4):
    print(f"\n--- [4.{idx+1}] {f['file']}:{f['line']} ---")
    print(f"Context:\n{f['context']}")
