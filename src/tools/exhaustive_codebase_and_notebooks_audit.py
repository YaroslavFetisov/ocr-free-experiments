import os
import re
import json

paths_to_scan = ["src", "notebooks"]

findings_except = []
findings_hardcoded_dates = []
findings_hardcoded_receipts = []
findings_sim_flags = []
findings_os_exists = []
findings_empty_returns = []

def scan_text_lines(file_path, lines, is_notebook=False, cell_idx=None):
    for idx, line in enumerate(lines):
        lineno = idx + 1
        location_str = f"{file_path} [Cell {cell_idx}]" if is_notebook else file_path
        
        # 1. except Exception / except:
        if ("except Exception" in line or "except:" in line) and not line.strip().startswith("#"):
            context = "".join(lines[idx:min(len(lines), idx+6)]).strip()
            findings_except.append({
                "location": location_str,
                "line": lineno,
                "code": line.strip(),
                "context": context
            })
            
        # 2A. Future dates regex (e.g. 2025..2099) in string literals
        future_date_matches = re.findall(r'["\'](?:\d{1,2}[/-]\d{1,2}[/-]|.*?\s+)?20(?:2[5-9]|[3-9]\d)["\']', line)
        if future_date_matches and not line.strip().startswith("#"):
            findings_hardcoded_dates.append({
                "location": location_str,
                "line": lineno,
                "matches": future_date_matches,
                "code": line.strip()
            })
            
        # 2B. Hardcoded synthetic receipt key-value pairs
        if any(term in line for term in ["TECH MEGASTORE", "ACADEMIC BOULEVARD", "SDN BHD"]):
            if not line.strip().startswith("#") and "systematic" not in file_path and "exhaustive" not in file_path:
                findings_hardcoded_receipts.append({
                    "location": location_str,
                    "line": lineno,
                    "code": line.strip()
                })
                
        # 3. Flags: simulation_mode, dry_run, is_mock, placeholder
        for flg in ["simulation_mode", "dry_run", "is_mock", "placeholder"]:
            if flg in line and not line.strip().startswith("#") and "exhaustive" not in file_path and "systematic" not in file_path:
                findings_sim_flags.append({
                    "location": location_str,
                    "line": lineno,
                    "flag": flg,
                    "code": line.strip()
                })
                
        # 4. os.path.exists checks
        if ("if os.path.exists" in line or "if not os.path.exists" in line) and not line.strip().startswith("#") and "exhaustive" not in file_path and "systematic" not in file_path:
            context = "".join(lines[idx:min(len(lines), idx+5)]).strip()
            findings_os_exists.append({
                "location": location_str,
                "line": lineno,
                "code": line.strip(),
                "context": context
            })
            
        # 5. Empty returns / pass statements in non-trivial code
        if line.strip() in ["return {}", "return []", "pass", "return None"] and not line.strip().startswith("#") and "exhaustive" not in file_path:
            context = "".join(lines[max(0, idx-2):min(len(lines), idx+3)]).strip()
            findings_empty_returns.append({
                "location": location_str,
                "line": lineno,
                "code": line.strip(),
                "context": context
            })

for scan_root in paths_to_scan:
    for root, _, files in os.walk(scan_root):
        for file in files:
            full_path = os.path.join(root, file).replace("\\", "/")
            if file.endswith(".py"):
                with open(full_path, "r", encoding="utf-8", errors="ignore") as f:
                    lines = f.readlines()
                scan_text_lines(full_path, lines, is_notebook=False)
            elif file.endswith(".ipynb"):
                with open(full_path, "r", encoding="utf-8", errors="ignore") as f:
                    nb = json.load(f)
                for c_idx, cell in enumerate(nb.get("cells", [])):
                    c_src = cell.get("source", [])
                    if isinstance(c_src, str):
                        c_src = c_src.splitlines(keepends=True)
                    scan_text_lines(full_path, c_src, is_notebook=True, cell_idx=c_idx)

out_report = {
    "total_except_blocks": len(findings_except),
    "total_future_dates": len(findings_hardcoded_dates),
    "total_hardcoded_receipts": len(findings_hardcoded_receipts),
    "total_simulation_flags": len(findings_sim_flags),
    "total_os_exists_checks": len(findings_os_exists),
    "total_empty_returns": len(findings_empty_returns),
    "findings_except": findings_except,
    "findings_hardcoded_dates": findings_hardcoded_dates,
    "findings_hardcoded_receipts": findings_hardcoded_receipts,
    "findings_simulation_flags": findings_sim_flags,
    "findings_os_exists": findings_os_exists,
    "findings_empty_returns": findings_empty_returns
}

with open("results/exhaustive_audit_report.json", "w", encoding="utf-8") as f:
    json.dump(out_report, f, indent=2)

print(f"[AUDIT COMPLETE]")
print(f"1. Except blocks (src + notebooks): {len(findings_except)}")
print(f"2A. Future dates (2025..2099):       {len(findings_hardcoded_dates)}")
print(f"2B. Synthetic receipt keywords:     {len(findings_hardcoded_receipts)}")
print(f"3.  Simulation / Dry-run flags:     {len(findings_sim_flags)}")
print(f"4.  os.path.exists checks:          {len(findings_os_exists)}")
print(f"5.  Empty returns / pass:           {len(findings_empty_returns)}")
