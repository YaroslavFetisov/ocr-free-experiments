import re

def standard_icdar_normalize(val):
    if val is None:
        return ""
    text = str(val).lower().strip()
    # Strip currency identifiers
    text = re.sub(r"^(?:rm|myr|\$|€|£)\s*", "", text)
    text = re.sub(r"\s*(?:rm|myr|\$|€|£)$", "", text)
    # Standardize numbers
    if re.match(r"^\d+,\d{1,2}$", text):
        text = text.replace(",", ".")
    # Normalize common abbreviations
    text = text.replace("sdn. bhd.", "sdn bhd").replace("sdn.bhd.", "sdn bhd").replace("sdn.bhd", "sdn bhd")
    text = text.replace("co.", "co").replace("no.", "no")
    # Replace non-alphanumeric except date slashes/hyphens and decimal dots with space
    text = re.sub(r"[^\w\s\./\-]", " ", text)
    # Remove dots that are not decimal separators in numbers
    text = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", text)
    # Normalize whitespace
    text = re.sub(r"\s+", " ", text)
    return text.strip(" .,;:-")

print("GT 'OJC MARKETING SDN. BHD.':", repr(standard_icdar_normalize("OJC MARKETING SDN. BHD.")))
print("Pred 'OJC MARKETING SDN BHD':", repr(standard_icdar_normalize("OJC MARKETING SDN BHD")))
print("Match:", standard_icdar_normalize("OJC MARKETING SDN. BHD.") == standard_icdar_normalize("OJC MARKETING SDN BHD"))
