import re
from typing import List

def normalize_code(code: str) -> str:
    code = re.sub(r"\r\n|\r", "\n", code)
    code = re.sub(r"[ \t]+", " ", code)
    code = re.sub(r"\n\s*\n+", "\n", code)
    return code.strip()

def simple_tokenize(code: str) -> List[str]:
    return re.findall(r"\w+|\S", code)
