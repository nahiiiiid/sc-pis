from typing import List, Dict, Any, Tuple
from diff_match_patch import diff_match_patch
from html import escape

def highlight_similar_regions(a: str, b: str, threshold: float = 0.8) -> Dict[str, Any]:
    dmp = diff_match_patch()
    diffs = dmp.diff_main(a, b)
    dmp.diff_cleanupSemantic(diffs)
    spans = []
    pos_a, pos_b = 0, 0
    for op, data in diffs:
        length = len(data)
        if op == 0:  # equal
            if length >= 20:
                spans.append({"a_start": pos_a, "a_end": pos_a+length, "b_start": pos_b, "b_end": pos_b+length, "text": data[:200]})
            pos_a += length
            pos_b += length
        elif op == -1:  # deletion from a
            pos_a += length
        else:  # insertion to b
            pos_b += length
    return {"spans": spans, "raw_diffs": diffs}

def colorized_side_by_side(a: str, b: str) -> Dict[str, str]:
    """Return HTML with similarities (equal) in red and non-similar in green for both sides."""
    dmp = diff_match_patch()
    diffs = dmp.diff_main(a, b)
    dmp.diff_cleanupSemantic(diffs)
    a_parts, b_parts = [], []
    for op, data in diffs:
        txt = escape(data)
        if op == 0:
            a_parts.append(f'<span class="sim">{txt}</span>')
            b_parts.append(f'<span class="sim">{txt}</span>')
        elif op == -1:
            a_parts.append(f'<span class="nonsim">{txt}</span>')
        elif op == 1:
            b_parts.append(f'<span class="nonsim">{txt}</span>')
    return {"a_html": "".join(a_parts), "b_html": "".join(b_parts)}
