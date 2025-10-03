from typing import List
from collections import deque

def winnowing_fingerprints(tokens: List[str], k: int = 5, window: int = 4):
    # k-gram hashes
    base = 257
    mod = 2**61-1
    hashes = []
    for i in range(len(tokens) - k + 1):
        h = 0
        for t in tokens[i:i+k]:
            for ch in t:
                h = (h * base + ord(ch)) % mod
        hashes.append((h, i))
    # winnowing: choose min hash in each window
    result = []
    dq = deque()
    for i, (h, idx) in enumerate(hashes):
        while dq and dq[-1][0] >= h:
            dq.pop()
        dq.append((h, i))
        if i >= window - 1:
            while dq and dq[0][1] <= i - window:
                dq.popleft()
            result.append((dq[0][0], dq[0][1]))
    # unique
    seen = set()
    uniq = []
    for h, i in result:
        if (h, i) not in seen:
            seen.add((h, i))
            uniq.append((h, i))
    return uniq

def fingerprint_overlap(fp_a, fp_b) -> float:
    set_a = {h for h,_ in fp_a}
    set_b = {h for h,_ in fp_b}
    if not set_a or not set_b:
        return 0.0
    inter = len(set_a & set_b)
    union = len(set_a | set_b)
    return inter / union
