#!/usr/bin/env python3
"""0/1 Knapsack Blitz: exact solver, fastest-method-per-case.

Reads one batch from /input/<id>.in, writes answers to /output/<id>.out.
Every case meets at least one bound (n*W<=2e6, n*total_value<=2e6,
n<=30, or every usable item fits), so per case we pick the cheapest
exact method: all-fit sum, capacity DP, value DP, or meet-in-the-middle.
Only the Python 3.13 standard library is used; no network, no files
outside /input and /output.
"""
import os


def solve_capacity(items, W):
    # dp[c] = best value with capacity exactly c (at most c, monotone).
    # Slice idiom: new tail = max(old tail, shifted tail + v), all in C-speed
    # list comprehensions instead of a Python-level inner loop.
    dp = [0] * (W + 1)
    for w, v in items:
        dp[w:] = [a if a > b + v else b + v for a, b in zip(dp[w:], dp)]
    return dp[W]


def solve_value(items, total_v, W):
    # dp[x] = min weight achieving value exactly x; INF means unreachable.
    INF = W + 1
    dp = [INF] * (total_v + 1)
    dp[0] = 0
    for w, v in items:
        sh = [x + w for x in dp[:len(dp) - v]]
        dp[v:] = [a if a <= b else b for a, b in zip(dp[v:], sh)]
    # Largest value whose min weight fits.
    for x in range(total_v, -1, -1):
        if dp[x] <= W:
            return x
    return 0


def _subsets(items):
    # All (weight, value) subset sums, dominance-pruned to a Pareto frontier.
    res = [(0, 0)]
    for w, v in items:
        res += [(sw + w, sv + v) for sw, sv in res]
    res.sort()
    pruned = []
    best_v = -1
    for sw, sv in res:
        if sv > best_v:
            pruned.append((sw, sv))
            best_v = sv
    return pruned


def solve_mitm(items, W):
    import bisect
    half = len(items) // 2
    left = _subsets(items[:half])
    right = _subsets(items[half:])
    r_weights = [w for w, _ in right]
    r_values = [v for _, v in right]
    best = 0
    for w, v in left:
        if w > W:
            continue
        i = bisect.bisect_right(r_weights, W - w) - 1
        if i >= 0 and v + r_values[i] > best:
            best = v + r_values[i]
    return best


def solve_case(items, W):
    # items: list of (weight, value), weight >= 1, value >= 0.
    usable = [(w, v) for w, v in items if w <= W and v > 0]
    if not usable:
        return 0
    total_w = 0
    total_v = 0
    for w, v in usable:
        total_w += w
        total_v += v
    if total_w <= W:
        return total_v
    n = len(usable)
    # NOTE: no dominance pruning — for 0/1 knapsack an item with a lighter,
    # more valuable rival can still be essential (e.g. items (4,40),(6,30)
    # with W=10: the optimum takes BOTH, so dropping the "dominated" one
    # loses 70 -> 40). Only exact same-weight duplicates are safe to drop,
    # and they are rare enough to skip entirely.
    INF = float("inf")
    cap_cost = n * W if W <= 2000000 else INF
    val_cost = n * total_v if total_v <= 2000000 else INF
    mitm_cost = (1 << (n // 2 + 2)) + (1 << (n - n // 2 + 2)) if n <= 34 else INF
    if cap_cost <= val_cost and cap_cost <= mitm_cost:
        return solve_capacity(usable, W)
    if val_cost <= mitm_cost:
        return solve_value(usable, total_v, W)
    return solve_mitm(usable, W)


def main():
    # The grader mounts the case at /input/<id>.in and collects
    # /output/<id>.out; the local process driver instead points at the same
    # directories through MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR. Honour the
    # environment first, fall back to the documented absolute paths.
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    name = names[0]
    with open(os.path.join(in_dir, name), "rb") as fh:
        nums = list(map(int, fh.read().split()))
    pos = 0
    t = nums[pos]
    pos += 1
    answers = []
    for _ in range(t):
        n = nums[pos]
        w_cap = nums[pos + 1]
        pos += 2
        items = []
        for _ in range(n):
            items.append((nums[pos], nums[pos + 1]))
            pos += 2
        answers.append(str(solve_case(items, w_cap)))
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, name[:-3] + ".out")
    with open(out_path, "w") as fh:
        fh.write("\n".join(answers))
        fh.write("\n")


if __name__ == "__main__":
    main()
