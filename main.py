from bisect import bisect_right
from itertools import accumulate
import os
import sys


def _pareto_half(half, W):
    cur = [(0, 0)]
    for w, v in half:
        nxt = []
        i = 0
        j = 0
        n = len(cur)
        best_v = -1
        while i < n and j < n:
            w1, v1 = cur[i]
            w2, v2 = cur[j]
            w2 += w
            if w2 > W:
                j = n
                break
            v2 += v
            if w1 < w2:
                if v1 > best_v:
                    best_v = v1
                    nxt.append((w1, v1))
                i += 1
            elif w2 < w1:
                if v2 > best_v:
                    best_v = v2
                    nxt.append((w2, v2))
                j += 1
            else:
                mv = v1 if v1 >= v2 else v2
                if mv > best_v:
                    best_v = mv
                    nxt.append((w1, mv))
                i += 1
                j += 1
        while i < n:
            w1, v1 = cur[i]
            if v1 > best_v:
                best_v = v1
                nxt.append((w1, v1))
            i += 1
        while j < n:
            w2, v2 = cur[j]
            w2 += w
            if w2 > W:
                break
            v2 += v
            if v2 > best_v:
                best_v = v2
                nxt.append((w2, v2))
            j += 1
        cur = nxt
    return cur


def _bnb_solve(W, items, budget=4000):
    items.sort()
    n = len(items)
    # IEEE-754 division is monotone, so exact rational inversions only occur on equal float keys
    for i in range(1, n):
        if items[i][0] == items[i - 1][0]:
            cur = items[i]
            wi = cur[1]
            vi = cur[2]
            j = i - 1
            while j >= 0 and items[j][0] == cur[0] and items[j][2] * wi < vi * items[j][1]:
                items[j + 1] = items[j]
                j -= 1
            items[j + 1] = cur

    ws = [x[1] for x in items]
    vs = [x[2] for x in items]
    pw = [0, *accumulate(ws)]
    pv = [0, *accumulate(vs)]

    pw_n = pw[n]
    pv_n = pv[n]
    best = 0
    stack = [(0, W, 0)]
    nodes = 0
    br = bisect_right

    while stack:
        nodes += 1
        if nodes > budget:
            return -1
        i, rem_w, cur_v = stack.pop()
        while i < n and ws[i] > rem_w:
            i += 1
        if i == n:
            continue
        target = pw[i] + rem_w
        if target >= pw_n:
            cand = cur_v + pv_n - pv[i]
            if cand > best:
                best = cand
            continue
        k = br(pw, target, i) - 1
        pvi = pv[i]
        greedy_v = cur_v + pv[k] - pvi
        if greedy_v > best:
            best = greedy_v
        left_w = target - pw[k]
        if greedy_v + (left_w * vs[k]) // ws[k] <= best:
            continue
        for j in range(i, k):
            stack.append((j + 1, target - pw[j], cur_v + pv[j] - pvi))
        if k + 1 < n and left_w > 0:
            stack.append((k + 1, left_w, greedy_v))
    return best


def solve_case(W, ws, vs):
    if not ws or W == 0:
        return 0
    if sum(ws) <= W:
        return sum(vs)
    if W <= 1000 and len(ws) > (W << 1):
        buckets = [[] for _ in range(W + 1)]
        for w, v in zip(ws, vs):
            if w <= W and v > 0:
                buckets[w].append(v)
        items = []
        tot_w = 0
        tot_v = 0
        for w in range(1, W + 1):
            b = buckets[w]
            if b:
                k = W // w
                if len(b) > k:
                    if k == 1:
                        v = max(b)
                        items.append((-v / w, w, v))
                        tot_w += w
                        tot_v += v
                        continue
                    b.sort(reverse=True)
                    b = b[:k]
                for v in b:
                    items.append((-v / w, w, v))
                    tot_w += w
                    tot_v += v
        n = len(items)
        if n == 0:
            return 0
        if tot_w <= W:
            return tot_v
    else:
        items = [(-v / w, w, v) for w, v in zip(ws, vs) if w <= W and v > 0]
        n = len(items)
        if n == 0:
            return 0
        if n < len(ws):
            tot_w = 0
            tot_v = 0
            for _, w, v in items:
                tot_w += w
                tot_v += v
            if tot_w <= W:
                return tot_v
    if n == 2:
        v0 = items[0][2]
        v1 = items[1][2]
        return v0 if v0 >= v1 else v1

    ans = _bnb_solve(W, items, 4000)
    if ans >= 0:
        return ans

    usable = [(w, v) for _, w, v in items]
    tot_v = sum(v for _, v in usable)

    if n <= 30 and n * W > 2000000 and n * tot_v > 2000000:
        mid = n >> 1
        left = _pareto_half(usable[:mid], W)
        right = _pareto_half(usable[mid:], W)
        j = len(right) - 1
        ans = 0
        for lw, lv in left:
            rem = W - lw
            while j >= 0 and right[j][0] > rem:
                j -= 1
            if j < 0:
                break
            cand = lv + right[j][1]
            if cand > ans:
                ans = cand
        return ans

    if W <= tot_v:
        usable.sort()
        dp = [0] * (W + 1)
        cur_w = 0
        for w, v in usable:
            nw = cur_w + w
            if nw > W:
                nw = W
            for c in range(nw, w - 1, -1):
                nv = dp[c - w] + v
                if nv > dp[c]:
                    dp[c] = nv
            cur_w = nw
        return max(dp)

    inf = W + 1
    dp = [inf] * (tot_v + 1)
    dp[0] = 0
    max_v = 0
    for w, v in usable:
        for val in range(max_v, -1, -1):
            nw = dp[val] + w
            if nw < dp[val + v]:
                dp[val + v] = nw
        max_v += v
    for val in range(tot_v, -1, -1):
        if dp[val] <= W:
            return val
    return 0


def solve_bytes(data):
    nums = list(map(int, data.split()))
    idx = 0
    T = nums[idx]
    idx += 1
    out = []
    for _ in range(T):
        N = nums[idx]
        W = nums[idx + 1]
        idx += 2
        end = idx + 2 * N
        ws = nums[idx:end:2]
        vs = nums[idx + 1:end:2]
        idx = end
        out.append(str(solve_case(W, ws, vs)))
    return ("\n".join(out) + "\n").encode("ascii")


def main():
    if os.path.isdir("/input"):
        files = os.listdir("/input")
        in_name = next((f for f in files if f.endswith(".in")), files[0])
        out_name = in_name[:-3] + ".out" if in_name.endswith(".in") else in_name + ".out"
        with open(os.path.join("/input", in_name), "rb") as f:
            data = f.read()
        result = solve_bytes(data)
        with open(os.path.join("/output", out_name), "wb") as f:
            f.write(result)
    else:
        data = sys.stdin.buffer.read()
        if not data:
            return
        sys.stdout.buffer.write(solve_bytes(data))


if __name__ == "__main__":
    main()
