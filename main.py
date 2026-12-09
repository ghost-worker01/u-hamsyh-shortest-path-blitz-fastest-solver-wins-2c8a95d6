"""Shortest Path Blitz: fastest exact single-source shortest path solver.

I/O contract (per the bounty rules; the listing's stdin/stdout wording is
overridden by the gate: entries read a file and write a file):
  - Grading: read the case from /input/<id>.in (the only file in /input)
    and write one answer line per query to /output/<id>.out.
  - Local check: when /input holds no .in file, read stdin, write stdout.
  - Input: "N M Q", then M lines "u v w" (directed edge u->v, weight w),
    then Q lines "s t" (query). Nodes are 0..N-1. Output: Q lines, the
    exact minimum total weight from s to t, or -1 when unreachable.

Algorithm (exact, deterministic, stdlib only, no network):
  - Queries are grouped by source; one search per distinct source, with
    an early stop the moment that source's last distinct target settles.
    Identical (s, t) pairs share one answer (the repeated-pairs test asks
    50,000 queries over 25 pairs). s == t is answered 0 with no search.
  - M == 0 is answered without building any graph (0 if s == t else -1).
  - Adjacency is a list of lists of one packed int per edge,
    (v << 40) | w (w <= 10^12 < 2**40, v < 2**15), so the hot loop does
    one list lookup per edge instead of two.
  - Heap engine: binary heap (heapq, C implementation) with one packed
    int per entry, (d << 15) | v (N <= 25,000 < 2**15), so no tuple is
    allocated per push/pop. Distances live in one list, reset per source
    through a touched list (only the nodes a search actually reached),
    never a fresh N-long list -- this is what keeps the many-sources
    tests (hundreds of sources) cheap.
  - Dial engine: when every weight is tiny (max weight <= 64, and
    max weight * N <= 1,000,000, so the longest simple path -- and with
    it the bucket array -- is bounded by 10**6) and there are few
    sources (<= 16), a Dial bucket queue replaces the heap: one list
    append per relaxation, no log factor. This is the many-ties test
    (weights 0, 1, 2 plus a few shortcuts up to 64), where it is ~1.35x
    the heap engine. The gate is static and computed from the edges
    only, so the bucket array can never grow past its bound.
  - Exact integers throughout: no floats anywhere, so answers past 2**53
    (the chain test reaches ~1.09e16) stay exact. Parallel edges, zero
    weights, zero cycles and self-loops are all handled by plain
    relaxation (only the minimum edge ever wins).
  - The program never removes /output itself; it only writes the one
    .out file inside it.
"""

import os
import sys
from heapq import heappush, heappop

MASK = (1 << 40) - 1
INF = 1 << 62  # > (N-1) * 10**12, the largest possible path weight


def run_heap(adj, s, tg, ans, dist):
    """Dijkstra from s; tg maps target -> list of answer indices.

    Stops as soon as every target in tg is settled. dist is reset
    through the touched list before returning.
    """
    mask = MASK
    inf = INF
    dist[s] = 0
    touched = [s]
    h = [s]  # packed (d << 15) | v; the source packs as 0 << 15 | s == s
    rem = len(tg)
    while h and rem:
        x = heappop(h)
        d = x >> 15
        u = x & 32767
        if d != dist[u]:
            continue
        if u in tg:
            for i in tg[u]:
                ans[i] = d
            rem -= 1
            if not rem:
                break
        du = d
        for e in adj[u]:
            v = e >> 40
            nd = du + (e & mask)
            if nd < dist[v]:
                if dist[v] == inf:
                    touched.append(v)
                dist[v] = nd
                heappush(h, (nd << 15) | v)
    for v in touched:
        dist[v] = inf


def run_dial(adj, s, tg, ans, dist):
    """Dial bucket Dijkstra from s (integer weights, tiny max weight).

    buckets[d] holds the nodes at distance d; the scan pointer only
    moves forward, so the whole run costs O(max distance + edges).
    Same contract as run_heap.
    """
    mask = MASK
    inf = INF
    dist[s] = 0
    touched = [s]
    buckets = [[s]]
    nb = 1
    cur = 0
    rem = len(tg)
    while rem:
        while cur < nb and not buckets[cur]:
            cur += 1
        if cur >= nb:
            break
        b = buckets[cur]
        while b and rem:
            u = b.pop()
            if dist[u] != cur:
                continue
            if u in tg:
                for i in tg[u]:
                    ans[i] = cur
                rem -= 1
                if not rem:
                    break
            for e in adj[u]:
                v = e >> 40
                nd = cur + (e & mask)
                if nd < dist[v]:
                    if dist[v] == inf:
                        touched.append(v)
                    dist[v] = nd
                    while nb <= nd:
                        buckets.append([])
                        nb += 1
                    buckets[nd].append(v)
    for v in touched:
        dist[v] = inf


def solve(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    N, M, Q = nums[0], nums[1], nums[2]
    qo = 3 + 3 * M
    ans = [-1] * Q
    if M == 0:
        # No edges: only s == t is reachable, at distance 0.
        for i in range(Q):
            if nums[3 + 2 * i] == nums[4 + 2 * i]:
                ans[i] = 0
        return "\n".join(map(str, ans)) + "\n"
    adj = [[] for _ in range(N)]
    for i in range(M):
        adj[nums[3 + 3 * i]].append((nums[4 + 3 * i] << 40) | nums[5 + 3 * i])
    by = {}
    for i in range(Q):
        s = nums[qo + 2 * i]
        t = nums[qo + 2 * i + 1]
        by.setdefault(s, []).append((t, i))
    wmax = max(nums[5:qo:3])
    # Dial only when the bucket array is provably bounded: the longest
    # simple path is at most (N-1) * wmax <= 10**6, and few sources keep
    # the per-source bucket scan cheap. The gate is static (edges only),
    # so even a zero-weight cycle can never push the bucket array past
    # its bound -- Dial stays O(max distance + edges) by construction.
    dial = wmax <= 64 and wmax * N <= 1000000 and len(by) <= 16
    run = run_dial if dial else run_heap
    dist = [INF] * N
    for s, ql in by.items():
        tg = {}
        for t, i in ql:
            if t == s:
                ans[i] = 0
            else:
                tg.setdefault(t, []).append(i)
        if tg:
            run(adj, s, tg, ans, dist)
    return "\n".join(map(str, ans)) + "\n"


def main():
    in_dir = "/input"
    if os.path.isdir(in_dir):
        names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
        if names:
            name = names[0]
            with open(os.path.join(in_dir, name), "rb") as fh:
                data = fh.read()
            res = solve(data)
            os.makedirs("/output", exist_ok=True)
            with open(os.path.join("/output", name[:-3] + ".out"), "wb") as fh:
                fh.write(res.encode())
            return
    data = sys.stdin.buffer.read()
    if data:
        sys.stdout.write(solve(data))


if __name__ == "__main__":
    main()
