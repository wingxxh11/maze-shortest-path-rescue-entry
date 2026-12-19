"""Fastest maze shortest-path solver.

Reads every maze from the single file in /input and writes one answer
line per maze to the matching file in /output.

Method dispatch, cheapest first:
  * a full wall row or column between S and E proves no path;
  * a monotone (only-toward-E) reachability sweep over row bitsets
    proves the Manhattan distance when such a path exists, which is
    then optimal;
  * a chain-run Dijkstra when junctions are rare (serpentines);
  * a bucket A* with a small excess cap and a pop budget, or a
    bidirectional list BFS on a padded byte grid.
"""

import heapq
import os

# Translate a maze row to a binary string: wall -> '0', open -> '1'.
_BITS = bytes(48 if i == 35 else 49 for i in range(256))


def monotone(lines, sr, sc, er, ec):
    """True when a path using only moves toward E exists.

    Reachable cells of the current row are a bitset; column c is bit
    cols-1-c, so moving right shifts bits down.  Sideways travel
    toward E is a masked flood fill done by doubling: the mask at
    each step has a bit set only where the whole jump landing there
    is open, so a jump can never cross a wall.  Rows are read only
    until the reachable set dies, which is usually a few rows in.
    """
    cols = len(lines[0])
    dc = (ec > sc) - (ec < sc)
    dr = (er > sr) - (er < sr)
    reach = 1 << (cols - 1 - sc)
    r = sr
    while True:
        open_row = int(lines[r].translate(_BITS), 2)
        reach &= open_row
        if not reach:
            return False
        if dc:
            x = reach
            mask = open_row
            step = 1
            while step < cols:
                if dc > 0:
                    x |= (x >> step) & mask
                    mask &= mask >> step
                else:
                    x |= (x << step) & mask
                    mask &= mask << step
                step <<= 1
            reach = x
        if r == er:
            return bool(reach >> (cols - 1 - ec) & 1)
        r += dr


def padded(lines, rows, cols):
    """The maze as a bytearray with a wall border, width cols + 2."""
    width = cols + 2
    border = b"#" * width
    body = b"##".join(lines)
    return bytearray(border + b"#" + body + b"#" + border), width


def bidir_list(grid, width, start, goal):
    """Bidirectional BFS, one level at a time, smaller frontier first.

    Cells are marked in place: 1 from S, 2 from E, 35 is a wall and
    46 is an unvisited open cell.  Meeting the other mark while
    expanding a level gives the exact distance, because a closer
    meeting would have been found when the other side expanded its
    previous level.
    """
    grid[start] = 1
    grid[goal] = 2
    front_a = [start]
    front_b = [goal]
    dist_a = 0
    dist_b = 0
    w = width
    g = grid
    while front_a and front_b:
        if len(front_a) <= len(front_b):
            nxt = []
            append = nxt.append
            for p in front_a:
                q = p - 1
                v = g[q]
                if v == 2:
                    return dist_a + 1 + dist_b
                if v == 46:
                    g[q] = 1
                    append(q)
                q = p + 1
                v = g[q]
                if v == 2:
                    return dist_a + 1 + dist_b
                if v == 46:
                    g[q] = 1
                    append(q)
                q = p - w
                v = g[q]
                if v == 2:
                    return dist_a + 1 + dist_b
                if v == 46:
                    g[q] = 1
                    append(q)
                q = p + w
                v = g[q]
                if v == 2:
                    return dist_a + 1 + dist_b
                if v == 46:
                    g[q] = 1
                    append(q)
            front_a = nxt
            dist_a += 1
        else:
            nxt = []
            append = nxt.append
            for p in front_b:
                q = p - 1
                v = g[q]
                if v == 1:
                    return dist_b + 1 + dist_a
                if v == 46:
                    g[q] = 2
                    append(q)
                q = p + 1
                v = g[q]
                if v == 1:
                    return dist_b + 1 + dist_a
                if v == 46:
                    g[q] = 2
                    append(q)
                q = p - w
                v = g[q]
                if v == 1:
                    return dist_b + 1 + dist_a
                if v == 46:
                    g[q] = 2
                    append(q)
                q = p + w
                v = g[q]
                if v == 1:
                    return dist_b + 1 + dist_a
                if v == 46:
                    g[q] = 2
                    append(q)
            front_b = nxt
            dist_b += 1
    return -1


def bucket_astar(grid, width, start, goal, er, ec, manh, excess, budget):
    """A* with Manhattan heuristic and buckets keyed by f = g + h.

    Returns the distance, or None when the search exceeds the
    excess cap or the pop budget and the caller should fall back.
    The heuristic is consistent, so the first time E is popped its
    g is optimal.
    """
    size = len(grid)
    dist = [-1] * size
    heur = [0] * size
    dist[start] = 0
    heur[start] = manh
    cap = manh + excess
    buckets = [[] for _ in range(cap + 2)]
    buckets[manh].append(start)
    w = width
    goal_r = er + 1
    goal_c = ec + 1
    pops = 0
    f = manh
    while f <= cap:
        bucket = buckets[f]
        while bucket:
            p = bucket.pop()
            hp = heur[p]
            g = f - hp
            if g != dist[p]:
                continue
            if p == goal:
                return g
            pops += 1
            if pops > budget:
                return None
            # Corridor grids burn pops without f rising toward the
            # cap; abort early and let the bidirectional search run.
            if pops == 4000 and f < manh + 16:
                return None
            if pops == 12000 and f < manh + 32:
                return None
            r, c = divmod(p, w)
            ng = g + 1
            q = p - 1
            if grid[q] != 35 and (dist[q] < 0 or dist[q] > ng):
                h = hp + (1 if c <= goal_c else -1)
                if ng + h <= cap:
                    dist[q] = ng
                    heur[q] = h
                    buckets[ng + h].append(q)
            q = p + 1
            if grid[q] != 35 and (dist[q] < 0 or dist[q] > ng):
                h = hp + (1 if c >= goal_c else -1)
                if ng + h <= cap:
                    dist[q] = ng
                    heur[q] = h
                    buckets[ng + h].append(q)
            q = p - w
            if grid[q] != 35 and (dist[q] < 0 or dist[q] > ng):
                h = hp + (1 if r <= goal_r else -1)
                if ng + h <= cap:
                    dist[q] = ng
                    heur[q] = h
                    buckets[ng + h].append(q)
            q = p + w
            if grid[q] != 35 and (dist[q] < 0 or dist[q] > ng):
                h = hp + (1 if r >= goal_r else -1)
                if ng + h <= cap:
                    dist[q] = ng
                    heur[q] = h
                    buckets[ng + h].append(q)
        f += 1
    return None


def row_masks(lines):
    """Open-cell bitmask per row, bit c = column c."""
    return [int(line[::-1].translate(_BITS), 2) for line in lines]


def junction_count(masks, rows):
    """Cells with at least three open neighbours, counted by bitsets."""
    total = 0
    for r in range(rows):
        o = masks[r]
        up = masks[r - 1] if r else 0
        down = masks[r + 1] if r + 1 < rows else 0
        a = up & o
        b = down & o
        c = (o << 1) & o
        d = (o >> 1) & o
        total += ((a & b & (c | d)) | (c & d & (a | b))).bit_count()
    return total


def chain_dijkstra(lines, rows, cols, sr, sc, er, ec, masks):
    """Compress degree-2 corridors into weighted edges, then Dijkstra.

    Nodes are junctions plus S and E.  Each corridor is walked once
    (interior cells are marked used) following the straight direction
    first.  Only called when junctions are rare, so the node graph
    is tiny next to the grid.
    """
    grid, w = padded(lines, rows, cols)
    is_node = bytearray(len(grid))
    nodes = []
    for r in range(rows):
        o = masks[r]
        up = masks[r - 1] if r else 0
        down = masks[r + 1] if r + 1 < rows else 0
        a = up & o
        b = down & o
        c = (o << 1) & o
        d = (o >> 1) & o
        j = (a & b & (c | d)) | (c & d & (a | b))
        base = (r + 1) * w + 1
        while j:
            lsb = j & -j
            p = base + lsb.bit_length() - 1
            is_node[p] = 1
            nodes.append(p)
            j ^= lsb
    start = (sr + 1) * w + sc + 1
    goal = (er + 1) * w + ec + 1
    for p in (start, goal):
        if not is_node[p]:
            is_node[p] = 1
            nodes.append(p)
    index = {p: i for i, p in enumerate(nodes)}
    adj = [[] for _ in nodes]
    used = bytearray(len(grid))
    for p in nodes:
        i = index[p]
        for step in (-1, 1, -w, w):
            q = p + step
            if grid[q] == 35 or used[q]:
                continue
            if is_node[q]:
                j = index[q]
                if j > i:
                    adj[i].append((j, 1))
                    adj[j].append((i, 1))
                continue
            # Walk the corridor.  Horizontal stretches are skipped
            # with C-speed finds: to the next wall, or to the first
            # node in between (a side branch makes its cell a node).
            # Only the first interior cell at each end is marked
            # used, which is enough to stop the far node re-walking
            # the same corridor.
            used[q] = 1
            prev, cur, length, direction = p, q, 1, step
            dead = False
            while not is_node[cur]:
                if direction == 1 or direction == -1:
                    if direction == 1:
                        end = grid.find(35, cur) - 1
                        nodepos = is_node.find(1, cur + 1, end + 1)
                    else:
                        end = grid.rfind(35, 0, cur) + 1
                        nodepos = is_node.rfind(1, end, cur)
                    if nodepos >= 0:
                        length += abs(nodepos - cur)
                        cur = nodepos
                        break
                    length += abs(end - cur)
                    prev, cur = cur, end
                    if is_node[cur]:
                        break
                    if grid[cur - w] != 35 and cur - w != prev:
                        prev, cur, direction = cur, cur - w, -w
                        length += 1
                    elif grid[cur + w] != 35 and cur + w != prev:
                        prev, cur, direction = cur, cur + w, w
                        length += 1
                    else:
                        dead = True
                        break
                else:
                    nxt = cur + direction
                    if nxt == prev or grid[nxt] == 35:
                        nxt = -1
                        for step2 in (-1, 1, -w, w):
                            t = cur + step2
                            if t != prev and grid[t] != 35:
                                nxt = t
                                direction = step2
                                break
                        if nxt < 0:
                            dead = True
                            break
                    prev, cur = cur, nxt
                    length += 1
            if not dead and is_node[cur]:
                used[cur - direction] = 1
                j = index[cur]
                if j != i:
                    adj[i].append((j, length))
                    adj[j].append((i, length))
    si, gi = index[start], index[goal]
    dist = [-1] * len(nodes)
    dist[si] = 0
    heap = [(0, si)]
    while heap:
        d, i = heapq.heappop(heap)
        if d != dist[i]:
            continue
        if i == gi:
            return d
        for j, wt in adj[i]:
            nd = d + wt
            if dist[j] < 0 or nd < dist[j]:
                dist[j] = nd
                heapq.heappush(heap, (nd, j))
    return -1


def solve(maze):
    lines = maze.split(b"\n")
    rows = len(lines)
    cols = len(lines[0])
    s = maze.index(83)
    e = maze.index(69)
    sr, sc = divmod(s, cols + 1)
    er, ec = divmod(e, cols + 1)
    manh = abs(sr - er) + abs(sc - ec)
    if manh == 1:
        return 1
    cells = rows * cols
    # Wall density from sampled rows; it only steers dispatch.
    step = max(1, rows // 32)
    sampled = lines[::step]
    density = sum(line.count(35) for line in sampled) / (len(sampled) * cols)

    # A full wall row strictly between S and E blocks every path.
    if sr != er and cols > 1:
        wall_row = b"#" * cols
        lo, hi = (sr, er) if sr < er else (er, sr)
        pos = maze.find(b"\n" + wall_row + b"\n")
        while pos >= 0:
            r = maze.count(b"\n", 0, pos + 1)
            if lo < r < hi:
                return -1
            if r >= hi:
                break
            pos = maze.find(b"\n" + wall_row + b"\n", pos + 1)

    if monotone(lines, sr, sc, er, ec):
        return manh

    # A full wall column between S and E also blocks every path:
    # OR every row mask and look for a zero bit between the columns.
    if sc != ec and cells >= 20000 and density <= 0.30:
        any_open = 0
        for mask in row_masks(lines):
            any_open |= mask
        lo, hi = (sc, ec) if sc < ec else (ec, sc)
        between = (any_open >> (lo + 1)) & ((1 << (hi - lo - 1)) - 1) \
            if hi - lo > 1 else 1
        if between != (1 << (hi - lo - 1)) - 1:
            return -1

    # Serpentine-like grids have almost no junctions; compress them.
    # Sample rows first so perfect/looped mazes abort cheaply.
    if cells >= 8000 and density >= 0.42:
        step = max(1, rows // 24)
        sample = list(range(0, rows, step))
        count = 0
        for r in sample:
            o = int(lines[r][::-1].translate(_BITS), 2)
            up = int(lines[r - 1][::-1].translate(_BITS), 2) if r else 0
            down = int(lines[r + 1][::-1].translate(_BITS), 2) \
                if r + 1 < rows else 0
            a = up & o
            b = down & o
            c = (o << 1) & o
            d = (o >> 1) & o
            count += ((a & b & (c | d)) | (c & d & (a | b))).bit_count()
        if count * rows // len(sample) <= cells // 200:
            masks = row_masks(lines)
            if junction_count(masks, rows) <= cells // 100:
                return chain_dijkstra(lines, rows, cols, sr, sc, er, ec,
                                      masks)

    grid, width = padded(lines, rows, cols)
    start = (sr + 1) * width + sc + 1
    goal = (er + 1) * width + ec + 1

    if cells >= 20000 and manh >= 80 and 0.08 <= density <= 0.40:
        got = bucket_astar(grid, width, start, goal, er, ec, manh,
                           excess=60, budget=min(30000, cells // 4))
        if got is not None:
            return got

    return bidir_list(grid, width, start, goal)


def main():
    names = os.listdir("/input")
    name = names[0]
    with open(os.path.join("/input", name), "rb") as fh:
        data = fh.read()
    answers = []
    for maze in data.rstrip(b"\n").split(b"\n\n"):
        if maze:
            answers.append(str(solve(maze)))
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open(os.path.join("/output", out_name), "w") as fh:
        fh.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
