import heapq
GRID = ["S..#....",
        ".#.#.##.",
        ".#...#..",
        ".####...",
        "......#G"]
def find(ch):
    return next((r, row.index(ch)) for r, row in enumerate(GRID) if ch in row)
def astar(start, goal):
    h = lambda p: abs(p[0]-goal[0]) + abs(p[1]-goal[1])   # Manhattan
    open_set = [(h(start), 0, start, [start])]
    best = {start: 0}
    while open_set:
        _, g, node, path = heapq.heappop(open_set)
        if node == goal:
            return path
        for dr, dc in ((1,0), (-1,0), (0,1), (0,-1)):
            r, c = node[0]+dr, node[1]+dc
            if 0 <= r < len(GRID) and 0 <= c < len(GRID[0]) and GRID[r][c] != '#':
                if g+1 < best.get((r, c), 1e9):
                    best[(r, c)] = g+1
                    heapq.heappush(open_set,
                        (g+1+h((r, c)), g+1, (r, c), path+[(r, c)]))
    return None
path = astar(find('S'), find('G'))
print("Path length:", len(path)-1)
for r, row in enumerate(GRID):
    print("".join('*' if (r, c) in path and ch == '.' else ch
                  for c, ch in enumerate(row)))
