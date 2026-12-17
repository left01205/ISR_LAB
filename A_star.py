import heapq
import matplotlib.pyplot as plt
import numpy as np

# 0 = free space, 1 = obstacle
grid = np.zeros((20, 20), dtype=int)
grid[5:15, 10] = 1  # vertical wall with gap

start, goal = (2, 2), (17, 17)
h = lambda a, b: abs(a[0] - b[0]) + abs(a[1] - b[1])  # Manhattan distance

pq = [(h(start, goal), 0, start, [start])]
visited = set()
path = []

while pq:
  _, g, cur, p = heapq.heappop(pq)
  if cur == goal:
    path = p
    break
  if cur in visited:
    continue
  visited.add(cur)

  for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
    nxt = (cur[0] + dr, cur[1] + dc)
    if (
        0 <= nxt[0] < grid.shape[0]
        and 0 <= nxt[1] < grid.shape[1]
        and grid[nxt] == 0
        and nxt not in visited
    ):
      heapq.heappush(pq, (g + 1 + h(nxt, goal), g + 1, nxt, p + [nxt]))

# Plot graph output
plt.figure(figsize=(6, 6))
plt.imshow(grid, cmap="Greys", origin="lower")
if path:
  ys, xs = zip(*path)
  plt.plot(xs, ys, color="red", linewidth=2.5, label="Optimal Path")
plt.scatter([start[1]], [start[0]], c="green", s=80, label="Start")
plt.scatter([goal[1]], [goal[0]], c="blue", s=80, label="Goal")
plt.title("A* Robot Path Planning")
plt.legend()
plt.grid(True, which="both", color="lightgray", linewidth=0.5)
plt.show()