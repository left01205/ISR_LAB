import numpy as np
np.random.seed(0)
maze = ["S...#",
        ".#..#",
        ".#...",
        "...#.",
        "#...G"]
moves = [(-1,0), (1,0), (0,-1), (0,1)]        # up down left right
Q = np.zeros((5, 5, 4))
alpha, gamma, eps = 0.1, 0.95, 0.2
def step(s, a):
    r, c = s[0]+moves[a][0], s[1]+moves[a][1]
    if not (0 <= r < 5 and 0 <= c < 5) or maze[r][c] == '#':
        return s, -5, False                   # hit wall
    if maze[r][c] == 'G':
        return (r, c), 100, True
    return (r, c), -1, False
for episode in range(2000):
    s = (0, 0)
    for _ in range(100):
        a = np.random.randint(4) if np.random.rand() < eps else Q[s].argmax()
        s2, reward, done = step(s, a)
        target = reward + (0 if done else gamma*Q[s2].max())
        Q[s][a] += alpha*(target - Q[s][a])
        s = s2
        if done:
            break
s, path, done = (0, 0), [(0, 0)], False
while not done and len(path) < 30:
    s, _, done = step(s, Q[s].argmax())
    path.append(s)
print("Reached goal:", done, "| steps:", len(path)-1)
print("Path:", path)
