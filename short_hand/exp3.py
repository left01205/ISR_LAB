import numpy as np
np.random.seed(1)
wrap = lambda a: (a + np.pi) % (2*np.pi) - np.pi
landmarks = np.array([[5, 0], [5, 8], [-4, 6], [0, 10]], float)
N, dt = len(landmarks), 0.1
true = np.zeros(3)                       # x, y, heading
mu = np.zeros(3 + 2*N)                   # robot pose + landmarks
P = np.diag([0.0]*3 + [1e6]*(2*N))
R = np.diag([0.02, 0.01])**2             # motion noise (per step)
Q = np.diag([0.1, 0.02])**2              # range, bearing noise
seen = set()
def move(s, v, w):
    return np.array([s[0]+v*dt*np.cos(s[2]), s[1]+v*dt*np.sin(s[2]),
                     wrap(s[2]+w*dt)])
for step in range(600):
    v, w = 1.0, 0.2
    true = move(true, v, w)
    true[0] += np.random.normal(0, 0.02)
    true[2] += np.random.normal(0, 0.01)
    # Prediction
    th = mu[2]
    G = np.eye(len(mu))
    G[0, 2], G[1, 2] = -v*dt*np.sin(th), v*dt*np.cos(th)
    V = np.array([[np.cos(th), 0], [np.sin(th), 0], [0, 1]])
    mu[:3] = move(mu[:3], v, w)
    P = G @ P @ G.T
    P[:3, :3] += V @ R @ V.T
    # Correction, one landmark at a time (known IDs)
    for i, lm in enumerate(landmarks):
        d = lm - true[:2]
        z = np.array([np.hypot(*d), wrap(np.arctan2(d[1], d[0]) - true[2])])
        z += np.random.multivariate_normal([0, 0], Q)
        j = 3 + 2*i
        if i not in seen:                # initialise new landmark
            a = mu[2] + z[1]
            mu[j:j+2] = mu[:2] + z[0]*np.array([np.cos(a), np.sin(a)])
            seen.add(i)
        dx, dy = mu[j:j+2] - mu[:2]
        q = dx*dx + dy*dy
        r = np.sqrt(q)
        H = np.zeros((2, len(mu)))
        H[:, :3] = [[-dx/r, -dy/r, 0], [dy/q, -dx/q, -1]]
        H[:, j:j+2] = [[dx/r, dy/r], [-dy/q, dx/q]]
        y = z - np.array([r, wrap(np.arctan2(dy, dx) - mu[2])])
        y[1] = wrap(y[1])
        K = P @ H.T @ np.linalg.inv(H @ P @ H.T + Q)
        mu += K @ y
        mu[2] = wrap(mu[2])
        P = (np.eye(len(mu)) - K @ H) @ P
    print("Robot position error: %.3f m" % np.linalg.norm(mu[:2]-true[:2]))
    for i, lm in enumerate(landmarks):
      est = mu[3+2*i:5+2*i]
      print("Landmark", i+1, "true", lm, "estimate", est.round(2))

