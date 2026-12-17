import numpy as np
np.random.seed(2)
dt = 0.1
Q = np.diag([0.05, 0.05, 0.02])**2       # process noise
R = np.diag([0.5, 0.5])**2               # GPS noise
def f(x, v, w):
    return np.array([x[0] + v*dt*np.cos(x[2]),
                     x[1] + v*dt*np.sin(x[2]),
                     x[2] + w*dt])
H = np.array([[1, 0, 0], [0, 1, 0]], float)
true, est, P = np.zeros(3), np.zeros(3), np.eye(3)*0.1
e_gps, e_ekf = [], []
for k in range(500):
    v, w = 1.0, 0.1
    true = f(true, v, w) + np.random.multivariate_normal(np.zeros(3), Q)
    z = H @ true + np.random.multivariate_normal(np.zeros(2), R)
    # Predict
    F = np.array([[1, 0, -v*dt*np.sin(est[2])],
                  [0, 1,  v*dt*np.cos(est[2])],
                  [0, 0, 1]])
    est = f(est, v, w)
    P = F @ P @ F.T + Q
    # Update
    K = P @ H.T @ np.linalg.inv(H @ P @ H.T + R)
    est = est + K @ (z - H @ est)
    P = (np.eye(3) - K @ H) @ P
    e_gps.append(np.sum((z - true[:2])**2))
    e_ekf.append(np.sum((est[:2] - true[:2])**2))
print(f"RMSE raw sensor: {np.sqrt(np.mean(e_gps)):.3f} m")
print(f"RMSE EKF:        {np.sqrt(np.mean(e_ekf)):.3f} m")
