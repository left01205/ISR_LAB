# pip install tensorflow numpy
import numpy as np
from tensorflow import keras
keras.utils.set_random_seed(0)
L1 = L2 = 1.0
def fk(q):                        # forward kinematics of 2-link arm
    t1, t2 = q[:, 0], q[:, 1]
    return np.stack([L1*np.cos(t1) + L2*np.cos(t1+t2),
                     L1*np.sin(t1) + L2*np.sin(t1+t2)], axis=1)
# Elbow restricted to one side, so each point has one solution
q = np.random.uniform([0, 0.2], [np.pi/2, 2.5], size=(20000, 2))
xy = fk(q)
model = keras.Sequential([
    keras.layers.Input((2,)),
    keras.layers.Dense(64, activation="tanh"),
    keras.layers.Dense(64, activation="tanh"),
    keras.layers.Dense(2)])
model.compile(optimizer=keras.optimizers.Adam(0.005), loss="mse")
model.fit(xy, q, epochs=60, batch_size=128, verbose=0)
q_test = np.random.uniform([0.1, 0.4], [1.4, 2.3], size=(500, 2))
target = fk(q_test)
reached = fk(model.predict(target, verbose=0))
err = np.linalg.norm(reached - target, axis=1)
print(f"Mean tip error: {err.mean():.4f} (link length = 1)")
