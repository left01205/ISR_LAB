class PID:
    def __init__(self, kp, ki, kd, dt, limit):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.dt, self.limit = dt, limit
        self.integral, self.prev = 0.0, None
    def update(self, setpoint, measured):
        error = setpoint - measured
        # derivative on measurement avoids a kick at the start
        d = 0 if self.prev is None else -(measured - self.prev) / self.dt
        self.prev = measured
        u = self.kp*error + self.ki*self.integral + self.kd*d
        if abs(u) < self.limit:                  # anti-windup
            self.integral += error * self.dt
        return max(-self.limit, min(self.limit, u))
# Plant: robot joint  J*acc + b*vel = torque - load
J, b, load, dt = 1.0, 0.5, 2.0, 0.01
pid = PID(kp=40, ki=20, kd=12, dt=dt, limit=50)
pos = vel = 0.0
for k in range(1001):
    torque = pid.update(1.0, pos)                # target = 1 rad
    vel += (torque - load - b*vel) / J * dt
    pos += vel * dt
    if k % 200 == 0:
        print(f"t={k*dt:4.1f} s  position={pos:.3f} rad")
