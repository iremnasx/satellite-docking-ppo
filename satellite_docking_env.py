import gymnasium as gym
from gymnasium import spaces
import numpy as np
import math


class SatelliteDockingEnv(gym.Env):
    """
    2D göreli yörünge (CW/Hill) translasyon + bağımsız rotasyon.
    Action: [Fx, Fy, tau]
    Observation: [x, y, x_dot, y_dot, theta_rel, theta_dot, rel_obs_x, rel_obs_y]
                 (hepsi normalize edilip [-1,1]'e clip edilir)
    """
    metadata = {"render_modes": []}
    

    # --- ölçekler (normalize için) ---
    X_SCALE = 1500.0
    V_SCALE = 10.0
    THETA_SCALE = np.pi          # theta / pi  ∈ [-1,1]
    THETA_DOT_SCALE = 50        # makul hız ölçeği
    OBSTACLE_SCALE = 2000.0

    @staticmethod
    def _wrap_angle(a: float) -> float:
        """Wrap angle to [-pi, pi]."""
        return (a + np.pi) % (2.0 * np.pi) - np.pi

    def __init__(self):
        super().__init__()

        # Fizik parametreleri
        self.n = 1.115e-3          # orbital açısal hız (rad/s)
        self.m = 1.33              # kütle (kg)
        self.MaxForce = 1.0        # maksimum itki (N)
        self.Ts = 0.5              # zaman adımı (s)
        self.DistanceThreshold = 1000.0  # sahne yarıçapı (m)
        self.v_term = 0.2          # docking hız eşiği (m/s)
        self.I = (1/6) * self.m * (0.1**2)  # atalet (yaklaşık)
        self.DockingReward = 5000.0
        self.PenaltyForOutOfFrame = -3000.0
        self.DockFailBase = 300.0
        self.NearMissCreditMax = 200.0

        # Reset aralığı ve engel
        self.enforce_los_at_reset = False
        self.enable_obstacle = True
        self.obstacle_radius = 10.0
        self.obstacle_position = np.array([300.0, 200.0], dtype=float)

        # Durum ve sayaçlar
        self.TimeCount = 0.0
        self.deputy_dock_vector = np.array([0.0, 1.0], dtype=float)  # body-ileri ekseni (sabit)
        self._distance_prev = 0.0
        self.los_bonus_given = False
        self._acc = dict(progress=0.0, boost=0.0, u=0.0, ang=0.0, omg=0.0, tau=0.0, time=0.0)


        # Action & Observation spaces
        thruster_limit = 1.0
        torque_limit = 1e-4
        self.action_space = spaces.Box(
            low=np.array([-thruster_limit, -thruster_limit, -torque_limit], dtype=np.float32),
            high=np.array([thruster_limit, thruster_limit,  torque_limit], dtype=np.float32),
            dtype=np.float32
        )

        # Observations normalize edilip [-1,1]'e clip edileceği için Box sınırları bu aralıkta
        self.observation_space = spaces.Box(
            low=np.full(8, -1.0, dtype=np.float32),
            high=np.full(8,  1.0, dtype=np.float32),
            dtype=np.float32
        )

        # --- obstacle params ---
        self.enable_obstacle = True
        self.obstacle_position = np.array([-500.0, 0.0], dtype=float)
        self.obstacle_radius = 10.0
        self.obstacle_warn_radius = 200.0
        self.ObstacleCollisionPenalty = -5000.0
        self.ObstacleNearWeight = 5.0

        # state: [x, y, x_dot, y_dot, theta, theta_dot]
        self.state = np.zeros(6, dtype=float)

    # -------------------- Gym API --------------------

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        rng = getattr(self, "np_random", np.random.default_rng(seed))

        # Pozisyonu halkadan seç
        angle = float(rng.uniform(0.0, 2.0 * np.pi))
        initial_position = np.array(
            [np.cos(angle) * 1000, np.sin(angle) * 1000],
            dtype=float
        )

        v_ang = float(rng.uniform(0.0, 2.0 * np.pi))
        initial_velocity = np.array([np.cos(v_ang), np.sin(v_ang)], dtype=float)

        # Başlangıç orientation'u sadece ilk hız yönüne hizala
        v_norm = np.linalg.norm(initial_velocity)
        v_hat = np.array([0.0, 1.0]) if v_norm < 1e-12 else initial_velocity / v_norm
        phi_v = float(np.arctan2(v_hat[1], v_hat[0]))   # atan2(vy, vx)
        theta  = self._wrap_angle(np.pi/2 - phi_v)      # fwd dünya açısı ≡ theta + π/2
        theta_dot = 0.0

        self.state = np.array([*initial_position, *initial_velocity, theta, theta_dot], dtype=float)
        self.deputy_dock_vector = np.array([0.0, 1.0], dtype=float)  # body-ileri sabit
        self.TimeCount = 0.0
        self._distance_prev = np.linalg.norm(self.state[:2])
        self.los_bonus_given = False

        # --- obstacle'ı chief'ten (0,0) 500 m uzaklıkta rastgele konumlandır ---
        if self.enable_obstacle:
            chief_pos = np.array([0.0, 0.0], dtype=float)
            ang_o = float(rng.uniform(0.0, 2.0 * np.pi))
            self.obstacle_position = chief_pos + 500.0 * np.array([np.cos(ang_o), np.sin(ang_o)], dtype=float)
        else:
            self.obstacle_position = np.array([300.0, 200.0], dtype=float)

        return self._get_obs(), {}

    def step(self, action):
        action = np.asarray(action, dtype=float)
        action = np.clip(action, self.action_space.low, self.action_space.high)

        # State unpack
        x, y, x_dot, y_dot, theta, theta_dot = self.state
        n = self.n
        self.TimeCount += self.Ts

        # İvme (dünya ekseninde thrust, rotasyonda torque)
        x_dotdot = action[0] / self.m
        y_dotdot = action[1] / self.m
        theta_ddot = action[2] / self.I

        # CW/Hill dinamiği
        x_ddot = 3.0 * n**2 * x + 2.0 * n * y_dot + x_dotdot
        y_ddot = -2.0 * n * x_dot + y_dotdot

        # Hız güncelle
        x_dot_new = x_dot + self.Ts * x_ddot
        y_dot_new = y_dot + self.Ts * y_ddot
        theta_dot_new = theta_dot + self.Ts * theta_ddot

        # Konum & açı güncelle
        x_new = x + self.Ts * x_dot
        y_new = y + self.Ts * y_dot
        theta_new = self._wrap_angle(theta + self.Ts * theta_dot_new)

        self.state = np.array([x_new, y_new, x_dot_new, y_dot_new, theta_new, theta_dot_new], dtype=float)

        # --------- Ödül/ceza ---------
        pos = self.state[:2]
        vel = self.state[2:4]
        theta_wrapped = self.state[4]
        theta_dot_now = self.state[5]       

        distance_to_target = float(np.linalg.norm(pos))
        current_velocity = float(np.linalg.norm(vel))
        force = (np.abs(action[0]) + np.abs(action[1])) / 2.0

        # Distance progress
        progress = self._distance_prev - distance_to_target
        self._distance_prev = distance_to_target

        # Velocity limit cezası
        vmax = 0.2 + 2.0 * self.n * distance_to_target
        vmin = max(0, 0.5 * self.n * distance_to_target - 0.2)
        if current_velocity > vmax:
            velocity_penalty = (current_velocity - vmax)
        elif current_velocity < vmin:
            velocity_penalty = (vmin - current_velocity)
        else:
            velocity_penalty = 0.0

        if self.enable_obstacle:
            obst_vec = pos - self.obstacle_position
            obstacle_distance = float(np.linalg.norm(obst_vec))
        else:
            obstacle_distance = float("inf")

        # Göreli açı (hedef yönü ile gövde-ileri)
        fwd = np.array([-np.sin(theta_wrapped), np.cos(theta_wrapped)], dtype=float)
        t_hat = -pos / (distance_to_target + 1e-12)
        sin_err = fwd[0]*t_hat[1] - fwd[1]*t_hat[0]
        cos_err = float(np.dot(fwd, t_hat))
        rel_theta = float(np.arctan2(sin_err, cos_err))
        ang_vel = float(theta_dot_now)

        # --- ORIENTATION PENALTIES ---
        d = distance_to_target
        r_far, r_lock, r_final = 300.0, 150.0, 5.0

        if d >= r_lock:
            angle_w = 0.90
        else:
            t_relax = np.clip((d - r_final) / (r_lock - r_final), 0.0, 1.0)
            angle_w = 0.60 + 0.30 * t_relax

        w_floor = 0.40
        t_omg = np.clip(1.0 - d / r_lock, 0.0, 1.0)
        angvel_w = w_floor + (1.0 - w_floor) * (t_omg ** 2)

        if d >= r_far:
            theta_tol = 0.06
        elif d >= r_lock:
            t = (r_far - d) / (r_far - r_lock)
            theta_tol = 0.06 - 0.02 * t
        else:
            t = np.clip((d - r_final) / (r_lock - r_final), 0.0, 1.0)
            theta_tol = 0.02 + 0.01 * t

        omega_far, omega_near = 0.06, 0.01
        t_tol = np.clip((d - r_final) / (r_far - r_final), 0.0, 1.0)
        omega_tol = omega_near + (omega_far - omega_near) * t_tol

        ex_theta = max(0.0, abs(rel_theta) - theta_tol)
        ex_omega = max(0.0, abs(ang_vel)   - omega_tol)

        angular_penalty = angle_w  * 3.0 * (ex_theta / np.pi)
        ang_vel_penalty = angvel_w * (ex_omega)

        # --- obstacle near penalty ---
        obstacle_near_penalty = 0.0
        if self.enable_obstacle and obstacle_distance <= self.obstacle_warn_radius:
                # Smooth penalty that grows as you approach 0 m, zero at 200 m.
            # q in [0,1], 0 at 200 m, 1 at 0 m
            q = max(0.0, 1.0 - obstacle_distance / self.obstacle_warn_radius)
            obstacle_near_penalty = self.ObstacleNearWeight * (q)

        # --- shaping ---
        shaping = (
            progress
            - (velocity_penalty ** 2)
            - self.Ts * (force ** 2)
            - angular_penalty   
            - ang_vel_penalty
            - obstacle_near_penalty
        )

        reward = shaping - 0.1

        self._acc["progress"] += progress
        self._acc["u"]        += 0.5 * (force**2)  
        self._acc["ang"]      += angular_penalty
        self._acc["omg"]      += ang_vel_penalty
        self._acc["time"]     += 0.05  

        # Başarı koşulu
        terminated = False
        truncated = False
        info = {}

        EPS = 1e-3
        is_success = (
            distance_to_target <= 1.0 and
            current_velocity    <= self.v_term + EPS and
            abs(rel_theta)      <= 0.04 + EPS and
            abs(ang_vel)        <= 0.06 + EPS
        )
        if is_success:
            reward += self.DockingReward
            terminated = True
            info["termination_reason"] = "successful_docking"
            print("Successful docking!")

        elif distance_to_target <= 1.0 and (current_velocity > 0.2 or abs(rel_theta) > 0.04 or abs(ang_vel) > 0.06):

            bonus, nm_info = self._near_miss_credit(current_velocity, rel_theta, ang_vel)

            net_penalty = self.DockFailBase - bonus # 300 - bonus (min 100, max 300)
            reward -= net_penalty
            terminated = True
            info["termination_reason"] = "soft_docking_penalty"
            info["soft_docking"] = {
                **nm_info,
                "base": float(self.DockFailBase),
                "net_penalty": float(net_penalty),
            }

            self._acc["soft_fail"] = self._acc.get("soft_fail", 0.0) + float(net_penalty)

            violations = []
            if current_velocity > 0.2:
                violations.append(f"velocity={current_velocity:.3f} > 0.2")
            if abs(rel_theta) > 0.04:
                violations.append(f"angle_err={abs(rel_theta):.4f} rad > 0.04")
            if abs(ang_vel) > 0.06:
                violations.append(f"ang_vel={abs(ang_vel):.4f} rad/s > 0.06")
            if violations:
                info["violations"] = violations
                print("Docking failed due to:", ", ".join(violations))

            print(f"Soft docking: base={self.DockFailBase:.0f}, bonus={bonus:.2f} -> net_penalty={net_penalty:.2f}")


        # Sınır dışı
        elif distance_to_target > 1.5 * self.DistanceThreshold:
            reward += self.PenaltyForOutOfFrame
            terminated = True
            info["termination_reason"] = "out_of_bounds"
            print("Out of bounds. Episode terminated.")

        elif self.enable_obstacle and obstacle_distance <= 50:
            reward += self.ObstacleCollisionPenalty
            terminated = True
            info["termination_reason"] = "obstacle_collision"
            info["obstacle_distance"] = obstacle_distance
            print("Collision with obstacle. Episode terminated.")

        # Süre limiti
        elif self.TimeCount >= 8000.0:
            reward -= 100.0
            truncated = True
            info["termination_reason"] = "time_exceeded"
            print("Time exceeded.")


        info["is_success"] = bool(terminated and info.get("termination_reason") == "successful_docking")

        info.update({
            "distance_to_target": distance_to_target,
            "velocity": current_velocity,
            "vmax": float(vmax),
            "vmin": float(max(0.0, vmin)),
            "velocity_penalty": float(velocity_penalty),
            "theta": float(theta_wrapped),
            "theta_rel": float(rel_theta),
            "theta_dot": float(theta_dot_new),
            "angular_penalty": float(angular_penalty),
            "ang_vel_penalty": float(ang_vel_penalty),
        })

        info.update({
            "r_progress": float(progress),
            "r_vel": float(-(velocity_penalty ** 2)),
            "r_force": float(- self.Ts * (force ** 2)),
            "r_ang": float(- angular_penalty),
            "r_omg": float(- ang_vel_penalty),
            "r_time": float(-0.1),
            "r_step_total": float(reward),
        })

        info["reward_breakdown"] = self._acc.copy()
        self._acc = {k:0.0 for k in self._acc}

        return self._get_obs(), float(reward), bool(terminated), bool(truncated), info
    
    # küçük hataları DA sert hissettiren near-miss kredi
    # (lineer yerine küçük hataları büyüten kök-eksponans + üst alma)
    def _near_miss_credit(self, vel, ang_err, ang_vel):
        V_T, TH_T, OMG_T = self.v_term, 0.04, 0.06

        ex_v   = max(0.0, abs(vel)                  - V_T)
        ex_ang = max(0.0, abs(self._wrap_angle(ang_err)) - TH_T)
        ex_omg = max(0.0, abs(ang_vel)              - OMG_T)

        # normalize
        kv, kang, komg = 0.10, 1.0, 2.0
        nv, nang, nomg = ex_v/kv, ex_ang/kang, ex_omg/komg

        # Küçük hataları büyüt: p<1  (örn. sqrt)
        p = 0.5
        nv, nang, nomg = nv**p, nang**p, nomg**p

        # Hassasiyet kazancı
        alpha = 1.5
        w_v, w_ang, w_omg = 1.0, 2.0, 1.5
        s = alpha * (w_v*nv + w_ang*nang + w_omg*nomg)

        # Yakınlık skoru (0,1] — s büyüdükçe küçülür
        closeness = 1.0 / (1.0 + s)

        # Üst alma: closeness<1 iken ^q → daha da küçülür (küçük hatalarda bile bonus düşsün)
        q = 1.5
        closeness = float(closeness ** q)

        bonus = float(self.NearMissCreditMax * closeness)  # 0..NearMissCreditMax

        info = {
            "excess":   {"v": ex_v, "ang": ex_ang, "omg": ex_omg},
            "normed":   {"nv": nv, "nang": nang, "nomg": nomg, "p": p, "alpha": alpha, "q": q},
            "closeness": closeness,
            "bonus":    bonus,
            "bonus_max": float(self.NearMissCreditMax),
        }
        return bonus, info





    # -------------------- Observations --------------------

    def _get_obs(self):
        x, y, x_dot, y_dot, theta, theta_dot = self.state

        # ölçüm gürültüsü (küçük)
        noise = np.random.normal(loc=0.0, scale=1.0, size=2)
        nrm = np.linalg.norm(noise)
        if nrm > 1e-6:
            noise = noise / nrm * 0.01  # ~1 cm
        else:
            noise = np.zeros(2)

        x_meas = x + noise[0]
        y_meas = y + noise[1]

        # --- relative angle ---
        theta_wrapped = self._wrap_angle(theta)
        pos = np.array([x, y], dtype=float)
        dist = float(np.linalg.norm(pos))

        fwd = np.array([-np.sin(theta_wrapped), np.cos(theta_wrapped)], dtype=float)  # world'de gövde-ileri
        t_hat = -pos / (dist + 1e-12)                                                # hedef yönü

        sin_err = fwd[0]*t_hat[1] - fwd[1]*t_hat[0]
        cos_err = float(np.dot(fwd, t_hat))
        rel_theta = float(np.arctan2(sin_err, cos_err))  # ∈ (-π, π]

        # normalization
        obs_core = np.array([
            x_meas / self.X_SCALE,
            y_meas / self.X_SCALE,
            x_dot / self.V_SCALE,
            y_dot / self.V_SCALE,
            rel_theta / self.THETA_SCALE,
            theta_dot / self.THETA_DOT_SCALE
        ], dtype=np.float32)

        # engelin göreli konumu (normalize)
        rel_obstacle = (self.obstacle_position - self.state[:2]) / self.OBSTACLE_SCALE
        rel_obstacle = rel_obstacle.astype(np.float32)

        # clip [-1, 1] — observation_space ile tutarlı
        obs_core = np.clip(obs_core, -1.0, 1.0)
        rel_obstacle = np.clip(rel_obstacle, -1.0, 1.0)

        obs = np.concatenate([obs_core, rel_obstacle]).astype(np.float32)

        # (opsiyonel) debug için sakla
        self._last_rel_theta = float(rel_theta)

        return obs

    # -------------------- Render/Close --------------------


    def render(self):
        pass

    def close(self):
        pass
