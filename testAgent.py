import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.animation as animation  # artık kullanmıyoruz ama kalsın sorun değil
from stable_baselines3 import PPO
from satellite_docking_env import SatelliteDockingEnv

# ===================== HIZ AYARLARI (kolayca değiştir) =====================
ANIM_INTERVAL_MS = 5   # frame bekleme (ms) -> küçülürse daha hızlı akar
ANIM_SKIP = 10           # frame atlama (1=her frame, 5=her 5 adımda bir)

# ===================== ENV & MODEL =====================
env = SatelliteDockingEnv()
model = PPO.load("ppo_models - Copy/ppo_satellite_best.zip", env=env)
# model = PPO.load("ppo_satellite_latesttt.zip", env=env)

# ---- çoklu epizot ayarları ----
n_episodes = 10
deterministic_test = False   # train gibi stokastik oyna
success = 0

# engel sabit ise dışarıda al
obstacle_pos = getattr(env, "obstacle_position", np.array([500.0, 500.0])).copy()
obstacle_radius = getattr(env, "obstacle_radius", 10.0)

# ===================== HELPERLAR =====================
def safe_xy(x, y):
    n = min(len(x), len(y))
    if n <= 0:
        return np.array([]), np.array([])
    return np.asarray(x[:n]), np.asarray(y[:n])

def safe_plot(x, y, *args, **kwargs):
    xs, ys = safe_xy(x, y)
    if len(xs) > 0 and len(ys) > 0:
        plt.plot(xs, ys, *args, **kwargs)

def play_episode_animation(
    fig, ax,
    deputy_positions, deputy_orientations,
    obstacle_pos, obstacle_radius,
    result_text, interval_ms=20, skip=1
):
    import matplotlib
    import numpy as np
    import matplotlib.patches as patches

    # Pencere kapalıysa hiç oynatma
    if not plt.fignum_exists(fig.number):
        return False

    # Sahneyi temizle ve kur
    ax.cla()
    ax.set_aspect('equal')
    ax.set_xlim(-1500, 1500)
    ax.set_ylim(-1500, 1500)
    ax.set_title("Satellite Docking Animation")

    # Statik elemanlar
    chief = patches.Rectangle((-15, -15), 30, 30, linewidth=1, edgecolor='red', facecolor='red')
    ax.add_patch(chief)
    obstacle_circle = patches.Circle((obstacle_pos[0], obstacle_pos[1]), obstacle_radius,
                                     linewidth=1, edgecolor='black', facecolor='gray', alpha=0.7)
    ax.add_patch(obstacle_circle)

    # Dinamik elemanlar
    deputy_size = 40.0
    half_size = deputy_size / 2.0
    deputy = patches.Rectangle((0, 0), deputy_size, deputy_size, facecolor='blue')
    ax.add_patch(deputy)
    docking_port = patches.Polygon([[0, 0], [0, 0], [0, 0]], color='blue')
    ax.add_patch(docking_port)
    trajectory_line, = ax.plot([], [], 'b-', linewidth=1, alpha=0.5, label='Path')

    # Frame oynatma
    wait_s = max(0.0, interval_ms) / 1000.0
    n = len(deputy_positions)

    # Veri yoksa bile sonucu 1 sn göster
    if n == 0:
        txt = ax.text(0.5, 0.98, result_text, transform=ax.transAxes,
                      ha='center', va='top',
                      bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.8))
        fig.canvas.draw_idle()
        plt.pause(1.0)
        txt.remove()
        fig.canvas.draw_idle()
        return True

    for i in range(0, n, max(1, int(skip))):
        if not plt.fignum_exists(fig.number):
            return False  # pencere kapatılmış

        pos = deputy_positions[i]
        th  = deputy_orientations[i]

        trans = matplotlib.transforms.Affine2D().rotate_around(pos[0], pos[1], th) + ax.transData
        deputy.set_xy((pos[0] - half_size, pos[1] - half_size))
        deputy.set_transform(trans)

        triangle = np.array([
            [pos[0],     pos[1] + half_size + 12],
            [pos[0]-20., pos[1] + half_size],
            [pos[0]+20., pos[1] + half_size]
        ])
        docking_port.set_xy(triangle)
        docking_port.set_transform(trans)

        # iz
        if i > 0:
            x_vals = [p[0] for p in deputy_positions[:i+1]]
            y_vals = [p[1] for p in deputy_positions[:i+1]]
            trajectory_line.set_data(x_vals, y_vals)

        fig.canvas.draw_idle()
        plt.pause(wait_s)

    # Episode sonucu 1 sn üstte
    txt = ax.text(0.5, 0.98, result_text, transform=ax.transAxes,
                  ha='center', va='top',
                  bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.8))
    fig.canvas.draw_idle()
    plt.pause(1.0)
    txt.remove()
    fig.canvas.draw_idle()
    return True

# ===================== TEK PENCERE: INTERAKTİF MOD ve FIG/AX =====================
plt.ion()
fig, ax = plt.subplots()

# Bu değişkenleri döngüden sonra son epizodun grafikleri için elde tutacağız
positions_x = positions_y = []
velocities_x = velocities_y = []
velocity_norms = action_magnitudes = []
actions_x = actions_y = actions_tau = []
rewards = []
cumulative_rewards = []
energy = time = []
distances_to_target = []
alignment_penalties = []
velocity_penalties = []
los_penalties = []
orientation_penalties = []
vmax_list = vmin_list = []
deputy_positions = deputy_orientations = []
theta_list = theta_dot_list = []
angular_penalties_true = ang_vel_penalties_true = []
r_prog = r_boost = []
r_vel_c = r_force_c = r_ang_c = r_omg_c = r_tau_c = r_time_c = []
r_step_total = []
reason = "unknown"
total_reward = 0.0

# ===================== EPISODE DÖNGÜSÜ =====================
for ep in range(n_episodes):
    # --------- Her epizot için taze kaplar ---------
    positions_x, positions_y = [], []
    velocities_x, velocities_y = [], []
    velocity_norms, action_magnitudes = [], []
    actions_x, actions_y, actions_tau = [], [], []
    rewards = []
    cumulative_rewards = []
    energy, time = [], []
    distances_to_target = []
    alignment_penalties = []
    velocity_penalties = []
    los_penalties = []
    orientation_penalties = []
    rel_theta_series = []
    vmax_list, vmin_list = [], []
    deputy_positions, deputy_orientations = [], []
    theta_list, theta_dot_list = [], []
    angular_penalties_true, ang_vel_penalties_true = [], []
    r_prog, r_boost = [], []
    r_vel_c, r_force_c, r_ang_c, r_omg_c, r_tau_c, r_time_c = [], [], [], [], [], []
    r_step_total = []

    # --------- INITIAL STATE ---------
    # obs, _ = env.reset(seed=ep)

    # obstacle_pos = env.obstacle_position.copy()
    # obstacle_radius = getattr(env, "obstacle_radius", 10.0)

    obs, _ = env.reset(seed=ep)

    # === TEST: ENGELİ DEPUTY (env.state[:2]) ile CHIEF ([0,0]) ARASINA KOY ===
    chief = np.array([0.0, 0.0], dtype=float)
    dep   = env.state[:2].astype(float)

    vec   = chief - dep
    dist  = float(np.linalg.norm(vec))
    if dist > 1e-9:
        dirvec = vec / dist
        # Çarpışmadan kaçınmak için her iki uçtan da güvenlik payı bırak
        margin_dep   = max(3*env.obstacle_radius, 30.0)   # deputy'den min uzaklık
        margin_chief = max(3*env.obstacle_radius, 30.0)   # chief'ten min uzaklık
        # Engel konumu için aralık [margin_dep, dist - margin_chief]
        s_min = margin_dep
        s_max = max(s_min + 1.0, dist - margin_chief)

        # Orta noktayı hedefle; aralık dar ise clamp edilmiş olur
        s = 0.5 * dist
        s = np.clip(s, s_min, s_max)

        env.obstacle_position = dep + dirvec * s
    else:
        # Deputy zaten chief'te ise: chief çevresine sabit bir offset koy
        env.obstacle_position = chief + np.array([env.obstacle_radius + 50.0, 0.0], dtype=float)

    # Bu epizot için animasyon/plot'ta aynı konumu kullan
    obstacle_pos = env.obstacle_position.copy()
    obstacle_radius = getattr(env, "obstacle_radius", 10.0)

    state = getattr(env, "state", None)
    if state is None:
        raise RuntimeError("Env 'state' özelliğini sağlamıyor. Lütfen SatelliteDockingEnv'i kontrol edin.")

    total_reward = 0.0
    total_energy = 0.0

    # --------- SIMULATION LOOP ---------
    max_steps = 16000
    info = {}
    for _ in range(max_steps):
        action, _ = model.predict(obs, deterministic=deterministic_test)
        action = np.asarray(action).flatten()  # (3,) -> [Fx, Fy, tau]
        obs, reward, terminated, truncated, info = env.step(action)

        # --- state parçala ---
        x, y, x_dot, y_dot, theta, theta_dot = env.state
        pos = np.array([x, y], dtype=float)
        vel = np.array([x_dot, y_dot], dtype=float)

        # --- türetilmiş metrikler ---
        distance_to_target = np.linalg.norm(pos)
        current_velocity = np.linalg.norm(vel)
        direction_to_target = -pos / (distance_to_target + 1e-9)
        vel_hat = vel / (current_velocity + 1e-9)
        velocity_alignment_cos = float(np.clip(np.dot(vel_hat, direction_to_target), -1.0, 1.0))
        alignment_penalty = 1.0 - velocity_alignment_cos  # 0 iyi, 2 kötü

        action_magnitude = float(np.sum(np.abs(action)))
        vmax = 0.2 + 2 * env.n * distance_to_target
        vmin = 0.5 * env.n * distance_to_target - 0.2

        # env ile aynı velocity_penalty
        if current_velocity > vmax:
            velocity_penalty = 0.35 * (current_velocity - vmax)
        elif current_velocity < vmin:
            velocity_penalty = 0.75 * (vmin - current_velocity)
        else:
            velocity_penalty = 0.0

        # --- Orientation (relative angle error) ---
        # world'de gövde-ileri
        R = np.array([[np.cos(theta), -np.sin(theta)],
                    [np.sin(theta),  np.cos(theta)]], dtype=float)
        body_forward_world = R @ env.deputy_dock_vector  # [0,1]
        target_dir = direction_to_target

        # rel theta = atan2(sin, cos)
        sin_err = body_forward_world[0]*target_dir[1] - body_forward_world[1]*target_dir[0]
        cos_err = float(np.clip(np.dot(body_forward_world, target_dir), -1.0, 1.0))
        rel_theta_now = float(np.arctan2(sin_err, cos_err))
        rel_theta_series.append(rel_theta_now)

        # Kontrol eforu (rapor için basit toplam)
        control_effort = float(np.sum(np.abs(action)))  # |Fx|+|Fy|+|tau|
        action_magnitudes.append(control_effort)


        # LoS penalty (env ile aynı)
        los_penalty = 0.0
        if 0.0 < distance_to_target <= 100.0:
            chief_vector = np.array([0.0, 1.0], dtype=float)
            cos_theta_los = float(np.clip(np.dot(vel_hat, chief_vector), -1.0, 1.0))
            angle = np.arccos(cos_theta_los)
            los_threshold = 30.0 * np.pi / 180.0
            if angle > los_threshold:
                los_penalty = float((angle - los_threshold) / (np.pi - los_threshold))

        # --- listelere ekle ---
        deputy_positions.append(pos.copy())
        deputy_orientations.append(float(theta))
        theta_list.append(float(theta))
        theta_dot_list.append(float(theta_dot))

        positions_x.append(pos[0]); positions_y.append(pos[1])
        velocities_x.append(vel[0]); velocities_y.append(vel[1])
        actions_x.append(float(action[0] if action.size > 0 else 0.0))
        actions_y.append(float(action[1] if action.size > 1 else 0.0))
        actions_tau.append(float(action[2] if action.size > 2 else 0.0))

        t_now = getattr(env, "TimeCount", len(time))
        time.append(t_now)

        distances_to_target.append(distance_to_target)
        velocity_norms.append(current_velocity)
        action_magnitudes.append(action_magnitude)
        vmax_list.append(vmax)
        vmin_list.append(max(0.0, vmin))

        total_energy += action_magnitude * getattr(env, "Ts", 1.0)
        energy.append(total_energy)

        total_reward += reward
        rewards.append(float(reward))
        cumulative_rewards.append(float(total_reward))

        velocity_penalties.append(float(velocity_penalty))
        los_penalties.append(float(los_penalty))
        angular_penalties_true.append(float(info.get("angular_penalty", np.nan)))
        ang_vel_penalties_true.append(float(info.get("ang_vel_penalty", np.nan)))

        r_prog.append(float(info.get("r_progress", np.nan)))
        r_boost.append(float(info.get("r_progress_boost", np.nan)))
        r_vel_c.append(float(info.get("r_vel", np.nan)))
        r_force_c.append(float(info.get("r_force", np.nan)))
        r_ang_c.append(float(info.get("r_ang", np.nan)))
        r_omg_c.append(float(info.get("r_omg", np.nan)))
        r_tau_c.append(float(info.get("r_tau", np.nan)))
        r_time_c.append(float(info.get("r_time", np.nan)))
        r_step_total.append(float(info.get("r_step_total", np.nan)))

        if terminated or truncated:
            break

    reason = info.get("termination_reason", "unknown")
    print(f"Ep {ep+1}/{n_episodes}: steps={len(time)}, reward={total_reward:.1f}, reason={reason}")
    if reason in ("successful_docking", "successful_docking_misaligned"):
        success += 1

    # --------- HER EPİZOT SONUNDA ANİMASYONU OYNAT + 1sn SONUÇ ---------
    # result_text = f"Episode {ep+1}/{n_episodes} → steps={len(time)}, reward={total_reward:.1f}, reason={reason}"
    # still_open = play_episode_animation(
    #     fig, ax,
    #     deputy_positions, deputy_orientations,
    #     obstacle_pos, obstacle_radius,
    #     result_text,
    #     interval_ms=ANIM_INTERVAL_MS, skip=ANIM_SKIP
    # )
    # if not still_open:
    #     print("Pencere kapatıldı, animasyon döngüsü sonlandırılıyor.")
    #     break

    result_text = f"Episode {ep+1}/{n_episodes} → steps={len(time)}, reward={total_reward:.1f}, reason={reason}"

    if reason != "time_exceeded":
        still_open = play_episode_animation(
            fig, ax,
            deputy_positions, deputy_orientations,
            obstacle_pos, obstacle_radius,
            result_text,
            interval_ms=ANIM_INTERVAL_MS, skip=ANIM_SKIP
        )
        if not still_open:
            print("Pencere kapatıldı, animasyon döngüsü sonlandırılıyor.")
            break
    else:
        print("⏱️ Süre doldu — animasyon oynatılmadı.")    

# ===================== INTERAKTİF MODU KAPAT, PENCEREYİ BLOKLA =====================
# ===================== INTERAKTİF MODU KAPAT, PENCEREYİ BLOKLA =====================
plt.ioff()
plt.show()

# ===================== RAPOR GRAFİKLERİ (AYRI AYRI FIGURE) =====================

# 1) 2D Trajectory + Obstacle + Target
plt.figure()
if len(positions_x) > 0:
    plt.plot(positions_x, positions_y, label='Trajectory')
plt.plot(0, 0, 'r*', label='Target')
if 'obstacle_pos' in locals():
    obstacle_plot = plt.Circle((obstacle_pos[0], obstacle_pos[1]),
                               obstacle_radius, color='gray', alpha=0.6, label='Obstacle')
    plt.gca().add_patch(obstacle_plot)
plt.xlabel('X (m)')
plt.ylabel('Y (m)')
plt.title('2D Trajectory')
plt.axis('equal'); plt.grid(True); plt.legend()
plt.tight_layout()

# 2) Step Reward vs Time
plt.figure()
safe_plot(time, rewards, label='Reward/step')
plt.xlabel('Time (s)')
plt.ylabel('Reward')
plt.title('Per-step Reward')
plt.grid(True); plt.legend()
plt.tight_layout()

# 3) Cumulative Reward vs Time
plt.figure()
safe_plot(time, cumulative_rewards, label='Cumulative Reward')
plt.xlabel('Time (s)')
plt.ylabel('Cumulative Reward')
plt.title('Cumulative Reward')
plt.grid(True); plt.legend()
plt.tight_layout()

# 4) Distance to Target vs Time
plt.figure()
safe_plot(time, distances_to_target, label='Distance to Target')
plt.xlabel('Time (s)')
plt.ylabel('Distance (m)')
plt.title('Distance to Target')
plt.grid(True); plt.legend()
plt.tight_layout()

# 5) Relative Angle Error vs Time
plt.figure()
safe_plot(time, rel_theta_series, label='Angle error (rad)')
plt.xlabel('Time (s)')
plt.ylabel('Angle (rad)')
plt.title('Relative Docking Angle Error')
plt.grid(True); plt.legend()
plt.tight_layout()

# 6) Velocity vs Time with Vmin/Vmax
plt.figure()
safe_plot(time, velocity_norms, label='|v|')
safe_plot(time, vmax_list, 'r--', label='Vmax')
safe_plot(time, vmin_list, 'g--', label='Vmin')
plt.xlabel('Time (s)')
plt.ylabel('Velocity (m/s)')
plt.title('Velocity and Limits')
plt.grid(True); plt.legend()
plt.tight_layout()

# 7) Control Effort vs Time (|Fx|+|Fy|+|tau|)
plt.figure()
safe_plot(time, action_magnitudes, label='Control Effort')
plt.xlabel('Time (s)')
plt.ylabel('|Fx|+|Fy|+|τ|')
plt.title('Control Effort Over Time')
plt.grid(True); plt.legend()
plt.tight_layout()

plt.show()
