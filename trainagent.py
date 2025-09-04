import os
import time
import numpy as np
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from satellite_docking_env import SatelliteDockingEnv

LOG_DIR = "logs"
MODEL_DIR = "ppo_models"
TENSORBOARD_LOG = "./ppo_logs"
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(TENSORBOARD_LOG, exist_ok=True)

# --- başarı oranı + ort. ödül ile hızlı değerlendirme (EvalCallback yok) ---
def evaluate_success(model, env, n_episodes=5):
    succ = 0
    rewards = []
    for _ in range(n_episodes):
        obs, _ = env.reset()
        terminated, truncated = False, False
        total_reward = 0.0
        last_info = {}
        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += float(reward)
            last_info = info
        rewards.append(total_reward)
        succ += int(last_info.get("termination_reason") == "successful_docking")
    success_rate = succ / max(1, n_episodes)
    mean_reward = float(np.mean(rewards)) if len(rewards) > 0 else 0.0
    return success_rate, mean_reward

def main():
    # Eğitim ve değerlendirme ortamları
    train_env = Monitor(SatelliteDockingEnv(), filename=os.path.join(LOG_DIR, "monitor_train.csv"))
    eval_env  = Monitor(SatelliteDockingEnv(), filename=os.path.join(LOG_DIR, "monitor_eval.csv"))

    latest_path = os.path.join(MODEL_DIR, "ppo_satellite_latest")
    best_path   = os.path.join(MODEL_DIR, "ppo_satellite_best2")

    model = PPO(
        "MlpPolicy",
        train_env,
        verbose=1,
        tensorboard_log=TENSORBOARD_LOG,
        device="cpu",
        learning_rate=3e-4,       # (default) sabit tut ya da
        n_steps=4096,             # rollout uzat
        batch_size=1024,          # daha büyük batch
        gamma=0.995,              # 0.99–0.995
        gae_lambda=0.95,
        ent_coef=0.01,            # azıcık keşif
        clip_range=0.2,
        max_grad_norm=0.5
    )

    timesteps_per_rollout = 16_000
    TOTAL_STEPS = 16_000_000
    remaining = TOTAL_STEPS

    total_start = time.time()
    print(f"Toplam adım: {TOTAL_STEPS:,}, rollout: {timesteps_per_rollout:,}")

    # "best" seçimi için ölçüt: önce success_rate, eşitse mean_reward
    best_sr, best_sr_meanrew = -1.0, -np.inf

    # ne sıklıkla eval? (rollout sayısı cinsinden)
    eval_every_rollouts = 5
    rollouts_done = 0

    while remaining > 0:
        chunk = min(timesteps_per_rollout, remaining)
        model.learn(
            total_timesteps=chunk,
            reset_num_timesteps=False,
            log_interval=1,
        )
        remaining -= chunk
        rollouts_done += 1

        # En son hali kaydet
        model.save(latest_path)

        # Hızlı EVAL: başarı oranına göre "best" modeli kaydet
        if rollouts_done % eval_every_rollouts == 0:
            sr, mr = evaluate_success(model, eval_env, n_episodes=5)
            print(f"[EVAL] success_rate={sr:.3f}, mean_reward={mr:.1f}")
            # önce success_rate, eşitse mean_reward ile kıyasla
            if (sr > best_sr) or (sr == best_sr and mr > best_sr_meanrew):
                best_sr, best_sr_meanrew = sr, mr
                model.save(best_path)
                print(f"Yeni EN İYİ model kaydedildi → {best_path}.zip "
                      f"(success_rate={sr:.3f}, mean_reward={mr:.1f})")

            # TensorBoard log
            if getattr(model, "_logger", None) is not None:
                model.logger.record("eval/success_rate", sr)
                model.logger.record("eval/mean_reward", mr)
                model.logger.dump(step=TOTAL_STEPS - remaining)

        # (opsiyonel) bilgi amaçlı: son rollout içindeki maksimum bölüm ödülü (best seçimi için kullanılmıyor)
        ep_infos = list(model.ep_info_buffer)
        if len(ep_infos) > 0:
            max_rew = max(e['r'] for e in ep_infos if 'r' in e)
            print(f"Last rollout max episode reward: {max_rew:.2f}")

    print(f"\nEğitim bitti. Süre: {(time.time()-total_start)/60:.1f} dk")
    print(f" Latest: {latest_path}.zip")
    print(f" Best: {best_path}.zip (success_rate={best_sr:.3f}, mean_reward={best_sr_meanrew:.1f})")

    train_env.close()
    eval_env.close()

if __name__ == "__main__":
    main()
