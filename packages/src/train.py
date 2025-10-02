import os
from stable_baselines3 import A2C
from stable_baselines3.common.vec_env import DummyVecEnv
from pingpong_env import PingPongEnv 


MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'models')
LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'logs')

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

env = PingPongEnv()
env = DummyVecEnv([lambda: env]) 

# モデルの定義
model = A2C(
    "MlpPolicy", 
    env, 
    verbose=1, 
    tensorboard_log=LOG_DIR 
)

# 学習の実行
TIMESTEPS = 5000000 # 学習ステップ数
print(f"--- A2C 学習開始: {TIMESTEPS} ステップ ---")
model.learn(total_timesteps=TIMESTEPS)
print("--- 学習完了 ---")

# モデルの保存
model_path = os.path.join(MODEL_DIR, "a2c_pingpong_model_final.zip")
model.save(model_path)
print(f"モデルを {model_path} に保存しました。")


# 学習済みモデルのテスト
print("\n--- 学習済みエージェントによるテスト ---")
test_env = PingPongEnv(render_mode="human")
test_env = DummyVecEnv([lambda: test_env])

obs = test_env.reset()
total_reward = 0
num_episodes = 5

for episode in range(num_episodes):
    obs = test_env.reset()
    done = False
    reward_sum = 0
    
    while not done:
        action, _states = model.predict(obs, deterministic=True)
        obs, rewards, dones, info = test_env.step(action)
        reward_sum += rewards[0]
        done = dones[0]

    print(f"テスト エピソード {episode + 1} 終了: 累計報酬={reward_sum:.2f}")

test_env.close()