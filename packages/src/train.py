# src/train.py

import os
from stable_baselines3 import A2C
from stable_baselines3.common.vec_env import DummyVecEnv
from pingpong_env import PingPongEnv 

# ファイルパスの設定
# プロジェクトルートの/data/models/に保存されます
MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'models')
LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'logs')

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# 1. 環境の準備
env = PingPongEnv()
# Stable-Baselines3は通常、ベクトル化された環境を必要とする
env = DummyVecEnv([lambda: env]) 

# 2. モデルの定義
# Policy: MlpPolicy (多層パーセプトロン)
# Learning Rate, Gamma (割引率) などはデフォルト値を使用
model = A2C(
    "MlpPolicy", 
    env, 
    verbose=1, # 学習の進行状況を表示
    tensorboard_log=LOG_DIR # TensorBoard用のログ出力先
)

# 3. 学習の実行
TIMESTEPS = 5000000 # 学習ステップ数
print(f"--- A2C 学習開始: {TIMESTEPS} ステップ ---")
model.learn(total_timesteps=TIMESTEPS)
print("--- 学習完了 ---")

# 4. モデルの保存
model_path = os.path.join(MODEL_DIR, "a2c_pingpong_model_final.zip")
model.save(model_path)
print(f"モデルを {model_path} に保存しました。")


# 5. 学習済みモデルのテスト（オプション）
print("\n--- 学習済みエージェントによるテスト ---")
# テスト用の環境を 'human' モードで作成し、レンダリングする
test_env = PingPongEnv(render_mode="human")
test_env = DummyVecEnv([lambda: test_env])

# ロードしたモデルを使用
obs = test_env.reset()
total_reward = 0
num_episodes = 5

for episode in range(num_episodes):
    obs = test_env.reset()
    done = False
    reward_sum = 0
    
    while not done:
        # deterministic=True で、学習したポリシーに従って行動を選択
        action, _states = model.predict(obs, deterministic=True)
        obs, rewards, dones, info = test_env.step(action)
        reward_sum += rewards[0]
        done = dones[0]

    print(f"テスト エピソード {episode + 1} 終了: 累計報酬={reward_sum:.2f}")

test_env.close()