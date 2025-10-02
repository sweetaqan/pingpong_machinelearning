# src/pingpong_env.py

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame # 描画に使用

class PingPongEnv(gym.Env):
    
    metadata = {'render_modes': ['human', 'rgb_array'], 'render_fps': 30}

    def __init__(self, render_mode=None):
        super().__init__()
        
        # 環境の定数
        self.WIDTH = 600  # 画面の幅
        self.HEIGHT = 400 # 画面の高さ
        self.PADDLE_WIDTH = 80 # パドルの幅
        self.PADDLE_HEIGHT = 10 # パドルの高さ
        self.BALL_RADIUS = 5 # ボールの半径
        #self.GRAVITY = 0.5 # 重力加速度
        self.VELOCITY_LIMIT = 15 # 速度の上限
        
        # 状態空間（Observation Space）の定義
        # [ボールx, ボールy, ボールvx, ボールvy, パドルx]
        low = np.array([0, 0, -self.VELOCITY_LIMIT, -self.VELOCITY_LIMIT, 0], dtype=np.float32)
        high = np.array([self.WIDTH, self.HEIGHT, self.VELOCITY_LIMIT, self.VELOCITY_LIMIT, self.WIDTH - self.PADDLE_WIDTH], dtype=np.float32)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

        # 行動空間（Action Space）の定義: 0:左, 1:静止, 2:右
        self.action_space = spaces.Discrete(3)
        
        self.render_mode = render_mode
        self.window = None
        self.clock = None

    def _get_obs(self):
        """現在の状態を返す"""
        return np.array([
            self.ball_x, 
            self.ball_y, 
            self.ball_vx, 
            self.ball_vy, 
            self.paddle_x
        ], dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # ボールを上部から初期化
        self.ball_x = self.np_random.uniform(self.BALL_RADIUS, self.WIDTH - self.BALL_RADIUS)
        self.ball_y = self.HEIGHT - self.BALL_RADIUS 
        self.ball_vx = self.np_random.uniform(-5, 5) 
        self.ball_vy = self.np_random.uniform(-10, -5) 
        
        # パドルを中央に初期化
        self.paddle_x = (self.WIDTH - self.PADDLE_WIDTH) / 2
        
        observation = self._get_obs()
        info = {}
        return observation, info

    def step(self, action):
        # 1. パドルの移動
        PADDLE_SPEED = 15
        if action == 0: 
            self.paddle_x -= PADDLE_SPEED
        elif action == 2: 
            self.paddle_x += PADDLE_SPEED
            
        self.paddle_x = np.clip(self.paddle_x, 0, self.WIDTH - self.PADDLE_WIDTH)

        # 2. ボールの物理計算
        #self.ball_vy -= self.GRAVITY
        self.ball_vx = np.clip(self.ball_vx, -self.VELOCITY_LIMIT, self.VELOCITY_LIMIT)
        self.ball_vy = np.clip(self.ball_vy, -self.VELOCITY_LIMIT, self.VELOCITY_LIMIT)

        # 3. ボールの位置更新
        self.ball_x += self.ball_vx
        self.ball_y += self.ball_vy

        # 4. 報酬と終了条件のチェック
        reward = 0
        terminated = False
        
        # (A) 横方向の壁との衝突
        if self.ball_x <= self.BALL_RADIUS or self.ball_x >= self.WIDTH - self.BALL_RADIUS:
            self.ball_vx *= -1 
            self.ball_x = np.clip(self.ball_x, self.BALL_RADIUS, self.WIDTH - self.BALL_RADIUS) 

        # (B) 上方向の壁との衝突
        if self.ball_y >= self.HEIGHT - self.BALL_RADIUS:
            #self.ball_vy *= -1 
            #self.ball_y = self.HEIGHT - self.BALL_RADIUS 
            reward = -10.0
            terminated = True
            
        # (C) パドルとの衝突（着地）
        if self.ball_y <= self.PADDLE_HEIGHT + self.BALL_RADIUS:
            if self.paddle_x <= self.ball_x <= self.paddle_x + self.PADDLE_WIDTH:
                # 成功: 跳ね返し
                self.ball_vy *= -1.05 
                self.ball_y = self.PADDLE_HEIGHT + self.BALL_RADIUS
                reward = 10.0 # 大きな成功報酬
            else:
                # 失敗: ボールを逃した
                reward = -10.0 # 大きな罰則
                terminated = True # エピソード終了

        # (D) 継続的な報酬/罰則
        if not terminated:
            reward += 0.01 
            distance_to_ball = np.abs(self.ball_x - (self.paddle_x + self.PADDLE_WIDTH / 2))
            reward -= 0.001 * distance_to_ball # ボールに近づくことを奨励

        truncated = False 
        
        observation = self._get_obs()
        info = {}
        
        if self.render_mode == 'human':
            self._render_frame()

        return observation, reward, terminated, truncated, info

    def _render_frame(self):
        if self.window is None and self.render_mode == "human":
            pygame.init()
            pygame.display.init()
            self.window = pygame.display.set_mode((self.WIDTH, self.HEIGHT))
        if self.clock is None and self.render_mode == "human":
            self.clock = pygame.time.Clock()

        canvas = pygame.Surface((self.WIDTH, self.HEIGHT))
        canvas.fill((0, 0, 0)) # 黒背景

        # パドル（青）
        pygame.draw.rect(
            canvas,
            (0, 0, 255),
            pygame.Rect(self.paddle_x, 0, self.PADDLE_WIDTH, self.PADDLE_HEIGHT),
        )

        # ボール（白）
        # pygameのY座標は上から下が正なので、画面の高さを引いて反転させる
        pygame.draw.circle(
            canvas,
            (255, 255, 255),
            (int(self.ball_x), int(self.HEIGHT - self.ball_y)), 
            self.BALL_RADIUS,
        )

        if self.render_mode == "human":
            self.window.blit(canvas, canvas.get_rect())
            pygame.event.pump()
            pygame.display.update()
            self.clock.tick(self.metadata["render_fps"])

    def close(self):
        if self.window is not None:
            pygame.display.quit()
            pygame.quit()
            self.window = None