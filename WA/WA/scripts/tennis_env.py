import os
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco
import mujoco.viewer
import time

class FedererTennisEnv(gym.Env):
    """
    费德勒网球机器人的强化学习环境
    """
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 500}

    def __init__(self, render_mode=None):
        super().__init__()
        
        # 1. 自动加载 XML 模型
        current_dir = os.path.dirname(os.path.abspath(__file__))
        xml_path = os.path.join(current_dir, "../assets/federer_robot_description/federer_robot_description/Federerrobot.xml")
        xml_path = os.path.normpath(xml_path)
        
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        
        self.render_mode = render_mode
        self.viewer = None
        
        # 提取关键部件的 ID，方便后续快速读取数据
        self.ball_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "tennis_ball")
        self.hit_point_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "hit_point")

        # 2. 定义动作空间 (Action Space)
        # 6 个电机，我们给它一个归一化的动作范围 [-1, 1]
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(6,), dtype=np.float32)

        # 3. 定义观察空间 (Observation Space)
        # 包含：6个关节角度 + 6个关节角速度 + 3个网球坐标 + 3个球拍击球点坐标 = 18维向量
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(18,), dtype=np.float32)
        self.current_step = 0
        self.max_steps = 500  # 500步 * 0.002秒 = 1秒的挥拍时间


    def _get_obs(self):
        """获取当前环境的观察值向量"""
        # 前 6 个 qpos 是机械臂关节角度
        qpos = self.data.qpos[:6].copy()
        # 前 6 个 qvel 是机械臂关节角速度
        qvel = self.data.qvel[:6].copy()
        
        # 获取网球的三维坐标 (x, y, z)
        ball_pos = self.data.xpos[self.ball_id].copy()
        # 获取球拍中心红点的三维坐标 (x, y, z)
        racket_pos = self.data.site_xpos[self.hit_point_id].copy()
        
        # 拼接成一个一维 numpy 数组
        obs = np.concatenate([qpos, qvel, ball_pos, racket_pos])
        return obs.astype(np.float32)

    def reset(self, seed=None, options=None):
        """重置环境到初始击球姿态"""
        self.current_step = 0
        super().reset(seed=seed)
        
        # 重置物理引擎状态
        mujoco.mj_resetData(self.model, self.data)
        
        # 加载我们在 XML 里写好的第 0 个 keyframe ("ready_pose")
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        mujoco.mj_forward(self.model, self.data)
        
        obs = self._get_obs()
        info = {}
        return obs, info

    def step(self, action):
        """执行一步动作"""
        # 将归一化的 action [-1, 1] 映射到实际电机的控制范围
        # （这里暂时简化为直接赋值，后续如果需要限制速度可以调整）
        self.data.ctrl[:6] = action * 6.0 # 假设最大转角为 ±6 弧度
        
        # 步进物理引擎
        mujoco.mj_step(self.model, self.data)
        
        obs = self._get_obs()
        
        # ==========================================
        # 核心：计算奖励 (Reward) - 防作弊精准打击版
        ball_pos = obs[12:15]
        racket_pos = obs[15:18]
        distance = np.linalg.norm(ball_pos - racket_pos)
        
        # 1. 距离奖励 (指数型)
        # 距离 1 米时奖励接近 0；距离 0.1 米时奖励约 0.36；完全重合时奖励为 1
        # 这种曲线会像漏斗一样把球拍“吸”向网球
        reward = np.exp(-10.0 * distance)
        
        # 2. 时间惩罚 (催促它赶紧打)
        # 每走一步扣 0.05 分，逼迫它用最快的时间结束战斗
        reward -= 0.05
        
        # 3. 获取球拍当前速度
        vel = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_SITE, self.hit_point_id, vel, 0)
        racket_vel = np.linalg.norm(vel[3:6])

        # 4. 终极一击判定！
        if distance < 0.05:
            # 打中了！基础大奖 100 分
            reward += 100.0
            
            # 真正的“大力抽杀”奖励：打中瞬间速度越快，额外奖金越高！
            reward += 10.0 * racket_vel 
            
            # 见好就收，回合结束
            terminated = True
            
        # 5. 体力惩罚 (防止过度用力导致动作畸形)
        reward -= 0.01 * np.sum(np.square(action))
        # ==========================================

        # 检查是否结束回合 (如果机械臂掉到地下，或者挥了太长时间)
        terminated = False
        
        self.current_step += 1
        truncated = False
        if self.current_step >= self.max_steps:
            truncated = True
        
        info = {"distance_to_ball": distance}
        
        if self.render_mode == "human":
            self.render()

        return obs, reward, terminated, truncated, info

    def render(self):
        """渲染画面"""
        if self.render_mode == "human":
            if self.viewer is None:
                # 1. 启动被动查看器
                self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
                
                # 2. 【在此处设置初始视角】
                # 这四行代码只会在窗口第一次打开时执行一次
                self.viewer.cam.lookat[:] = [-11.885, 0, 1.0] # 盯着底线中间看
                self.viewer.cam.distance = 9.0               # 距离 6 米
                self.viewer.cam.azimuth = 0                # 斜后方视角
                self.viewer.cam.elevation = -20              # 稍微俯视
            
            # 3. 同步数据到画面
            self.viewer.sync()
            # 控制渲染频率，使其不要跑得比物理步长快
            time.sleep(self.model.opt.timestep)

    def close(self):
        if self.viewer is not None:
            self.viewer.close()

if __name__ == "__main__":
    # 创建环境并开启人类可视化模式
    env = FedererTennisEnv(render_mode="human")
    obs, info = env.reset()
    
    print("环境初始化成功！观察空间维度:", env.observation_space.shape)
    
    # 模拟 AI 随机挥拍 200 步
    print("开始随机挥拍测试...")
    for i in range(2000):
        # 让环境随机生成一个动作 [-1 到 1 之间的 6 个数字]
        random_action = env.action_space.sample() 
        
        obs, reward, terminated, truncated, info = env.step(random_action)
        
        if terminated or truncated:
            env.reset()
            
    env.close()