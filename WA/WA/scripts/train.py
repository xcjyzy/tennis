from stable_baselines3 import PPO
from tennis_env import FedererTennisEnv
import os

def main():
    print("🤖 正在初始化网球训练场...")
    # 注意：训练的时候我们不需要看画面，把 render_mode 设为 None
    # 这样训练速度会快几千倍！
    env = FedererTennisEnv(render_mode=None)

    print("🧠 正在植入 PPO 神经网络大脑...")
    # 定义 PPO 模型
    # MlpPolicy: 多层感知机神经网络
    # verbose=1: 打印训练日志
    model = PPO("MlpPolicy", env, verbose=1, tensorboard_log="./tennis_log/")

    print("⚡ 开始进行 10 万步的闭关修炼...")
    # 10万步大约需要几分钟时间，足够 AI 摸索出把手举起来的规律了
    model.learn(total_timesteps=1000000)

    # 保存训练好的大脑
    model.save("ppo_federer_v4")
    print("✅ 修炼完成！模型已保存为 ppo_federer_v4.zip")

if __name__ == "__main__":
    main()