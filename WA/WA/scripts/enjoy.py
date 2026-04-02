import time
from stable_baselines3 import PPO
from tennis_env import FedererTennisEnv

def main():
    print("🎾 正在准备球场...")
    # 这一次，我们一定要打开画面看它表演！
    env = FedererTennisEnv(render_mode="human")

    print("🧠 正在给机器人载入训练好的大脑 ...")
    # 载入刚才保存的模型
    try:
        model = PPO.load("ppo_federer_v4")
    except Exception as e:
        print(f"❌ 找不到模型文件，请确保 ppo_federer_vX.zip 和此脚本在同一目录下！报错: {e}")
        return

    print("🎬 Action! 来看费德勒机器人的挥拍！")
    
    # 让它连续挥拍尝试 5 次
    for episode in range(5):
        obs, info = env.reset()
        done = False
        print(f"--- 第 {episode + 1} 次挥拍 ---")
        
        while not done:
            # 让大脑根据当前看到的画面(obs)决定动作(action)
            # deterministic=True 表示每次遇到相同情况，都做出最确定的“最优”选择，不再随机瞎探索
            action, _states = model.predict(obs, deterministic=True)
            
            # 执行动作
            obs, reward, terminated, truncated, info = env.step(action)
            
            # 如果回合结束（满 500 步了）
            done = terminated or truncated

    env.close()
    print("🎉 演示结束！")

if __name__ == "__main__":
    main()