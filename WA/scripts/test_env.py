import mujoco
import mujoco.viewer
import time
import os
#仅用作测试基础mujoco环境
#获取当前脚本(test_env.py)所在的目录绝对路径
current_dir = os.path.dirname(os.path.abspath(__file__))
# 拼接出 Federerrobot.xml 的路径
xml_path = os.path.join(current_dir, "../assets/federer_robot_description/federer_robot_description/Federerrobot.xml")

# 将路径标准化，适配 Windows 系统
xml_path = os.path.normpath(xml_path)

print(f"正在加载模型文件: {xml_path}")

# 2. 载入世界
try:
    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)
except Exception as e:
    print(f"模型加载失败，请检查路径或XML内部语法: {e}")
    exit()

# 3. 启动可视化窗口
with mujoco.viewer.launch_passive(model, data) as viewer:
    
    # ================== 初始视角设置 ==================
    # 1. 镜头中心盯住哪里？(设为机器人的坐标中心，稍微偏上一点)
    viewer.cam.lookat[:] = [-11.885, 0, 1.0] 
    
    # 2. 镜头距离目标多远？(拉远一点能看到支架和部分球场)
    viewer.cam.distance = 9.5 
    
    # 3. 镜头的水平旋转角度 (Azimuth)
    # 90 是正侧面，180 是正后方。135 大概是经典的“斜后方越肩视角”
    viewer.cam.azimuth = 0
    
    # 4. 镜头的俯仰角度 (Elevation)
    # 负数代表从上往下俯视。-20度是一个很舒服的观察角度
    viewer.cam.elevation = -20 

    # 从你写的 keyframe 提取并强制覆盖初始姿态
    mujoco.mj_resetDataKeyframe(model, data, 0) 
    mujoco.mj_forward(model, data)
    
    print("仿真启动！机器人应该保持在 Ready Pose。")
    # 4. 运行物理循环
    while viewer.is_running():
        step_start = time.time()
        
        # 让引擎步进一步
        mujoco.mj_step(model, data)
        
        # 同步画面
        viewer.sync()
        
        # 保证仿真时间与真实时间 1:1 流逝 (0.002秒)
        time_until_next_step = model.opt.timestep - (time.time() - step_start)
        if time_until_next_step > 0:
            time.sleep(time_until_next_step)