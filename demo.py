import os
import sys
import configparser

# 你的 venv_basic 路径
VENV_DIR = "venv_basic"
PYVENV_CFG = os.path.join(VENV_DIR, "pyvenv.cfg")

# 获取当前系统的 Python 路径
CURRENT_PYTHON = sys.executable
PYTHON_DIR = os.path.dirname(CURRENT_PYTHON)

# 修改 pyvenv.cfg
if os.path.exists(PYVENV_CFG):
    with open(PYVENV_CFG, "r") as f:
        lines = f.readlines()

    # 替换 home 和 executable 路径
    new_lines = []
    for line in lines:
        if line.startswith("home ="):
            line = f"home = {PYTHON_DIR}\n"
        elif line.startswith("executable ="):
            line = f"executable = {CURRENT_PYTHON}\n"
        new_lines.append(line)

    # 写入新配置
    with open(PYVENV_CFG, "w") as f:
        f.writelines(new_lines)
    print("✅ pyvenv.cfg 已自动修正！")
else:
    print("❌ 错误：pyvenv.cfg 不存在！")

print(f"新配置：\n- home = {PYTHON_DIR}\n- executable = {CURRENT_PYTHON}")