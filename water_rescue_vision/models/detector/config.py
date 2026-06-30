"""
检测模型配置模块

定义类别常量、类别映射等配置信息。
"""

# ---- 类别定义 ----
CLASS_NAMES = ["person", "boat", "surfboard", "wood", "life_buoy"]
NUM_CLASSES = 5

# 类别ID到名称的映射
CLASS_ID_MAP = {
    0: "person",
    1: "boat",
    2: "surfboard",
    3: "wood",
    4: "life_buoy",
}

# SeaDronesSee原始类别到本项目类别的映射
SDS_CLASS_MAP = {
    "human": "person",
    "boat": "boat",
    "surfboard": "surfboard",
    "wood": "wood",
    "life_buoy": "life_buoy",
}

# SDS原始类别ID到本项目类别ID的映射
SDS_ID_MAP = {
    0: 0,  # human -> person
    1: 1,  # boat -> boat
    2: 2,  # surfboard -> surfboard
    3: 3,  # wood -> wood
    4: 4,  # life_buoy -> life_buoy
}

# 类别颜色（BGR格式，用于可视化）
CLASS_COLORS = {
    0: (0, 255, 0),     # person - 绿色
    1: (255, 0, 0),     # boat - 蓝色
    2: (0, 255, 255),   # surfboard - 黄色
    3: (139, 69, 19),   # wood - 棕色
    4: (0, 165, 255),   # life_buoy - 橙色
}

# 类别中文标签
CLASS_LABELS_CN = {
    0: "落水者",
    1: "船只",
    2: "冲浪板",
    3: "木材",
    4: "救生圈",
}

# 类别名称到ID的映射
CLASS_NAME_TO_ID = {v: k for k, v in CLASS_ID_MAP.items()}
