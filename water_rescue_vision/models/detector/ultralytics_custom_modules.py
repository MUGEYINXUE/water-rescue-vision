"""
Ultralytics自定义模块注册

将创新模块（CBAM注意力、WADE水域感知增强等）注册到ultralytics框架中，
使其可以在YAML模型配置文件中使用。

核心机制：
1. 将自定义模块注入到ultralytics.nn.tasks模块的命名空间，
   使parse_model中的globals()能找到它们
2. Monkey-patch parse_model函数，添加自定义模块的特殊参数处理
   （类似AIFI模块的处理方式：args = [ch[f], *args]）

已注册模块：
- CBAM: 通道+空间注意力模块（ultralytics内置）
- WADE: 水域场景感知增强检测模块（自定义创新模块）

用法:
    from models.detector.ultralytics_custom_modules import register_custom_modules
    register_custom_modules()
    # 之后即可使用 YOLO('configs/yolo11n_wade.yaml') 加载模型
"""

import torch
import torch.nn as nn


def register_custom_modules():
    """将自定义模块注册到ultralytics框架

    执行以下操作：
    1. 将ultralytics内置的CBAM模块注入到tasks命名空间
    2. 将自定义WADE模块注入到tasks命名空间
    3. Monkey-patch parse_model函数，添加CBAM和WADE的参数处理逻辑

    必须在创建YOLO模型之前调用此函数。
    """
    import inspect
    from ultralytics.nn import tasks
    from ultralytics.nn.modules import CBAM as UltralyticsCBAM

    # === Step 1: 注入CBAM到tasks命名空间 ===
    if not hasattr(tasks, 'CBAM') or tasks.CBAM is not UltralyticsCBAM:
        tasks.CBAM = UltralyticsCBAM
        print("[INFO] 已将CBAM注入到ultralytics.nn.tasks命名空间")

    # === Step 2: 注入WADE到tasks命名空间 ===
    import sys
    from pathlib import Path
    # 确保项目根目录在sys.path中
    project_root = str(Path(__file__).parent.parent.parent)
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    from models.detector.wade_module import WADE
    if not hasattr(tasks, 'WADE'):
        tasks.WADE = WADE
        print("[INFO] 已将WADE注入到ultralytics.nn.tasks命名空间")
    elif tasks.WADE is not WADE:
        tasks.WADE = WADE
        print("[INFO] 已更新ultralytics.nn.tasks命名空间中的WADE")

    # === Step 3: Monkey-patch parse_model，添加CBAM和WADE特殊处理 ===
    # 检查是否已经patch过
    if hasattr(tasks.parse_model, '_custom_patched'):
        print("[INFO] parse_model已经包含自定义模块处理，跳过patch")
        return

    original_source = inspect.getsource(tasks.parse_model)

    # 在AIFI处理之前添加CBAM和WADE的特殊处理
    # CBAM的__init__签名为 (c1, kernel_size=7)
    # WADE的__init__签名为 (channels, reduction=16)
    # 都需要自动从ch[f]获取输入通道数
    old_str = "elif m is AIFI:"
    new_str = """elif m is CBAM:
            c2 = ch[f]
            args = [ch[f], *args]
        elif m is WADE:
            c2 = ch[f]
            args = [ch[f], *args]
        elif m is AIFI:"""

    if old_str not in original_source:
        print("[WARNING] 未找到AIFI处理代码，可能ultralytics版本不兼容")
        print("[WARNING] 尝试直接使用CBAM/WADE（可能需要手动指定通道数）")
        return

    new_source = original_source.replace(old_str, new_str)

    # 编译并替换parse_model函数
    code_obj = compile(new_source, "<patched_parse_model>", "exec")
    exec(code_obj, tasks.__dict__)

    # 标记已patch
    tasks.parse_model._custom_patched = True
    tasks.parse_model._cbam_patched = True  # 兼容旧代码
    print("[INFO] 已monkey-patch parse_model，添加CBAM和WADE参数处理")

    print("[INFO] 自定义模块注册完成（CBAM, WADE）")


def verify_registration():
    """验证自定义模块是否正确注册

    Returns:
        bool: 注册是否成功
    """
    try:
        from ultralytics.nn import tasks
        from ultralytics.nn.modules import CBAM as UltralyticsCBAM
        from models.detector.wade_module import WADE

        # 检查CBAM是否在tasks命名空间中
        if not hasattr(tasks, 'CBAM'):
            print("[ERROR] CBAM未在tasks命名空间中")
            return False

        # 检查WADE是否在tasks命名空间中
        if not hasattr(tasks, 'WADE'):
            print("[ERROR] WADE未在tasks命名空间中")
            return False

        # 检查parse_model是否已patch
        if not hasattr(tasks.parse_model, '_custom_patched'):
            print("[ERROR] parse_model未包含自定义模块处理")
            return False

        # 尝试加载CBAM模型
        from ultralytics import YOLO
        import tempfile
        import os

        yaml_cbam = """
nc: 5
scales:
  n: [0.5, 0.25, 1024]

backbone:
  - [-1, 1, Conv, [64, 3, 2]]
  - [-1, 1, Conv, [128, 3, 2]]
  - [-1, 2, C3k2, [256, False, 0.25]]
  - [-1, 1, Conv, [256, 3, 2]]
  - [-1, 2, C3k2, [512, False, 0.25]]
  - [-1, 1, Conv, [512, 3, 2]]
  - [-1, 2, C3k2, [512, True]]
  - [-1, 1, Conv, [1024, 3, 2]]
  - [-1, 2, C3k2, [1024, True]]
  - [-1, 1, SPPF, [1024, 5]]

head:
  - [-1, 1, nn.Upsample, [None, 2, nearest]]
  - [[-1, 6], 1, Concat, [1]]
  - [-1, 2, C3k2, [512, False]]
  - [-1, 1, nn.Upsample, [None, 2, nearest]]
  - [[-1, 4], 1, Concat, [1]]
  - [-1, 2, C3k2, [256, False]]
  - [-1, 1, CBAM, []]
  - [-1, 1, Conv, [256, 3, 2]]
  - [[-1, 12], 1, Concat, [1]]
  - [-1, 2, C3k2, [512, False]]
  - [-1, 1, CBAM, []]
  - [-1, 1, Conv, [512, 3, 2]]
  - [[-1, 9], 1, Concat, [1]]
  - [-1, 2, C3k2, [1024, True]]
  - [-1, 1, CBAM, []]
  - [[16, 20, 24], 1, Detect, [nc]]
"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write(yaml_cbam)
            tmp_path = f.name

        try:
            model = YOLO(tmp_path)
            total_params = sum(p.numel() for p in model.model.parameters())
            print(f"[INFO] CBAM模型验证成功！参数量: {total_params:,}")
        finally:
            os.unlink(tmp_path)

        # 尝试加载WADE模型
        yaml_wade = """
nc: 5
scales:
  n: [0.5, 0.25, 1024]

backbone:
  - [-1, 1, Conv, [64, 3, 2]]
  - [-1, 1, Conv, [128, 3, 2]]
  - [-1, 2, C3k2, [256, False, 0.25]]
  - [-1, 1, Conv, [256, 3, 2]]
  - [-1, 2, C3k2, [512, False, 0.25]]
  - [-1, 1, Conv, [512, 3, 2]]
  - [-1, 2, C3k2, [512, True]]
  - [-1, 1, Conv, [1024, 3, 2]]
  - [-1, 2, C3k2, [1024, True]]
  - [-1, 1, SPPF, [1024, 5]]

head:
  - [-1, 1, nn.Upsample, [None, 2, nearest]]
  - [[-1, 6], 1, Concat, [1]]
  - [-1, 2, C3k2, [512, False]]
  - [-1, 1, nn.Upsample, [None, 2, nearest]]
  - [[-1, 4], 1, Concat, [1]]
  - [-1, 2, C3k2, [256, False]]
  - [-1, 1, WADE, []]
  - [-1, 1, Conv, [256, 3, 2]]
  - [[-1, 12], 1, Concat, [1]]
  - [-1, 2, C3k2, [512, False]]
  - [-1, 1, WADE, []]
  - [-1, 1, Conv, [512, 3, 2]]
  - [[-1, 9], 1, Concat, [1]]
  - [-1, 2, C3k2, [1024, True]]
  - [-1, 1, WADE, []]
  - [[16, 20, 24], 1, Detect, [nc]]
"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write(yaml_wade)
            tmp_path = f.name

        try:
            model = YOLO(tmp_path)
            total_params = sum(p.numel() for p in model.model.parameters())
            print(f"[INFO] WADE模型验证成功！参数量: {total_params:,}")
        finally:
            os.unlink(tmp_path)

        print("[INFO] 所有自定义模块验证通过！")
        return True

    except Exception as e:
        print(f"[ERROR] 验证失败: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    register_custom_modules()
    verify_registration()