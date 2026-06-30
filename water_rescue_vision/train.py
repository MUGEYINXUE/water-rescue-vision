"""
Water Rescue Vision - 训练入口脚本

支持单GPU和分布式训练（DeepSpeed ZeRO-2 / DDP）。
使用 accelerate + DeepSpeed 进行分布式训练，AdamW优化器。

用法:
    # 单卡训练
    python train.py --data-root /path/to/dataset

    # 分布式训练（通过脚本启动）
    bash scripts/train_distributed.sh 4

    # 恢复训练
    python train.py --data-root /path/to/dataset --resume runs/train/best_latest.pt
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist
import torch.optim as optim
import yaml

# 添加项目根目录到sys.path
PROJECT_ROOT = Path(__file__).parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="Water Rescue Vision - 训练入口",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # 配置文件
    parser.add_argument(
        "--model-config",
        type=str,
        default="configs/model_config.yaml",
        help="模型配置文件路径",
    )
    parser.add_argument(
        "--train-config",
        type=str,
        default="configs/train_config.yaml",
        help="训练配置文件路径",
    )
    parser.add_argument(
        "--deepspeed-config",
        type=str,
        default="configs/deepspeed_config.json",
        help="DeepSpeed配置文件路径",
    )

    # 数据路径
    parser.add_argument(
        "--data-root",
        type=str,
        default="YOUR_DATA_ROOT_HERE",
        help="数据集根目录路径",
    )

    # 训练参数（覆盖配置文件）
    parser.add_argument("--epochs", type=int, default=None, help="训练轮数")
    parser.add_argument("--batch-size", type=int, default=None, help="批大小")
    parser.add_argument("--lr", type=float, default=None, help="学习率")
    parser.add_argument(
        "--resume", type=str, default=None, help="恢复训练的检查点路径"
    )

    # 分布式参数
    parser.add_argument(
        "--distributed", action="store_true", help="启用分布式训练"
    )
    parser.add_argument("--backend", type=str, default="nccl", help="分布式后端")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")

    # 知识蒸馏
    parser.add_argument(
        "--teacher-model",
        type=str,
        default=None,
        help="教师模型路径（用于知识蒸馏）",
    )

    return parser.parse_args()


def load_config(config_path: str) -> dict:
    """加载YAML配置文件

    Args:
        config_path: 配置文件路径

    Returns:
        配置字典
    """
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def setup_distributed(backend: str = "nccl"):
    """初始化分布式训练环境

    Args:
        backend: 分布式后端，默认nccl

    Returns:
        (rank, world_size, local_rank) 元组
    """
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
    else:
        print("[WARNING] 未检测到分布式环境变量，将以单GPU模式运行")
        return 0, 1, 0

    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend=backend, rank=rank, world_size=world_size)

    return rank, world_size, local_rank


def set_seed(seed: int):
    """设置随机种子

    Args:
        seed: 随机种子值
    """
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def build_model(
    model_cfg: dict,
    device: torch.device,
    samples_per_class: list = None,
) -> torch.nn.Module:
    """构建检测模型

    Args:
        model_cfg: 模型配置字典
        device: 计算设备
        samples_per_class: 各类别样本数列表，用于ClassAwareLoss

    Returns:
        模型实例
    """
    from models.detector.yolo_v11 import YOLOv11WaterRescue

    opt_cfg = model_cfg.get("optimization", {})
    loss_weights_cfg = model_cfg.get("model", {}).get("loss_weights", {})
    input_size = model_cfg.get("model", {}).get("input_size", 640)

    model = YOLOv11WaterRescue(
        num_classes=model_cfg.get("classes", {}).get("num_classes", 5),
        depth_multiple=model_cfg.get("model", {}).get("depth_multiple", 0.50),
        width_multiple=model_cfg.get("model", {}).get("width_multiple", 0.75),
        use_auto_anchor=opt_cfg.get("auto_anchor", {}).get("enabled", True),
        use_class_aware_loss=opt_cfg.get("class_aware_loss", {}).get("enabled", True),
        samples_per_class=samples_per_class,
        class_aware_beta=opt_cfg.get("class_aware_loss", {}).get("beta", 0.9999),
        class_aware_focal_gamma=opt_cfg.get("class_aware_loss", {}).get("focal_gamma", 2.0),
        class_aware_mode=opt_cfg.get("class_aware_loss", {}).get("mode", "dynamic"),
        # 第二轮优化：从配置读取损失权重
        box_weight=loss_weights_cfg.get("box_weight", 12.0),
        cls_weight=loss_weights_cfg.get("cls_weight", 1.0),
        dfl_weight=loss_weights_cfg.get("dfl_weight", 2.0),
        obj_weight=loss_weights_cfg.get("obj_weight", 1.0),
        # 第二轮优化：从配置读取输入分辨率
        input_size=input_size,
    )
    model = model.to(device)
    return model


def build_optimizer(model: torch.nn.Module, train_cfg: dict) -> optim.Optimizer:
    """构建优化器

    Args:
        model: 模型
        train_cfg: 训练配置

    Returns:
        AdamW优化器
    """
    opt_cfg = train_cfg.get("optimizer", {})
    lr = opt_cfg.get("lr", 0.001)
    weight_decay = opt_cfg.get("weight_decay", 0.0005)
    betas = opt_cfg.get("betas", [0.9, 0.999])

    # 对bias和BN参数不使用weight_decay
    param_groups = []
    decay_params = []
    no_decay_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "bias" in name or "bn" in name or "norm" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]

    optimizer = optim.AdamW(param_groups, lr=lr, betas=tuple(betas))
    return optimizer


def build_scheduler(optimizer: optim.Optimizer, train_cfg: dict) -> object:
    """构建学习率调度器（含Warmup）

    前warmup_epochs个epoch线性预热 1e-5→1e-3，
    之后使用CosineAnnealingLR。

    Args:
        optimizer: 优化器
        train_cfg: 训练配置

    Returns:
        LinearWarmupScheduler实例
    """
    from models.trainer.trainer import LinearWarmupScheduler

    sched_cfg = train_cfg.get("scheduler", {})
    warmup_cfg = train_cfg.get("warmup", {})
    epochs = train_cfg.get("training", {}).get("epochs", 300)

    warmup_epochs = warmup_cfg.get("epochs", 5)
    start_lr = warmup_cfg.get("start_lr", 1e-5)
    target_lr = train_cfg.get("optimizer", {}).get("lr", 1e-3)
    eta_min = sched_cfg.get("eta_min", 1e-5)

    # 主调度器：CosineAnnealingLR
    main_scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs - warmup_epochs,
        eta_min=eta_min,
    )

    # 包装为Warmup调度器
    scheduler = LinearWarmupScheduler(
        optimizer=optimizer,
        warmup_epochs=warmup_epochs,
        start_lr=start_lr,
        target_lr=target_lr,
        main_scheduler=main_scheduler,
    )

    return scheduler


def build_datasets(train_cfg: dict, data_root: str):
    """构建训练和验证数据集

    Args:
        train_cfg: 训练配置
        data_root: 数据集根目录

    Returns:
        (train_dataset, val_dataset) 元组
    """
    from datasets.sea_drones_see import SeaDronesSeeDataset
    from datasets.transforms import TrainTransform, ValTransform

    img_size = train_cfg.get("dataset", {}).get("input_size", 640)
    aug_cfg = train_cfg.get("augmentation", {})

    # 训练集
    train_transform = TrainTransform(
        img_size=img_size,
        enable_mosaic=aug_cfg.get("mosaic", True),
        enable_mixup=aug_cfg.get("mixup", True),
        mosaic_prob=aug_cfg.get("mosaic_prob", 1.0),
        mixup_prob=aug_cfg.get("mixup_prob", 0.15),
        fog_noise_prob=aug_cfg.get("fog_noise_prob", 0.2),
        sun_flare_prob=aug_cfg.get("sun_flare_prob", 0.15),
        wave_overlay_prob=aug_cfg.get("wave_overlay_prob", 0.1),
    )

    train_dataset = SeaDronesSeeDataset(
        data_root=data_root,
        split="train",
        img_size=img_size,
        transform=train_transform,
        cache=train_cfg.get("data", {}).get("cache", False),
    )

    # 验证集
    val_transform = ValTransform(img_size=img_size)
    val_dataset = SeaDronesSeeDataset(
        data_root=data_root,
        split="val",
        img_size=img_size,
        transform=val_transform,
        cache=False,
    )

    return train_dataset, val_dataset


def build_dataloaders(
    train_dataset,
    val_dataset,
    train_cfg: dict,
    distributed: bool = False,
    rank: int = 0,
    world_size: int = 1,
):
    """构建DataLoader

    Args:
        train_dataset: 训练数据集
        val_dataset: 验证数据集
        train_cfg: 训练配置
        distributed: 是否分布式
        rank: 当前进程rank
        world_size: 总进程数

    Returns:
        (train_loader, val_loader) 元组
    """
    from datasets.collate import build_dataloader

    training_cfg = train_cfg.get("training", {})
    batch_size = training_cfg.get("batch_size", 16)
    num_workers = training_cfg.get("num_workers", 8)
    pin_memory = training_cfg.get("pin_memory", True)
    seed = training_cfg.get("seed", 42)

    train_loader = build_dataloader(
        dataset=train_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=True,
        pin_memory=pin_memory,
        drop_last=True,
        distributed=distributed,
        rank=rank,
        world_size=world_size,
        seed=seed,
    )

    val_loader = build_dataloader(
        dataset=val_dataset,
        batch_size=batch_size,
        num_workers=min(num_workers, 2),  # 验证集减少worker数量
        shuffle=False,
        pin_memory=pin_memory,
        drop_last=False,
        distributed=distributed,
        rank=rank,
        world_size=world_size,
        seed=seed,
    )

    return train_loader, val_loader


def main():
    """训练主函数"""
    args = parse_args()

    # 加载配置
    model_cfg = load_config(args.model_config)
    train_cfg = load_config(args.train_config)

    # 合并配置
    config = {**model_cfg, **train_cfg}

    # 数据路径：命令行参数 > 配置文件 > 默认值
    data_root = args.data_root
    if data_root == "YOUR_DATA_ROOT_HERE":
        data_root = train_cfg.get("data", {}).get("data_root", "YOUR_DATA_ROOT_HERE")

    if data_root == "YOUR_DATA_ROOT_HERE":
        logger.error(
            "数据集路径未设置！请通过以下方式之一指定：\n"
            "  1. 命令行参数: --data-root /path/to/dataset\n"
            "  2. 环境变量: DATA_ROOT=/path/to/dataset\n"
            "  3. 配置文件: configs/train_config.yaml 中 data.data_root"
        )
        sys.exit(1)

    # 命令行参数覆盖配置
    if args.epochs is not None:
        config.setdefault("training", {})["epochs"] = args.epochs
    if args.batch_size is not None:
        config.setdefault("training", {})["batch_size"] = args.batch_size
    if args.lr is not None:
        config.setdefault("optimizer", {})["lr"] = args.lr

    # 初始化分布式
    rank, world_size, local_rank = 0, 1, 0
    if args.distributed:
        rank, world_size, local_rank = setup_distributed(args.backend)

    # 设置随机种子
    set_seed(args.seed)

    # 设备
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    # 打印训练信息
    if rank == 0:
        logger.info("=" * 60)
        logger.info("Water Rescue Vision - Training")
        logger.info("=" * 60)
        logger.info(f"Data root: {data_root}")
        logger.info(f"Epochs: {config.get('training', {}).get('epochs', 300)}")
        logger.info(f"Batch size: {config.get('training', {}).get('batch_size', 16)}")
        logger.info(f"Learning rate: {config.get('optimizer', {}).get('lr', 0.001)}")
        logger.info(f"Distributed: {args.distributed}")
        logger.info(f"World size: {world_size}")
        logger.info(f"Device: {device}")
        logger.info(f"Mixed precision: {config.get('training', {}).get('mixed_precision', True)}")
        logger.info("=" * 60)

    # 构建数据集
    if rank == 0:
        logger.info("[INFO] 构建数据集...")
    train_dataset, val_dataset = build_datasets(config, data_root)

    # 统计类别分布（用于ClassAwareLoss）
    from models.detector.config import NUM_CLASSES
    samples_per_class = [0] * NUM_CLASSES
    if rank == 0:
        logger.info("[INFO] 统计类别分布...")
        for idx in range(len(train_dataset)):
            ann = train_dataset._load_annotations(idx)
            for a in ann:
                cls_id = int(a[0])
                if 0 <= cls_id < NUM_CLASSES:
                    samples_per_class[cls_id] += 1
        logger.info(f"[INFO] 类别分布: {dict(zip(range(NUM_CLASSES), samples_per_class))}")

    # AutoAnchor: 生成自适应锚框
    auto_anchor_cfg = config.get("auto_anchor", {})
    if auto_anchor_cfg.get("enabled", True) and rank == 0:
        from models.detector.auto_anchor import AutoAnchor

        logger.info("[INFO] 运行AutoAnchor生成自适应锚框...")
        # 从训练集标注中提取目标宽高
        annotations_wh = AutoAnchor.load_annotations_from_dataset(
            str(Path(data_root) / "labels" / "train"),
            img_size=config.get("dataset", {}).get("input_size", 640),
        )
        if len(annotations_wh) > 0:
            anchor_gen = AutoAnchor(
                num_anchors=auto_anchor_cfg.get("num_anchors", 9),
                img_size=config.get("dataset", {}).get("input_size", 640),
            )
            custom_anchors = anchor_gen.auto_anchor(
                annotations_wh,
                kmeans_iter=auto_anchor_cfg.get("kmeans_iter", 1000),
                ga_generations=auto_anchor_cfg.get("genetic_generations", 1000),
            )
            logger.info(f"[INFO] AutoAnchor完成，锚框: {custom_anchors.tolist()}")
        else:
            logger.warning("[WARNING] 未找到标注数据，跳过AutoAnchor")

    # 构建DataLoader
    if rank == 0:
        logger.info("[INFO] 构建DataLoader...")
    train_loader, val_loader = build_dataloaders(
        train_dataset, val_dataset, config,
        distributed=args.distributed,
        rank=rank,
        world_size=world_size,
    )

    # 构建模型（传递samples_per_class用于ClassAwareLoss）
    if rank == 0:
        logger.info("[INFO] 构建模型...")
    model = build_model(config, device, samples_per_class=samples_per_class)

    # 加载COCO预训练权重（迁移学习 - 第二轮优化关键步骤）
    pretrained_path = Path(PROJECT_ROOT).parent / "yolo11n.pt"
    if pretrained_path.exists():
        if rank == 0:
            logger.info(f"[INFO] 加载COCO预训练权重: {pretrained_path}")
        model.load_pretrained(str(pretrained_path))
    else:
        if rank == 0:
            logger.warning(f"[WARNING] 未找到预训练权重: {pretrained_path}，将从零训练")

    # 分布式包装
    if args.distributed and world_size > 1:
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=config.get("distributed", {}).get(
                "find_unused_parameters", False
            ),
        )

    # 构建优化器
    if rank == 0:
        logger.info("[INFO] 构建优化器...")
    optimizer = build_optimizer(model, config)

    # 构建调度器
    if rank == 0:
        logger.info("[INFO] 构建学习率调度器...")
    scheduler = build_scheduler(optimizer, config)

    # 构建训练器
    from models.trainer.trainer import Trainer

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        config=config,
        device=device,
    )

    # 开始训练
    if args.resume:
        if rank == 0:
            logger.info(f"[INFO] 恢复训练: {args.resume}")
        result = trainer.resume_train(checkpoint_path=args.resume)
    else:
        result = trainer.train()

    # 打印结果
    if rank == 0:
        logger.info("=" * 60)
        logger.info("训练结果")
        logger.info("=" * 60)
        logger.info(f"Best mAP@0.5: {result.get('best_mAP', 0.0):.4f}")
        logger.info(f"Total epochs: {result.get('total_epochs', 0)}")
        logger.info(f"Elapsed: {result.get('elapsed_hours', 0.0):.2f} hours")

        # 生成训练报告
        trainer.generate_training_report()

    # 清理分布式
    if args.distributed and dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
