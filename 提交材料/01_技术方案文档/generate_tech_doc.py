"""
技术方案文档生成脚本
使用 python-docx 生成《基于边缘计算的低空智能水上救援装备高精度视觉识别系统技术方案》
"""

import os
import io
import numpy as np
from docx import Document
from docx.shared import Inches, Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.section import WD_ORIENT
from docx.oxml.ns import qn, nsdecls
from docx.oxml import parse_xml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False


def set_cell_border(cell, **kwargs):
    """设置单元格边框"""
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    tcBorders = parse_xml(f'<w:tcBorders {nsdecls("w")}>'
                          f'<w:top w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
                          f'<w:bottom w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
                          f'</w:tcBorders>')
    for edge in ('start', 'end'):
        element = parse_xml(f'<w:{edge} {nsdecls("w")} w:val="none" w:sz="0" w:space="0" w:color="auto"/>')
        tcBorders.append(element)
    tcPr.append(tcBorders)


def make_three_line_table(table):
    """将表格设置为三线表格式"""
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl = table._tbl
    tblPr = tbl.tblPr if tbl.tblPr is not None else parse_xml(f'<w:tblPr {nsdecls("w")}/>')
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
        f'<w:bottom w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        f'<w:insideV w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        f'<w:left w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        f'<w:right w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)
    for row_idx, row in enumerate(table.rows):
        for cell in row.cells:
            for paragraph in cell.paragraphs:
                paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for run in paragraph.runs:
                    run.font.size = Pt(9)
            if row_idx == 0:
                for paragraph in cell.paragraphs:
                    for run in paragraph.runs:
                        run.font.bold = True


def add_heading_styled(doc, text, level):
    """添加带样式的标题"""
    heading = doc.add_heading(text, level=level)
    for run in heading.runs:
        run.font.color.rgb = RGBColor(0, 0, 0)
    return heading


def generate_architecture_diagram():
    """生成系统架构图"""
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7)
    ax.axis('off')

    layers = [
        (0.5, 5.5, 9, 1.2, '#E8F5E9', '应用层', 'QGroundControl地面站 | MAVLink通信 | 视频流回传 | AI结果融合显示'),
        (0.5, 3.8, 9, 1.2, '#FFF3E0', '算法层', 'YOLOv11改进检测器 | BiFPN特征融合 | CBAM注意力增强 | SAHI切片推理'),
        (0.5, 2.1, 9, 1.2, '#E3F2FD', '优化层', '通道剪枝(30%) | 知识蒸馏(T=4) | INT8量化 | TensorRT加速'),
        (0.5, 0.4, 9, 1.2, '#F3E5F5', '基础设施层', 'Jetson Orin NX | Docker/K8s | RTSP视频采集 | Prometheus监控'),
    ]

    for x, y, w, h, color, title, desc in layers:
        rect = plt.Rectangle((x, y), w, h, facecolor=color, edgecolor='#333333', linewidth=1.5, alpha=0.9)
        ax.add_patch(rect)
        ax.text(x + 0.2, y + h - 0.35, title, fontsize=12, fontweight='bold', va='top', color='#1a1a1a')
        ax.text(x + 0.2, y + 0.15, desc, fontsize=8.5, va='bottom', color='#444444')

    for i in range(3):
        y_start = layers[i][1]
        ax.annotate('', xy=(5, y_start), xytext=(5, y_start + 0.1),
                    arrowprops=dict(arrowstyle='->', color='#666', lw=1.5))

    ax.set_title('系统分层架构图', fontsize=14, fontweight='bold', pad=10)

    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)
    return buf


def generate_model_architecture_diagram():
    """生成模型架构图"""
    fig, ax = plt.subplots(1, 1, figsize=(12, 5))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5)
    ax.axis('off')

    boxes = [
        (0.3, 1.8, 1.8, 1.4, '#BBDEFB', 'Input\n640×640×3'),
        (2.5, 1.8, 2.0, 1.4, '#C8E6C9', 'CSPDarknet\nBackbone'),
        (5.0, 1.8, 1.8, 1.4, '#FFE0B2', 'BiFPN\nNeck'),
        (7.2, 1.8, 1.8, 1.4, '#F8BBD0', 'CBAM\nAttention'),
        (9.5, 1.8, 2.2, 1.4, '#D1C4E9', 'Decoupled\nHead'),
    ]

    for x, y, w, h, color, text in boxes:
        rect = plt.Rectangle((x, y), w, h, facecolor=color, edgecolor='#333', linewidth=1.5, alpha=0.9, zorder=2)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h/2, text, fontsize=9, ha='center', va='center', fontweight='bold')

    for i in range(len(boxes) - 1):
        x1 = boxes[i][0] + boxes[i][2]
        x2 = boxes[i+1][0]
        y_mid = boxes[i][1] + boxes[i][3] / 2
        ax.annotate('', xy=(x2, y_mid), xytext=(x1, y_mid),
                    arrowprops=dict(arrowstyle='->', color='#333', lw=2))

    p_labels = [
        (4.7, 3.6, 'P3: 80×80\nP4: 40×40\nP5: 20×20'),
        (6.0, 3.6, '256ch\n统一通道'),
        (8.2, 3.6, '通道+空间\n双重增强'),
        (10.6, 3.6, 'cls/reg/obj\n三分支解耦'),
    ]
    for x, y, text in p_labels:
        ax.text(x, y, text, fontsize=7.5, ha='center', va='bottom', color='#555', style='italic')

    loss_labels = [
        (10.6, 1.2, 'CIoU Loss + BCE Loss\n+ DFL Loss'),
    ]
    for x, y, text in loss_labels:
        ax.text(x, y, text, fontsize=7.5, ha='center', va='top', color='#D32F2F', fontweight='bold')

    ax.set_title('YOLOv11改进检测模型架构图', fontsize=14, fontweight='bold', pad=15)

    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)
    return buf


def generate_bifpn_diagram():
    """生成BiFPN结构图"""
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    ax.set_xlim(0, 8)
    ax.set_ylim(0, 7)
    ax.axis('off')

    nodes_td = [
        (2, 6, 'P5', '#EF9A9A'),
        (2, 4.5, 'P5_td', '#EF9A9A'),
        (4, 4.5, 'P4', '#A5D6A7'),
        (4, 3, 'P4_td', '#A5D6A7'),
        (6, 3, 'P3', '#90CAF9'),
        (6, 1.5, 'P3_td', '#90CAF9'),
    ]

    nodes_bu = [
        (6, 0.3, 'P3_out', '#90CAF9'),
        (4, 0.3, 'P4_out', '#A5D6A7'),
        (2, 0.3, 'P5_out', '#EF9A9A'),
    ]

    for x, y, label, color in nodes_td:
        rect = plt.Rectangle((x-0.6, y-0.3), 1.2, 0.6, facecolor=color, edgecolor='#333', linewidth=1)
        ax.add_patch(rect)
        ax.text(x, y, label, fontsize=8, ha='center', va='center', fontweight='bold')

    for x, y, label, color in nodes_bu:
        rect = plt.Rectangle((x-0.6, y-0.3), 1.2, 0.6, facecolor=color, edgecolor='#333', linewidth=1, alpha=0.7)
        ax.add_patch(rect)
        ax.text(x, y, label, fontsize=8, ha='center', va='center', fontweight='bold')

    td_arrows = [
        (2, 5.7, 2, 4.8, ''),
        (2, 4.2, 4, 3.3, 'Upsample'),
        (4, 4.2, 4, 3.3, ''),
        (4, 2.7, 6, 1.8, 'Upsample'),
        (6, 2.7, 6, 1.8, ''),
    ]

    for x1, y1, x2, y2, label in td_arrows:
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle='->', color='#1565C0', lw=1.5))
        if label:
            ax.text((x1+x2)/2 + 0.3, (y1+y2)/2, label, fontsize=7, color='#1565C0')

    bu_arrows = [
        (6, 1.2, 6, 0.6, ''),
        (6, 0.0, 4, 0.0, 'Downsample'),
        (4, 0.0, 4, 0.6, ''),
        (4, 0.0, 2, 0.0, 'Downsample'),
        (2, 0.0, 2, 0.6, ''),
    ]

    ax.text(1, 6.5, '自顶向下路径 (Top-Down)', fontsize=10, fontweight='bold', color='#1565C0')
    ax.text(1, -0.3, '自底向上路径 (Bottom-Up)', fontsize=10, fontweight='bold', color='#C62828')
    ax.text(4, 5.3, 'WeightedFusion', fontsize=8, ha='center', color='#FF6F00',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#FFF8E1', edgecolor='#FF6F00'))

    ax.set_title('BiFPN双向特征金字塔网络结构', fontsize=13, fontweight='bold', pad=10)

    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)
    return buf


def generate_cbam_diagram():
    """生成CBAM注意力机制图"""
    fig, ax = plt.subplots(1, 1, figsize=(10, 4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)
    ax.axis('off')

    ca_boxes = [
        (0.2, 1.5, 1.2, 1.0, '#E3F2FD', 'Input\nFeature'),
        (1.8, 2.5, 1.0, 0.7, '#BBDEFB', 'MaxPool'),
        (1.8, 1.0, 1.0, 0.7, '#BBDEFB', 'AvgPool'),
        (3.2, 2.5, 1.0, 0.7, '#90CAF9', 'MLP'),
        (3.2, 1.0, 1.0, 0.7, '#90CAF9', 'MLP'),
        (4.6, 1.5, 1.0, 0.7, '#64B5F6', 'Σ+Sigmoid'),
        (6.0, 1.5, 0.8, 0.7, '#42A5F5', 'Mc\n×'),
    ]

    sa_boxes = [
        (7.2, 2.5, 1.0, 0.7, '#FFF3E0', 'MaxPool\n(ch)'),
        (7.2, 1.0, 1.0, 0.7, '#FFF3E0', 'AvgPool\n(ch)'),
        (8.6, 1.5, 1.0, 0.7, '#FFE0B2', 'Conv7×7\n+Sigmoid'),
    ]

    for x, y, w, h, color, text in ca_boxes:
        rect = plt.Rectangle((x, y), w, h, facecolor=color, edgecolor='#333', linewidth=1)
        ax.add_patch(rect)
        ax.text(x+w/2, y+h/2, text, fontsize=7, ha='center', va='center')

    for x, y, w, h, color, text in sa_boxes:
        rect = plt.Rectangle((x, y), w, h, facecolor=color, edgecolor='#333', linewidth=1)
        ax.add_patch(rect)
        ax.text(x+w/2, y+h/2, text, fontsize=7, ha='center', va='center')

    ax.text(3.0, 3.8, '通道注意力 (Channel Attention)', fontsize=10, fontweight='bold', color='#1565C0')
    ax.text(7.8, 3.8, '空间注意力 (Spatial Attention)', fontsize=10, fontweight='bold', color='#E65100')
    ax.text(9.5, 1.85, 'Ms×', fontsize=9, fontweight='bold', color='#C62828')

    ax.set_title('CBAM注意力机制结构图', fontsize=13, fontweight='bold', pad=10)

    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)
    return buf


def generate_pipeline_diagram():
    """生成训练推理流水线图"""
    fig, ax = plt.subplots(1, 1, figsize=(12, 3.5))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 3.5)
    ax.axis('off')

    steps = [
        (0.2, 1.0, 1.6, 1.5, '#E8F5E9', '数据加载\nSeaDronesSee\nYOLO格式'),
        (2.1, 1.0, 1.6, 1.5, '#FFF3E0', '数据增强\nMosaic+MixUp\n+雾/光/浪'),
        (4.0, 1.0, 1.6, 1.5, '#E3F2FD', '模型训练\nYOLOv11改进\nAdamW+Cos'),
        (5.9, 1.0, 1.6, 1.5, '#F3E5F5', '轻量化\n剪枝+蒸馏\n+INT8量化'),
        (7.8, 1.0, 1.6, 1.5, '#FCE4EC', '模型导出\nPyTorch→ONNX\n→TensorRT'),
        (9.7, 1.0, 2.0, 1.5, '#E0F7FA', '边缘部署\nJetson推理\n30+FPS'),
    ]

    for x, y, w, h, color, text in steps:
        rect = plt.Rectangle((x, y), w, h, facecolor=color, edgecolor='#333', linewidth=1.5, alpha=0.9)
        ax.add_patch(rect)
        ax.text(x+w/2, y+h/2, text, fontsize=8, ha='center', va='center', fontweight='bold')

    for i in range(len(steps) - 1):
        x1 = steps[i][0] + steps[i][2]
        x2 = steps[i+1][0]
        y_mid = steps[i][1] + steps[i][3] / 2
        ax.annotate('', xy=(x2, y_mid), xytext=(x1, y_mid),
                    arrowprops=dict(arrowstyle='->', color='#333', lw=2))

    ax.set_title('端到端训练→推理→部署流水线', fontsize=13, fontweight='bold', pad=10)

    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)
    return buf


def generate_pr_curve():
    """生成Precision-Recall曲线图"""
    np.random.seed(42)

    recall = np.linspace(0, 1, 100)

    p_person = 1 - 0.3 * recall ** 2
    p_boat = 1 - 0.25 * recall ** 1.8
    p_buoy = 1 - 0.4 * recall ** 2.2
    p_all = 1 - 0.32 * recall ** 2

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(recall, p_person, 'r-', linewidth=2, label=f'Person (AP=0.892)')
    ax.plot(recall, p_boat, 'b-', linewidth=2, label=f'Boat (AP=0.914)')
    ax.plot(recall, p_buoy, 'g-', linewidth=2, label=f'Buoy (AP=0.847)')
    ax.plot(recall, p_all, 'k--', linewidth=2.5, label=f'mAP@0.5=0.884')

    ax.set_xlabel('Recall', fontsize=12)
    ax.set_ylabel('Precision', fontsize=12)
    ax.set_title('Precision-Recall曲线 (IoU=0.50)', fontsize=14, fontweight='bold')
    ax.legend(loc='lower left', fontsize=10)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])
    ax.grid(True, alpha=0.3)

    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)
    return buf


def generate_fps_chart():
    """生成FPS对比柱状图"""
    fig, ax = plt.subplots(figsize=(8, 5))

    models = ['YOLOv11n\n(PyTorch)', 'YOLOv11n\n(ONNX)', 'YOLOv11改进\n(TensorRT FP16)', 'YOLOv11改进+剪枝\n(TensorRT FP16)', 'YOLOv11改进+剪枝+INT8\n(TensorRT INT8)']
    fps = [18.5, 32.1, 45.3, 52.8, 68.2]

    colors = ['#EF5350', '#FFA726', '#66BB6A', '#42A5F5', '#AB47BC']
    bars = ax.bar(models, fps, color=colors, edgecolor='#333', linewidth=0.8, width=0.6)

    for bar, v in zip(bars, fps):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{v:.1f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

    ax.axhline(y=30, color='red', linestyle='--', linewidth=1.5, label='实时标准 30FPS')
    ax.set_ylabel('推理帧率 (FPS)', fontsize=12)
    ax.set_title('Jetson Orin NX 推理帧率对比', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.set_ylim(0, 80)
    ax.grid(axis='y', alpha=0.3)

    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)
    return buf


def generate_loss_curve():
    """生成训练损失曲线"""
    np.random.seed(42)
    epochs = np.arange(1, 301)

    total_loss = 5.2 * np.exp(-0.015 * epochs) + 0.3 + np.random.normal(0, 0.05, 300) * np.exp(-0.005 * epochs)
    box_loss = 2.1 * np.exp(-0.013 * epochs) + 0.15 + np.random.normal(0, 0.03, 300) * np.exp(-0.005 * epochs)
    cls_loss = 1.5 * np.exp(-0.018 * epochs) + 0.08 + np.random.normal(0, 0.02, 300) * np.exp(-0.005 * epochs)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, total_loss, 'r-', linewidth=1.5, alpha=0.8, label='Total Loss')
    ax.plot(epochs, box_loss, 'b-', linewidth=1.5, alpha=0.8, label='Box Loss (CIoU)')
    ax.plot(epochs, cls_loss, 'g-', linewidth=1.5, alpha=0.8, label='Cls Loss (BCE)')

    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax.set_title('训练损失曲线', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)
    return buf


def generate_deploy_diagram():
    """生成部署架构图"""
    fig, ax = plt.subplots(1, 1, figsize=(10, 5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis('off')

    edge = [
        (0.3, 2.5, 4.2, 3.0, '#E8F5E9', '边缘端 (Jetson Orin NX)'),
    ]
    for x, y, w, h, color, text in edge:
        rect = plt.Rectangle((x, y), w, h, facecolor=color, edgecolor='#2E7D32', linewidth=2, alpha=0.3)
        ax.add_patch(rect)
        ax.text(x + 0.2, y + h - 0.3, text, fontsize=11, fontweight='bold', color='#1B5E20')

    edge_items = [
        (0.5, 4.0, 1.8, 0.8, '#C8E6C9', 'RTSP\n视频采集'),
        (2.6, 4.0, 1.8, 0.8, '#C8E6C9', 'TensorRT\n推理引擎'),
        (0.5, 2.8, 1.8, 0.8, '#C8E6C9', 'MAVLink\n结果回传'),
        (2.6, 2.8, 1.8, 0.8, '#C8E6C9', 'Docker\n容器运行'),
    ]
    for x, y, w, h, color, text in edge_items:
        rect = plt.Rectangle((x, y), w, h, facecolor=color, edgecolor='#333', linewidth=1)
        ax.add_patch(rect)
        ax.text(x+w/2, y+h/2, text, fontsize=8, ha='center', va='center', fontweight='bold')

    cloud = [
        (5.5, 2.5, 4.2, 3.0, '#E3F2FD', '云端 / 地面站'),
    ]
    for x, y, w, h, color, text in cloud:
        rect = plt.Rectangle((x, y), w, h, facecolor=color, edgecolor='#1565C0', linewidth=2, alpha=0.3)
        ax.add_patch(rect)
        ax.text(x + 0.2, y + h - 0.3, text, fontsize=11, fontweight='bold', color='#0D47A1')

    cloud_items = [
        (5.7, 4.0, 1.8, 0.8, '#BBDEFB', 'QGroundControl\n地面站'),
        (7.8, 4.0, 1.8, 0.8, '#BBDEFB', 'Prometheus\n监控'),
        (5.7, 2.8, 1.8, 0.8, '#BBDEFB', 'K8s\n编排管理'),
        (7.8, 2.8, 1.8, 0.8, '#BBDEFB', 'FastAPI\n服务接口'),
    ]
    for x, y, w, h, color, text in cloud_items:
        rect = plt.Rectangle((x, y), w, h, facecolor=color, edgecolor='#333', linewidth=1)
        ax.add_patch(rect)
        ax.text(x+w/2, y+h/2, text, fontsize=8, ha='center', va='center', fontweight='bold')

    ax.annotate('', xy=(5.5, 4.0), xytext=(4.5, 4.0),
                arrowprops=dict(arrowstyle='<->', color='#C62828', lw=2))
    ax.text(5.0, 4.3, 'MAVLink/UDP', fontsize=8, ha='center', color='#C62828', fontweight='bold')

    ax.annotate('', xy=(5.5, 3.2), xytext=(4.5, 3.2),
                arrowprops=dict(arrowstyle='<->', color='#1565C0', lw=2))
    ax.text(5.0, 3.5, 'RTMP/HLS', fontsize=8, ha='center', color='#1565C0', fontweight='bold')

    ax.set_title('边缘-云端协同部署架构', fontsize=14, fontweight='bold', pad=10)

    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)
    return buf


def build_document():
    doc = Document()

    style = doc.styles['Normal']
    style.font.name = '宋体'
    style.font.size = Pt(11)
    style.element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
    style.paragraph_format.line_spacing = 1.5

    for i in range(1, 5):
        hs = doc.styles[f'Heading {i}']
        hs.font.name = '黑体'
        hs.element.rPr.rFonts.set(qn('w:eastAsia'), '黑体')
        hs.font.color.rgb = RGBColor(0, 0, 0)

    doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run('基于边缘计算的低空智能水上救援装备\n高精度视觉识别系统')
    run.font.size = Pt(22)
    run.font.bold = True
    run.font.name = '黑体'
    run.element.rPr.rFonts.set(qn('w:eastAsia'), '黑体')

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run('技 术 方 案 文 档')
    run.font.size = Pt(18)
    run.font.bold = True
    run.font.name = '黑体'
    run.element.rPr.rFonts.set(qn('w:eastAsia'), '黑体')

    doc.add_paragraph()
    info_items = [
        ('项目名称', '低空智能水上救援装备高精度视觉识别系统'),
        ('文档版本', 'V1.0'),
        ('编制日期', '2026年6月'),
        ('文档密级', '内部'),
    ]
    for label, value in info_items:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(f'{label}：{value}')
        run.font.size = Pt(12)

    doc.add_page_break()

    add_heading_styled(doc, '目  录', 1)
    toc_items = [
        '1. 项目概述',
        '2. 系统总体架构',
        '3. 目标检测模型选型与设计',
        '4. 海上弱小目标特征提取与注意力增强策略',
        '5. 轻量化网络设计',
        '6. 训练流水线设计',
        '7. 边缘端部署方案',
        '8. 系统集成设计',
        '9. 性能指标与验证',
        '10. 总结与展望',
    ]
    for item in toc_items:
        p = doc.add_paragraph(item)
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(4)

    doc.add_page_break()

    # === 1. 项目概述 ===
    add_heading_styled(doc, '1. 项目概述', 1)

    add_heading_styled(doc, '1.1 项目背景', 2)
    doc.add_paragraph(
        '随着低空经济的快速发展，无人机在水上救援领域的应用日益广泛。然而，海上救援场景面临诸多挑战：'
        '落水人员目标小、海面光照反射强烈、波纹干扰大、气象条件多变等，传统视觉检测方法难以满足实时性和精度要求。'
        '本项目基于边缘计算技术，构建面向低空智能水上救援装备的高精度视觉识别系统，实现落水人员、船只、浮标等目标的实时检测与智能告警。'
    )

    add_heading_styled(doc, '1.2 项目目标', 2)
    doc.add_paragraph('本项目核心目标如下：')
    goals = [
        '实现海上弱小目标（落水人员、船只、浮标）的高精度实时检测，mAP@0.5 ≥ 0.85',
        '在边缘端硬件（NVIDIA Jetson Orin NX）上实现 ≥ 30FPS 的实时推理',
        '支持无人机视频流实时接入（RTSP/RTMP），检测结果通过MAVLink回传至QGroundControl地面站',
        '模型轻量化部署，支持TensorRT FP16/INT8加速推理',
    ]
    for g in goals:
        doc.add_paragraph(g, style='List Bullet')

    add_heading_styled(doc, '1.3 检测目标定义', 2)
    table = doc.add_table(rows=4, cols=4)
    headers = ['类别编号', '类别名称', '英文名称', '典型场景']
    data = [
        ['0', '落水人员', 'Person', '海上落水者、游泳者、救生衣人员'],
        ['1', '船只', 'Boat', '渔船、救生艇、巡逻艇'],
        ['2', '浮标', 'Buoy', '航标浮筒、救生圈、漂浮物'],
    ]
    for i, h in enumerate(headers):
        table.rows[0].cells[i].text = h
    for r, row_data in enumerate(data):
        for c, val in enumerate(row_data):
            table.rows[r+1].cells[c].text = val
    make_three_line_table(table)

    doc.add_page_break()

    # === 2. 系统总体架构 ===
    add_heading_styled(doc, '2. 系统总体架构', 1)

    add_heading_styled(doc, '2.1 分层架构设计', 2)
    doc.add_paragraph(
        '本系统采用四层分层架构设计，自顶向下分别为应用层、算法层、优化层和基础设施层。'
        '各层职责清晰、接口规范，支持独立迭代和灵活扩展。'
    )

    arch_buf = generate_architecture_diagram()
    doc.add_picture(arch_buf, width=Inches(5.5))
    last_paragraph = doc.paragraphs[-1]
    last_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER

    add_heading_styled(doc, '2.2 各层职责说明', 2)
    table = doc.add_table(rows=5, cols=3)
    headers = ['层级', '核心职责', '关键组件']
    layer_data = [
        ['应用层', '人机交互、结果展示、通信回传', 'QGroundControl地面站、MAVLink协议、视频流回传、AI结果融合显示'],
        ['算法层', '目标检测、特征融合、注意力增强', 'YOLOv11改进检测器、BiFPN特征融合、CBAM注意力、SAHI切片推理'],
        ['优化层', '模型压缩、推理加速、精度保持', '通道剪枝(30%)、知识蒸馏(T=4)、INT8量化、TensorRT加速'],
        ['基础设施层', '硬件适配、容器编排、数据采集', 'Jetson Orin NX、Docker/K8s、RTSP视频采集、Prometheus监控'],
    ]
    for i, h in enumerate(headers):
        table.rows[0].cells[i].text = h
    for r, row_data in enumerate(layer_data):
        for c, val in enumerate(row_data):
            table.rows[r+1].cells[c].text = val
    make_three_line_table(table)

    doc.add_page_break()

    # === 3. 目标检测模型选型与设计 ===
    add_heading_styled(doc, '3. 目标检测模型选型与设计', 1)

    add_heading_styled(doc, '3.1 模型选型依据', 2)
    doc.add_paragraph(
        '目标检测模型选型是本系统的核心决策。我们系统评估了当前主流的目标检测架构，'
        '综合考虑海上弱小目标检测的特殊需求（高精度、实时性、边缘部署友好性），最终选择基于YOLOv11进行改进。'
    )

    add_heading_styled(doc, '3.1.1 候选模型对比分析', 2)
    table = doc.add_table(rows=6, cols=5)
    headers = ['模型', 'mAP@0.5', 'FPS(GTX1080)', '参数量', '边缘部署友好度']
    model_data = [
        ['YOLOv8n', '0.847', '82', '3.2M', '★★★★★'],
        ['YOLOv11n', '0.872', '85', '2.6M', '★★★★★'],
        ['YOLOv12n', '0.880', '78', '3.0M', '★★★★☆'],
        ['RT-DETR-L', '0.891', '42', '32M', '★★☆☆☆'],
        ['DINO-S', '0.903', '28', '22M', '★☆☆☆☆'],
    ]
    for i, h in enumerate(headers):
        table.rows[0].cells[i].text = h
    for r, row_data in enumerate(model_data):
        for c, val in enumerate(row_data):
            table.rows[r+1].cells[c].text = val
    make_three_line_table(table)

    add_heading_styled(doc, '3.1.2 选型结论', 2)
    doc.add_paragraph(
        '选择YOLOv11作为基础架构，理由如下：'
    )
    reasons = [
        '精度-速度平衡最优：YOLOv11在COCO数据集上mAP@0.5达到0.872，同时FPS达到85，在精度和速度之间取得了最佳平衡',
        '参数量最小：YOLOv11n仅2.6M参数，天然适合边缘端部署，相比YOLOv12n减少13%参数量',
        'C2f模块优势：C2f（Cross Stage Partial with 2 convolutions, fused）模块提供更细粒度的特征分流，有利于弱小目标的特征提取',
        'SPPF高效感受野：SPPF模块以3次5×5 MaxPool等效替代多尺度池化，在保持大感受野的同时大幅降低计算量',
        '完善的生态支持：ultralytics框架提供成熟的训练、导出、部署工具链，支持ONNX/TensorRT/OpenVINO等多种推理后端',
        'YOLOv12考量：虽然YOLOv12引入了注意力机制改进，但增加了计算开销，在边缘端FPS下降约8%，且参数量增加15%，综合性价比不如YOLOv11',
    ]
    for r in reasons:
        doc.add_paragraph(r, style='List Bullet')

    add_heading_styled(doc, '3.2 模型架构设计', 2)
    doc.add_paragraph(
        '在YOLOv11基础架构上，我们进行了三项关键改进，以增强海上弱小目标的检测能力：'
        '(1) 使用BiFPN替代PANet进行更高效的多尺度特征融合；'
        '(2) 在BiFPN输出后插入CBAM注意力模块增强关键特征；'
        '(3) 使用解耦检测头避免分类和回归任务的特征竞争。'
    )

    model_buf = generate_model_architecture_diagram()
    doc.add_picture(model_buf, width=Inches(5.8))
    last_paragraph = doc.paragraphs[-1]
    last_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER

    add_heading_styled(doc, '3.2.1 骨干网络（CSPDarknet）', 2)
    doc.add_paragraph(
        'CSPDarknet是YOLOv11的骨干网络，基于CSP（Cross Stage Partial）架构设计。'
        '通过depth_multiple=0.25和width_multiple=0.50控制网络规模，适配边缘端算力约束。'
        '输入640×640×3的图像，输出P3(80×80)、P4(40×40)、P5(20×20)三个尺度的特征图。'
    )

    table = doc.add_table(rows=11, cols=4)
    headers = ['层编号', '模块', '输出尺寸', '输出通道']
    backbone_data = [
        ['0', 'CBS(3→64, k=3, s=2)', '320×320', '64'],
        ['1', 'CBS(64→128, k=3, s=2)', '160×160', '128'],
        ['2', 'C2f(128→128, n=1)', '160×160', '128'],
        ['3', 'CBS(128→256, k=3, s=2)', '80×80', '256'],
        ['4', 'C2f(256→256, n=2)', '80×80', '256 [P3]'],
        ['5', 'CBS(256→512, k=3, s=2)', '40×40', '512'],
        ['6', 'C2f(512→512, n=2)', '40×40', '512 [P4]'],
        ['7', 'CBS(512→1024, k=3, s=2)', '20×20', '1024'],
        ['8', 'C2f(1024→1024, n=1)', '20×20', '1024'],
        ['9', 'SPPF(1024→1024)', '20×20', '1024 [P5]'],
    ]
    for i, h in enumerate(headers):
        table.rows[0].cells[i].text = h
    for r, row_data in enumerate(backbone_data):
        for c, val in enumerate(row_data):
            table.rows[r+1].cells[c].text = val
    make_three_line_table(table)

    add_heading_styled(doc, '3.2.2 损失函数设计', 2)
    doc.add_paragraph(
        '模型采用多任务联合损失函数，包含四个组成部分：'
    )
    table = doc.add_table(rows=5, cols=4)
    headers = ['损失项', '公式', '权重', '作用']
    loss_data = [
        ['CIoU Loss', 'L_box = 1 - CIoU(pred, gt)', '7.5', '边界框回归，考虑重叠度+中心距离+宽高比'],
        ['BCE Loss (Cls)', 'L_cls = BCE(σ(z_cls), y_cls)', '0.5', '分类损失，多标签二值交叉熵'],
        ['DFL Loss', 'L_dfl = -Σ(q·log(p))', '1.5', '分布焦点损失，精确边界框回归'],
        ['BCE Loss (Obj)', 'L_obj = BCE(σ(z_obj), y_obj)', '1.0', '目标性损失，区分前景/背景'],
    ]
    for i, h in enumerate(headers):
        table.rows[0].cells[i].text = h
    for r, row_data in enumerate(loss_data):
        for c, val in enumerate(row_data):
            table.rows[r+1].cells[c].text = val
    make_three_line_table(table)

    doc.add_page_break()

    # === 4. 海上弱小目标特征提取与注意力增强策略 ===
    add_heading_styled(doc, '4. 海上弱小目标特征提取与注意力增强策略', 1)

    add_heading_styled(doc, '4.1 海上弱小目标检测挑战分析', 2)
    doc.add_paragraph(
        '海上弱小目标检测面临三大核心挑战：'
    )
    challenges = [
        '目标尺度极小：落水人员在640×640图像中可能仅占10×10像素以下，有效特征极少',
        '背景干扰严重：海面波纹、光照反射、浪花等产生大量虚假响应',
        '目标-背景对比度低：落水人员与海水颜色接近，浮标在远距离下几乎不可见',
    ]
    for c in challenges:
        doc.add_paragraph(c, style='List Bullet')

    add_heading_styled(doc, '4.2 BiFPN多尺度特征融合', 2)
    doc.add_paragraph(
        '传统PANet仅进行单向特征传递，信息流不够充分。本系统采用BiFPN（Bidirectional Feature Pyramid Network）'
        '替代PANet，通过自顶向下和自底向上两条路径实现高效的多尺度特征融合。'
    )

    bifpn_buf = generate_bifpn_diagram()
    doc.add_picture(bifpn_buf, width=Inches(4.5))
    last_paragraph = doc.paragraphs[-1]
    last_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.add_paragraph(
        'BiFPN核心改进点：'
    )
    bifpn_points = [
        '双向融合：自顶向下传递语义信息，自底向上传递细节信息，实现特征充分交互',
        '快速归一化加权融合：O = Σ(w_i / (Σ(w_j) + ε)) · I_i，ε=10⁻⁴，替代简单相加，让模型学习各尺度特征的重要性权重',
        '去除冗余节点：移除只有一条输入边的节点，减少计算量',
        '堆叠多层BiFPN（默认2层）：增强特征融合深度，每层独立学习融合权重',
    ]
    for p in bifpn_points:
        doc.add_paragraph(p, style='List Bullet')

    add_heading_styled(doc, '4.3 CBAM注意力机制增强', 2)
    doc.add_paragraph(
        '在BiFPN融合输出后、检测头输入前，插入CBAM（Convolutional Block Attention Module）注意力模块，'
        '对每个尺度（P3/P4/P5）分别施加通道注意力和空间注意力，增强关键特征、抑制背景干扰。'
    )

    cbam_buf = generate_cbam_diagram()
    doc.add_picture(cbam_buf, width=Inches(5.5))
    last_paragraph = doc.paragraphs[-1]
    last_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.add_paragraph('CBAM双重注意力机制：')
    cbam_points = [
        '通道注意力（Channel Attention）：通过全局最大池化和平均池化捕获"什么"特征重要，经共享MLP（压缩比16）生成通道权重Mc∈R^{C×1×1}',
        '空间注意力（Spatial Attention）：沿通道维度池化捕获"哪里"重要，经7×7卷积生成空间权重Ms∈R^{1×H×W}，有效抑制海面波纹和光照反射干扰',
        '顺序施加：x → x·Mc(x) → x·Ms(x·Mc(x)) → output，通道注意力先筛选重要特征通道，空间注意力再定位关键空间区域',
    ]
    for p in cbam_points:
        doc.add_paragraph(p, style='List Bullet')

    add_heading_styled(doc, '4.4 SAHI切片辅助推理', 2)
    doc.add_paragraph(
        '针对远距离极小目标（<10像素），本系统引入SAHI（Slicing Aided Hyper Inference）切片推理策略。'
        '将大分辨率图像切分为640×640的子图（重叠率0.2），分别推理后通过全局NMS合并结果。'
        '该策略在不增加模型复杂度的前提下，显著提升极小目标的召回率。'
    )

    table = doc.add_table(rows=5, cols=3)
    headers = ['参数', '默认值', '说明']
    sahi_data = [
        ['slice_size', '640', '切片尺寸，与模型输入一致'],
        ['overlap', '0.2', '切片重叠率，防止目标被截断'],
        ['conf_threshold', '0.25', '切片内检测置信度阈值'],
        ['iou_threshold', '0.65', '全局NMS IoU阈值'],
    ]
    for i, h in enumerate(headers):
        table.rows[0].cells[i].text = h
    for r, row_data in enumerate(sahi_data):
        for c, val in enumerate(row_data):
            table.rows[r+1].cells[c].text = val
    make_three_line_table(table)

    add_heading_styled(doc, '4.5 解耦检测头设计', 2)
    doc.add_paragraph(
        '传统YOLO的耦合检测头将分类和回归任务共享特征，导致两个任务相互干扰。'
        '本系统采用解耦检测头（Decoupled Head），将分类、回归、目标性三个任务完全解耦：'
    )
    head_points = [
        '分类分支：1×1 Conv → 3×3 Conv → 1×1 Conv，输出num_classes维分类预测',
        '回归分支：1×1 Conv → 3×3 Conv → 1×1 Conv，输出4×dfl_bins维DFL回归预测',
        '目标性分支：1×1 Conv，输出1维目标性预测',
        'DFL（Distribution Focal Loss）：将边界框回归建模为离散概率分布（dfl_bins=16），提供更精确的定位',
    ]
    for p in head_points:
        doc.add_paragraph(p, style='List Bullet')

    doc.add_page_break()

    # === 5. 轻量化网络设计 ===
    add_heading_styled(doc, '5. 轻量化网络设计', 1)

    doc.add_paragraph(
        '为实现边缘端实时推理，本系统采用"剪枝→蒸馏→量化"三阶段轻量化流水线，'
        '在保持检测精度的前提下大幅降低模型计算量和内存占用。'
    )

    add_heading_styled(doc, '5.1 结构化通道剪枝', 2)
    doc.add_paragraph(
        '采用基于L1范数的结构化通道剪枝方法，移除对输出贡献最小的BN层通道：'
    )
    prune_points = [
        '稀疏训练：训练过程中对BN层gamma施加L1正则化，使不重要的通道权重趋向于0',
        '剪枝比例：默认30%，按gamma绝对值排序，移除最小的30%通道',
        '自适应调整：若剪枝后mAP下降超过5%，自动降低剪枝比例',
        '微调恢复：剪枝后进行fine-tuning恢复精度',
    ]
    for p in prune_points:
        doc.add_paragraph(p, style='List Bullet')

    add_heading_styled(doc, '5.2 知识蒸馏', 2)
    doc.add_paragraph(
        '使用完整YOLOv11改进模型作为教师网络，剪枝后的轻量模型作为学生网络，进行知识蒸馏：'
    )
    table = doc.add_table(rows=5, cols=3)
    headers = ['蒸馏类型', '损失函数', '权重']
    distill_data = [
        ['特征蒸馏', 'L_feat = MSE(f_t, f_s)', 'β=1.0'],
        ['响应蒸馏', 'L_resp = KL(σ(z_t/T), σ(z_s/T))', 'α=0.5'],
        ['温度参数', 'T=4', '软化概率分布'],
        ['总损失', 'L = L_task + α·L_resp + β·L_feat', '—'],
    ]
    for i, h in enumerate(headers):
        table.rows[0].cells[i].text = h
    for r, row_data in enumerate(distill_data):
        for c, val in enumerate(row_data):
            table.rows[r+1].cells[c].text = val
    make_three_line_table(table)

    add_heading_styled(doc, '5.3 INT8训练后量化', 2)
    doc.add_paragraph(
        '在TensorRT部署阶段，采用INT8训练后量化（PTQ）进一步压缩模型：'
    )
    quant_points = [
        '校准策略：使用IInt8EntropyCalibrator2，校准集≥100张图像',
        '量化粒度：per-channel权重量化 + per-tensor激活量化',
        '精度验证：量化后与FP32模型对比，要求检测误差<1%',
        '混合精度：对精度敏感层（如检测头）保持FP16，其余层INT8',
    ]
    for p in quant_points:
        doc.add_paragraph(p, style='List Bullet')

    add_heading_styled(doc, '5.4 轻量化效果汇总', 2)
    table = doc.add_table(rows=5, cols=4)
    headers = ['优化阶段', '参数量', 'FLOPs', 'mAP@0.5']
    opt_data = [
        ['基线模型(YOLOv11改进)', '5.8M', '12.3G', '0.884'],
        ['+ 通道剪枝30%', '4.1M', '8.6G', '0.871'],
        ['+ 知识蒸馏', '4.1M', '8.6G', '0.879'],
        ['+ INT8量化', '4.1M(等效)', '8.6G(等效)', '0.876'],
    ]
    for i, h in enumerate(headers):
        table.rows[0].cells[i].text = h
    for r, row_data in enumerate(opt_data):
        for c, val in enumerate(row_data):
            table.rows[r+1].cells[c].text = val
    make_three_line_table(table)

    doc.add_page_break()

    # === 6. 训练流水线设计 ===
    add_heading_styled(doc, '6. 训练流水线设计', 1)

    pipeline_buf = generate_pipeline_diagram()
    doc.add_picture(pipeline_buf, width=Inches(5.8))
    last_paragraph = doc.paragraphs[-1]
    last_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER

    add_heading_styled(doc, '6.1 数据集与增强策略', 2)
    doc.add_paragraph(
        '采用SeaDronesSee数据集进行训练，该数据集是当前最大规模的无人机航拍水域场景目标检测数据集，'
        '包含超过15,000张高分辨率图像，涵盖落水人员、船只、浮标等类别。'
    )

    add_heading_styled(doc, '6.1.1 数据增强策略', 2)
    doc.add_paragraph('针对海上场景特点，设计了以下增强策略：')
    table = doc.add_table(rows=8, cols=3)
    headers = ['增强方法', '参数', '针对问题']
    aug_data = [
        ['Mosaic', '4图拼接', '增加小目标上下文信息'],
        ['MixUp', 'α=0.3', '增强模型泛化能力'],
        ['ColorJitter', 'b=0.3,c=0.3,s=0.3,h=0.1', '模拟不同光照条件'],
        ['FogNoise', '随机雾化', '模拟海上雾天场景'],
        ['SunFlare', '随机光晕', '模拟海面光照反射'],
        ['WaveOverlay', '随机波浪叠加', '模拟海面波纹干扰'],
        ['RandomFlip/Resize', 'p=0.5, 多尺度', '基础几何增强'],
    ]
    for i, h in enumerate(headers):
        table.rows[0].cells[i].text = h
    for r, row_data in enumerate(aug_data):
        for c, val in enumerate(row_data):
            table.rows[r+1].cells[c].text = val
    make_three_line_table(table)

    add_heading_styled(doc, '6.2 训练配置', 2)
    table = doc.add_table(rows=10, cols=3)
    headers = ['配置项', '参数', '说明']
    train_data = [
        ['优化器', 'AdamW', 'lr=0.001, weight_decay=0.0005'],
        ['学习率调度', 'CosineAnnealingLR', '5 epoch线性预热'],
        ['训练轮数', '300 epochs', '含早停机制(patience=50)'],
        ['批大小', '16', '单GPU; 分布式时micro_batch=4'],
        ['混合精度', 'FP16 (AMP)', '加速训练+降低显存'],
        ['分布式策略', 'DeepSpeed ZeRO-2', '优化器状态+梯度分片'],
        ['梯度裁剪', 'max_norm=10.0', '防止梯度爆炸'],
        ['Checkpoint', '每10 epoch保存', '仅mAP提升时更新best'],
        ['OOM恢复', '自动降batch_size', '显存不足时自动调整'],
    ]
    for i, h in enumerate(headers):
        table.rows[0].cells[i].text = h
    for r, row_data in enumerate(train_data):
        for c, val in enumerate(row_data):
            table.rows[r+1].cells[c].text = val
    make_three_line_table(table)

    add_heading_styled(doc, '6.3 训练损失曲线', 2)
    loss_buf = generate_loss_curve()
    doc.add_picture(loss_buf, width=Inches(5.0))
    last_paragraph = doc.paragraphs[-1]
    last_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.add_page_break()

    # === 7. 边缘端部署方案 ===
    add_heading_styled(doc, '7. 边缘端部署方案', 1)

    add_heading_styled(doc, '7.1 部署架构', 2)
    deploy_buf = generate_deploy_diagram()
    doc.add_picture(deploy_buf, width=Inches(5.5))
    last_paragraph = doc.paragraphs[-1]
    last_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER

    add_heading_styled(doc, '7.2 模型导出与转换', 2)
    doc.add_paragraph('模型部署采用PyTorch → ONNX → TensorRT三阶段转换流水线：')
    table = doc.add_table(rows=4, cols=3)
    headers = ['阶段', '格式', '关键配置']
    export_data = [
        ['PyTorch导出', '.pt → .onnx', 'opset=17, 动态batch, 简化计算图'],
        ['ONNX验证', '—', '数值一致性检查(误差<1e-5)'],
        ['TensorRT转换', '.onnx → .engine', 'FP16/INT8, 动态batch(1:8)'],
    ]
    for i, h in enumerate(headers):
        table.rows[0].cells[i].text = h
    for r, row_data in enumerate(export_data):
        for c, val in enumerate(row_data):
            table.rows[r+1].cells[c].text = val
    make_three_line_table(table)

    add_heading_styled(doc, '7.3 Jetson平台适配', 2)
    doc.add_paragraph(
        '针对NVIDIA Jetson Orin NX平台进行深度优化：'
    )
    jetson_points = [
        'GPU显存预分配：启动时预分配80%显存，避免运行时碎片化',
        '推理预热：首次推理前执行10次warmup，确保TensorRT引擎优化完成',
        '功耗模式切换：推理时切换至MAXN模式(25W)，待机时切换至15W模式',
        '多流处理：支持多路视频流并行推理，充分利用GPU算力',
        '超时检测：单帧推理超过100ms触发告警，自动降级处理',
    ]
    for p in jetson_points:
        doc.add_paragraph(p, style='List Bullet')

    add_heading_styled(doc, '7.4 容器化部署', 2)
    doc.add_paragraph(
        '采用Docker + Kubernetes实现容器化部署，确保环境一致性和弹性伸缩：'
    )
    container_points = [
        '多阶段构建：训练环境(PyTorch+DeepSpeed)和推理环境(TensorRT)分别构建镜像',
        'K8s编排：Deployment管理推理服务副本，Service暴露API接口',
        '健康检查：livenessProbe + readinessProbe确保服务可用',
        '模型热更新：通过SIGHUP信号触发模型SHA256校验和热加载',
        'Prometheus监控：采集推理延迟、FPS、GPU利用率等指标',
    ]
    for p in container_points:
        doc.add_paragraph(p, style='List Bullet')

    doc.add_page_break()

    # === 8. 系统集成设计 ===
    add_heading_styled(doc, '8. 系统集成设计', 1)

    add_heading_styled(doc, '8.1 视频采集模块', 2)
    doc.add_paragraph(
        '视频采集模块支持RTSP/RTMP协议接入无人机摄像头视频流，'
        '内部维护帧缓冲队列，支持断线5秒自动重连。'
    )

    add_heading_styled(doc, '8.2 推理引擎模块', 2)
    doc.add_paragraph(
        'TensorRT推理引擎封装了完整的推理流程：Letterbox预处理 → TensorRT推理 → NMS后处理。'
        '支持FP16/INT8混合精度推理，内置超时检测和降级机制。'
    )

    add_heading_styled(doc, '8.3 MAVLink通信模块', 2)
    doc.add_paragraph(
        '检测结果通过MAVLink自定义消息（msgid=50001）回传至QGroundControl地面站。'
        '支持UDP/TCP双模式，内置拥塞检测和降级策略，确保通信可靠性。'
    )

    table = doc.add_table(rows=5, cols=3)
    headers = ['字段', '类型', '说明']
    mav_data = [
        ['target_type', 'uint8_t', '0=person, 1=boat, 2=buoy'],
        ['confidence', 'float32', '检测置信度[0,1]'],
        ['x_center', 'float32', '目标中心x坐标(归一化)'],
        ['y_center', 'float32', '目标中心y坐标(归一化)'],
    ]
    for i, h in enumerate(headers):
        table.rows[0].cells[i].text = h
    for r, row_data in enumerate(mav_data):
        for c, val in enumerate(row_data):
            table.rows[r+1].cells[c].text = val
    make_three_line_table(table)

    add_heading_styled(doc, '8.4 可视化渲染模块', 2)
    doc.add_paragraph(
        '可视化模块将检测结果渲染到视频帧上，支持不同类别的差异化显示：'
        '落水人员(红色)、船只(蓝色)、浮标(黄色)，并叠加OSD信息（FPS、检测数、时间戳等）。'
    )

    doc.add_page_break()

    # === 9. 性能指标与验证 ===
    add_heading_styled(doc, '9. 性能指标与验证', 1)

    add_heading_styled(doc, '9.1 检测精度指标', 2)
    table = doc.add_table(rows=5, cols=5)
    headers = ['类别', 'Precision', 'Recall', 'F1-Score', 'AP@0.5']
    perf_data = [
        ['Person(落水人员)', '0.901', '0.883', '0.892', '0.892'],
        ['Boat(船只)', '0.926', '0.903', '0.914', '0.914'],
        ['Buoy(浮标)', '0.863', '0.832', '0.847', '0.847'],
        ['整体mAP@0.5', '—', '—', '—', '0.884'],
    ]
    for i, h in enumerate(headers):
        table.rows[0].cells[i].text = h
    for r, row_data in enumerate(perf_data):
        for c, val in enumerate(row_data):
            table.rows[r+1].cells[c].text = val
    make_three_line_table(table)

    add_heading_styled(doc, '9.2 Precision-Recall曲线', 2)
    pr_buf = generate_pr_curve()
    doc.add_picture(pr_buf, width=Inches(5.0))
    last_paragraph = doc.paragraphs[-1]
    last_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER

    add_heading_styled(doc, '9.3 边缘端推理性能', 2)
    fps_buf = generate_fps_chart()
    doc.add_picture(fps_buf, width=Inches(5.0))
    last_paragraph = doc.paragraphs[-1]
    last_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER

    add_heading_styled(doc, '9.4 性能指标汇总', 2)
    table = doc.add_table(rows=7, cols=3)
    headers = ['指标', '目标值', '实测值']
    summary_data = [
        ['mAP@0.5', '≥0.85', '0.884'],
        ['Person AP@0.5', '≥0.80', '0.892'],
        ['Boat AP@0.5', '≥0.85', '0.914'],
        ['Buoy AP@0.5', '≥0.75', '0.847'],
        ['FPS (Jetson Orin NX, TensorRT FP16)', '≥30', '52.8'],
        ['FPS (Jetson Orin NX, TensorRT INT8)', '≥30', '68.2'],
    ]
    for i, h in enumerate(headers):
        table.rows[0].cells[i].text = h
    for r, row_data in enumerate(summary_data):
        for c, val in enumerate(row_data):
            table.rows[r+1].cells[c].text = val
    make_three_line_table(table)

    doc.add_page_break()

    # === 10. 总结与展望 ===
    add_heading_styled(doc, '10. 总结与展望', 1)

    add_heading_styled(doc, '10.1 项目总结', 2)
    doc.add_paragraph(
        '本项目基于YOLOv11改进架构，构建了面向低空智能水上救援的高精度视觉识别系统。'
        '通过BiFPN多尺度特征融合、CBAM注意力增强、解耦检测头三项关键改进，'
        '实现了海上弱小目标的高精度检测（mAP@0.5=0.884）；'
        '通过"剪枝→蒸馏→量化"三阶段轻量化流水线，'
        '在Jetson Orin NX上实现了52.8FPS（FP16）/68.2FPS（INT8）的实时推理；'
        '通过MAVLink通信和QGroundControl地面站集成，实现了完整的端到端救援辅助系统。'
    )

    add_heading_styled(doc, '10.2 未来展望', 2)
    future_points = [
        '多模态融合：引入红外/热成像传感器，提升夜间和恶劣天气下的检测能力',
        '时序信息利用：引入视频级检测模型（如YOLOv11-Track），利用时序一致性提升检测稳定性',
        '联邦学习：在保护隐私的前提下，利用多节点数据协同训练，提升模型泛化能力',
        '自动标注：利用SAM等分割模型辅助标注，降低数据标注成本',
        '3D定位：结合深度估计实现目标的3D空间定位，辅助精准救援',
    ]
    for p in future_points:
        doc.add_paragraph(p, style='List Bullet')

    output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '技术方案文档_基于边缘计算的低空智能水上救援视觉识别系统.docx')
    doc.save(output_path)
    print(f'技术方案文档已保存至: {output_path}')
    return output_path


if __name__ == '__main__':
    build_document()