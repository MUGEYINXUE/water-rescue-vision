"""
评估报告生成模块 - Markdown/PDF格式评估报告。

实现功能：
- 生成Markdown格式报告（P-R曲线图内嵌、指标表格、FPS测试结果）
- 生成PDF格式报告（Markdown→PDF转换）
- 指标精确到小数点后4位
"""

import logging
import os
from datetime import datetime
from typing import Dict, List, Optional

from .types import EvaluationResult

logger = logging.getLogger(__name__)

# 指标精度
METRICS_PRECISION = 4


class ReportGenerator:
    """评估报告生成器。

    支持生成Markdown和PDF格式的评估报告。

    Attributes:
        output_dir: 报告输出目录
    """

    def __init__(
        self,
        output_dir: str = "./eval_results",
    ) -> None:
        """初始化报告生成器。

        Args:
            output_dir: 报告输出目录
        """
        self.output_dir: str = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    @staticmethod
    def _format_value(value: Optional[float], precision: int = METRICS_PRECISION) -> str:
        """格式化指标值。

        None值显示为 N/A，否则精确到指定小数位。

        Args:
            value: 指标值
            precision: 小数位数

        Returns:
            格式化后的字符串
        """
        if value is None:
            return "N/A"
        return f"{value:.{precision}f}"

    def _generate_markdown_single(
        self,
        result: EvaluationResult,
    ) -> str:
        """生成单模型Markdown报告内容。

        Args:
            result: 评估结果

        Returns:
            Markdown格式报告字符串
        """
        lines: List[str] = []

        # 标题
        lines.append(f"# 评估报告 - {result.model_name}")
        lines.append("")
        lines.append(f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append("")

        # 概览
        lines.append("## 1. 评估概览")
        lines.append("")
        lines.append(f"| 指标 | 值 |")
        lines.append(f"|------|------|")
        lines.append(f"| 模型名称 | {result.model_name} |")
        lines.append(f"| 总检测数 | {result.total_detections} |")
        lines.append(f"| 总真值数 | {result.total_ground_truths} |")
        lines.append(f"| mAP@0.5 | {self._format_value(result.map_50.get('mAP'))} |")
        lines.append(f"| mAP@0.5:0.95 | {self._format_value(result.map_50_95.get('mAP'))} |")
        lines.append("")

        # 每类别指标
        lines.append("## 2. 各类别指标")
        lines.append("")
        lines.append("| 类别 | Precision | Recall | F1 | AP@0.5 | AP@0.5:0.95 |")
        lines.append("|------|-----------|--------|-----|--------|-------------|")

        for class_name in sorted(result.class_metrics.keys()):
            metrics = result.class_metrics[class_name]
            p = self._format_value(metrics.get("precision"))
            r = self._format_value(metrics.get("recall"))
            f1 = self._format_value(metrics.get("f1"))
            ap_50 = self._format_value(result.map_50.get(class_name))
            ap_50_95 = self._format_value(result.map_50_95.get(class_name))
            lines.append(f"| {class_name} | {p} | {r} | {f1} | {ap_50} | {ap_50_95} |")

        lines.append("")

        # P-R曲线
        lines.append("## 3. P-R曲线")
        lines.append("")
        for class_name, path in sorted(result.pr_curve_paths.items()):
            if path and os.path.exists(path):
                # 使用相对路径引用图片
                rel_path = os.path.relpath(path, self.output_dir)
                lines.append(f"### {class_name}")
                lines.append("")
                lines.append(f"![{class_name} P-R曲线]({rel_path})")
                lines.append("")
            else:
                lines.append(f"### {class_name}")
                lines.append("")
                lines.append("*P-R曲线未生成*")
                lines.append("")

        # FPS基准测试
        lines.append("## 4. FPS基准测试")
        lines.append("")
        if result.fps_result is not None:
            fps = result.fps_result
            lines.append("| 指标 | 值 |")
            lines.append("|------|------|")
            lines.append(f"| 硬件 | {fps.hardware_info} |")
            lines.append(f"| TensorRT版本 | {fps.tensorrt_version} |")
            lines.append(f"| 推理精度 | {fps.inference_precision} |")
            lines.append(f"| 总测试帧数 | {fps.total_frames} |")
            lines.append(f"| 总测试时间 | {self._format_value(fps.total_time_s, 2)} s |")
            lines.append(f"| 平均FPS | {self._format_value(fps.avg_fps, 2)} |")
            lines.append(f"| 最低FPS | {self._format_value(fps.min_fps, 2)} |")
            lines.append(f"| 最高FPS | {self._format_value(fps.max_fps, 2)} |")
            lines.append(f"| FPS标准差 | {self._format_value(fps.fps_std, 2)} |")
            lines.append(f"| FPS中位数 | {self._format_value(fps.median_fps, 2)} |")
            lines.append(f"| FPS P95 | {self._format_value(fps.p95_fps, 2)} |")
            lines.append(f"| FPS P99 | {self._format_value(fps.p99_fps, 2)} |")
            if fps.is_extended:
                lines.append(f"| 备注 | 延长测试（标准差过大） |")
        else:
            lines.append("*未执行FPS基准测试*")

        lines.append("")

        return "\n".join(lines)

    def _generate_markdown_comparison(
        self,
        model_results: Dict[str, EvaluationResult],
    ) -> str:
        """生成多模型对比Markdown报告内容。

        Args:
            model_results: 模型名 -> 评估结果的映射

        Returns:
            Markdown格式报告字符串
        """
        lines: List[str] = []

        # 标题
        lines.append("# 模型对比评估报告")
        lines.append("")
        lines.append(f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append("")

        model_names = list(model_results.keys())

        # mAP对比
        lines.append("## 1. mAP对比")
        lines.append("")
        header = "| 指标 |" + "|".join(model_names) + "|"
        separator = "|------|" + "|".join(["------" for _ in model_names]) + "|"
        lines.append(header)
        lines.append(separator)

        # mAP@0.5
        row = "| mAP@0.5 |"
        for name in model_names:
            val = self._format_value(model_results[name].map_50.get("mAP"))
            row += f" {val} |"
        lines.append(row)

        # mAP@0.5:0.95
        row = "| mAP@0.5:0.95 |"
        for name in model_names:
            val = self._format_value(model_results[name].map_50_95.get("mAP"))
            row += f" {val} |"
        lines.append(row)

        lines.append("")

        # 各类别指标对比
        all_classes: set = set()
        for result in model_results.values():
            all_classes.update(result.class_metrics.keys())

        for class_name in sorted(all_classes):
            lines.append(f"## {class_name} 对比")
            lines.append("")
            header = "| 指标 |" + "|".join(model_names) + "|"
            separator = "|------|" + "|".join(["------" for _ in model_names]) + "|"
            lines.append(header)
            lines.append(separator)

            for metric_name in ["precision", "recall", "f1"]:
                row = f"| {metric_name.capitalize()} |"
                for name in model_names:
                    metrics = model_results[name].class_metrics.get(class_name, {})
                    val = self._format_value(metrics.get(metric_name))
                    row += f" {val} |"
                lines.append(row)

            # AP@0.5
            row = "| AP@0.5 |"
            for name in model_names:
                val = self._format_value(model_results[name].map_50.get(class_name))
                row += f" {val} |"
            lines.append(row)

            # AP@0.5:0.95
            row = "| AP@0.5:0.95 |"
            for name in model_names:
                val = self._format_value(model_results[name].map_50_95.get(class_name))
                row += f" {val} |"
            lines.append(row)

            lines.append("")

        # FPS对比
        lines.append("## FPS对比")
        lines.append("")
        header = "| 指标 |" + "|".join(model_names) + "|"
        separator = "|------|" + "|".join(["------" for _ in model_names]) + "|"
        lines.append(header)
        lines.append(separator)

        for metric_key, metric_label in [
            ("avg_fps", "平均FPS"),
            ("min_fps", "最低FPS"),
            ("fps_std", "FPS标准差"),
            ("median_fps", "FPS中位数"),
        ]:
            row = f"| {metric_label} |"
            for name in model_names:
                fps = model_results[name].fps_result
                if fps is not None:
                    val = self._format_value(getattr(fps, metric_key, None), 2)
                else:
                    val = "N/A"
                row += f" {val} |"
            lines.append(row)

        lines.append("")

        return "\n".join(lines)

    def generate_report(
        self,
        results: List[EvaluationResult],
        output_name: str = "eval_report",
        fmt: str = "both",
    ) -> Dict[str, str]:
        """生成评估报告。

        Args:
            results: 评估结果列表
            output_name: 输出文件名（不含扩展名）
            fmt: 输出格式，"markdown"/"pdf"/"both"

        Returns:
            生成的文件路径字典 {"markdown": path, "pdf": path}
        """
        generated: Dict[str, str] = {}

        # 生成Markdown内容
        md_parts: List[str] = []
        for result in results:
            md_parts.append(self._generate_markdown_single(result))
            md_parts.append("")  # 空行分隔

        md_content = "\n".join(md_parts)

        # 保存Markdown
        if fmt in ("markdown", "both"):
            md_path = os.path.join(self.output_dir, f"{output_name}.md")
            with open(md_path, "w", encoding="utf-8") as f:
                f.write(md_content)
            generated["markdown"] = md_path
            logger.info("Markdown报告已生成: %s", md_path)

        # 生成PDF
        if fmt in ("pdf", "both"):
            pdf_path = self._markdown_to_pdf(md_content, output_name)
            if pdf_path:
                generated["pdf"] = pdf_path

        return generated

    def generate_comparison_report(
        self,
        model_results: Dict[str, EvaluationResult],
        output_name: str = "model_comparison_report",
        fmt: str = "both",
    ) -> Dict[str, str]:
        """生成多模型对比报告。

        Args:
            model_results: 模型名 -> 评估结果的映射
            output_name: 输出文件名
            fmt: 输出格式

        Returns:
            生成的文件路径字典
        """
        generated: Dict[str, str] = {}

        md_content = self._generate_markdown_comparison(model_results)

        # 保存Markdown
        if fmt in ("markdown", "both"):
            md_path = os.path.join(self.output_dir, f"{output_name}.md")
            with open(md_path, "w", encoding="utf-8") as f:
                f.write(md_content)
            generated["markdown"] = md_path
            logger.info("对比报告Markdown已生成: %s", md_path)

        # 生成PDF
        if fmt in ("pdf", "both"):
            pdf_path = self._markdown_to_pdf(md_content, output_name)
            if pdf_path:
                generated["pdf"] = pdf_path

        return generated

    def _markdown_to_pdf(
        self,
        md_content: str,
        output_name: str,
    ) -> Optional[str]:
        """将Markdown内容转换为PDF。

        优先使用pandoc，不可用时使用weasyprint或pdfkit。

        Args:
            md_content: Markdown内容
            output_name: 输出文件名

        Returns:
            PDF文件路径，转换失败返回 None
        """
        pdf_path = os.path.join(self.output_dir, f"{output_name}.pdf")

        # 方法1: 使用pandoc
        try:
            import subprocess
            result = subprocess.run(
                ["pandoc", "--version"],
                capture_output=True,
                timeout=5,
            )
            if result.returncode == 0:
                # 先保存临时Markdown文件
                temp_md = os.path.join(self.output_dir, f"{output_name}_temp.md")
                with open(temp_md, "w", encoding="utf-8") as f:
                    f.write(md_content)

                result = subprocess.run(
                    [
                        "pandoc",
                        temp_md,
                        "-o", pdf_path,
                        "--pdf-engine=xelatex",
                        "-V", "CJKmainfont=SimSun",
                        "-V", "geometry:margin=1in",
                    ],
                    capture_output=True,
                    timeout=60,
                )

                # 清理临时文件
                if os.path.exists(temp_md):
                    os.remove(temp_md)

                if result.returncode == 0 and os.path.exists(pdf_path):
                    logger.info("PDF报告已生成(pandoc): %s", pdf_path)
                    return pdf_path
                else:
                    logger.warning("pandoc转换失败: %s", result.stderr.decode())
        except (FileNotFoundError, subprocess.TimeoutExpired):
            logger.info("pandoc不可用，尝试其他方法")

        # 方法2: 使用weasyprint
        try:
            import markdown
            from weasyprint import HTML

            html_content = markdown.markdown(
                md_content,
                extensions=["tables", "fenced_code"],
            )
            # 添加CSS样式
            html_with_style = f"""
            <html>
            <head>
            <style>
                body {{ font-family: "SimSun", "Microsoft YaHei", sans-serif; margin: 40px; }}
                table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
                th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                th {{ background-color: #f2f2f2; }}
                h1 {{ color: #333; }}
                h2 {{ color: #555; }}
                img {{ max-width: 100%; }}
            </style>
            </head>
            <body>
            {html_content}
            </body>
            </html>
            """
            HTML(string=html_with_style).write_pdf(pdf_path)
            if os.path.exists(pdf_path):
                logger.info("PDF报告已生成(weasyprint): %s", pdf_path)
                return pdf_path
        except ImportError:
            logger.info("weasyprint不可用，尝试其他方法")
        except Exception as e:
            logger.warning("weasyprint转换失败: %s", e)

        # 方法3: 使用fpdf2（纯Python方案）
        try:
            from fpdf import FPDF

            pdf = FPDF()
            pdf.add_page()
            pdf.set_font("Helvetica", size=10)

            # 简化处理：将Markdown文本写入PDF
            for line in md_content.split("\n"):
                if line.startswith("# "):
                    pdf.set_font("Helvetica", "B", 16)
                    pdf.cell(0, 10, line[2:], ln=True)
                    pdf.set_font("Helvetica", size=10)
                elif line.startswith("## "):
                    pdf.set_font("Helvetica", "B", 13)
                    pdf.cell(0, 8, line[3:], ln=True)
                    pdf.set_font("Helvetica", size=10)
                elif line.startswith("|") and "---" not in line:
                    # 表格行
                    cells = [c.strip() for c in line.split("|")[1:-1]]
                    col_width = 180 / max(len(cells), 1)
                    for cell in cells:
                        pdf.cell(col_width, 7, cell, border=1)
                    pdf.ln()
                elif line.strip():
                    pdf.multi_cell(0, 6, line)

            pdf.output(pdf_path)
            if os.path.exists(pdf_path):
                logger.info("PDF报告已生成(fpdf2): %s", pdf_path)
                return pdf_path
        except ImportError:
            logger.info("fpdf2不可用")
        except Exception as e:
            logger.warning("fpdf2转换失败: %s", e)

        logger.warning(
            "PDF生成失败。请安装 pandoc、weasyprint 或 fpdf2 中的至少一个。"
            "Markdown报告仍可使用。"
        )
        return None