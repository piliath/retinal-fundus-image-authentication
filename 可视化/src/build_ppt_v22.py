r"""
Unified Master Builder for the 29-slide 16:9 editable PPTX deck (Chapters 1 + 2 complete):
  C:\Users\lidi1\Desktop\计算机视觉\大作业\汇报PPT_v6_第1至2章定稿.pptx

Slide Map (29 slides):
  P1      封面
  P2      小组分工
  P3      目录
  P4      第 1 章分隔页（1 任务背景与数据清洗）
  P5-P11  第 1 章正文（1.1 任务背景/数据集/划分 + 1.2 数据体检/去重/边缘伪影/正圆清洗）
  P12     第 2 章分隔页（2 全局图像特征路线）
  P13     2.1 小节分隔页（2.1 传统全局特征）
  P14-P21 2.1 正文 8 页（全部去掉右上角小节标）
  P22     2.1 阶段成绩汇总（AA Benchmark 风格双库柱状图）
  P23     2.2 小节分隔页（2.2 深度全局特征）
  P24-P28 2.2 正文 5 页（基线热图 / CLAHE+ROI / PCA去共性原理(正负同框) / k值影响 / 四步正向叠加）
  P29     2.2 全局图像特征路线小结（AA Benchmark 风格 2.1+2.2 累积双库柱状图）
"""
import os
import sys
import json
from pptx import Presentation
from pptx.util import Inches
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

PROJECT_DIR = r"C:\Users\lidi1\Desktop\计算机视觉\大作业\project"
sys.path.insert(0, os.path.join(PROJECT_DIR, "src"))

from build_ppt_v1 import (
    C_WHITE, C_INK, C_BODY, C_MUTED, C_RULE, C_BLUE, C_RED, C_GREEN, C_AMBER, C_GOLD_LINE,
    asset, set_slide_bg, add_rule, add_box, add_oval, add_line,
    add_arrow_right, add_text, add_header, add_page_num, add_conclusion,
)
from build_ppt_v4 import add_chapter_divider, add_booktabs_table

OUT_PPTX = r"C:\Users\lidi1\Desktop\计算机视觉\大作业\汇报PPT_v22_最终提交版.pptx"
C_VIOLET = RGBColor(0x6B, 0x4C, 0x9A)
C_TEAL   = RGBColor(0x0E, 0x8A, 0x91)
C_ORANGE = RGBColor(0xD1, 0x6A, 0x47)
C_SIFT   = RGBColor(0xC9, 0x8A, 0x2E)


def add_subsection_divider(prs, blank, num_str: str, title: str, preview_imgs, page_num: int, show_arrow: bool = False):
    """Minimalist pure-white sub-section divider: crisp left title (no filler subtitle) + 2 right visual previews."""
    s = prs.slides.add_slide(blank)
    set_slide_bg(s)
    add_text(s, 1.05, 2.74, 1.60, 0.96, num_str, size=50, bold=True, color=C_BLUE, valign=MSO_ANCHOR.MIDDLE)
    add_text(s, 2.70, 2.82, 4.15, 0.80, title, size=30, bold=True, color=C_INK, valign=MSO_ANCHOR.MIDDLE)
    add_rule(s, 1.05, 3.88, 5.55, 0.015, C_RULE)

    # Right visual foreshadowing: 2 clean representative figures from this section (no captions/chrome)
    if len(preview_imgs) == 2:
        img_w = 2.24
        iy = 2.58
        if show_arrow:
            s.shapes.add_picture(asset(preview_imgs[0]), Inches(7.18), Inches(iy), width=Inches(img_w))
            add_arrow_right(s, 9.60, iy + img_w * 0.5 - 0.10, 0.36, 0.20, color=C_MUTED)
            s.shapes.add_picture(asset(preview_imgs[1]), Inches(10.14), Inches(iy), width=Inches(img_w))
        else:
            s.shapes.add_picture(asset(preview_imgs[0]), Inches(7.38), Inches(iy), width=Inches(img_w))
            s.shapes.add_picture(asset(preview_imgs[1]), Inches(10.02), Inches(iy), width=Inches(img_w))

    add_page_num(s, page_num)
    return s


def build_v14():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.500)
    blank = prs.slide_layouts[6]

    p8_md5 = json.load(open(asset("p8_md5.json"), encoding="utf-8"))
    md5_p06 = p8_md5["P06_2.jpg"]
    md5_p33 = p8_md5["P33_1.jpg"]

    # ================================================================
    # P1: 封面
    # ================================================================
    s1 = prs.slides.add_slide(blank)
    set_slide_bg(s1)
    add_text(s1, 0.96, 2.28, 6.20, 1.80, "基于眼底视网膜图像的\n身份认证", size=42, bold=True,
             color=C_INK, line_spacing=1.24)
    add_text(s1, 0.96, 5.15, 6.20, 0.95,
             "李镝、陈其名、商汉唐、谢承伯、陈锦骁\n2026 年 12 月",
             size=14.0, color=C_MUTED, line_spacing=1.70)
    s1.shapes.add_picture(asset("cover_eye.png"), Inches(7.52), Inches(1.06), width=Inches(5.20))

    # ================================================================
    # P2: 小组分工
    # ================================================================
    s2 = prs.slides.add_slide(blank)
    set_slide_bg(s2)
    add_header(s2, "小组分工")
    rows_s2 = [
        ("成员", "负责模块", "主要工作"),
        ("李镝", "数据清洗（1.2）\n深度学习关键点（3.3）",
         "数据体检去重与正圆清洗；SuperRetina 复现与旋转微调；两阶段级联与阈值标定；全组整合与 PPT 制作"),
        ("陈其名", "传统全局特征（2.1）",
         "六种传统全局特征对比；血管增强与预处理改进；HOG 平移匹配、自动视盘定位及结构消融"),
        ("商汉唐", "深度全局特征（2.2）\n血管结构关键点（3.2）",
         "ResNet50 热力图诊断、CLAHE 视盘裁剪与 PCA 去共性；血管骨架提取、极坐标描述子与两点 RANSAC 匹配"),
        ("谢承伯", "深度全局特征（2.2）",
         "多种预训练深度全局特征方法横向对比与基线评估"),
        ("陈锦骁", "通用局部关键点（3.1）",
         "SIFT 特征提取与四种匹配策略对比；绿通道 CLAHE 增强、自适应圆形掩码与 RANSAC 几何验证"),
    ]
    add_booktabs_table(
        s2, 0.72, 1.54, 11.89, 4.90, rows_s2,
        col_widths=[1.35, 2.75, 7.79], row_heights=[0.58] + [0.86] * 5,
        font_size=12.2, align_cols=[PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.LEFT],
    )
    add_page_num(s2, 2)

    # ================================================================
    # P3: 目录
    # ================================================================
    s3 = prs.slides.add_slide(blank)
    set_slide_bg(s3)
    add_header(s3, "目录")
    chapters = [
        ("1", "任务背景与数据清洗", "1.1  任务背景与数据集\n1.2  数据清洗流程"),
        ("2", "全局图像特征路线", "2.1  传统全局特征\n2.2  深度全局特征"),
        ("3", "局部关键点路线", "3.1  通用局部关键点 (SIFT)\n3.2  血管结构关键点\n3.3  深度学习关键点 (SuperRetina)"),
        ("4", "全景对比与总结", "4.1  多路线对比    4.2  两阶段级联\n4.3  阈值权衡        4.4  选型与总结"),
    ]
    for (num, title, subs), (bx, by) in zip(chapters, [(0.92, 1.68), (7.02, 1.68), (0.92, 4.30), (7.02, 4.30)]):
        add_rule(s3, bx, by, 5.20, 0.016, C_BLUE)
        add_text(s3, bx, by + 0.18, 0.72, 0.78, num, size=36, bold=True, color=C_BLUE, valign=MSO_ANCHOR.MIDDLE)
        add_text(s3, bx + 0.78, by + 0.28, 4.40, 0.50, title, size=20, bold=True, color=C_INK, valign=MSO_ANCHOR.MIDDLE)
        add_text(s3, bx + 0.78, by + 0.92, 4.40, 0.92, subs, size=14, color=C_BODY, line_spacing=1.65)
    add_page_num(s3, 3)

    # ================================================================
    # P4: 第 1 章分隔页
    # ================================================================
    add_chapter_divider(prs, blank, "1", "任务背景与数据清洗",
                        ["1.1  任务背景与数据集", "1.2  数据清洗流程"], page_num=4)

    # ================================================================
    # P5: 1.1 小节分隔页
    # ================================================================
    add_subsection_divider(prs, blank, "1.1", "任务背景与数据集",
                           ["p5_vistel_rgb.png", "p5_fire_S.png"], page_num=5, show_arrow=False)

    # ================================================================
    # P6-P8: 1.1 正文 (Locked verified slides)
    # ================================================================
    # P6: 1.1 任务背景
    s5 = prs.slides.add_slide(blank)
    set_slide_bg(s5)
    add_header(s5, "1.1 任务背景")
    py = 1.56
    for idx, (head, body) in enumerate([
        ("唯一性", "视网膜血管分支拓扑因人而异，同卵双胞胎亦不相同"),
        ("防伪性", "血管位于眼球内部深处，难以被复制或伪造"),
        ("稳定性", "成年后结构基本恒定，适用于高保密身份认证"),
    ]):
        add_text(s5, 0.72, py, 4.85, 0.36, head, size=15, bold=True, color=C_INK)
        add_text(s5, 0.72, py + 0.40, 4.85, 0.56, body, size=12.5, color=C_BODY, line_spacing=1.40)
        if idx < 2:
            add_rule(s5, 0.72, py + 1.08, 3.80, 0.010, C_RULE)
        py += 1.28
    add_conclusion(s5, 0.72, 5.62, 4.95, 0.90,
                   "视网膜血管拓扑稳定且唯一，\n适合高安全等级的身份认证任务。", color=C_RED, size=15.5)
    img_x, img_y, img_s = 6.24, 1.44, 4.84
    s5.shapes.add_picture(asset("p4_anatomy_eye_white.png"), Inches(img_x), Inches(img_y), width=Inches(img_s))
    lm = json.load(open(asset("p4_landmarks_crop.json"), encoding="utf-8"))
    o, fv, vs = lm["optic"], lm["fovea"], lm["vessel"]
    od_x, od_y = img_x + o["x0"] * img_s, img_y + o["y0"] * img_s
    od_w, od_h = (o["x1"] - o["x0"]) * img_s, (o["y1"] - o["y0"]) * img_s
    add_box(s5, od_x, od_y, od_w, od_h, fill_color=None, line_color=RGBColor(0xFF, 0xD5, 0x4F), line_pt=2.0)
    add_line(s5, od_x + od_w * 0.5, od_y, 6.72, 1.62, color=C_AMBER, width_pt=1.4)
    add_text(s5, 6.24, 1.24, 1.15, 0.34, "视盘", size=13, bold=True, color=C_AMBER)
    fx, fy = img_x + fv["x"] * img_s, img_y + fv["y"] * img_s
    add_oval(s5, fx - 0.13, fy - 0.13, 0.26, 0.26, line_color=RGBColor(0x00, 0xE5, 0xFF), line_pt=2.0)
    add_line(s5, fx + 0.13, fy, 11.40, fy, color=C_BLUE, width_pt=1.4)
    add_text(s5, 11.48, fy - 0.18, 1.40, 0.36, "黄斑中心凹", size=13, bold=True, color=C_BLUE)
    vx, vy = img_x + vs["x"] * img_s, img_y + vs["y"] * img_s
    add_oval(s5, vx - 0.15, vy - 0.15, 0.30, 0.30, line_color=RGBColor(0x69, 0xF0, 0xAE), line_pt=2.0)
    add_line(s5, vx + 0.15, vy - 0.04, 11.40, 2.22, color=C_GREEN, width_pt=1.4)
    add_text(s5, 11.48, 2.04, 1.55, 0.36, "视网膜血管树", size=13, bold=True, color=C_GREEN)
    add_page_num(s5, 6)

    # P7: 1.1 数据集概况
    s6 = prs.slides.add_slide(blank)
    set_slide_bg(s6)
    add_header(s6, "1.1 数据集概况")
    add_text(s6, 0.72, 1.22, 2.00, 0.34, "FIRE", size=15, bold=True, color=C_BLUE)
    for idx, (fn, cap) in enumerate([("p5_fire_S.png", "S · 高重叠 (71)"),
                                     ("p5_fire_P.png", "P · 大位移 (49)"),
                                     ("p5_fire_A.png", "A · 病变 (14)")]):
        ix = 0.72 + idx * 1.92
        s6.shapes.add_picture(asset(fn), Inches(ix), Inches(1.62), width=Inches(1.74))
        add_text(s6, ix, 3.44, 1.74, 0.30, cap, size=11, color=C_BODY, align=PP_ALIGN.CENTER)
    add_text(s6, 6.95, 1.22, 2.00, 0.34, "Vistel", size=15, bold=True, color=C_BLUE)
    for idx, (fn, cap) in enumerate([("p5_vistel_rgb.png", "彩照"),
                                     ("p5_vistel_vessel.png", "血管概率图"),
                                     ("p5_vistel_odf.png", "视盘与黄斑标注")]):
        ix = 6.95 + idx * 1.92
        s6.shapes.add_picture(asset(fn), Inches(ix), Inches(1.62), width=Inches(1.74))
        add_text(s6, ix, 3.44, 1.74, 0.30, cap, size=11, color=C_BODY, align=PP_ALIGN.CENTER)
    add_booktabs_table(
        s6, 0.72, 4.24, 11.89, 2.10,
        [("数据集", "原始规模", "分辨率", "眼数", "附带标注", "主要特点"),
         ("FIRE", "268 文件 / 134 对", "2912 × 2912", "41 眼（39 人）", "FOV 掩码、控制点", "大位移、病变、跨对复图"),
         ("Vistel", "198 张", "1810~2070（6 种）", "40 眼（20 人）", "血管概率图、视盘/黄斑", "色偏、眼球偏移、多分辨率")],
        col_widths=[1.05, 1.90, 1.90, 1.85, 2.40, 2.79], row_heights=[0.54, 0.78, 0.78],
        font_size=12.0, align_cols=[PP_ALIGN.LEFT] * 6,
    )
    add_page_num(s6, 7)

    # P8: 1.1 数据划分
    s7 = prs.slides.add_slide(blank)
    set_slide_bg(s7)
    add_header(s7, "1.1 数据划分")
    add_text(s7, 0.72, 1.26, 4.10, 0.34, "原始数据", size=12.5, bold=True, color=C_MUTED)
    add_text(s7, 6.28, 1.26, 2.40, 0.34, "Query（待测集）", size=12.5, bold=True, color=C_BLUE)
    add_text(s7, 9.10, 1.26, 3.50, 0.34, "Gallery（注册底库）", size=12.5, bold=True, color=C_GREEN)

    add_text(s7, 0.72, 1.72, 4.40, 0.36, "Vistel　40 眼 · 198 张", size=15, bold=True, color=C_INK)
    for vi, (fn, lbl) in enumerate([("p6_v_0.png", "*_0"), ("p6_v_1.png", "*_1"), ("p6_v_2.png", "*_2"), ("p6_v_3.png", "*_3")]):
        vx = 0.72 + vi * 0.96
        s7.shapes.add_picture(asset(fn), Inches(vx), Inches(2.22), width=Inches(0.84))
        add_text(s7, vx, 3.10, 0.84, 0.28, lbl, size=10.5, bold=(vi == 0), color=C_BLUE if vi == 0 else C_MUTED, align=PP_ALIGN.CENTER)
    add_text(s7, 4.56, 2.46, 0.36, 0.36, "…", size=16, bold=True, color=C_MUTED, align=PP_ALIGN.CENTER)
    add_arrow_right(s7, 5.18, 2.54, 0.66, 0.24, color=C_MUTED)
    add_text(s7, 5.04, 2.84, 0.94, 0.30, "按编号拆分", size=10, color=C_MUTED, align=PP_ALIGN.CENTER)
    s7.shapes.add_picture(asset("p6_v_0.png"), Inches(6.28), Inches(2.22), width=Inches(0.84))
    add_oval(s7, 6.26, 2.20, 0.88, 0.88, line_color=C_BLUE, line_pt=1.8)
    add_text(s7, 7.26, 2.22, 1.60, 0.42, "40 张", size=20, bold=True, color=C_BLUE)
    add_text(s7, 7.26, 2.66, 1.65, 0.44, "每眼第 1 张\n(*_0)", size=11, color=C_BODY, line_spacing=1.25)
    for gi, fn in enumerate(["p6_v_1.png", "p6_v_2.png", "p6_v_3.png"]):
        s7.shapes.add_picture(asset(fn), Inches(9.10 + gi * 0.62), Inches(2.22), width=Inches(0.84))
    add_text(s7, 11.24, 2.22, 1.40, 0.42, "158 张", size=20, bold=True, color=C_GREEN)
    add_text(s7, 11.24, 2.66, 1.45, 0.44, "每眼其余图\n(1~11 张)", size=11, color=C_BODY, line_spacing=1.25)
    add_rule(s7, 0.72, 3.64, 11.89, 0.012, C_RULE)
    add_text(s7, 0.72, 3.92, 4.60, 0.36, "FIRE　134 对 → 去重 41 眼 · 122 张", size=15, bold=True, color=C_INK)
    for fi, (fn, lbl) in enumerate([("p6_f_q.png", "图 1"), ("p6_f_g1.png", "图 2"), ("p6_f_g2.png", "图 3"), ("p6_f_g3.png", "图 4")]):
        fx = 0.72 + fi * 0.96
        s7.shapes.add_picture(asset(fn), Inches(fx), Inches(4.42), width=Inches(0.84))
        add_text(s7, fx, 5.30, 0.84, 0.28, lbl, size=10.5, bold=(fi == 0), color=C_BLUE if fi == 0 else C_MUTED, align=PP_ALIGN.CENTER)
    add_text(s7, 4.56, 4.66, 0.36, 0.36, "…", size=16, bold=True, color=C_MUTED, align=PP_ALIGN.CENTER)
    add_arrow_right(s7, 5.18, 4.74, 0.66, 0.24, color=C_MUTED)
    add_text(s7, 5.04, 5.04, 0.94, 0.30, "按眼拆分", size=10, color=C_MUTED, align=PP_ALIGN.CENTER)
    s7.shapes.add_picture(asset("p6_f_q.png"), Inches(6.28), Inches(4.42), width=Inches(0.84))
    add_oval(s7, 6.26, 4.40, 0.88, 0.88, line_color=C_BLUE, line_pt=1.8)
    add_text(s7, 7.26, 4.42, 1.60, 0.42, "41 张", size=20, bold=True, color=C_BLUE)
    add_text(s7, 7.26, 4.86, 1.65, 0.44, "每眼抽取 1 张", size=11, color=C_BODY)
    for gi, fn in enumerate(["p6_f_g1.png", "p6_f_g2.png", "p6_f_g3.png"]):
        s7.shapes.add_picture(asset(fn), Inches(9.10 + gi * 0.62), Inches(4.42), width=Inches(0.84))
    add_text(s7, 11.24, 4.42, 1.40, 0.42, "81 张", size=20, bold=True, color=C_GREEN)
    add_text(s7, 11.24, 4.86, 1.45, 0.44, "其余入底库\n(0 跨集复图)", size=11, color=C_BODY, line_spacing=1.25)
    add_conclusion(s7, 0.72, 6.02, 11.50, 0.48,
                   "每张 Query 与全部 Gallery 做 1:N 检索，Top-1 匹配到同一只眼即认证正确。", color=C_RED, size=15.5)
    add_page_num(s7, 8)

    # ================================================================
    # P9: 1.2 小节分隔页
    # ================================================================
    add_subsection_divider(prs, blank, "1.2", "数据清洗流程",
                           ["p9_fire_notch_zoom_before.png", "p10_fire_notch_zoom_after.png"],
                           page_num=9, show_arrow=True)

    # P10: 1.2 数据体检
    s8 = prs.slides.add_slide(blank)
    set_slide_bg(s8)
    add_header(s8, "1.2 数据体检", step_idx=1)
    cy = 1.68
    for idx, (head, body) in enumerate([
        ("文件与标注完整性", "FIRE 与 Vistel 全部正常解码；\n原图与血管图、坐标标注尺寸一一对应。\n排查出 FIRE 官方 P37 控制点标注存在异常。"),
        ("分辨率不统一", "FIRE 统一为 2912 × 2912；\nVistel 包含 6 种不同分辨率（1810~2070），\n其中 3 种罕见尺寸仅归属单一员工。"),
    ]):
        add_text(s8, 0.72, cy, 4.60, 0.36, head, size=15, bold=True, color=C_INK)
        add_text(s8, 0.72, cy + 0.44, 4.65, 1.20, body, size=12.5, color=C_BODY, line_spacing=1.48)
        if idx == 0:
            add_rule(s8, 0.72, cy + 1.84, 4.30, 0.010, C_RULE)
        cy += 2.16
    add_text(s8, 5.80, 1.38, 6.80, 0.34, "Vistel 图像分辨率与受试者分布（共 198 张 / 20 人）", size=13, bold=True, color=C_INK)
    s8.shapes.add_picture(asset("p7_vistel_res_dist.png"), Inches(5.72), Inches(1.82), width=Inches(6.88))
    add_conclusion(s8, 5.80, 5.96, 6.80, 0.56,
                   "罕见分辨率按人聚集，后续模型输入必须统一缩放。", color=C_RED, size=15.5)
    add_page_num(s8, 10)

    # P11: 1.2 数据去重
    s9 = prs.slides.add_slide(blank)
    set_slide_bg(s9)
    add_header(s9, "1.2 数据去重", step_idx=2)
    fy = 1.48
    for idx, (num, lbl, col) in enumerate([
        ("268", "FIRE 原始文件（134 对）", C_BODY),
        ("124", "MD5 精确去重", C_INK),
        ("122", "像素比对合并", C_RED),
        ("41 眼", "连通分量聚类（每眼 2~9 张）", C_GREEN),
    ]):
        add_text(s9, 0.72, fy, 1.38, 0.54, num, size=25, bold=True, color=col, valign=MSO_ANCHOR.MIDDLE)
        add_text(s9, 2.12, fy + 0.06, 2.55, 0.44, lbl, size=12.5, color=C_BODY, valign=MSO_ANCHOR.MIDDLE)
        if idx < 3:
            add_text(s9, 1.02, fy + 0.56, 0.48, 0.30, "↓", size=14, bold=True, color=C_MUTED)
        fy += 0.98
    add_conclusion(s9, 0.72, 5.58, 3.92, 1.05,
                   "结合哈希与像素比对，把 268 个文件清理为 41 只独立眼睛，避免同一底片跨集复用。",
                   color=C_RED, size=14.5, line_spacing=1.42)
    add_rule(s9, 4.78, 1.36, 0.012, 5.30, C_RULE)
    add_text(s9, 5.10, 1.30, 7.50, 0.34, "重编码复图排查", size=14.5, bold=True, color=C_INK)
    add_text(s9, 5.10, 1.78, 7.40, 0.30, "情况 1 · 同一张底片重新保存（MD5 不同）", size=12, bold=True, color=C_RED)
    s9.shapes.add_picture(asset("p8_p06_2_circ.png"), Inches(5.10), Inches(2.16), width=Inches(1.52))
    add_text(s9, 5.10, 3.72, 1.52, 0.40, f"P06_2\n{md5_p06[:4]}…{md5_p06[-4:]}", size=10, color=C_MUTED, align=PP_ALIGN.CENTER, line_spacing=1.18)
    add_text(s9, 6.62, 2.74, 0.32, 0.36, "−", size=18, bold=True, color=C_MUTED, align=PP_ALIGN.CENTER)
    s9.shapes.add_picture(asset("p8_p33_1_circ.png"), Inches(6.94), Inches(2.16), width=Inches(1.52))
    add_text(s9, 6.94, 3.72, 1.52, 0.40, f"P33_1\n{md5_p33[:4]}…{md5_p33[-4:]}", size=10, color=C_MUTED, align=PP_ALIGN.CENTER, line_spacing=1.18)
    add_text(s9, 8.46, 2.74, 0.32, 0.36, "=", size=18, bold=True, color=C_MUTED, align=PP_ALIGN.CENTER)
    s9.shapes.add_picture(asset("p8_diff_reencoded.png"), Inches(8.78), Inches(2.16), width=Inches(1.52))
    add_text(s9, 8.70, 3.72, 1.68, 0.30, "像素差值（50× 放大）", size=10, bold=True, color=C_RED, align=PP_ALIGN.CENTER)
    add_text(s9, 10.50, 2.30, 2.15, 0.44, "MAE = 0.13", size=17, bold=True, color=C_RED)
    add_text(s9, 10.50, 2.78, 2.15, 0.80, "只有细碎压缩噪点\n看不到血管错位\n→ 判定为同一张图", size=11.5, color=C_BODY, line_spacing=1.35)
    add_rule(s9, 5.10, 4.26, 7.50, 0.010, C_RULE)
    add_text(s9, 5.10, 4.40, 7.40, 0.30, "情况 2 · 同眼最相近的两次实拍（不同照片）", size=12, bold=True, color=C_GREEN)
    s9.shapes.add_picture(asset("p8_s61_1_circ.png"), Inches(5.10), Inches(4.78), width=Inches(1.52))
    add_text(s9, 5.10, 6.34, 1.52, 0.28, "S61_1", size=10, color=C_MUTED, align=PP_ALIGN.CENTER)
    add_text(s9, 6.62, 5.36, 0.32, 0.36, "−", size=18, bold=True, color=C_MUTED, align=PP_ALIGN.CENTER)
    s9.shapes.add_picture(asset("p8_s61_2_circ.png"), Inches(6.94), Inches(4.78), width=Inches(1.52))
    add_text(s9, 6.94, 6.34, 1.52, 0.28, "S61_2", size=10, color=C_MUTED, align=PP_ALIGN.CENTER)
    add_text(s9, 8.46, 5.36, 0.32, 0.36, "=", size=18, bold=True, color=C_MUTED, align=PP_ALIGN.CENTER)
    s9.shapes.add_picture(asset("p8_diff_real_pair.png"), Inches(8.78), Inches(4.78), width=Inches(1.52))
    add_text(s9, 8.70, 6.34, 1.68, 0.30, "像素差值（8× 放大）", size=10, bold=True, color=C_GREEN, align=PP_ALIGN.CENTER)
    add_text(s9, 10.50, 4.92, 2.15, 0.44, "MAE = 2.66", size=17, bold=True, color=C_GREEN)
    add_text(s9, 10.50, 5.40, 2.15, 0.80, "出现清晰血管重影\n差距达 20 倍\n→ 保留为两张图", size=11.5, color=C_BODY, line_spacing=1.35)
    add_page_num(s9, 11)

    # P12: 1.2 边缘伪影的影响
    s10 = prs.slides.add_slide(blank)
    set_slide_bg(s10)
    add_header(s10, "1.2 边缘伪影的影响", step_idx=3)
    add_text(s10, 0.72, 1.22, 4.90, 0.34, "问题 · 两类外缘几何伪影", size=14, bold=True, color=C_INK)
    s10.shapes.add_picture(asset("p9_fire_raw.png"), Inches(0.72), Inches(1.68), width=Inches(2.18))
    bx0, by0 = 0.72 + 0.703 * 2.18, 1.68 + 0.070 * 2.18
    bw0, bh0 = 0.242 * 2.18, 0.242 * 2.18
    add_box(s10, bx0, by0, bw0, bh0, fill_color=None, line_color=RGBColor(0xFF, 0xD5, 0x4F), line_pt=1.8)
    add_line(s10, bx0 + bw0, by0, 3.36, 1.68, color=C_GOLD_LINE, width_pt=1.2)
    add_line(s10, bx0 + bw0, by0 + bh0, 3.36, 3.86, color=C_GOLD_LINE, width_pt=1.2)
    s10.shapes.add_picture(asset("p9_fire_notch_zoom_before.png"), Inches(3.36), Inches(1.68), width=Inches(2.18))
    add_text(s10, 0.72, 3.92, 2.18, 0.28, "FIRE 原图", size=11, color=C_MUTED, align=PP_ALIGN.CENTER)
    add_text(s10, 3.36, 3.92, 2.18, 0.28, "1:30 镜头凸起（4×）", size=11, bold=True, color=C_AMBER, align=PP_ALIGN.CENTER)
    s10.shapes.add_picture(asset("p9_vistel_var_before.png"), Inches(0.72), Inches(4.42), width=Inches(2.18))
    vx0, vy0 = 0.72 + (390 / 840) * 2.18, 4.42
    vw0, vh0 = (280 / 840) * 2.18, (280 / 840) * 2.18
    add_box(s10, vx0, vy0, vw0, vh0, fill_color=None, line_color=RGBColor(0xFF, 0xD5, 0x4F), line_pt=1.8)
    add_line(s10, vx0 + vw0, vy0, 3.36, 4.42, color=C_GOLD_LINE, width_pt=1.2)
    add_line(s10, vx0 + vw0, vy0 + vh0, 3.36, 6.60, color=C_GOLD_LINE, width_pt=1.2)
    s10.shapes.add_picture(asset("p9_vistel_var_zoom_before.png"), Inches(3.36), Inches(4.42), width=Inches(2.18))
    add_text(s10, 0.72, 6.66, 2.18, 0.28, "Vistel 198 图轮廓方差", size=11, color=C_MUTED, align=PP_ALIGN.CENTER)
    add_text(s10, 3.36, 6.66, 2.18, 0.28, "顶部平切拐角放大（3×）", size=11, bold=True, color=C_AMBER, align=PP_ALIGN.CENTER)
    add_rule(s10, 6.00, 1.38, 0.010, 2.02, C_RULE)
    add_arrow_right(s10, 5.76, 3.68, 0.54, 0.30, color=C_RED)
    add_text(s10, 5.66, 4.02, 0.74, 0.30, "引发", size=11, bold=True, color=C_RED, align=PP_ALIGN.CENTER)
    add_rule(s10, 6.00, 4.46, 0.010, 2.10, C_RULE)
    add_text(s10, 6.56, 1.22, 6.00, 0.34, "后果 · 诱发捷径与局部误匹配", size=14, bold=True, color=C_RED)
    add_text(s10, 6.56, 1.66, 5.80, 0.30, "1. 零血管纯外圈检索（仅留黑白轮廓）", size=12.5, bold=True, color=C_INK)
    for si, (val, lbl, col) in enumerate([("2.5%", "随机基线", C_MUTED),
                                          ("17.5%", "Vistel 纯轮廓", C_AMBER),
                                          ("23.1%", "FIRE 纯轮廓", C_RED)]):
        sx = 6.56 + si * 2.02
        add_text(s10, sx, 2.04, 1.85, 0.66, val, size=32, bold=True, color=col)
        add_text(s10, sx, 2.72, 1.85, 0.28, lbl, size=11.5, color=C_MUTED)
    add_rule(s10, 6.56, 3.16, 6.04, 0.010, C_RULE)
    add_text(s10, 6.56, 3.30, 5.90, 0.30, "2. 陌生人裸 SIFT 误匹配（A01_1 vs P06_2）", size=12.5, bold=True, color=C_INK)
    s10.shapes.add_picture(asset("p9_sift_rim_false_matches.png"), Inches(6.56), Inches(3.68), width=Inches(4.24))
    add_text(s10, 10.96, 4.06, 1.66, 1.35, "假匹配集中吸附在黑边与 1:30 凸起处", size=11.5, color=C_BODY, line_spacing=1.42)
    add_conclusion(s10, 6.56, 6.02, 6.04, 0.72,
                   "边缘凸起与非正圆边界会诱导模型走捷径，\n并直接干扰局部关键点匹配。", color=C_RED, size=15.0)
    add_page_num(s10, 12)

    # P13: 1.2 统一正圆清洗
    s11 = prs.slides.add_slide(blank)
    set_slide_bg(s11)
    add_header(s11, "1.2 统一正圆清洗", step_idx=3)
    add_text(s11, 0.72, 1.20, 6.80, 0.30, "FIRE · 1:30 镜头凸起（4× 放大）", size=12, bold=True, color=C_INK)
    s11.shapes.add_picture(asset("p9_fire_notch_zoom_before.png"), Inches(0.72), Inches(1.54), width=Inches(1.48))
    add_arrow_right(s11, 2.38, 2.18, 0.36, 0.20, color=C_MUTED)
    s11.shapes.add_picture(asset("p10_fire_notch_zoom_after.png"), Inches(2.92), Inches(1.54), width=Inches(1.48))
    add_text(s11, 4.66, 1.84, 2.75, 0.44, "234 → 0 px", size=19, bold=True, color=C_GREEN)
    add_text(s11, 4.66, 2.32, 2.75, 0.52, "凸起完全削平，1:30 处\nSIFT 误匹配 7 → 0", size=11, color=C_BODY, line_spacing=1.30)
    add_rule(s11, 0.72, 3.16, 6.80, 0.010, C_RULE)
    add_text(s11, 0.72, 3.28, 6.80, 0.30, "Vistel · 顶部平切拐角轮廓方差（3× 放大）", size=12, bold=True, color=C_INK)
    s11.shapes.add_picture(asset("p9_vistel_var_zoom_before.png"), Inches(0.72), Inches(3.62), width=Inches(1.48))
    add_arrow_right(s11, 2.38, 4.26, 0.36, 0.20, color=C_MUTED)
    s11.shapes.add_picture(asset("p10_vistel_var_zoom_after.png"), Inches(2.92), Inches(3.62), width=Inches(1.48))
    add_text(s11, 4.66, 3.92, 2.75, 0.44, "≤ 1.0 px", size=19, bold=True, color=C_GREEN)
    add_text(s11, 4.66, 4.40, 2.75, 0.52, "平切边与侧凸清零\n全库回归一致正圆", size=11, color=C_BODY, line_spacing=1.30)
    add_rule(s11, 0.72, 5.24, 6.80, 0.010, C_RULE)
    s11.shapes.add_picture(asset("p10_shortcut_before_after.png"), Inches(0.68), Inches(5.36), width=Inches(5.45))
    add_text(s11, 6.24, 5.84, 1.45, 0.85, "纯轮廓捷径\n跌回随机水平", size=11.5, bold=True, color=C_GREEN, line_spacing=1.35)
    add_rule(s11, 7.86, 1.24, 0.012, 5.75, C_RULE)
    add_text(s11, 8.22, 1.22, 4.30, 0.36, "清洗方法", size=15.5, bold=True, color=C_INK)
    add_text(s11, 8.22, 1.66, 4.30, 0.30, "统一内接正圆裁剪", size=13, bold=True, color=C_INK)
    add_text(s11, 8.22, 1.98, 4.35, 0.62, "FIRE R = 0.462 · Vistel R = 0.470\n圆外置零，保留 >94% 有效眼底区。", size=11.5, color=C_BODY, line_spacing=1.38)
    add_text(s11, 8.22, 2.74, 4.35, 0.30, "无损 PNG 存盘（圆外 35× 增亮）", size=13, bold=True, color=C_INK)
    s11.shapes.add_picture(asset("p10_ring_jpeg98.png"), Inches(8.22), Inches(3.10), width=Inches(1.66))
    add_arrow_right(s11, 10.02, 3.84, 0.32, 0.18, color=C_MUTED)
    s11.shapes.add_picture(asset("p10_ring_png_lossless.png"), Inches(10.48), Inches(3.10), width=Inches(1.66))
    add_text(s11, 8.12, 4.80, 1.86, 0.36, "JPG (q=98) · 3.8 万噪点", size=10, bold=True, color=C_RED, align=PP_ALIGN.CENTER)
    add_text(s11, 10.42, 4.80, 1.78, 0.36, "无损 PNG · 0 噪点", size=10, bold=True, color=C_GREEN, align=PP_ALIGN.CENTER)
    add_rule(s11, 8.22, 5.24, 4.35, 0.012, C_RULE)
    add_conclusion(s11, 8.22, 5.42, 4.35, 1.38,
                   "无损内接正圆清洗消除了外缘凸起与轮廓差异，纯轮廓捷径跌回随机水平，确保后续各路线只依靠眼底真实结构进行匹配。",
                   color=C_RED, size=14.2, line_spacing=1.42)
    add_page_num(s11, 13)

    # ================================================================
    # P14: 第 2 章分隔页
    # ================================================================
    add_chapter_divider(prs, blank, "2", "全局图像特征路线",
                        ["2.1  传统全局特征", "2.2  深度全局特征"], page_num=14)

    # ================================================================
    # P15: 2.1 小节分隔页
    # ================================================================
    add_subsection_divider(prs, blank, "2.1", "传统全局特征",
                           ["p11_step2_vessel.png", "p11_step3_hog_vis.png"],
                           page_num=15, show_arrow=True)

    # ================================================================
    # P14-P21: 2.1 正文 8 页 (Clean headers — NO top-right 2.1/2.2 badge!)
    # ================================================================
    # P14: 2.1 特征选型与血管增强
    s14 = prs.slides.add_slide(blank)
    set_slide_bg(s14)
    add_header(s14, "2.1 特征选型与血管增强")
    add_text(s14, 0.72, 1.22, 5.80, 0.34, "HOG 特征提取直观示意", size=14, bold=True, color=C_INK)
    for idx, (fn, cap) in enumerate([("p11_step1_raw.png", "眼底原图"),
                                     ("p11_step2_vessel.png", "亮度 + 血管增强"),
                                     ("p11_step3_hog_vis.png", "8×8 网格线条方向")]):
        ix = 0.72 + idx * 1.98
        s14.shapes.add_picture(asset(fn), Inches(ix), Inches(1.64), width=Inches(1.52))
        add_text(s14, ix - 0.08, 3.22, 1.68, 0.30, cap, size=10.5, bold=(idx == 2),
                 color=C_BLUE if idx == 2 else C_BODY, align=PP_ALIGN.CENTER)
        if idx < 2:
            add_arrow_right(s14, ix + 1.60, 2.30, 0.28, 0.18, color=C_MUTED)
    add_rule(s14, 0.72, 3.64, 5.60, 0.010, C_RULE)
    add_text(s14, 0.72, 3.78, 5.60, 0.32, "6 种传统全局特征平均准确率对比（HOG 居首）", size=13, bold=True, color=C_INK)
    s14.shapes.add_picture(asset("p13_feature_mean_acc.png"), Inches(0.66), Inches(4.12), width=Inches(5.68))
    add_rule(s14, 6.60, 1.24, 0.012, 5.55, C_RULE)
    add_text(s14, 6.96, 1.22, 5.60, 0.34, "预处理方式对比（固定 HOG）", size=14, bold=True, color=C_INK)
    add_booktabs_table(
        s14, 6.96, 1.66, 5.65, 3.36,
        [("预处理方式", "Vistel", "FIRE"),
         ("Lab 亮度 + 多尺度血管增强", "92.5%", "70.7%"),
         ("绿通道反转", "92.5%", "68.3%"),
         ("RGB 最优加权 (0.7 / 0.3 / 0)", "92.5%", "68.3%"),
         ("灰度 + 直方图均衡化", "87.5%", "65.9%"),
         ("红通道", "90.0%", "61.0%"),
         ("蓝通道", "82.5%", "56.1%")],
        col_widths=[3.25, 1.20, 1.20], row_heights=[0.48] * 7, highlight_row=1, font_size=11.5,
    )
    add_conclusion(s14, 6.96, 5.42, 5.65, 1.10,
                   "HOG 擅长刻画线条方向分布，配合多尺度血管增强在传统全局特征中综合最优。", color=C_RED, size=15.0)
    add_page_num(s14, 16)

    # P15: 2.1 整图基线与旋转排查
    s15 = prs.slides.add_slide(blank)
    set_slide_bg(s15)
    add_header(s15, "2.1 整图基线与旋转排查")
    add_text(s15, 0.72, 1.24, 4.90, 0.34, "整图 HOG 基线与旋转尝试", size=14, bold=True, color=C_INK)
    add_booktabs_table(
        s15, 0.72, 1.68, 4.92, 2.38,
        [("方案", "Vistel", "FIRE", "增益"),
         ("整图 HOG 基线", "77.5% (31/40)", "41.5% (17/41)", "—"),
         ("+ 视盘-黄斑自动转正", "77.5% (31/40)", "41.5% (17/41)", "+0.0%"),
         ("+ ±8° 多角度匹配", "77.5% (31/40)", "41.5% (17/41)", "+0.0%")],
        col_widths=[1.88, 1.15, 1.15, 0.74], row_heights=[0.52, 0.62, 0.62, 0.62], font_size=10.8,
    )
    add_text(s15, 0.72, 4.26, 4.90, 0.88,
             "眼底相机下巴托固定了头部姿态，跨次拍摄几乎不发生大角度旋转；自动转正与多角度匹配均无任何增益。",
             size=12, color=C_BODY, line_spacing=1.45)
    add_conclusion(s15, 0.72, 5.42, 4.92, 1.15,
                   "旋转矫正无效——整图基线准确率受限的主因不是旋转，而是最高达 61.3% 的大平移。", color=C_RED, size=15.0)
    add_rule(s15, 5.84, 1.24, 0.012, 5.50, C_RULE)
    add_text(s15, 6.12, 1.24, 6.50, 0.34, "极端平移实拍：FIRE P15（旋转仅 3.6°，中心平移 61.3%）", size=13.5, bold=True, color=C_INK)
    s15.shapes.add_picture(asset("p14_shift_p15_1.png"), Inches(6.30), Inches(1.68), width=Inches(2.38))
    add_arrow_right(s15, 9.02, 2.74, 0.56, 0.28, color=C_RED)
    add_text(s15, 8.80, 3.06, 1.00, 0.30, "平移 61.3%", size=10.5, bold=True, color=C_RED, align=PP_ALIGN.CENTER)
    s15.shapes.add_picture(asset("p14_shift_p15_2.png"), Inches(9.92), Inches(1.68), width=Inches(2.38))
    add_text(s15, 6.30, 4.10, 2.38, 0.28, "P15_1（青点为同一血管区）", size=10.5, color=C_MUTED, align=PP_ALIGN.CENTER)
    add_text(s15, 9.92, 4.10, 2.38, 0.28, "P15_2（同一血管区甩至对侧）", size=10.5, color=C_MUTED, align=PP_ALIGN.CENTER)
    add_rule(s15, 6.12, 4.50, 6.50, 0.010, C_RULE)
    s15.shapes.add_picture(asset("p14_geo_summary_bars.png"), Inches(6.04), Inches(4.64), width=Inches(6.62))
    add_page_num(s15, 17)

    # P16: 2.1 HOG 为何怕平移
    s16 = prs.slides.add_slide(blank)
    set_slide_bg(s16)
    add_header(s16, "2.1 HOG 为何怕平移")
    p13_scores = json.load(open(asset("p13_scores.json"), encoding="utf-8"))
    for idx, (ctitle, s_lbl, scol) in enumerate([
        ("原图", f"基准  {p13_scores[0]:.2f}", C_INK),
        ("原图向右挪 10%", f"骤降至  {p13_scores[1]:.2f}", C_RED),
        ("最像的陌生人", f"反超至  {p13_scores[2]:.2f}", C_AMBER),
    ]):
        cx = 0.72 + idx * 2.24
        add_text(s16, cx, 1.24, 2.00, 0.34, ctitle, size=13, bold=True, color=C_INK, align=PP_ALIGN.CENTER)
        s16.shapes.add_picture(asset(f"p13_grid_{idx}.png"), Inches(cx), Inches(1.66), width=Inches(2.00))
        s16.shapes.add_picture(asset(f"p13_zoom_{idx}.png"), Inches(cx + 0.25), Inches(3.84), width=Inches(1.50))
        add_text(s16, cx, 5.40, 2.00, 0.26, "黄框内血管放大", size=10, color=C_MUTED, align=PP_ALIGN.CENTER)
        add_text(s16, cx, 5.74, 2.00, 0.38, s_lbl, size=14.5, bold=True, color=scol, align=PP_ALIGN.CENTER)
    add_rule(s16, 7.46, 1.26, 0.012, 5.45, C_RULE)
    add_text(s16, 7.78, 1.24, 4.85, 0.34, "全库平移衰减曲线（81 张均值）", size=13.5, bold=True, color=C_INK)
    s16.shapes.add_picture(asset("p13_shift_curve.png"), Inches(7.70), Inches(1.68), width=Inches(4.95))
    add_text(s16, 7.78, 4.10, 4.85, 1.15,
             "HOG 按固定网格逐格比对。照片仅向右挪动 10%，同一黄框里的血管就跨格错位，相似度骤降至 0.30，反而低于视盘位置碰巧相近的陌生人（0.38）。",
             size=12, color=C_BODY, line_spacing=1.46)
    add_conclusion(s16, 7.78, 5.48, 4.85, 1.08,
                   "仅平移约 10% 即可让同眼相似度跌破陌生人，这是整图 HOG 误认的直接原因。", color=C_RED, size=15.0)
    add_page_num(s16, 18)

    # P17: 2.1 平移匹配与视盘定位原理
    s17 = prs.slides.add_slide(blank)
    set_slide_bg(s17)
    add_header(s17, "2.1 平移匹配与视盘定位原理")
    add_text(s17, 0.72, 1.24, 4.35, 0.34, "1. 允许格子平移（±2 格）", size=14.5, bold=True, color=C_INK)
    add_text(s17, 0.72, 1.66, 4.35, 1.35,
             "比对时允许特征网格上下左右滑动最多 2 格并取最高分。\n右图示例：仅右移 1 格即重新对准黄框内血管，相似度从 0.30 回升至 0.85，整图准确率升至 95.0% / 73.2%。",
             size=12, color=C_BODY, line_spacing=1.45)
    s17.shapes.add_picture(asset("p13_grid_1.png"), Inches(5.38), Inches(1.30), width=Inches(1.56))
    s17.shapes.add_picture(asset("p13_zoom_1.png"), Inches(7.04), Inches(1.56), width=Inches(1.04))
    add_text(s17, 5.38, 2.92, 2.70, 0.30, "固定网格比对  0.30", size=11.5, bold=True, color=C_RED, align=PP_ALIGN.CENTER)
    add_arrow_right(s17, 8.32, 1.96, 0.44, 0.24, color=C_BLUE)
    add_text(s17, 8.14, 2.26, 0.80, 0.28, "挪 1 格", size=10, bold=True, color=C_BLUE, align=PP_ALIGN.CENTER)
    s17.shapes.add_picture(asset("p13_grid_3.png"), Inches(8.98), Inches(1.30), width=Inches(1.56))
    s17.shapes.add_picture(asset("p13_zoom_3.png"), Inches(10.64), Inches(1.56), width=Inches(1.04))
    add_text(s17, 8.98, 2.92, 2.70, 0.30, "格子跟着挪 1 格  0.85", size=11.5, bold=True, color=C_GREEN, align=PP_ALIGN.CENTER)
    add_rule(s17, 0.72, 3.44, 11.89, 0.012, C_RULE)
    add_text(s17, 0.72, 3.64, 4.35, 0.34, "2. 三线索自动定位视盘（0.6R 裁剪）", size=14.5, bold=True, color=C_INK)
    add_text(s17, 0.72, 4.06, 4.35, 1.15,
             "面对 FIRE-P 超过 2 格的大位移，结合亮度、血管密度、血管指向三条先验线索加权求峰值，自动框出视盘居中裁块并融合整图 HOG。",
             size=12, color=C_BODY, line_spacing=1.45)
    add_conclusion(s17, 0.72, 5.42, 4.35, 1.05,
                   "小位移用网格滑动补偿，大位移用自动视盘裁剪对齐。", color=C_RED, size=14.8)
    for ci, (fn, cap, sym) in enumerate([
        ("p16_clue_bright.png", "线索 1 · 局部亮", "+"),
        ("p16_clue_dense.png", "线索 2 · 血管密", "+"),
        ("p16_clue_point.png", "线索 3 · 血管指向", "="),
        ("p16_clue_final.png", "峰值定位视盘框", None),
    ]):
        cx = 5.36 + ci * 1.86
        s17.shapes.add_picture(asset(fn), Inches(cx), Inches(4.06), width=Inches(1.52))
        add_text(s17, cx - 0.08, 5.66, 1.68, 0.32, cap, size=10.5, bold=(ci == 3),
                 color=C_BLUE if ci == 3 else C_BODY, align=PP_ALIGN.CENTER)
        if sym is not None:
            add_text(s17, cx + 1.54, 4.64, 0.30, 0.36, sym, size=16, bold=True,
                     color=C_BLUE if sym == "=" else C_MUTED, align=PP_ALIGN.CENTER)
    add_page_num(s17, 19)

    # P18: 2.1 大位移视盘对齐实拍
    s18 = prs.slides.add_slide(blank)
    set_slide_bg(s18)
    add_header(s18, "2.1 大位移视盘对齐实拍")
    xs_18 = [0.72, 2.34, 4.36, 5.98]
    for hx, htxt in zip(xs_18, ["待测图", "同眼参考图", "左图视盘血管", "右图视盘血管"]):
        add_text(s18, hx, 1.22, 1.48, 0.32, htxt, size=11.5, bold=True, color=C_MUTED, align=PP_ALIGN.CENTER)
    for row_i, ry in enumerate([1.64, 3.42, 5.20], start=1):
        s18.shapes.add_picture(asset(f"p14_ex{row_i}_q.png"), Inches(xs_18[0]), Inches(ry), width=Inches(1.50))
        s18.shapes.add_picture(asset(f"p14_ex{row_i}_g.png"), Inches(xs_18[1]), Inches(ry), width=Inches(1.50))
        add_arrow_right(s18, 3.96, ry + 0.65, 0.30, 0.20, color=C_BLUE)
        s18.shapes.add_picture(asset(f"p14_ex{row_i}_vq.png"), Inches(xs_18[2]), Inches(ry), width=Inches(1.50))
        s18.shapes.add_picture(asset(f"p14_ex{row_i}_vg.png"), Inches(xs_18[3]), Inches(ry), width=Inches(1.50))
    add_rule(s18, 7.80, 1.26, 0.012, 5.45, C_RULE)
    add_text(s18, 8.16, 1.56, 4.45, 0.38, "为何视盘锚定 + 整图融合有效", size=15, bold=True, color=C_INK)
    add_text(s18, 8.16, 2.10, 4.45, 1.20,
             "左侧三组均为原整图 HOG 误认的 FIRE-P 大位移样本：同一只眼两次拍摄时，视盘分别偏于画面不同角落，整图网格彻底错位。",
             size=12.5, color=C_BODY, line_spacing=1.50)
    add_text(s18, 8.16, 3.52, 4.45, 1.20,
             "经三线索自动框出 0.6R 视盘区域后，裁出的核心血管分支几乎完全重合；再融合整图 HOG 补充外围主干走向。",
             size=12.5, color=C_BODY, line_spacing=1.50)
    add_conclusion(s18, 8.16, 5.18, 4.45, 1.25,
                   "视盘居中裁剪把剧烈平移转化为局部对齐，使原本误认的大位移样本全部正确识别。", color=C_RED, size=15.0)
    add_page_num(s18, 20)

    # P19: 2.1 演进效果与分场景拆解
    s19 = prs.slides.add_slide(blank)
    set_slide_bg(s19)
    add_header(s19, "2.1 演进效果与分场景拆解")
    add_text(s19, 0.72, 1.26, 6.80, 0.34, "五步演进 Top-1 准确率对比", size=14, bold=True, color=C_INK)
    s19.shapes.add_picture(asset("p15_ablation_steps.png"), Inches(0.66), Inches(1.74), width=Inches(6.92))
    add_rule(s19, 7.82, 1.26, 0.012, 5.45, C_RULE)
    add_text(s19, 8.12, 1.26, 4.50, 0.34, "FIRE 分场景拆解", size=14, bold=True, color=C_INK)
    add_booktabs_table(
        s19, 8.12, 1.74, 4.50, 2.52,
        [("类别", "场景特点", "整图 HOG", "最终方案"),
         ("S", "高重叠", "12 / 12", "12 / 12"),
         ("A", "病变变化", "5 / 5", "5 / 5"),
         ("P", "低重叠大位移", "3 / 27", "22 / 27")],
        col_widths=[0.68, 1.48, 1.17, 1.17], row_heights=[0.54, 0.66, 0.66, 0.66],
        highlight_row=3, font_size=11.5,
    )
    add_text(s19, 8.12, 4.38, 4.50, 0.34, "注：3 张图同时归属两类，分项合计 44。", size=10.5, color=C_MUTED)
    add_conclusion(s19, 8.12, 5.14, 4.50, 1.35,
                   "Vistel 达 100%、FIRE 达 87.8%，全部提升均来自大位移 P 类（3/27 → 22/27）。", color=C_RED, size=15.0)
    add_page_num(s19, 21)

    # P20: 2.1 视盘 HOG 机制验证
    s20 = prs.slides.add_slide(blank)
    set_slide_bg(s20)
    add_header(s20, "2.1 视盘 HOG 机制验证")
    add_text(s20, 0.72, 1.22, 5.80, 0.34, "拆解视盘区域的血管与轮廓（2×3 消融实拍）", size=14, bold=True, color=C_INK)
    for idx, (fn, cap) in enumerate([
        ("p16_part_orig.png", "完整视盘图"),
        ("p16_part_mask.png", "蓝:血管 · 橙:轮廓"),
        ("p16_part_vessel.png", "只留血管"),
        ("p16_part_outline.png", "只留视盘轮廓"),
        ("p16_part_no_vessel.png", "去掉血管"),
        ("p16_part_none.png", "两样都去掉"),
    ]):
        r, c = divmod(idx, 3)
        tx, ty = 0.72 + c * 1.94, 1.68 + r * 2.14
        s20.shapes.add_picture(asset(fn), Inches(tx), Inches(ty), width=Inches(1.72))
        add_text(s20, tx - 0.04, ty + 1.76, 1.80, 0.28, cap, size=10.5, color=C_BODY, align=PP_ALIGN.CENTER)
    add_text(s20, 0.72, 6.08, 5.75, 0.42,
             "得分归因：血管（47%）+ 视盘轮廓（32%）仅占 45% 面积，却贡献了 79% 得分。",
             size=12, bold=True, color=C_BLUE)
    add_rule(s20, 6.72, 1.24, 0.012, 5.45, C_RULE)
    add_text(s20, 7.04, 1.22, 5.55, 0.34, "结构消融准确率与同眼得分对比", size=14, bold=True, color=C_INK)
    add_booktabs_table(
        s20, 7.04, 1.68, 5.56, 3.44,
        [("送入 HOG 的内容", "Vistel", "FIRE", "同眼均分"),
         ("完整视盘图", "100.0%", "85.4%", "0.84 / 0.68"),
         ("只留血管", "95.0%", "85.4%", "0.76 / 0.60"),
         ("去掉视盘轮廓", "97.5%", "80.5%", "0.75 / 0.60"),
         ("去掉血管", "85.0%", "70.7%", "0.63 / 0.49"),
         ("只留视盘轮廓", "67.5%", "39.0%", "0.74 / 0.60"),
         ("两样都去掉", "57.5%", "22.0%", "0.30 / 0.21")],
        col_widths=[2.02, 1.05, 1.05, 1.44], row_heights=[0.48] + [0.49] * 6,
        highlight_row=2, font_size=11.0,
    )
    add_conclusion(s20, 7.04, 5.48, 5.56, 1.05,
                   "视盘 HOG 真正依赖血管与视盘轮廓完成认证（血管为主、轮廓为辅），并非外部捷径。", color=C_RED, size=15.0)
    add_page_num(s20, 22)

    # P21: 2.1 剩余错例与方法边界
    s21 = prs.slides.add_slide(blank)
    set_slide_bg(s21)
    add_header(s21, "2.1 剩余错例与方法边界")
    add_text(s21, 1.56, 1.24, 7.80, 0.34, "视盘拍偏或完全出画（4 / 5 例）", size=14, bold=True, color=C_RED)
    add_text(s21, 10.36, 1.24, 2.30, 0.34, "明暗反差过大（1 / 5 例）", size=14, bold=True, color=C_AMBER)
    add_text(s21, 0.72, 2.32, 0.76, 0.40, "待测图", size=12, bold=True, color=C_MUTED, valign=MSO_ANCHOR.MIDDLE)
    add_text(s21, 0.72, 4.18, 0.76, 0.40, "同眼图", size=12, bold=True, color=C_MUTED, valign=MSO_ANCHOR.MIDDLE)
    for idx, (ex, elbl) in enumerate(zip([1.56, 3.64, 5.72, 7.80, 10.36], ["eye_11", "eye_15", "eye_16", "eye_27", "eye_25"])):
        s21.shapes.add_picture(asset(f"p17_err_{idx}_q.png"), Inches(ex), Inches(1.72), width=Inches(1.68))
        s21.shapes.add_picture(asset(f"p17_err_{idx}_g.png"), Inches(ex), Inches(3.56), width=Inches(1.68))
        add_text(s21, ex, 5.28, 1.68, 0.28, elbl, size=11, color=C_MUTED, align=PP_ALIGN.CENTER)
    add_rule(s21, 9.90, 1.32, 0.012, 4.18, C_RULE)
    add_conclusion(s21, 0.72, 5.88, 11.80, 0.78,
                   "依赖视盘锚定的传统全局特征在视盘出画时直接失去依据，极端大位移仍需局部特征方法解决。", color=C_RED, size=15.0)
    add_page_num(s21, 23)

    # ================================================================
    # P24: 2.1 阶段成绩汇总 (AA-style color-coded leapfrog chart!)
    # ================================================================
    s22 = prs.slides.add_slide(blank)
    set_slide_bg(s22)
    add_header(s22, "2.1 阶段成绩汇总")
    s22.shapes.add_picture(asset("p24_aa_leapfrog_21.png"), Inches(0.86), Inches(1.20), width=Inches(11.60))
    add_conclusion(
        s22, 0.86, 5.96, 11.60, 0.60,
        "传统全局 HOG 路线经平移匹配与自动视盘锚定，Vistel 提升 +22.5% 至 100.0%，FIRE 提升 +46.3% 至 87.8%。",
        color=C_RED, size=15.5,
    )
    add_page_num(s22, 24)

    # ================================================================
    # P25: 2.2 小节分隔页
    # ================================================================
    add_subsection_divider(prs, blank, "2.2", "深度全局特征",
                           ["p21_v_cam_rgb.png", "p22_s2_roi_cam.png"],
                           page_num=25, show_arrow=True)

    # ================================================================
    # P24: 2.2 冻结 ResNet50 基线与热图诊断 (Clean header!)
    # ================================================================
    s24 = prs.slides.add_slide(blank)
    set_slide_bg(s24)
    add_header(s24, "2.2 冻结 ResNet50 基线与热图诊断")
    add_text(s24, 0.72, 1.24, 4.95, 0.34, "冻结预训练基线与硬掩码对照（无微调）", size=14, bold=True, color=C_INK)
    add_booktabs_table(
        s24, 0.72, 1.68, 4.95, 2.32,
        [("输入配置", "Vistel R1 / mAP", "FIRE R1 / mAP"),
         ("原图 RGB 基线", "80.0% / 69.6%", "46.3% / 47.1%"),
         ("RGB + 圆形 FOV 掩码", "80.0% / 69.6%", "46.3% / 47.5%"),
         ("RGB + 硬 OD 掩码", "60.0% / 42.0%", "41.5% / 40.5%")],
        col_widths=[1.95, 1.50, 1.50], row_heights=[0.52, 0.60, 0.60, 0.60], font_size=11.0,
    )
    add_text(s24, 0.72, 4.20, 4.95, 1.05,
             "Grad-CAM 统计显示：原图下视盘仅分到 5.1%–6.4% 的注意力能量；硬 OD 掩码把外围涂黑虽将视盘富集提到 5.6–5.7×，但丢失周围血管上下文，导致检索大跌。",
             size=12, color=C_BODY, line_spacing=1.45)
    add_conclusion(s24, 0.72, 5.48, 4.95, 1.10,
                   "冻结 ResNet50 不会自动聚焦视盘，而硬涂黑会破坏上下文——需用局部对比增强与视盘裁切放大替代。",
                   color=C_RED, size=14.8)
    add_rule(s24, 5.88, 1.26, 0.012, 5.45, C_RULE)
    xs_24 = [6.36, 7.96, 9.56, 11.16]
    for hx, htxt in zip(xs_24, ["原图 RGB", "原图 Grad-CAM", "硬 OD 掩码", "OD ROI 裁剪"]):
        add_text(s24, hx, 1.24, 1.46, 0.32, htxt, size=11, bold=True, color=C_MUTED, align=PP_ALIGN.CENTER)
    add_text(s24, 5.96, 2.26, 0.36, 0.60, "V\ni\ns\nt\ne\nl", size=9.5, bold=True, color=C_MUTED, align=PP_ALIGN.CENTER)
    add_text(s24, 5.96, 4.30, 0.36, 0.60, "F\nI\nR\nE", size=9.5, bold=True, color=C_MUTED, align=PP_ALIGN.CENTER)
    for row_tag, ry in [("v", 1.72), ("f", 3.82)]:
        for col_i, fn_suf in enumerate(["rgb", "cam_rgb", "cam_odmask", "cam_roi"]):
            s24.shapes.add_picture(asset(f"p21_{row_tag}_{fn_suf}.png"), Inches(xs_24[col_i]), Inches(ry), width=Inches(1.44))
    add_text(s24, 6.36, 5.56, 6.26, 0.72,
             "青框为视盘位置：原图热力图呈弥散斑块；硬掩码外围全黑丢上下文；\nOD ROI 裁剪把视盘放大填满 224×224 输入，热力能量集中至 43%–44%。",
             size=11.5, color=C_BODY, align=PP_ALIGN.CENTER, line_spacing=1.42)
    add_page_num(s24, 26)

    # ================================================================
    # P25: 2.2 绿通道 CLAHE 与视盘 ROI 裁剪
    # ================================================================
    s25 = prs.slides.add_slide(blank)
    set_slide_bg(s25)
    add_header(s25, "2.2 绿通道 CLAHE 与视盘 ROI 裁剪")
    add_text(s25, 0.72, 1.22, 4.35, 0.34, "1. 绿通道 CLAHE 增强对比度", size=14.5, bold=True, color=C_INK)
    add_text(s25, 0.72, 1.64, 4.35, 1.48,
             "眼底绿通道的血管与背景对比度最高；进一步采用限制对比度自适应直方图均衡（CLAHE），分块拉开窄动态范围、限制噪声放大，使细微血管与视盘边缘更清晰。",
             size=12, color=C_BODY, line_spacing=1.45)
    s25.shapes.add_picture(asset("p22_s1_rgb.png"), Inches(5.32), Inches(1.30), width=Inches(1.52))
    add_text(s25, 5.32, 2.88, 1.52, 0.28, "原始彩照", size=10.5, color=C_MUTED, align=PP_ALIGN.CENTER)
    add_arrow_right(s25, 6.92, 1.98, 0.24, 0.16, color=C_MUTED)
    s25.shapes.add_picture(asset("p22_s1_green.png"), Inches(7.24), Inches(1.30), width=Inches(1.52))
    add_text(s25, 7.24, 2.88, 1.52, 0.28, "绿通道", size=10.5, color=C_MUTED, align=PP_ALIGN.CENTER)
    add_arrow_right(s25, 8.84, 1.98, 0.24, 0.16, color=C_BLUE)
    s25.shapes.add_picture(asset("p22_s1_clahe.png"), Inches(9.16), Inches(1.30), width=Inches(1.52))
    add_text(s25, 9.16, 2.88, 1.52, 0.28, "绿通道 CLAHE", size=10.5, bold=True, color=C_BLUE, align=PP_ALIGN.CENTER)
    s25.shapes.add_picture(asset("p22_s1_hist.png"), Inches(10.80), Inches(1.38), width=Inches(1.88))
    add_text(s25, 10.80, 2.88, 1.88, 0.28, "亮度分布拉开", size=10, color=C_MUTED, align=PP_ALIGN.CENTER)
    add_rule(s25, 0.72, 3.38, 11.89, 0.012, C_RULE)
    add_text(s25, 0.72, 3.58, 4.35, 0.34, "2. 视盘 ROI 裁切放大（30% 边长）", size=14.5, bold=True, color=C_INK)
    add_text(s25, 0.72, 4.00, 4.35, 1.15,
             "视盘区域仅占整图 9% 像素，直接缩放到 224×224 会丢失血管细节。裁出 30% 边长的视盘邻域并放大填满输入，既保留血管上下文又缓解位置偏移。",
             size=12, color=C_BODY, line_spacing=1.45)
    add_conclusion(s25, 0.72, 5.42, 4.35, 1.05,
                   "CLAHE 增强血管细节、OD ROI 放大核心区域，两步叠加将双库准确率提高到 87.5% / 61.0%。",
                   color=C_RED, size=14.5)
    s25.shapes.add_picture(asset("p22_s2_full_box.png"), Inches(5.60), Inches(3.86), width=Inches(1.94))
    add_text(s25, 5.52, 5.88, 2.10, 0.30, "CLAHE 整图（青框占 9%）", size=10.5, color=C_MUTED, align=PP_ALIGN.CENTER)
    add_arrow_right(s25, 7.72, 4.74, 0.36, 0.22, color=C_BLUE)
    s25.shapes.add_picture(asset("p22_s2_roi_crop.png"), Inches(8.26), Inches(3.86), width=Inches(1.94))
    add_text(s25, 8.20, 5.88, 2.06, 0.30, "裁切放大填满 100%", size=10.5, bold=True, color=C_BLUE, align=PP_ALIGN.CENTER)
    s25.shapes.add_picture(asset("p22_s2_roi_cam.png"), Inches(10.50), Inches(3.86), width=Inches(1.94))
    add_text(s25, 10.44, 5.88, 2.06, 0.30, "ROI 内 Grad-CAM", size=10.5, color=C_BODY, align=PP_ALIGN.CENTER)
    add_page_num(s25, 27)

    # ================================================================
    # P26: 2.2 特征去共性原理（PCA drop-k）— Split Page 1: Left geom flow + Right POS & NEG histograms!
    # ================================================================
    s26 = prs.slides.add_slide(blank)
    set_slide_bg(s26)
    add_header(s26, "2.2 特征去共性原理（PCA drop-k）")

    # Left: Geometric intuition diagram + concise 2-step explanation + red conclusion
    add_text(s26, 0.72, 1.22, 5.85, 0.34, "特征空间几何直观示意", size=14, bold=True, color=C_INK)
    s26.shapes.add_picture(asset("p26_pca_geom_flow.png"), Inches(0.68), Inches(1.62), width=Inches(5.90))

    add_text(
        s26, 0.72, 4.86, 5.80, 0.85,
        "步骤：先减去图库均值 μ 消除共同的眼底底色偏移，再通过 SVD 丢弃方差最大的前 5 个共性主成分并重新 L2 归一化。",
        size=12, color=C_BODY, line_spacing=1.45,
    )
    add_conclusion(
        s26, 0.72, 5.84, 5.80, 0.85,
        "减均值并丢弃前 5 个主成分后，同眼与陌生眼均值间距从 0.15 拉大到 0.58，有效减少误认。",
        color=C_RED, size=14.8,
    )

    add_rule(s26, 6.72, 1.24, 0.012, 5.50, C_RULE)

    # Right: Real 2-row BOTH positive & negative cosine distribution comparison!
    add_text(s26, 7.00, 1.22, 5.65, 0.34, "同眼（正样本）与陌生眼（负样本）分布前后对比", size=14, bold=True, color=C_INK)
    s26.shapes.add_picture(asset("p26_pos_neg_before_after.png"), Inches(6.94), Inches(1.66), width=Inches(5.72))
    add_page_num(s26, 28)

    # ================================================================
    # P27: 2.2 丢弃主成分数 k 的影响 — Split Page 2: Clean curve, ZERO AI buzzwords!
    # ================================================================
    s27 = prs.slides.add_slide(blank)
    set_slide_bg(s27)
    add_header(s27, "2.2 丢弃主成分数 k 的影响")

    add_text(s27, 0.72, 1.24, 6.50, 0.34, "不同 k 值下的准确率与 mAP 变化（CLAHE + OD ROI）", size=14, bold=True, color=C_INK)
    s27.shapes.add_picture(asset("p27_drop_k_clean.png"), Inches(0.66), Inches(1.74), width=Inches(6.62))

    add_rule(s27, 7.56, 1.26, 0.012, 5.45, C_RULE)

    add_text(s27, 7.90, 1.48, 4.70, 0.36, "不同区间现象", size=15, bold=True, color=C_INK)
    pts_k = [
        ("k = 0（仅减均值）", "已去掉最主要的均值偏移，但前几个高方差方向仍混有光照与背景共性。"),
        ("k = 3 ~ 12（采用 k = 5）", "两库指标均处在较高水平，k = 5 即可去掉主要共性干扰，k = 10 附近略高。"),
        ("k > 20（丢弃过多）", "开始删掉代表个体血管差异的有效维度，双库准确率与 mAP 同步下滑。"),
    ]
    ky = 2.04
    for h_k, b_k in pts_k:
        add_text(s27, 7.90, ky, 4.70, 0.32, h_k, size=13, bold=True, color=C_INK)
        add_text(s27, 7.90, ky + 0.34, 4.70, 0.62, b_k, size=11.8, color=C_BODY, line_spacing=1.40)
        ky += 1.08

    add_conclusion(
        s27, 7.90, 5.48, 4.70, 1.05,
        "丢弃前 5 个主成分即可去掉主要域共性；继续丢弃过多维度会损失个体血管特征，准确率随之下降。",
        color=C_RED, size=14.5,
    )
    add_page_num(s27, 29)

    # ================================================================
    # P28: 2.2 四步正向叠加效果 (Removed "对照：RGB+ROI+drop5" completely!)
    # ================================================================
    s28 = prs.slides.add_slide(blank)
    set_slide_bg(s28)
    add_header(s28, "2.2 四步正向叠加效果")

    add_text(s28, 0.72, 1.24, 6.45, 0.34, "冻结 ResNet50 四步叠加 Top-1 准确率演进", size=14, bold=True, color=C_INK)
    s28.shapes.add_picture(asset("p24_resnet_path_bars.png"), Inches(0.66), Inches(1.70), width=Inches(6.52))

    add_rule(s28, 7.42, 1.26, 0.012, 5.45, C_RULE)

    add_text(s28, 7.72, 1.24, 4.90, 0.34, "逐阶叠加指标（Rank-1 / mAP）", size=14, bold=True, color=C_INK)
    add_booktabs_table(
        s28, 7.72, 1.72, 4.90, 2.94,
        [("叠加阶段", "Vistel", "FIRE"),
         ("原图 RGB", "80.0% / 69.6%", "46.3% / 47.1%"),
         ("+ 绿通道 CLAHE", "80.0% / 66.8%", "51.2% / 49.6%"),
         ("+ 视盘 ROI", "87.5% / 79.5%", "61.0% / 65.2%"),
         ("+ PCA drop5", "95.0% / 91.6%", "65.9% / 68.9%")],
        col_widths=[1.96, 1.47, 1.47], row_heights=[0.54, 0.60, 0.60, 0.60, 0.60],
        highlight_row=4, font_size=11.2,
    )

    add_conclusion(
        s28, 7.68, 5.26, 5.05, 1.05,
        "无需微调权重，四步正向叠加将冻结 ResNet50 提高到\nVistel 95.0% / FIRE 65.9%（mAP 91.6% / 68.9%）。",
        color=C_RED, size=13.8,
    )
    add_page_num(s28, 30)

    # ================================================================
    # P31: 2.2 全局图像特征路线小结 (AA-style multi-color ranked leapfrog leaderboard!)
    # ================================================================
    s29 = prs.slides.add_slide(blank)
    set_slide_bg(s29)
    add_header(s29, "2.2 全局图像特征路线小结")

    s29.shapes.add_picture(asset("p31_aa_leapfrog_21_22.png"), Inches(0.88), Inches(1.16), width=Inches(11.56))

    add_text(
        s29, 0.86, 5.66, 11.60, 0.38,
        "2.1 传统全局 (HOG)：局部对齐效果好，但依赖视盘入画　｜　2.2 深度全局 (ResNet50)：无需手工设计特征，但全局池化丢失空间位置",
        size=11.8, color=C_BODY, align=PP_ALIGN.CENTER,
    )
    add_conclusion(
        s29, 0.86, 6.14, 11.60, 0.54,
        "两条全局路线在 Vistel 均达 95% 以上，但面对大位移低重叠的 FIRE 仍受限，接下来转向局部关键点路线。",
        color=C_RED, size=15.2,
    )
    add_page_num(s29, 31)

    # ================================================================
    # P32: 第 3 章分隔页（3 局部关键点路线）
    # ================================================================
    add_chapter_divider(
        prs, blank, "3", "局部关键点路线",
        ["3.1  通用局部关键点（SIFT）", "3.2  血管结构关键点", "3.3  深度学习关键点（SuperRetina）"],
        page_num=32,
    )

    # ================================================================
    # P33: 3.1 小节分隔页（左纯标题 + 右双图预告）
    # ================================================================
    add_subsection_divider(
        prs, blank, "3.1", "通用局部关键点",
        ["p34_s2_dog.png", "p33_sift_kpts_preview.png"],
        page_num=33, show_arrow=True,
    )

    # ================================================================
    # P34: 3.1 SIFT 原理与灰度基线问题（上真图四步流 + 下灰度基线数据与问题）
    # ================================================================
    s31_1 = prs.slides.add_slide(blank)
    set_slide_bg(s31_1)
    add_header(s31_1, "3.1 SIFT 原理与灰度基线问题")

    add_text(s31_1, 0.72, 1.18, 11.80, 0.30, "SIFT 局部特征提取与匹配流程", size=13.8, bold=True, color=C_INK)
    s31_1.shapes.add_picture(asset("p34_s1_raw.png"), Inches(0.76), Inches(1.56), width=Inches(1.90))
    add_text(s31_1, 0.68, 3.52, 2.06, 0.28, "1. 眼底原图（768²）", size=10.6, color=C_BODY, align=PP_ALIGN.CENTER)
    add_arrow_right(s31_1, 2.80, 2.40, 0.34, 0.20, color=C_MUTED)

    s31_1.shapes.add_picture(asset("p34_s2_dog.png"), Inches(3.28), Inches(1.56), width=Inches(1.90))
    add_text(s31_1, 3.10, 3.52, 2.26, 0.28, "2. 高斯差分找尺度极值", size=10.6, color=C_BODY, align=PP_ALIGN.CENTER)
    add_arrow_right(s31_1, 5.32, 2.40, 0.34, 0.20, color=C_MUTED)

    s31_1.shapes.add_picture(asset("p34_s3_kpts_orient.png"), Inches(5.80), Inches(1.56), width=Inches(1.90))
    add_text(s31_1, 5.58, 3.52, 2.34, 0.28, "3. 关键点主方向与 128 维描述子", size=10.4, bold=True, color=C_SIFT, align=PP_ALIGN.CENTER)
    add_arrow_right(s31_1, 7.84, 2.40, 0.34, 0.20, color=C_MUTED)

    s31_1.shapes.add_picture(asset("p33_sift_match_preview.png"), Inches(8.38), Inches(1.56), width=Inches(4.12))
    add_text(s31_1, 8.38, 3.52, 4.12, 0.28, "4. 描述子距离匹配与几何筛选", size=10.6, bold=True, color=C_GREEN, align=PP_ALIGN.CENTER)

    add_rule(s31_1, 0.72, 3.96, 11.89, 0.012, C_RULE)

    add_text(s31_1, 0.72, 4.10, 5.55, 0.30, "灰度图 + 最近邻匹配基线实测", size=13.5, bold=True, color=C_INK)
    add_booktabs_table(
        s31_1, 0.72, 4.48, 5.55, 1.80,
        [("数据集", "平均关键点", "Top-1", "EER", "AUC"),
         ("Vistel", "613 点", "92.5%", "42.5%", "0.651"),
         ("FIRE",   "143 点", "65.9%", "40.4%", "0.637")],
        col_widths=[1.15, 1.30, 1.05, 1.05, 1.00],
        row_heights=[0.54, 0.63, 0.63],
        font_size=11.0,
        align_cols=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER],
    )

    add_rule(s31_1, 6.56, 4.10, 0.012, 2.66, C_RULE)

    add_text(s31_1, 6.84, 4.10, 5.75, 0.30, "基线表现不佳的两个原因", size=13.5, bold=True, color=C_INK)
    add_text(
        s31_1, 6.84, 4.46, 5.75, 1.24,
        "• 灰度图血管对比度低：FIRE 均仅检出 143 个点，且不少点落在圆形黑边过渡带；\n"
        "• 最近邻匹配误连过多：仅靠距离阈值会保留大量偶然相似错配，EER 高达 40% 以上。",
        size=11.4, color=C_BODY, line_spacing=1.42,
    )
    add_conclusion(
        s31_1, 6.84, 5.86, 5.75, 0.86,
        "直接对灰度眼底图做 SIFT 最近邻匹配容易欠检与误连，需从图像增强与匹配筛选两方面改进。",
        color=C_RED, size=13.8,
    )
    add_page_num(s31_1, 34)

    # ================================================================
    # P35: 3.1 绿通道 CLAHE 与自适应圆形掩码
    # ================================================================
    s31_2 = prs.slides.add_slide(blank)
    set_slide_bg(s31_2)
    add_header(s31_2, "3.1 绿通道 CLAHE 与自适应圆形掩码")

    # Left: Gray vs Green CLAHE real fundus keypoints
    add_text(s31_2, 0.72, 1.20, 5.75, 0.30, "1. 绿通道 CLAHE 增强血管纹理", size=13.6, bold=True, color=C_INK)
    s31_2.shapes.add_picture(asset("p35_gray_kpts.png"), Inches(0.76), Inches(1.66), width=Inches(2.50))
    add_arrow_right(s31_2, 3.38, 2.82, 0.34, 0.18, color=C_GREEN)
    s31_2.shapes.add_picture(asset("p35_green_kpts.png"), Inches(3.84), Inches(1.66), width=Inches(2.50))

    add_text(s31_2, 0.66, 4.26, 2.70, 0.46, "灰度图\nFIRE 均 143 点", size=10.6, color=C_BODY, align=PP_ALIGN.CENTER, line_spacing=1.30)
    add_text(s31_2, 3.74, 4.26, 2.70, 0.46, "绿通道 + CLAHE\nFIRE 均 1957 点（约增 14 倍）", size=10.6, bold=True, color=C_GREEN, align=PP_ALIGN.CENTER, line_spacing=1.30)

    add_text(
        s31_2, 0.72, 4.92, 5.65, 1.00,
        "眼底绿通道血管对比度最高，配合 CLAHE 局部均衡后细小血管清晰显现，关键点数量由百余个增至两千左右，FIRE 基础匹配 Top-1 随即由 65.9% 升至 80.5%。",
        size=11.4, color=C_BODY, line_spacing=1.40,
    )

    add_rule(s31_2, 6.62, 1.24, 0.012, 5.50, C_RULE)

    # Right: Adaptive circle mask removing rim keypoints + honest effect analysis
    add_text(s31_2, 6.90, 1.20, 5.70, 0.30, "2. 自适应圆形掩码滤除边缘点", size=13.6, bold=True, color=C_INK)
    s31_2.shapes.add_picture(asset("p35_nomask_rim.png"), Inches(6.94), Inches(1.66), width=Inches(2.50))
    add_arrow_right(s31_2, 9.56, 2.82, 0.34, 0.18, color=C_BLUE)
    s31_2.shapes.add_picture(asset("p35_masked_clean.png"), Inches(10.02), Inches(1.66), width=Inches(2.50))

    add_text(s31_2, 6.84, 4.26, 2.70, 0.46, "无掩码（红点为边缘带）\nVistel 边缘占 13.7%", size=10.6, color=C_RED, align=PP_ALIGN.CENTER, line_spacing=1.30)
    add_text(s31_2, 9.92, 4.26, 2.70, 0.46, "内缩圆掩码过滤后\n边缘降至 1.4%", size=10.6, bold=True, color=C_BLUE, align=PP_ALIGN.CENTER, line_spacing=1.30)

    add_text(
        s31_2, 6.90, 4.92, 5.70, 0.88,
        "自动拟合眼底外接圆并内缩 3–5 px。在纹理较弱的灰度图上，掩码把 FIRE RANSAC 从 65.9% 提至 82.9%；在绿通道上则将 EER 由 2.31% 降至 1.48%。",
        size=11.3, color=C_BODY, line_spacing=1.38,
    )
    add_conclusion(
        s31_2, 6.90, 5.96, 5.70, 0.84,
        "绿通道 CLAHE 解决关键点过少的问题，圆形掩码有效去除边缘干扰点。",
        color=C_RED, size=14.0,
    )
    add_page_num(s31_2, 35)

    # ================================================================
    # P36: 3.1 四种匹配策略对比（左 2x2 实拍演进 + 右 Top-1 & EER 柱图）
    # ================================================================
    s31_3 = prs.slides.add_slide(blank)
    set_slide_bg(s31_3)
    add_header(s31_3, "3.1 四种匹配策略对比")

    add_text(s31_3, 0.72, 1.18, 5.80, 0.30, "同一对 FIRE 眼底图的四步匹配过滤（绿线一致 / 红线错配）", size=12.4, bold=True, color=C_INK)
    m_grid = [
        ("p36_m1_baseline.png",   "1. Baseline 最近邻（大量红线错配）", 0.72, 1.54, C_RED),
        ("p36_m2_crosscheck.png", "2. CrossCheck 双向互选",            3.66, 1.54, C_BODY),
        ("p36_m3_ratio.png",      "3. Lowe Ratio（d1 < 0.75 d2）",      0.72, 4.10, C_SIFT),
        ("p36_m4_ransac.png",     "4. Ratio + RANSAC（仅留一致绿线）",  3.66, 4.10, C_GREEN),
    ]
    for fn, cap, gx, gy, col in m_grid:
        s31_3.shapes.add_picture(asset(fn), Inches(gx), Inches(gy), width=Inches(2.82))
        add_text(s31_3, gx - 0.04, gy + 1.42, 2.90, 0.30, cap, size=9.8, bold=(col in (C_SIFT, C_GREEN)), color=col, align=PP_ALIGN.CENTER)

    add_rule(s31_3, 6.66, 1.24, 0.012, 5.52, C_RULE)

    add_text(s31_3, 6.90, 1.18, 5.70, 0.30, "FIRE 绿通道 + 掩码四策略实测（Vistel 后两步均 100%）", size=12.4, bold=True, color=C_INK)
    s31_3.shapes.add_picture(asset("p36_sift_methods_bars.png"), Inches(6.84), Inches(1.56), width=Inches(5.80))

    add_text(
        s31_3, 6.90, 4.98, 5.70, 0.80,
        "关键点增多后，Baseline 与 CrossCheck 仍保留大量局部相似错配（EER 高达 22%–47%）；引入 Lowe Ratio 过滤歧义点后双库 Top-1 即达 100%，叠加 RANSAC 再把 EER 压低至 1.48%。",
        size=11.2, color=C_BODY, line_spacing=1.38,
    )
    add_conclusion(
        s31_3, 6.90, 5.90, 5.70, 0.84,
        "仅靠距离或双向匹配无法挡住误连，Lowe Ratio 与 RANSAC 是 SIFT 准确认证的关键。",
        color=C_RED, size=14.0,
    )
    add_page_num(s31_3, 36)

    # ================================================================
    # P37: 3.1 RANSAC 几何一致性原理（专页把 RANSAC 讲通透，为 3.2/3.3 铺垫！）
    # ================================================================
    s31_4 = prs.slides.add_slide(blank)
    set_slide_bg(s31_4)
    add_header(s31_4, "3.1 RANSAC 几何一致性原理")

    add_text(s31_4, 0.72, 1.18, 11.89, 0.30, "用随机抽样一致（RANSAC）剔除空间矛盾的错误连线", size=13.8, bold=True, color=C_INK)

    r_steps = [
        ("p37_ransac_step1_ratio.png",   "1. Ratio 后仍混有交叉红线错配", C_RED),
        ("p37_ransac_step2_sample4.png", "2. 随机抽 4 对点（橙）估单应矩阵并投票", C_SIFT),
        ("p37_ransac_step3_inliers.png", "3. 迭代选最多内点模型，剔除全部红线", C_GREEN),
    ]
    for ri, (rfn, rcap, rcol) in enumerate(r_steps):
        rx = 0.72 + ri * 4.06
        s31_4.shapes.add_picture(asset(rfn), Inches(rx), Inches(1.62), width=Inches(3.66))
        add_text(s31_4, rx - 0.06, 3.44, 3.78, 0.32, rcap, size=10.6, bold=(ri > 0), color=rcol, align=PP_ALIGN.CENTER)
        if ri < 2:
            add_arrow_right(s31_4, rx + 3.74, 2.42, 0.26, 0.16, color=C_MUTED)

    add_rule(s31_4, 0.72, 3.96, 11.89, 0.012, C_RULE)

    add_text(s31_4, 0.72, 4.14, 5.70, 0.32, "1. 为何描述子相似仍会连错", size=13.6, bold=True, color=C_INK)
    add_text(
        s31_4, 0.72, 4.52, 5.70, 1.30,
        "眼底各处血管分叉外观相似，Lowe Ratio 只看单个点的局部描述子距离，无法判断两张图的连线在空间位置上是否协调，因此仍会留下方向杂乱的红线错配。",
        size=11.5, color=C_BODY, line_spacing=1.42,
    )

    add_rule(s31_4, 6.66, 4.14, 0.012, 2.58, C_RULE)

    add_text(s31_4, 6.94, 4.14, 5.65, 0.32, "2. 随机抽样投票筛出真正一致的内点", size=13.6, bold=True, color=C_INK)
    add_text(
        s31_4, 6.94, 4.52, 5.65, 1.12,
        "同一只眼的两张照片满足统一的二维投影变换（单应矩阵 H）。RANSAC 每次随机抽 4 对点拟合 H，统计重投影误差小于 5 px 的支持点数；重复迭代取内点最多的模型，将不符合该几何关系的红线直接剔除。",
        size=11.4, color=C_BODY, line_spacing=1.40,
    )
    add_conclusion(
        s31_4, 6.94, 5.82, 5.65, 0.86,
        "RANSAC 把局部点匹配升级为全局几何验证，后续 3.2 与 3.3 均沿用这一核心思路。",
        color=C_RED, size=14.0,
    )
    add_page_num(s31_4, 37)

    # ================================================================
    # P38: 3.1 错例分析与 SIFT 局限
    # ================================================================
    s31_5 = prs.slides.add_slide(blank)
    set_slide_bg(s31_5)
    add_header(s31_5, "3.1 错例分析与 SIFT 局限")

    add_text(s31_5, 0.72, 1.18, 6.00, 0.30, "FIRE 绿通道 RANSAC 真实错例（共 3 对，EER = 1.48%）", size=13.2, bold=True, color=C_INK)

    add_text(s31_5, 0.72, 1.56, 4.60, 0.26, "异眼误接受：fire_eye_20 ↔ fire_eye_01（实测 22 内点）", size=10.8, bold=True, color=C_RED)
    s31_5.shapes.add_picture(asset("p38_sift_err_fa.png"), Inches(0.72), Inches(1.86), width=Inches(4.36))
    add_text(s31_5, 5.20, 2.30, 1.48, 0.40, "22 内点", size=18, bold=True, color=C_RED)
    add_text(s31_5, 5.20, 2.74, 1.48, 0.64, "不同眼睛\n高于阈值 21", size=10.8, color=C_BODY, line_spacing=1.35)

    add_rule(s31_5, 0.72, 4.04, 5.88, 0.010, C_RULE)

    add_text(s31_5, 0.72, 4.16, 4.60, 0.26, "同眼误拒绝：fire_eye_01（实测仅 11 / 4 内点）", size=10.8, bold=True, color=C_BLUE)
    s31_5.shapes.add_picture(asset("p38_sift_err_fr.png"), Inches(0.72), Inches(4.46), width=Inches(4.36))
    add_text(s31_5, 5.20, 4.90, 1.48, 0.40, "11 内点", size=18, bold=True, color=C_BLUE)
    add_text(s31_5, 5.20, 5.34, 1.48, 0.64, "同一只眼\n低于阈值 21", size=10.8, color=C_BODY, line_spacing=1.35)

    add_rule(s31_5, 6.78, 1.24, 0.012, 5.55, C_RULE)

    add_text(s31_5, 7.06, 1.24, 5.52, 0.34, "为何还要继续探索 3.2 与 3.3？", size=14.5, bold=True, color=C_INK)
    lim_pts = [
        ("1. 真假边界仍有交叉（EER = 1.48%）",
         "部分异眼在局部纹理相似处凑出 22 个假内点，反而高过困难同眼的 11 个真内点，开集设阈仍有误识风险。"),
        ("2. 关键点过于冗余，匹配耗时极高",
         "绿通道单图提取约 2000 个通用纹理点，FIRE 上 1:81 匹配耗时达 3.58 秒/图，难以实时部署。"),
        ("3. 缺乏明确的眼底血管语义",
         "SIFT 属于自然图像通用算子，大量点落在非血管背景纹理上，对失焦模糊与暗光较为敏感。"),
    ]
    ly = 1.74
    for li, (lh, lb) in enumerate(lim_pts):
        add_text(s31_5, 7.06, ly, 5.52, 0.30, lh, size=12.6, bold=True, color=C_INK)
        add_text(s31_5, 7.06, ly + 0.34, 5.52, 0.84, lb, size=11.3, color=C_BODY, line_spacing=1.38)
        if li < 2:
            add_rule(s31_5, 7.06, ly + 1.22, 5.52, 0.010, C_RULE)
        ly += 1.34

    add_conclusion(
        s31_5, 7.06, 5.84, 5.52, 0.90,
        "SIFT 靠 2000 点取得高检索率，但耗时高达 3.58 秒且 EER 仍有 1.48%，因此进一步探索专用血管点与深度关键点。",
        color=C_RED, size=13.8,
    )
    add_page_num(s31_5, 38)

    # ================================================================
    # P39: 3.1 阶段成绩汇总（AA 排行榜：2.1 + 2.2 + 3.1 SIFT 跨越弧线）
    # ================================================================
    s31_6 = prs.slides.add_slide(blank)
    set_slide_bg(s31_6)
    add_header(s31_6, "3.1 阶段成绩汇总")

    s31_6.shapes.add_picture(asset("p39_aa_31_sift.png"), Inches(0.84), Inches(1.16), width=Inches(11.64))

    add_conclusion(
        s31_6, 0.84, 5.96, 11.64, 0.56,
        "绿通道 CLAHE、圆形掩码与 Ratio+RANSAC 将 SIFT 在 FIRE 上提升 34.1%，双库 Top-1 均达 100.0%。",
        color=C_RED, size=14.6,
    )
    add_page_num(s31_6, 39)

    # ================================================================
    # P40: 3.2 小节分隔页（左纯标题 + 右双图预告）
    # ================================================================
    add_subsection_divider(
        prs, blank, "3.2", "血管结构关键点",
        ["p34_step2_prob.png", "p34_step4_kpts.png"],
        page_num=40, show_arrow=True,
    )

    # ================================================================
    # P34: 3.2 血管骨架与分叉关键点提取
    # ================================================================
    s34 = prs.slides.add_slide(blank)
    set_slide_bg(s34)
    add_header(s34, "3.2 血管骨架与分叉关键点提取")

    add_text(s34, 0.72, 1.18, 11.80, 0.32, "血管分叉点提取流程",
             size=13.5, bold=True, color=C_INK)
    pipe_items = [
        ("p34_step1_raw.png",  "1. 眼底原图（512²）", C_BODY),
        ("p34_step2_prob.png", "2. Frangi + 0.5×Sato 血管图", C_BODY),
        ("p34_step3_skel.png", "3. 自适应 Otsu + 单像素骨架", C_BODY),
        ("p34_step4_kpts.png", "4. 分叉聚类 + NMS（61 点）", C_GREEN),
    ]
    for idx, (fn, cap, col) in enumerate(pipe_items):
        px = 0.82 + idx * 3.12
        s34.shapes.add_picture(asset(fn), Inches(px), Inches(1.56), width=Inches(2.14))
        add_text(s34, px - 0.14, 3.74, 2.42, 0.30, cap, size=10.8, bold=(idx == 3), color=col, align=PP_ALIGN.CENTER)
        if idx < 3:
            add_arrow_right(s34, px + 2.34, 2.52, 0.44, 0.22, color=C_MUTED)

    add_rule(s34, 0.72, 4.16, 11.89, 0.012, C_RULE)

    s34.shapes.add_picture(asset("p34_bifurcation_zoom.png"), Inches(0.72), Inches(4.30), width=Inches(5.78))
    add_rule(s34, 6.76, 4.30, 0.012, 2.56, C_RULE)

    add_text(s34, 7.04, 4.32, 5.55, 0.34, "关键点定义与筛选", size=14, bold=True, color=C_INK)
    add_text(
        s34, 7.04, 4.70, 5.55, 1.10,
        "在单像素骨架上定位 8 邻域度数 ≥ 3 的血管分叉/交叉点；3×3 邻域先聚类合并为单点，再按关联分支总长排序并做 14 px 非极大值抑制（NMS），每图仅保留约 44 个语义明确的结构点。",
        size=11.8, color=C_BODY, line_spacing=1.42,
    )
    add_conclusion(
        s34, 7.04, 5.92, 5.55, 0.88,
        "无需训练，每张眼底仅靠约 44 个血管分叉点即可完成识别。",
        color=C_RED, size=14.6,
    )
    add_page_num(s34, 41)

    # ================================================================
    # P35: 3.2 局部极坐标描述子设计（第二步：怎么描述点）
    # ================================================================
    s35 = prs.slides.add_slide(blank)
    set_slide_bg(s35)
    add_header(s35, "3.2 局部极坐标描述子设计")

    add_text(s35, 0.72, 1.22, 6.20, 0.34, "极坐标统计分叉朝向", size=14, bold=True, color=C_INK)
    s35.shapes.add_picture(asset("p36_polar_grid_real.png"), Inches(0.72), Inches(1.66), height=Inches(3.42))
    add_text(
        s35, 0.72, 5.42, 6.22, 1.15,
        "以分叉点为圆心，在 3 个同心环与 16 个方向扇区内统计骨架像素并归一化，直接记录各条分支的延伸朝向。",
        size=11.8, color=C_BODY, line_spacing=1.45,
    )

    add_rule(s35, 7.18, 1.24, 0.012, 5.55, C_RULE)

    add_text(s35, 7.46, 1.22, 5.15, 0.34, "为何不做旋转不变", size=14, bold=True, color=C_INK)
    s35.shapes.add_picture(asset("p36_desc_compare.png"), Inches(7.42), Inches(1.64), width=Inches(5.22))
    add_text(
        s35, 7.46, 4.76, 5.15, 0.86,
        "Shape Context 取傅里叶幅值换取旋转不变，却抹掉了分支朝向这一关键线索；眼底实拍旋转小于 7°，小角度旋转交由后端 RANSAC 显式对齐更优。",
        size=11.6, color=C_BODY, line_spacing=1.40,
    )
    add_conclusion(
        s35, 7.46, 5.76, 5.15, 0.96,
        "保留分支绝对方向使 FIRE 从 85.4% 升至 97.6%，旋转交由后端几何验证处理。",
        color=C_RED, size=14.2,
    )
    add_page_num(s35, 42)

    # ================================================================
    # P36: 3.2 两点相似 RANSAC 几何验证（第三步：真实眼底图直观看懂）
    # ================================================================
    s36 = prs.slides.add_slide(blank)
    set_slide_bg(s36)
    add_header(s36, "3.2 两点相似 RANSAC 几何验证")

    add_text(s36, 0.72, 1.24, 5.30, 0.28, "Hungarian 局部匹配：27 对中混入 14 对交叉错配（红线）",
             size=12.0, bold=True, color=C_RED)
    s36.shapes.add_picture(asset("p36_eye16_hungarian.png"), Inches(0.84), Inches(1.56), width=Inches(5.05))

    add_rule(s36, 0.72, 4.10, 5.25, 0.010, C_RULE)

    add_text(s36, 0.72, 4.22, 5.30, 0.28, "两点相似 RANSAC：剔除全部错配，保留 15 个一致内点（绿线）",
             size=12.0, bold=True, color=C_GREEN)
    s36.shapes.add_picture(asset("p36_eye16_ransac.png"), Inches(0.84), Inches(4.54), width=Inches(5.05))

    add_rule(s36, 6.26, 1.24, 0.012, 5.60, C_RULE)

    ransac_pts = [
        ("1. 局部匹配的局限",
         "Hungarian 仅比较单个分叉的局部特征相似度，未考虑空间位置关系，容易把不同区域的相似分叉误配在一起（图中交叉红线）。"),
        ("2. 两点 RANSAC 如何筛选",
         "与 3.1 的四点单应矩阵不同，3.2 的稀疏分叉点每次只需挑 2 对候选点，即可推算出整张眼的平移、旋转与缩放（相似变换）；再用该变换检验其余点，误差小于 8 px 记为一致内点。"),
        ("3. 带来的直接效果",
         "用一致内点数主导打分后，FIRE 准确率从 90.2% 升至 95.1%；同时自动过滤短分支带来的毛刺假点，使后续保留短分支继续提分至 97.6%。"),
    ]
    ry = 1.38
    for idx_r, (rh, rb) in enumerate(ransac_pts):
        add_text(s36, 6.62, ry, 5.95, 0.34, rh, size=14.2, bold=True, color=C_INK)
        add_text(s36, 6.62, ry + 0.38, 5.95, 0.96, rb, size=11.8, color=C_BODY, line_spacing=1.42)
        if idx_r < 2:
            add_rule(s36, 6.62, ry + 1.40, 5.95, 0.010, C_RULE)
        ry += 1.52

    add_conclusion(
        s36, 6.62, 5.98, 5.95, 0.88,
        "RANSAC 用整张眼的统一运动规律清除了局部错配，让稀疏分叉点在大位移下依然准确对齐。",
        color=C_RED, size=14.4,
    )
    add_page_num(s36, 43)

    # ================================================================
    # P37: 3.2 双库五步正向演进（方法讲完后收口定量总表）
    # ================================================================
    s37 = prs.slides.add_slide(blank)
    set_slide_bg(s37)
    add_header(s37, "3.2 双库五步正向演进")

    add_text(s37, 0.72, 1.22, 6.50, 0.34, "五步演进曲线（纯 RGB 输入）", size=13.5, bold=True, color=C_INK)
    s37.shapes.add_picture(asset("p35_stack_evolution.png"), Inches(0.64), Inches(1.66), width=Inches(6.62))

    add_rule(s37, 7.46, 1.24, 0.012, 5.55, C_RULE)

    add_text(s37, 7.72, 1.22, 4.92, 0.34, "正向叠加指标（Rank-1 / mAP）", size=13.5, bold=True, color=C_INK)
    add_booktabs_table(
        s37, 7.72, 1.64, 4.92, 3.00,
        [("阶段", "Vistel 自提取", "FIRE", "均点数"),
         ("S1 基础骨架前端", "90.0% / 86.0%", "53.7% / 57.2%", "8 / 11"),
         ("S2 + Sato 细分支", "97.5% / 96.3%", "90.2% / 89.1%", "21 / 22"),
         ("S3 + Otsu 0.7", "97.5% / 97.5%", "90.2% / 90.9%", "26 / 29"),
         ("S4 + 两点 RANSAC", "100.0% / 100.0%", "95.1% / 95.8%", "26 / 29"),
         ("S5 + 保留短叶枝", "100.0% / 100.0%", "97.6% / 97.3%", "44 / 44")],
        col_widths=[1.48, 1.44, 1.32, 0.68], row_heights=[0.48, 0.50, 0.50, 0.50, 0.50, 0.52],
        highlight_row=5, font_size=9.8,
    )
    add_conclusion(
        s37, 7.72, 5.14, 4.92, 1.05,
        "补回细血管与引入 RANSAC 带来最主要提升，双库最终达到 100.0% 与 97.6%。",
        color=C_RED, size=14.4,
    )
    add_page_num(s37, 44)

    # ================================================================
    # P38: 3.2 匹配实例与唯一错例分析
    # ================================================================
    s38 = prs.slides.add_slide(blank)
    set_slide_bg(s38)
    add_header(s38, "3.2 匹配实例与唯一错例分析")

    # Left: Two real FIRE successes (including eye_16 which failed in 2.1 HOG!)
    add_text(s38, 0.72, 1.20, 5.85, 0.32, "成功案例 · 大位移下仍保持平行一致内点", size=14, bold=True, color=C_GREEN)

    add_text(s38, 0.72, 1.56, 4.10, 0.24, "FIRE eye_00（常规高重叠同眼）", size=10.8, color=C_BODY)
    s38.shapes.add_picture(asset("p38_match_fire_ok00.png"), Inches(0.72), Inches(1.84), width=Inches(4.02))
    add_text(s38, 4.90, 2.22, 1.62, 0.44, "20 内点", size=20, bold=True, color=C_GREEN)
    add_text(s38, 4.90, 2.68, 1.62, 0.68, "得分 20.23\nTop-1 命中", size=11, color=C_BODY, line_spacing=1.35)

    add_rule(s38, 0.72, 3.92, 5.72, 0.010, C_RULE)

    add_text(s38, 0.72, 4.02, 4.30, 0.24, "FIRE eye_16（2.1 HOG 曾因视盘出画失手）", size=10.8, bold=True, color=C_BLUE)
    s38.shapes.add_picture(asset("p38_match_fire_ok16.png"), Inches(0.72), Inches(4.30), width=Inches(4.02))
    add_text(s38, 4.90, 4.68, 1.62, 0.44, "15 内点", size=20, bold=True, color=C_BLUE)
    add_text(s38, 4.90, 5.14, 1.62, 0.68, "得分 15.24\n大位移命中", size=11, color=C_BODY, line_spacing=1.35)

    add_rule(s38, 6.68, 1.24, 0.012, 4.96, C_RULE)

    # Right: Sole Rank-1 failure on FIRE (fire_eye_24_img0)
    add_text(s38, 6.96, 1.20, 5.65, 0.32, "唯一失手 · FIRE eye_24（低对比 + 极小重叠）", size=14, bold=True, color=C_RED)

    add_text(s38, 6.96, 1.56, 4.10, 0.24, "错误 Top-1：匹配到陌生眼 eye_01", size=10.8, bold=True, color=C_RED)
    s38.shapes.add_picture(asset("p38_match_fail_wrong.png"), Inches(6.96), Inches(1.84), width=Inches(4.02))
    add_text(s38, 11.12, 2.22, 1.55, 0.44, "6 假内点", size=20, bold=True, color=C_RED)
    add_text(s38, 11.12, 2.68, 1.55, 0.68, "得分 6.19\n偶然对齐", size=11, color=C_BODY, line_spacing=1.35)

    add_rule(s38, 6.96, 3.92, 5.65, 0.010, C_RULE)

    add_text(s38, 6.96, 4.02, 4.10, 0.24, "真实身份 Rank-5：同眼 eye_24 共享分叉过少", size=10.8, color=C_BLUE)
    s38.shapes.add_picture(asset("p38_match_fail_true.png"), Inches(6.96), Inches(4.30), width=Inches(4.02))
    add_text(s38, 11.12, 4.68, 1.55, 0.44, "5 真内点", size=20, bold=True, color=C_BLUE)
    add_text(s38, 11.12, 5.14, 1.55, 0.68, "得分 5.20\n仅差 1 点", size=11, color=C_BODY, line_spacing=1.35)

    add_conclusion(
        s38, 0.72, 6.40, 11.89, 0.50,
        "血管结构点能正确匹配视盘出画的大位移样本；仅在视野重叠极小、共享分叉不足（5 点）时易被偶然假对齐反超。",
        color=C_RED, size=14.6,
    )
    add_page_num(s38, 45)

    # ================================================================
    # P39: 3.2 阶段成绩汇总（AA 三色跨栏排行榜：2.1 + 2.2 + 3.2）
    # ================================================================
    s39 = prs.slides.add_slide(blank)
    set_slide_bg(s39)
    add_header(s39, "3.2 阶段成绩汇总")

    s39.shapes.add_picture(asset("p39_aa_leapfrog_3routes.png"), Inches(0.84), Inches(1.16), width=Inches(11.64))

    add_conclusion(
        s39, 0.84, 5.96, 11.64, 0.56,
        "无需训练，3.2 仅用约 44 个血管分叉点就将 FIRE 提高到 97.6%（+43.9%）、Vistel 达 100.0%，点数量远少于 SIFT。",
        color=C_RED, size=14.6,
    )
    add_page_num(s39, 46)

    # ================================================================
    # P40: 3.3 小节分隔页（左纯标题 + 右双图预告）
    # ================================================================
    add_subsection_divider(
        prs, blank, "3.3", "深度学习关键点",
        ["p41_s2_heatmap.png", "p41_s3_kpts.png"],
        page_num=47, show_arrow=True,
    )

    # ================================================================
    # P41: 3.3 SuperRetina 模型简介（左真图对比 + 右三段平实介绍）
    # ================================================================
    s41_intro = prs.slides.add_slide(blank)
    set_slide_bg(s41_intro)
    add_header(s41_intro, "3.3 SuperRetina 模型简介")

    add_text(s41_intro, 0.72, 1.24, 6.00, 0.34, "同一张眼底图上的取点对比（FIRE 样本）",
             size=13.8, bold=True, color=C_INK)

    s41_intro.shapes.add_picture(asset("p41_intro_vessel_kpts.png"), Inches(0.76), Inches(1.88), width=Inches(2.68))
    add_arrow_right(s41_intro, 3.56, 3.12, 0.34, 0.20, color=C_MUTED)
    s41_intro.shapes.add_picture(asset("p41_intro_sr_kpts.png"), Inches(4.02), Inches(1.88), width=Inches(2.68))

    add_text(s41_intro, 0.64, 4.74, 2.92, 0.32, "手工血管分叉点（44 点）",
             size=11.8, bold=True, color=C_GREEN, align=PP_ALIGN.CENTER)
    add_text(s41_intro, 0.64, 5.10, 2.92, 0.54, "依赖血管骨架提取\n主要集中在粗血管分叉处",
             size=10.6, color=C_MUTED, align=PP_ALIGN.CENTER, line_spacing=1.35)

    add_text(s41_intro, 3.90, 4.74, 2.92, 0.32, "SuperRetina 关键点（474 点）",
             size=11.8, bold=True, color=C_VIOLET, align=PP_ALIGN.CENTER)
    add_text(s41_intro, 3.90, 5.10, 2.92, 0.54, "网络端到端学习\n94.9% 均匀分布于视盘外围",
             size=10.6, color=C_MUTED, align=PP_ALIGN.CENTER, line_spacing=1.35)

    add_rule(s41_intro, 6.96, 1.26, 0.012, 5.50, C_RULE)

    intro_pts = [
        ("1. 模型出处",
         "ECCV 2022 提出的眼底专用半监督关键点模型（Liu et al.），课程资料推荐的深度局部特征代表方法。"),
        ("2. 端到端双分支",
         "单一网络共享编码特征，一次前向同时输出关键点位置与 256 维局部描述子，无需手工血管分割与固定规则。"),
        ("3. 眼底场景特点",
         "针对眼底标注稀少、对比度不均与大位移设计，单图稳定提取约 450 个均匀关键点，对视盘偏移容错率高。"),
    ]
    y_in = 1.28
    for idx_in, (h_in, b_in) in enumerate(intro_pts):
        add_text(s41_intro, 7.26, y_in, 5.32, 0.32, h_in, size=13.5, bold=True, color=C_INK)
        add_text(s41_intro, 7.26, y_in + 0.36, 5.32, 0.90, b_in, size=11.6, color=C_BODY, line_spacing=1.40)
        if idx_in < 2:
            add_rule(s41_intro, 7.26, y_in + 1.32, 5.32, 0.010, C_RULE)
        y_in += 1.46

    add_conclusion(
        s41_intro, 7.26, 5.76, 5.32, 0.96,
        "SuperRetina 将眼底关键点检测与描述子提取统一到同一网络中，无需手工规则即可在全眼底稳定取点。",
        color=C_RED, size=14.0,
    )
    add_page_num(s41_intro, 48)

    # ================================================================
    # P42: 3.3 SuperRetina 原理与渐进扩点（全真图展示，零文字方框！）
    # ================================================================
    s41 = prs.slides.add_slide(blank)
    set_slide_bg(s41)
    add_header(s41, "3.3 SuperRetina 原理与渐进扩点")

    add_text(s41, 0.72, 1.18, 11.80, 0.30, "一次前向同时输出关键点与描述子", size=13.8, bold=True, color=C_INK)
    s41.shapes.add_picture(asset("p41_s1_raw.png"), Inches(0.76), Inches(1.56), width=Inches(1.92))
    add_text(s41, 0.68, 3.54, 2.08, 0.28, "1. 眼底原图", size=10.8, color=C_BODY, align=PP_ALIGN.CENTER)
    add_arrow_right(s41, 2.82, 2.42, 0.34, 0.20, color=C_MUTED)

    s41.shapes.add_picture(asset("p41_s2_heatmap.png"), Inches(3.30), Inches(1.56), width=Inches(1.92))
    add_text(s41, 3.14, 3.54, 2.24, 0.28, "2. 网络预测热力图", size=10.8, color=C_BODY, align=PP_ALIGN.CENTER)
    add_arrow_right(s41, 5.36, 2.42, 0.34, 0.20, color=C_MUTED)

    s41.shapes.add_picture(asset("p41_s3_kpts.png"), Inches(5.84), Inches(1.56), width=Inches(1.92))
    add_text(s41, 5.66, 3.54, 2.28, 0.28, "3. 筛选均匀关键点（约 448 点）", size=10.8, bold=True, color=C_BLUE, align=PP_ALIGN.CENTER)
    add_arrow_right(s41, 7.90, 2.42, 0.34, 0.20, color=C_MUTED)

    s41.shapes.add_picture(asset("p41_s4_match_pair.png"), Inches(8.42), Inches(1.56), width=Inches(4.12))
    add_text(s41, 8.42, 3.54, 4.12, 0.28, "4. 描述子匹配 + RANSAC 几何筛选", size=10.8, bold=True, color=C_GREEN, align=PP_ALIGN.CENTER)

    add_rule(s41, 0.72, 3.98, 11.89, 0.012, C_RULE)

    add_text(s41, 0.72, 4.10, 7.40, 0.30, "PKE 渐进式扩点训练", size=13.8, bold=True, color=C_INK)
    pke_steps = [
        ("p41_pke1_init.png",   "初始少量标注（31 红点）", C_RED),
        ("p41_pke2_expand.png", "跨视角重复命中（青点）", C_BLUE),
        ("p41_pke3_full.png",   "扩充后全眼底均匀布点", C_GREEN),
    ]
    for pi, (pfn, pcap, pcol) in enumerate(pke_steps):
        px = 0.76 + pi * 2.52
        s41.shapes.add_picture(asset(pfn), Inches(px), Inches(4.50), width=Inches(1.92))
        add_text(s41, px - 0.24, 6.46, 2.40, 0.32, pcap, size=10.2, bold=(pi == 2), color=pcol, align=PP_ALIGN.CENTER)
        if pi < 2:
            add_arrow_right(s41, px + 2.04, 5.38, 0.34, 0.18, color=C_MUTED)

    add_rule(s41, 8.20, 4.14, 0.012, 2.66, C_RULE)

    add_text(
        s41, 8.46, 4.24, 4.14, 1.38,
        "人工标注数百个眼底关键点成本很高。SuperRetina 先从少量分叉点起步，每轮把不同视角下在同一位置重复检出的新点加入训练，逐步把关键点铺满全眼底。",
        size=11.5, color=C_BODY, line_spacing=1.42,
    )
    add_conclusion(
        s41, 8.46, 5.76, 4.14, 1.00,
        "无需手工设计特征，网络直接在全眼底均匀提取稳定关键点与描述子。",
        color=C_RED, size=13.8,
    )
    add_page_num(s41, 49)

    # ================================================================
    # P43: 3.3 实测表现与大角度旋转短板（尝试 -> 分析根因）
    # ================================================================
    s42 = prs.slides.add_slide(blank)
    set_slide_bg(s42)
    add_header(s42, "3.3 实测表现与大角度旋转短板")

    add_text(s42, 0.72, 1.22, 6.00, 0.32, "FIRE 实测结果",
             size=13.5, bold=True, color=C_INK)
    add_booktabs_table(
        s42, 0.72, 1.62, 6.00, 2.28,
        [("测试场景（FIRE 41×81）", "Top-1", "真同眼均内点"),
         ("洁净原图", "100.0%", "249.3"),
         ("严重失焦模糊", "100.0%", "88.3"),
         ("暗光 + 噪声", "100.0%", "94.9"),
         ("大角度旋转 +30°", "9.8%", "0.6")],
        col_widths=[3.10, 1.35, 1.55], row_heights=[0.46, 0.45, 0.45, 0.45, 0.47],
        highlight_row=4, font_size=10.6,
    )
    s42.shapes.add_picture(asset("p42_rot_decay_clean.png"), Inches(0.68), Inches(4.06), width=Inches(6.04))

    add_rule(s42, 6.96, 1.24, 0.012, 5.55, C_RULE)

    add_text(s42, 7.26, 1.28, 5.32, 0.36, "为何超过 20° 突然失效？", size=15, bold=True, color=C_INK)
    pts_42 = [
        ("1. 训练增强仅含 ±3° 旋转",
         "查看官方训练代码 train_util.py，描述子分支的旋转增强被限制在 [-3°, +3°]，网络几乎没见过大角度旋转后的局部血管。"),
        ("2. 拍摄设备角度差异",
         "台式眼底相机有下巴托固定，实拍偏转小于 7°，原版模型够用；换作便携设备歪拍超过 20° 时，描述子迅速失效，准确率跌至 9.8%。"),
    ]
    y42 = 1.84
    for i42, (h42, b42) in enumerate(pts_42):
        add_text(s42, 7.26, y42, 5.32, 0.34, h42, size=13.4, bold=True, color=C_INK)
        add_text(s42, 7.26, y42 + 0.38, 5.32, 1.12, b42, size=11.8, color=C_BODY, line_spacing=1.44)
        if i42 == 0:
            add_rule(s42, 7.26, y42 + 1.58, 5.32, 0.010, C_RULE)
        y42 += 1.78

    add_conclusion(
        s42, 7.26, 5.66, 5.32, 1.00,
        "原版在正常、模糊与暗光下均达 100%，但训练旋转范围仅 ±3°，超过 20° 准确率骤降。",
        color=C_RED, size=14.4,
    )
    add_page_num(s42, 50)

    # ================================================================
    # P44: 3.3 自监督旋转微调原理（真图直观看清“保持不变 vs 重点调整”）
    # ================================================================
    s43 = prs.slides.add_slide(blank)
    set_slide_bg(s43)
    add_header(s43, "3.3 自监督旋转微调原理")

    add_text(s43, 0.72, 1.16, 11.80, 0.30, "用同一张原图与随机旋转图构造自监督训练",
             size=13.8, bold=True, color=C_INK)
    s43.shapes.add_picture(asset("p43_rot_pair_abc.png"), Inches(3.14), Inches(1.50), height=Inches(3.40))

    add_rule(s43, 0.72, 5.04, 11.89, 0.012, C_RULE)

    add_text(s43, 0.72, 5.16, 5.70, 0.34, "保持不变的部分", size=14, bold=True, color=C_BLUE)
    add_text(
        s43, 0.72, 5.56, 5.75, 1.30,
        "• 仅用 Vistel 底库 158 张原图训练，不使用 Query 与任何 FIRE 图像；\n"
        "• 冻结官方原版作为教师，在原图上提供稳定的关键点位置与热力图；\n"
        "• 检测分支仅用低学习率微调，基本保留原有的找点位置。",
        size=11.2, color=C_BODY, line_spacing=1.45,
    )

    add_rule(s43, 6.66, 5.16, 0.012, 1.66, C_RULE)

    add_text(s43, 6.94, 5.16, 5.65, 0.34, "重点调整的部分", size=14, bold=True, color=C_GREEN)
    add_text(
        s43, 6.94, 5.56, 5.65, 0.72,
        "用 3.75 倍学习率重点更新描述子分支：让旋转前后的同一位置（A 与 A'）特征更接近，不同位置（A 与 B'）特征更分散，共训练 18 轮（5.4 分钟）。",
        size=11.2, color=C_BODY, line_spacing=1.40,
    )
    add_conclusion(
        s43, 6.94, 6.34, 5.65, 0.56,
        "不接触测试集且保留原有找点能力，只重点让描述子适应旋转后的血管形态。",
        color=C_RED, size=14.0,
    )
    add_page_num(s43, 51)

    # ================================================================
    # P45: 3.3 旋转微调效果与 TTA 对照
    # ================================================================
    s44 = prs.slides.add_slide(blank)
    set_slide_bg(s44)
    add_header(s44, "3.3 旋转微调效果与 TTA 对照")

    add_text(s44, 0.72, 1.20, 6.00, 0.30, "FIRE eye_03 旋转 +30° 匹配对比",
             size=13.8, bold=True, color=C_INK)

    add_text(s44, 0.72, 1.56, 4.30, 0.26, "微调前（官方原版）", size=11.2, bold=True, color=C_RED)
    s44.shapes.add_picture(asset("p44_rot30_before.png"), Inches(0.72), Inches(1.86), width=Inches(4.32))
    add_text(s44, 5.18, 2.34, 1.48, 0.42, "0 内点", size=20, bold=True, color=C_RED)
    add_text(s44, 5.18, 2.80, 1.48, 0.62, "无法匹配\n检索失败", size=11, color=C_BODY, line_spacing=1.35)

    add_rule(s44, 0.72, 4.04, 5.88, 0.010, C_RULE)

    add_text(s44, 0.72, 4.16, 4.50, 0.26, "微调后（Rot-FT 单次推理）", size=11.2, bold=True, color=C_GREEN)
    s44.shapes.add_picture(asset("p44_rot30_after.png"), Inches(0.72), Inches(4.46), width=Inches(4.32))
    add_text(s44, 5.18, 4.94, 1.48, 0.42, "133 内点", size=20, bold=True, color=C_GREEN)
    add_text(s44, 5.18, 5.40, 1.48, 0.62, "单次前向\nTop-1 命中", size=11, color=C_BODY, line_spacing=1.35)

    add_rule(s44, 6.78, 1.24, 0.012, 5.55, C_RULE)

    add_text(s44, 7.04, 1.20, 5.55, 0.30, "0°–45° 旋转准确率曲线（FIRE）", size=13.8, bold=True, color=C_INK)
    s44.shapes.add_picture(asset("p43_rot_rescue_clean.png"), Inches(6.98), Inches(1.58), width=Inches(5.64))
    add_text(
        s44, 7.04, 5.16, 5.55, 0.66,
        "微调后在正常与暗光下仍为 100%（模糊 92.7%），单次推理把 +30° 从 9.8% 提到 100.0%；若需应对 45° 极端旋转，多角度 TTA-5 可全程 100%，但耗时增至 5 倍。",
        size=11.2, color=C_BODY, line_spacing=1.36,
    )
    add_conclusion(
        s44, 7.04, 5.96, 5.55, 0.84,
        "旋转微调不增加推理耗时，将 FIRE +30° 准确率从 9.8% 提升至 100.0%。",
        color=C_RED, size=14.0,
    )
    add_page_num(s44, 52)

    # ================================================================
    # P46: 3.3 阶段成绩汇总（Vistel 排除 SuperRetina，仅在 FIRE 横向对比）
    # ================================================================
    s45 = prs.slides.add_slide(blank)
    set_slide_bg(s45)
    add_header(s45, "3.3 阶段成绩汇总")

    s45.shapes.add_picture(asset("p46_aa_4routes.png"), Inches(0.84), Inches(1.18), width=Inches(11.64))

    add_text(
        s45, 0.84, 5.58, 11.64, 0.34,
        "说明：SuperRetina 官方预训练包含 Vistel 图像，故 Vistel 榜不纳入 SuperRetina，仅在 FIRE 上对比。",
        size=11.2, color=C_MUTED, align=PP_ALIGN.CENTER,
    )
    add_conclusion(
        s45, 0.84, 6.02, 11.64, 0.54,
        "SuperRetina 在 FIRE 上达到 100.0% 且 EER 降至 0%，微调后单次推理可稳定应对 ±30° 旋转。",
        color=C_RED, size=14.8,
    )
    add_page_num(s45, 53)

    # ================================================================
    # P47: 第 4 章分隔页（4 全景对比与总结）
    # ================================================================
    add_chapter_divider(
        prs, blank, "4", "全景对比与总结",
        ["4.1  多路线横向对比", "4.2  两阶段级联加速", "4.3  认证阈值与 FAR/FRR", "4.4  场景选型与项目总结"],
        page_num=54,
    )

    # ================================================================
    # P55: 4.1 五条路线全景对比
    # ================================================================
    s48 = prs.slides.add_slide(blank)
    set_slide_bg(s48)
    add_header(s48, "4.1 五条路线全景对比")

    add_booktabs_table(
        s48, 0.72, 1.32, 11.89, 3.96,
        [("技术路线", "FIRE", "Vistel", "1:81 匹配耗时", "是否训练", "位移与旋转表现", "主要局限"),
         ("2.1 传统全局 (HOG)", "87.8%", "100.0%", "0.35 ms", "否", "小平移有效 / 小角度", "视盘出画与暗光下容易出错"),
         ("2.2 深度全局 (ResNet50)", "65.9%", "95.0%", "0.42 ms", "冻结预训练", "依赖视盘裁切定位", "大位移下易失准，但检索很快"),
         ("3.1 通用关键点 (SIFT)", "100.0%", "100.0%", "3578 ms", "否", "抗大位移 / 旋转", "约 2000 点匹配极慢；FIRE EER 1.48%"),
         ("3.2 血管结构关键点", "97.6%", "100.0%", "91.3 ms", "否", "抗大位移 / 小角度", "重叠极小时分叉不足；提取耗时高"),
         ("3.3 SuperRetina", "100.0%", "不纳入*", "45.2 ms", "半监督+微调", "抗大位移 / ±30° 旋转", "需 GPU 推理；大底库遍历较慢")],
        col_widths=[2.35, 1.05, 1.00, 1.40, 1.25, 2.00, 2.84],
        row_heights=[0.51, 0.69, 0.69, 0.69, 0.69, 0.69],
        highlight_row=5, font_size=10.6,
        align_cols=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.LEFT, PP_ALIGN.LEFT],
    )
    add_text(
        s48, 0.72, 5.42, 11.89, 0.36,
        "* 说明：SuperRetina 官方预训练包含 Vistel 图像，故 Vistel 栏不纳入对比；匹配耗时以底库特征预提取后的 1:81 检索计。",
        size=10.6, color=C_MUTED,
    )
    add_conclusion(
        s48, 0.72, 5.96, 11.89, 0.62,
        "全局方法不到 1 ms 但在大位移下受限；三条局部路线均将 FIRE 提至 97.6%–100%，其中 SuperRetina 兼顾速度与零误识。",
        color=C_RED, size=14.4,
    )
    add_page_num(s48, 55)

    # ================================================================
    # P56: 4.1 准确率与推理耗时权衡（全部 5 条独立路线）
    # ================================================================
    s49 = prs.slides.add_slide(blank)
    set_slide_bg(s49)
    add_header(s49, "4.1 准确率与推理耗时权衡")

    s49.shapes.add_picture(asset("p49_aa_pareto.png"), Inches(1.22), Inches(1.16), height=Inches(4.32))

    add_text(
        s49, 0.84, 5.68, 11.64, 0.34,
        "2.1 HOG（0.35 ms）与 3.3 SuperRetina（45.2 ms）位于 Pareto 前沿；3.1 SIFT 虽达 100%，但耗时达 3578 ms（慢 79 倍）。",
        size=11.2, color=C_BODY, align=PP_ALIGN.CENTER,
    )
    add_conclusion(
        s49, 0.84, 6.10, 11.64, 0.52,
        "全局特征快但准确率偏低，局部特征准但逐张匹配慢，适合结合使用。",
        color=C_RED, size=14.6,
    )
    add_page_num(s49, 56)

    # ================================================================
    # P50: 4.1 难例对比与局部路线优势
    # ================================================================
    s50 = prs.slides.add_slide(blank)
    set_slide_bg(s50)
    add_header(s50, "4.1 难例对比与局部路线优势")

    add_text(s50, 0.72, 1.18, 5.80, 0.30, "案例一 · 视盘完全出画（FIRE eye_16）", size=13.2, bold=True, color=C_INK)
    s50.shapes.add_picture(asset("p43_rec_eye16.png"), Inches(0.72), Inches(1.52), width=Inches(4.78))
    add_text(s50, 5.80, 1.54, 6.80, 0.30, "全局方法为何出错", size=12.6, bold=True, color=C_RED)
    add_text(s50, 5.80, 1.88, 6.80, 0.64,
             "两张图像平移超过 60%，右图视盘完全移出画面；整图网格严重错位，2.1 视盘锚定与 2.2 视盘裁切均无法对齐。",
             size=11.4, color=C_BODY, line_spacing=1.36)
    add_text(s50, 5.80, 2.58, 6.80, 0.30, "局部方法如何命中", size=12.6, bold=True, color=C_GREEN)
    add_text(s50, 5.80, 2.92, 6.80, 0.64,
             "不依赖视盘位置，SuperRetina 在残余重叠区检出 122 个一致内点，3.2 血管结构亦以 15 个内点正确命中。",
             size=11.4, color=C_BODY, line_spacing=1.36)

    add_rule(s50, 0.72, 3.80, 11.89, 0.012, C_RULE)

    add_text(s50, 0.72, 3.92, 5.80, 0.30, "案例二 · 拍摄明暗反差剧烈（FIRE eye_25）", size=13.2, bold=True, color=C_INK)
    s50.shapes.add_picture(asset("p43_rec_eye25.png"), Inches(0.72), Inches(4.26), width=Inches(4.78))
    add_text(s50, 5.80, 4.28, 6.80, 0.30, "全局方法为何出错", size=12.6, bold=True, color=C_RED)
    add_text(s50, 5.80, 4.62, 6.80, 0.64,
             "同一只眼两次拍摄亮度反差悬殊，整图梯度与像素分布发生整体偏移，全局余弦相似度被其他明亮陌生眼反超。",
             size=11.4, color=C_BODY, line_spacing=1.36)
    add_text(s50, 5.80, 5.32, 6.80, 0.30, "局部方法如何命中", size=12.6, bold=True, color=C_GREEN)
    add_text(s50, 5.80, 5.66, 6.80, 0.56,
             "局部描述子只依赖血管周围的局部结构，受整体亮度变化影响很小，稳定匹配 165 个内点并排在第 1 位。",
             size=11.4, color=C_BODY, line_spacing=1.36)

    add_conclusion(
        s50, 0.72, 6.46, 11.89, 0.44,
        "全局特征依赖整图或视盘对齐；局部关键点仅凭残余重叠区的稳定点，在大位移和明暗反差下依然能完成认证。",
        color=C_RED, size=14.0,
    )
    add_page_num(s50, 57)

    # ================================================================
    # P51: 4.2 两阶段级联原理与匹配加速（顶真图流程 + 左下极简 KNN 曲线）
    # ================================================================
    s51 = prs.slides.add_slide(blank)
    set_slide_bg(s51)
    add_header(s51, "4.2 两阶段级联原理与匹配加速")

    add_text(s51, 0.72, 1.18, 11.80, 0.30, "两阶段级联检索流程", size=13.8, bold=True, color=C_INK)

    s51.shapes.add_picture(asset("p51_cascade_q.png"), Inches(0.76), Inches(1.62), width=Inches(1.76))
    add_text(s51, 0.64, 3.44, 2.00, 0.28, "1. 查询眼底图", size=10.6, color=C_BODY, align=PP_ALIGN.CENTER)

    add_arrow_right(s51, 3.20, 2.42, 0.42, 0.20, color=C_BLUE)
    add_text(s51, 2.60, 1.88, 1.62, 0.44, "2.1 HOG 粗排\n约 0.35 ms", size=9.6, bold=True, color=C_BLUE, align=PP_ALIGN.CENTER)

    cand_imgs = [("p51_cascade_c1.png", "候选 1"), ("p51_cascade_c2.png", "候选 2"), ("p51_cascade_c3.png", "候选 K")]
    for ci, (cfn, clbl) in enumerate(cand_imgs):
        cx = 4.30 + ci * 1.14
        s51.shapes.add_picture(asset(cfn), Inches(cx), Inches(1.94), width=Inches(1.04))
        add_text(s51, cx - 0.04, 3.02, 1.12, 0.24, clbl, size=9.2, color=C_MUTED, align=PP_ALIGN.CENTER)
    add_text(s51, 4.24, 3.44, 3.46, 0.28, "2. 筛出 Top-K 候选眼", size=10.6, bold=True, color=C_BLUE, align=PP_ALIGN.CENTER)

    add_arrow_right(s51, 8.10, 2.42, 0.42, 0.20, color=C_VIOLET)
    add_text(s51, 7.68, 1.88, 1.26, 0.44, "SuperRetina\n局部精排", size=9.4, bold=True, color=C_VIOLET, align=PP_ALIGN.CENTER)

    s51.shapes.add_picture(asset("p41_s4_match_pair.png"), Inches(8.98), Inches(1.66), width=Inches(3.62))
    add_text(s51, 8.98, 3.44, 3.62, 0.28, "3. 仅精排前 K 个候选", size=10.6, bold=True, color=C_GREEN, align=PP_ALIGN.CENTER)

    add_rule(s51, 0.72, 3.88, 11.89, 0.012, C_RULE)

    add_text(s51, 0.72, 4.00, 6.00, 0.30, "调低 KNN 比例阈值加速局部匹配", size=13.2, bold=True, color=C_INK)
    s51.shapes.add_picture(asset("p51_knn_clean.png"), Inches(0.68), Inches(4.36), width=Inches(5.68))

    add_rule(s51, 6.62, 4.04, 0.012, 2.74, C_RULE)

    add_text(s51, 6.88, 4.04, 5.70, 0.30, "1. 粗排缩小匹配范围", size=13.0, bold=True, color=C_INK)
    add_text(s51, 6.88, 4.38, 5.70, 0.66,
             "先用 2.1 HOG 在 0.35 ms 内筛出前 K 个候选眼（Top-15 召回 95.1%，高于 ResNet50 的 85.4%），省去对全库逐张精排的开销。",
             size=11.2, color=C_BODY, line_spacing=1.38)
    add_text(s51, 6.88, 5.10, 5.70, 0.30, "2. 收紧 KNN 降低单次耗时", size=13.0, bold=True, color=C_INK)
    add_text(s51, 6.88, 5.44, 5.70, 0.66,
             "精排阶段将最近邻比例阈值从官方 0.90 调至 0.80，过滤弱歧义点对；在 FIRE 保持 100% 准确率的同时提速约 3 倍，并减少陌生人误配。",
             size=11.2, color=C_BODY, line_spacing=1.38)
    add_conclusion(
        s51, 6.88, 6.18, 5.70, 0.62,
        "先用 HOG 缩小匹配范围，再调低 KNN 阈值减少冗余点对，显著降低检索耗时。",
        color=C_RED, size=13.8,
    )
    add_page_num(s51, 58)

    # ================================================================
    # P52: 4.2 两阶段级联实测效果（突出 Top-15）
    # ================================================================
    s52 = prs.slides.add_slide(blank)
    set_slide_bg(s52)
    add_header(s52, "4.2 两阶段级联实测效果")

    s52.shapes.add_picture(asset("p52_cascade_clean.png"), Inches(0.66), Inches(1.26), width=Inches(7.02))

    add_rule(s52, 7.82, 1.26, 0.012, 5.52, C_RULE)

    add_text(s52, 8.10, 1.32, 4.52, 0.34, "1. FIRE 准确率与耗时", size=14.0, bold=True, color=C_INK)
    add_text(s52, 8.10, 1.72, 4.52, 1.28,
             "取 Top-15 候选时，FIRE 准确率从仅用 HOG 的 87.8% 提升到 95.1%；单图匹配耗时仅 8.7 ms，比全库精排（45.6 ms）快 5.2 倍。",
             size=11.6, color=C_BODY, line_spacing=1.44)

    add_rule(s52, 8.10, 3.16, 4.52, 0.010, C_RULE)

    add_text(s52, 8.10, 3.36, 4.52, 0.34, "2. Vistel 表现与漏检原因", size=14.0, bold=True, color=C_INK)
    add_text(s52, 8.10, 3.76, 4.52, 1.48,
             "Vistel 上取 Top-5 即达 100.0%（耗时 3.8 ms）；FIRE 上有 2 例视盘完全出画的样本未进入 HOG 前 15，改用全库精排可全部找回。",
             size=11.6, color=C_BODY, line_spacing=1.44)

    add_conclusion(
        s52, 8.10, 5.56, 4.52, 1.08,
        "选用 Top-15 时，级联方案在 8.7 ms 内将 FIRE 准确率提高到 95.1%，兼顾了准确率与速度。",
        color=C_RED, size=14.2,
    )
    add_page_num(s52, 59)

    # ================================================================
    # P53: 4.3 级联系统阈值 T 对 FAR 与 FRR 的影响（单图极简，紧承 4.2 级联）
    # ================================================================
    s53 = prs.slides.add_slide(blank)
    set_slide_bg(s53)
    add_header(s53, "4.3 级联系统阈值 T 对 FAR 与 FRR 的影响")

    add_text(s53, 0.72, 1.20, 6.95, 0.30, "HOG + SuperRetina Top-15 级联在 FIRE 上的 FAR / FRR 曲线", size=13.5, bold=True, color=C_INK)
    s53.shapes.add_picture(asset("p53_cascade_far_frr.png"), Inches(0.66), Inches(1.62), width=Inches(6.92))

    add_rule(s53, 7.80, 1.26, 0.012, 5.52, C_RULE)

    add_text(s53, 8.08, 1.34, 4.54, 0.34, "1. 阈值高低的影响", size=14.0, bold=True, color=C_INK)
    add_text(s53, 8.08, 1.74, 4.54, 1.28,
             "实际使用时需设定内点数阈值 T 来决定是否放行：T 低于 13 时陌生人容易通过（FAR 上升）；T 高于 88 时本人容易被误拒（FRR 上升）。",
             size=11.6, color=C_BODY, line_spacing=1.44)

    add_rule(s53, 8.08, 3.16, 4.54, 0.010, C_RULE)

    add_text(s53, 8.08, 3.36, 4.54, 0.34, "2. 推荐取 T = 35", size=14.0, bold=True, color=C_INK)
    add_text(s53, 8.08, 3.76, 4.54, 1.54,
             "在 [13, 88] 区间内，级联系统保持 0% FAR 与 4.9% FRR（即粗排漏掉的 2 例，全库精排时为 0%）。取 T = 35 距两端边界均有余量，高保密场景可调高至 45–50。",
             size=11.6, color=C_BODY, line_spacing=1.44)

    add_conclusion(
        s53, 8.08, 5.56, 4.54, 1.08,
        "取 T = 35 时级联系统在 FIRE 上误识率为 0%，可根据实际安全要求左右微调。",
        color=C_RED, size=14.2,
    )
    add_page_num(s53, 60)

    # ================================================================
    # P54: 4.4 场景选型与项目总结
    # ================================================================
    s55 = prs.slides.add_slide(blank)
    set_slide_bg(s55)
    add_header(s55, "4.4 场景选型与项目总结")

    add_text(s55, 0.72, 1.18, 11.89, 0.30, "不同部署场景的路线建议", size=13.8, bold=True, color=C_INK)
    add_booktabs_table(
        s55, 0.72, 1.54, 11.89, 2.52,
        [("应用场景", "推荐方案", "选型依据"),
         ("台式固定眼底相机（偏转 < 7°）", "3.3 SuperRetina（knn = 0.80）", "FIRE 100.0%，单图匹配 45.2 ms，对模糊与暗光稳定"),
         ("便携 / 手持设备（歪拍 ±30°）", "3.3 SuperRetina 旋转微调版", "单次推理不增耗时，+30° 准确率由 9.8% 提升至 100.0%"),
         ("无 GPU / 无训练轻量部署", "3.2 血管结构 / 2.1 HOG", "纯 CPU 运行、无需训练；小位移用 HOG，大位移用血管结构"),
         ("大规模底库实时检索", "2.1 HOG 粗排 + 3.3 精排级联", "8.7 ms 将 FIRE 提至 95.1%，Vistel 3.8 ms 达 100.0%")],
        col_widths=[3.25, 3.20, 5.44],
        row_heights=[0.46, 0.51, 0.51, 0.51, 0.53],
        font_size=11.0,
        align_cols=[PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.LEFT],
    )

    add_rule(s55, 0.72, 4.26, 11.89, 0.012, C_RULE)

    add_text(s55, 0.72, 4.38, 11.89, 0.32, "项目总结", size=13.8, bold=True, color=C_INK)
    summary_items = [
        ("1. 数据清洗", "通过二级去重消除跨集重复图像，并统一裁为正圆去除边缘干扰，确保评估结果可信。"),
        ("2. 问题定位", "对比多种全局特征并统计几何偏移后发现，实拍主要难点是大平移（最高 61.3%），而非小角度旋转（< 7°）。"),
        ("3. 方法演进", "SIFT、血管分叉点与 SuperRetina 依次解决了大位移、冗余耗时与开集误识难题，配合旋转微调、HOG 级联与阈值标定形成完整方案。"),
    ]
    sy = 4.78
    for sh, sb in summary_items:
        add_text(s55, 0.72, sy, 1.50, 0.36, sh, size=11.8, bold=True, color=C_BLUE)
        add_text(s55, 2.28, sy, 10.33, 0.56, sb, size=11.4, color=C_BODY, line_spacing=1.34)
        sy += 0.62

    add_page_num(s55, 61)

    # ================================================================
    # P55: 致谢封底页（极简纯白，呼应封面）
    # ================================================================
    s56 = prs.slides.add_slide(blank)
    set_slide_bg(s56)
    add_text(s56, 0.96, 2.52, 6.20, 0.90, "感谢聆听", size=46, bold=True, color=C_INK)
    add_rule(s56, 0.96, 3.60, 4.40, 0.020, C_BLUE)
    add_text(s56, 0.96, 3.86, 6.20, 0.50, "欢迎各位老师与同学批评指正", size=18, color=C_BODY)
    add_text(s56, 0.96, 5.20, 6.20, 0.80,
             "基于眼底视网膜图像的身份认证\n李镝、陈其名、商汉唐、谢承伯、陈锦骁 · 2026 年 12 月",
             size=13.0, color=C_MUTED, line_spacing=1.65)
    s56.shapes.add_picture(asset("cover_eye.png"), Inches(7.52), Inches(1.06), width=Inches(5.20))
    add_page_num(s56, 62)

    assert len(prs.slides) == 62, f"Expected 62 slides, got {len(prs.slides)}"
    prs.save(OUT_PPTX)
    print(f"Saved complete 62-slide v22 final PPTX successfully: {OUT_PPTX}")


if __name__ == "__main__":
    build_v14()
