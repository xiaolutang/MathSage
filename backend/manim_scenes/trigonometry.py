"""
三角函数图像教学动画 — 3Blue1Brown 风格（含语音同步 + 字幕）

教学内容：单位圆 → 正弦曲线的映射
叙事结构：引入 → 单位圆 → 展开正弦曲线 → 结论

渲染命令：
    python3 manim_scenes/render_trigonometry.py         # 一键渲染
    manim -pql trigonometry.py TrigScene                # 仅渲染视频
"""

from manim import *
import numpy as np

BLUE_D = "#58C4DD"
GREEN_D = "#83C167"
YELLOW_D = "#FFFF00"
ORANGE_D = "#FF862F"
GREY_A = "#BBBBBB"


class TrigScene(Scene):
    """三角函数图像教学动画（~65秒，与旁白同步，底部字幕）。"""

    def construct(self):
        self._setup_sub()
        self._act1_intro()        # ~10.70s
        self._act2_circle()       # ~16.42s
        self._act3_unfold()       # ~21.70s
        self._act4_conclusion()   # ~16.37s
        self.play(FadeOut(self.sub_bg), run_time=0.3)

    # ─── 字幕系统 ─────────────────────────────────────────
    def _setup_sub(self):
        self.sub_bg = Rectangle(
            width=14.2, height=0.6,
            fill_color="#000000", fill_opacity=0.8,
            stroke_width=0,
        ).move_to(DOWN * 3.5)
        self.add(self.sub_bg)
        self.cur_sub = None

    def _sub(self, text, *anims, rt=0.3):
        new = Text(text, font_size=20, color="#CCCCCC")
        new.move_to(DOWN * 3.5)
        all_a = list(anims)
        if self.cur_sub:
            all_a += [FadeOut(self.cur_sub, shift=DOWN * 0.05),
                      FadeIn(new, shift=UP * 0.05)]
        else:
            all_a.append(FadeIn(new))
        self.play(*all_a, run_time=rt)
        if self.cur_sub:
            self.remove(self.cur_sub)
        self.cur_sub = new

    def _sub_off(self, *anims, rt=0.3):
        all_a = list(anims)
        if self.cur_sub:
            all_a.append(FadeOut(self.cur_sub))
        if all_a:
            self.play(*all_a, run_time=rt)
        if self.cur_sub:
            self.remove(self.cur_sub)
            self.cur_sub = None

    # ──────────────────────────────────────────────────────
    # 第一幕：引入（目标 10.70s）
    # ──────────────────────────────────────────────────────
    def _act1_intro(self):
        title = Text("三角函数图像", font_size=52, color=WHITE)
        title.shift(UP * 1.0)
        sub = Text("正弦曲线从何而来？", font_size=26, color=GREY_A)
        sub.next_to(title, DOWN, buff=0.5)

        self._sub("三角函数是描述周期现象的重要工具。",
                  Write(title), rt=2.5)                               # 2.5
        self._sub("正弦曲线是怎么来的？",
                  FadeIn(sub, shift=UP * 0.3), rt=1.5)                # 1.5
        self._sub("它和单位圆有什么关系？")                          # 0.3
        self.wait(4.15)                                               # 4.15
        self._sub_off(FadeOut(title), FadeOut(sub), rt=1.5)          # 1.5
        self.wait(0.75)                                               # 0.75
        # Total: 10.70s

    # ──────────────────────────────────────────────────────
    # 第二幕：单位圆（目标 16.42s）
    # ──────────────────────────────────────────────────────
    def _act2_circle(self):
        section = Text("单位圆上的动点", font_size=36, color=WHITE)
        section.to_edge(UP, buff=0.6)

        # 单位圆（居中偏左）
        radius = 1.5
        center = LEFT * 3.2 + UP * 0.2
        circle = Circle(radius=radius, color=BLUE_D, stroke_width=2.5)
        circle.move_to(center)

        # 坐标轴参考线
        h_line = Line(center + LEFT * radius * 1.3,
                       center + RIGHT * radius * 1.3,
                       color=GREY_A, stroke_width=1)
        v_line = Line(center + DOWN * radius * 1.3,
                       center + UP * radius * 1.3,
                       color=GREY_A, stroke_width=1)

        # 标注半径=1
        r_label = Text("r = 1", font_size=20, color=GREY_A)
        r_label.next_to(circle, UP, buff=0.2)

        self._sub("这是单位圆，半径为 1",
                  Write(section), Create(circle), rt=2.0)             # 2.0
        self._sub("坐标轴参考线",
                  Create(h_line), Create(v_line), Write(r_label),
                  rt=1.5)                                             # 1.5
        self.wait(1.0)                                                # 1.0

        # 动点从 (1,0) 开始旋转
        angle_examples = [PI / 6, PI / 4, PI / 3, PI / 2,
                          2 * PI / 3, 5 * PI / 6, PI]

        dot = Dot(center + RIGHT * radius, color=GREEN_D, radius=0.08)
        self.add(dot)

        self._sub("动点从最右边开始，逆时针旋转",
                  FadeIn(dot), rt=1.5)                                # 1.5

        # 纵坐标投影线
        v_proj = DashedLine(
            center + RIGHT * radius,
            center + RIGHT * radius * 0,  # 投影到 y 轴
            color=YELLOW_D, stroke_width=1.5, dash_length=0.1,
        )
        y_label = Text("sin \u03b8", font_size=20, color=YELLOW_D)
        y_label.next_to(center + RIGHT * radius, RIGHT, buff=0.15)

        self._sub("纵坐标就是 sin(\u03b8)",
                  Create(v_proj), Write(y_label), rt=1.5)             # 1.5

        # 旋转几个位置
        for angle in angle_examples:
            pos = center + radius * np.array([np.cos(angle), np.sin(angle), 0])
            self.play(dot.animate.move_to(pos), run_time=0.4)
            # 更新投影线
            self.remove(v_proj, y_label)
            v_proj = DashedLine(pos, center + np.array([0, pos[1] - center[1], 0]),
                                color=YELLOW_D, stroke_width=1.5, dash_length=0.1)
            y_val = np.sin(angle)
            y_label = Text(f"sin\u03b8={y_val:.2f}", font_size=18, color=YELLOW_D)
            y_label.next_to(center + np.array([0, pos[1] - center[1], 0]),
                            LEFT, buff=0.15)
            self.play(Create(v_proj), Write(y_label), run_time=0.3)

        # 7 angles × 0.7s = 4.9s
        # Cumulative: 2.0+1.5+1.0+1.5+1.5+4.9 = 12.4s

        self.wait(1.52)                                               # 1.52
        self._sub_off(
            FadeOut(section), FadeOut(circle),
            FadeOut(h_line), FadeOut(v_line), FadeOut(r_label),
            FadeOut(dot), FadeOut(v_proj), FadeOut(y_label),
            rt=1.5,                                                   # 1.5
        )
        self.wait(1.0)                                                # 1.0
        # Total: 12.4+1.52+1.5+1.0 = 16.42s

    # ──────────────────────────────────────────────────────
    # 第三幕：展开正弦曲线（目标 21.70s）
    # ──────────────────────────────────────────────────────
    def _act3_unfold(self):
        section = Text("展开正弦曲线", font_size=36, color=WHITE)
        section.to_edge(UP, buff=0.6)

        # 左侧：小单位圆
        uc_center = LEFT * 4.5 + UP * 0.1
        uc_r = 1.2
        uc = Circle(radius=uc_r, color=BLUE_D, stroke_width=2)
        uc.move_to(uc_center)

        # 右侧：坐标系 (theta vs sin)
        axes = Axes(
            x_range=[0, 2 * PI + 0.5, PI / 2],
            y_range=[-1.5, 1.5, 0.5],
            x_length=6, y_length=3,
            axis_config={"color": GREY_A, "stroke_width": 1.5},
            tips=False,
        ).shift(RIGHT * 1.5 + DOWN * 0.1)

        self._sub("左边单位圆，右边展开坐标系",
                  Write(section), Create(uc), Create(axes), rt=2.5)   # 2.5
        self._sub("横轴是角度，纵轴是正弦值")                       # 0.3
        self.wait(1.0)                                                # 1.0

        # 动点 + 连线
        dot = Dot(uc_center + RIGHT * uc_r, color=GREEN_D, radius=0.06)
        self.add(dot)

        # 逐步旋转，在右侧画 sin 曲线点
        n_steps = 24
        angles = np.linspace(0, 2 * PI, n_steps, endpoint=False)

        dots_right = VGroup()
        trace_line = None

        for i, angle in enumerate(angles):
            # 圆上的位置
            cx = uc_center[0] + uc_r * np.cos(angle)
            cy = uc_center[1] + uc_r * np.sin(angle)
            dot_pos = np.array([cx, cy, 0])
            self.play(dot.animate.move_to(dot_pos), run_time=0.25)

            # 右侧对应点
            sv = np.sin(angle)
            right_dot = Dot(axes.c2p(angle, sv), color=YELLOW_D, radius=0.05)
            dots_right.add(right_dot)

            # 连线（圆上点 → 右侧点）
            if trace_line:
                self.remove(trace_line)
            trace_line = DashedLine(dot_pos, axes.c2p(angle, sv),
                                color=YELLOW_D, stroke_width=1, dash_length=0.08)

            self.play(
                FadeIn(right_dot, scale=0.5),
                Create(trace_line),
                run_time=0.25,
            )

        # 24 steps × 0.5 = 12.0s
        # Cumulative: 2.5+0.3+1.0+12.0 = 15.8s

        # 画出完整正弦曲线
        if trace_line:
            self.remove(trace_line)
        sin_curve = axes.plot(lambda x: np.sin(x),
                              x_range=[0, 2 * PI],
                              color=YELLOW_D, stroke_width=2.5)

        self._sub("这就是正弦曲线",
                  Create(sin_curve), FadeOut(dots_right),
                  FadeOut(dot), rt=2.0)                               # 2.0
        self.wait(1.9)                                                # 1.9

        # 清场
        self._sub_off(
            FadeOut(section), FadeOut(uc), FadeOut(axes),
            FadeOut(sin_curve),
            rt=1.0,                                                   # 1.0
        )
        self.wait(1.0)                                                # 1.0
        # Total: 15.8+2.0+1.9+1.0+1.0 = 21.7s

    # ──────────────────────────────────────────────────────
    # 第四幕：结论（目标 16.37s）
    # ──────────────────────────────────────────────────────
    def _act4_conclusion(self):
        formula = Text("sin(x) = 单位圆上动点的纵坐标",
                       font_size=36, color=BLUE_D)
        formula.shift(UP * 0.5)

        self._sub("正弦曲线来自单位圆",
                  Write(formula), rt=3.0)                             # 3.0
        self.wait(1.5)                                                # 1.5

        line1 = Text("横轴 = 旋转角度", font_size=24, color=GREY_A)
        line1.next_to(formula, DOWN, buff=0.6)
        line2 = Text("纵轴 = 纵坐标 = sin(x)", font_size=24, color=GREEN_D)
        line2.next_to(line1, DOWN, buff=0.3)

        self._sub("横轴是角度，纵轴是正弦值",
                  Write(line1), rt=1.5)                               # 1.5
        self._sub("纵坐标的展开就是正弦曲线",
                  Write(line2), rt=1.5)                               # 1.5

        box = SurroundingRectangle(formula, color=YELLOW_D, buff=0.2)
        insight = Text("余弦曲线类似，取的是横坐标",
                       font_size=24, color=YELLOW_D)
        insight.next_to(line2, DOWN, buff=0.6)

        self.wait(1.0)                                                # 1.0
        self.play(Create(box), run_time=0.8)                          # 0.8
        self._sub("余弦取的是横坐标",
                  Write(insight), rt=1.5)                             # 1.5
        self.wait(4.07)                                               # 4.07

        self._sub_off(
            FadeOut(formula), FadeOut(line1), FadeOut(line2),
            FadeOut(box), FadeOut(insight),
            rt=1.0,                                                   # 1.0
        )
        # Total: 3.0+1.5+1.5+1.5+1.0+0.8+1.5+1.77+1.0 = 14.07
        # Need 16.37: diff=2.3 → add to wait 1.77 → 4.07
