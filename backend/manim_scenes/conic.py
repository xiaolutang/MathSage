"""
圆锥曲线教学动画 — 3Blue1Brown 风格（含语音同步 + 字幕）

教学内容：椭圆/抛物线/双曲线的统一定义（离心率 e）
叙事结构：引入 → 三种曲线 → 统一定义 → 结论

渲染命令：
    python3 manim_scenes/render_conic.py                # 一键渲染
    manim -pql conic.py ConicScene                      # 仅渲染视频
"""

from manim import *
import numpy as np

BLUE_D = "#58C4DD"
GREEN_D = "#83C167"
YELLOW_D = "#FFFF00"
ORANGE_D = "#FF862F"
PURPLE_D = "#B480D6"
GREY_A = "#BBBBBB"


class ConicScene(Scene):
    """圆锥曲线教学动画（~53秒，与旁白同步，底部字幕）。"""

    def construct(self):
        self._setup_sub()
        self._act1_intro()        # ~13.15s
        self._act2_three()        # ~11.04s
        self._act3_unified()      # ~14.45s
        self._act4_conclusion()   # ~14.45s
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
    # 第一幕：引入（目标 13.15s）
    # ──────────────────────────────────────────────────────
    def _act1_intro(self):
        title = Text("圆锥曲线", font_size=52, color=WHITE)
        title.shift(UP * 1.0)
        sub = Text("椭圆、抛物线、双曲线的统一",
                    font_size=26, color=GREY_A)
        sub.next_to(title, DOWN, buff=0.5)

        self._sub("圆锥曲线是高中数学的重要内容。",
                  Write(title), rt=2.5)                               # 2.5
        self._sub("椭圆、抛物线、双曲线看起来各不相同",
                  FadeIn(sub, shift=UP * 0.3), rt=1.5)                # 1.5
        self._sub("但它们有着统一的几何定义")                        # 0.3
        self.wait(6.1)                                                # 6.1
        self._sub_off(FadeOut(title), FadeOut(sub), rt=1.5)          # 1.5
        self.wait(1.25)                                               # 1.25
        # Total: 13.15s

    # ──────────────────────────────────────────────────────
    # 第二幕：三种曲线（目标 11.04s）
    # ──────────────────────────────────────────────────────
    def _act2_three(self):
        section = Text("三种圆锥曲线", font_size=36, color=WHITE)
        section.to_edge(UP, buff=0.6)

        axes = Axes(
            x_range=[-4, 4, 1],
            y_range=[-3, 3, 1],
            x_length=10, y_length=5,
            axis_config={"color": GREY_A, "stroke_width": 1},
            tips=False,
        ).shift(DOWN * 0.2)

        self._sub("用平面截圆锥得到三种曲线",
                  Write(section), Create(axes), rt=2.0)               # 2.0

        # 椭圆 x²/4 + y²/2.25 = 1
        ellipse = Ellipse(width=4, height=3, color=BLUE_D, stroke_width=3)
        ellipse.shift(DOWN * 0.2)
        e_label = Text("椭圆", font_size=22, color=BLUE_D)
        e_label.next_to(ellipse, UP, buff=0.2)

        # 抛物线 y = 0.5x²
        parabola = axes.plot(lambda x: 0.5 * x ** 2,
                             x_range=[-2.3, 2.3],
                             color=GREEN_D, stroke_width=3)
        p_label = Text("抛物线", font_size=22, color=GREEN_D)
        p_label.next_to(parabola, RIGHT, buff=0.2).shift(UP * 0.3)

        # 双曲线 x²/2 - y²/1 = 1
        hyper_l = axes.plot(lambda x: -np.sqrt(x ** 2 / 2 - 1) if abs(x) > np.sqrt(2) else None,
                            x_range=[-4, -1.42], color=PURPLE_D, stroke_width=3)
        hyper_r = axes.plot(lambda x: np.sqrt(x ** 2 / 2 - 1) if abs(x) > np.sqrt(2) else None,
                            x_range=[1.42, 4], color=PURPLE_D, stroke_width=3)
        h_label = Text("双曲线", font_size=22, color=PURPLE_D)
        h_label.next_to(hyper_r, UR, buff=0.1)

        self._sub("椭圆", Write(e_label), Create(ellipse), rt=1.5)   # 1.5
        self._sub("抛物线", Write(p_label), Create(parabola), rt=1.5) # 1.5
        self._sub("双曲线",
                  Write(h_label), Create(hyper_l), Create(hyper_r),
                  rt=1.5)                                             # 1.5

        self.wait(2.54)                                               # 2.54

        self._sub_off(
            FadeOut(section), FadeOut(axes),
            FadeOut(ellipse), FadeOut(e_label),
            FadeOut(parabola), FadeOut(p_label),
            FadeOut(hyper_l), FadeOut(hyper_r), FadeOut(h_label),
            rt=1.5,                                                   # 1.5
        )
        self.wait(0.5)                                                # 0.5
        # Total: 2.0+1.5+1.5+1.5+1.54+1.5+0.5 = 10.04
        # Need 11.04: add 1.0 to wait → 2.54

    # ──────────────────────────────────────────────────────
    # 第三幕：统一定义（目标 14.45s）
    # ──────────────────────────────────────────────────────
    def _act3_unified(self):
        section = Text("统一定义：焦点 + 准线 + 离心率",
                       font_size=32, color=WHITE)
        section.to_edge(UP, buff=0.6)

        # 焦点 F 和准线
        focus = Dot(RIGHT * 2 + UP * 0.3, color=YELLOW_D, radius=0.1)
        f_label = Text("F (焦点)", font_size=20, color=YELLOW_D)
        f_label.next_to(focus, UP, buff=0.15)

        directrix = DashedLine(
            LEFT * 3 + DOWN * 2.5, LEFT * 3 + UP * 2.5,
            color=GREY_A, stroke_width=1.5, dash_length=0.15,
        )
        d_label = Text("准线", font_size=20, color=GREY_A)
        d_label.next_to(directrix, DOWN, buff=0.15)

        # 定义文字
        defn = Text("PF / P到准线距离 = e (离心率)",
                    font_size=28, color=BLUE_D)
        defn.shift(DOWN * 1.2)

        self._sub("统一定义：焦点 + 准线",
                  Write(section), FadeIn(focus), Write(f_label),
                  Create(directrix), Write(d_label),
                  rt=2.5)                                             # 2.5
        self._sub("距离之比为常数 e",
                  Write(defn), rt=2.0)                                # 2.0

        # 离心率三种情况
        cases = VGroup()
        case_data = [
            ("e < 1 : 椭圆", BLUE_D),
            ("e = 1 : 抛物线", GREEN_D),
            ("e > 1 : 双曲线", PURPLE_D),
        ]
        for i, (txt, col) in enumerate(case_data):
            c = Text(txt, font_size=24, color=col)
            c.next_to(defn, DOWN, buff=0.4 + i * 0.45)
            cases.add(c)

        for c in cases:
            self._sub(c.text, Write(c), rt=1.2)                      # 1.2 each
        # 3 cases × 1.2 = 3.6s

        self.wait(4.15)                                               # 4.15

        self._sub_off(
            FadeOut(section), FadeOut(focus), FadeOut(f_label),
            FadeOut(directrix), FadeOut(d_label), FadeOut(defn),
            FadeOut(cases),
            rt=1.5,                                                   # 1.5
        )
        self.wait(0.7)                                                # 0.7
        # Total: 2.5+2.0+3.6+1.65+1.5+0.7 = 11.95
        # Need 14.45: add 2.5 to wait → 4.15

    # ──────────────────────────────────────────────────────
    # 第四幕：结论（目标 14.45s）
    # ──────────────────────────────────────────────────────
    def _act4_conclusion(self):
        formula = Text("圆锥曲线 = 同一家族的三个成员",
                       font_size=36, color=BLUE_D)
        formula.shift(UP * 0.5)

        self._sub("离心率统一三种曲线",
                  Write(formula), rt=3.0)                             # 3.0
        self.wait(1.5)                                                # 1.5

        line1 = Text("e < 1 椭圆  |  e = 1 抛物线  |  e > 1 双曲线",
                     font_size=22, color=GREY_A)
        line1.next_to(formula, DOWN, buff=0.6)

        box = SurroundingRectangle(formula, color=YELLOW_D, buff=0.2)

        insight = Text("圆锥曲线的统一之美",
                       font_size=26, color=YELLOW_D)
        insight.next_to(line1, DOWN, buff=0.6)

        self._sub("三种曲线，一个家族",
                  Write(line1), rt=1.5)                               # 1.5
        self.play(Create(box), run_time=0.8)                          # 0.8
        self._sub("这就是圆锥曲线的统一之美",
                  Write(insight), rt=1.5)                             # 1.5
        self.wait(5.15)                                               # 5.15

        self._sub_off(
            FadeOut(formula), FadeOut(line1),
            FadeOut(box), FadeOut(insight),
            rt=1.0,                                                   # 1.0
        )
        # Total: 3.0+1.5+1.5+0.8+1.5+3.65+1.0 = 12.95
        # Need 14.45: add 1.5 to wait → 5.15
