"""
导数几何意义教学动画 — 3Blue1Brown 风格（含语音同步 + 字幕）

教学内容：f'(x₀) = 切线斜率（割线逼近切线）
叙事结构：引入 → 割线与平均变化率 → 割线逼近切线 → 结论

渲染命令：
    python3 manim_scenes/render_derivative.py          # 一键渲染
    manim -pql derivative.py DerivativeScene            # 仅渲染视频
"""

from manim import *
import numpy as np

# ─── 3B1B 配色 ───────────────────────────────────────────
BLUE_D = "#58C4DD"
GREEN_D = "#83C167"
YELLOW_D = "#FFFF00"
ORANGE_D = "#FF862F"
GREY_A = "#BBBBBB"

P_X = 1.0                          # 固定点 P 的 x 坐标
Q_XS = [2.5, 2.0, 1.5, 1.2, 1.05]  # Q 逐步靠近 P


class DerivativeScene(Scene):
    """导数几何意义教学动画（~63秒，与旁白同步，底部字幕）。"""

    def construct(self):
        self._setup_sub()
        self._act1_intro()        # ~10.03s
        self._act2_secant()       # ~17.23s
        self._act3_approach()     # ~22.39s
        self._act4_conclusion()   # ~13.90s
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
        """切换字幕，可与动画并行。"""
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
        """清除字幕，可与动画并行。"""
        all_a = list(anims)
        if self.cur_sub:
            all_a.append(FadeOut(self.cur_sub))
        if all_a:
            self.play(*all_a, run_time=rt)
        if self.cur_sub:
            self.remove(self.cur_sub)
            self.cur_sub = None

    # ─── 辅助 ─────────────────────────────────────────────
    def _line_through(self, x0, y0, slope, color=ORANGE_D, width=2):
        """经过 (x0,y0)、斜率 slope 的直线。"""
        xl, xr = -0.3, 3.3
        return Line(
            self.axes.c2p(xl, y0 + slope * (xl - x0)),
            self.axes.c2p(xr, y0 + slope * (xr - x0)),
            color=color, stroke_width=width,
        )

    # ──────────────────────────────────────────────────────
    # 第一幕：引入（目标 10.03s）
    # ──────────────────────────────────────────────────────
    def _act1_intro(self):
        title = Text("导数的几何意义", font_size=52, color=WHITE)
        title.shift(UP * 1.0)
        sub = Text("如何用几何方式理解「瞬时变化率」？",
                    font_size=26, color=GREY_A)
        sub.next_to(title, DOWN, buff=0.5)

        self._sub("导数告诉我们函数在某一点的变化快慢。",
                  Write(title), rt=2.5)                              # 2.5
        self._sub("但「变化率」在几何上意味着什么？",
                  FadeIn(sub, shift=UP * 0.3), rt=1.5)               # 1.5
        self._sub("让我们从一条曲线开始探索。")                      # 0.3
        self.wait(3.48)                                               # 3.48
        self._sub_off(FadeOut(title), FadeOut(sub), rt=1.5)          # 1.5
        self.wait(0.75)                                               # 0.75
        # Total: 10.03s

    # ──────────────────────────────────────────────────────
    # 第二幕：割线与平均变化率（目标 17.23s）
    # ──────────────────────────────────────────────────────
    def _act2_secant(self):
        section = Text("割线与平均变化率", font_size=36, color=WHITE)
        section.to_edge(UP, buff=0.6)

        self.axes = Axes(
            x_range=[-0.5, 3.5, 1],
            y_range=[-0.5, 7, 1],
            x_length=8, y_length=5,
            axis_config={"color": GREY_A, "stroke_width": 1.5},
            tips=False,
        ).shift(DOWN * 0.2)

        def f(x):
            return x ** 2

        self.curve = self.axes.plot(f, x_range=[0, 2.65],
                                    color=BLUE_D, stroke_width=3)
        clabel = Text("y = x\u00b2", font_size=24, color=BLUE_D)
        clabel.next_to(self.axes.c2p(2.6, f(2.6)), UR, buff=0.1)

        self._sub("这是 y = x² 的图像",
                  Write(section), rt=1.5)                             # 1.5
        self._sub("画一条抛物线",
                  Create(self.axes), rt=2.0)                          # 2.0
        self.play(Create(self.curve), run_time=2.0)                   # 2.0
        self.play(Write(clabel), run_time=0.6)                        # 0.6
        self.wait(0.5)                                                # 0.5

        # P 和 Q
        p_y = f(P_X)
        self.p_dot = Dot(self.axes.c2p(P_X, p_y),
                         color=GREEN_D, radius=0.08)
        p_lbl = Text("P", font_size=22, color=GREEN_D)
        p_lbl.next_to(self.p_dot, DL, buff=0.15)

        q_x0 = Q_XS[0]
        q_y0 = f(q_x0)
        q_dot = Dot(self.axes.c2p(q_x0, q_y0),
                    color=ORANGE_D, radius=0.08)
        q_lbl = Text("Q", font_size=22, color=ORANGE_D)
        q_lbl.next_to(q_dot, UR, buff=0.15)

        slope0 = (q_y0 - p_y) / (q_x0 - P_X)
        self.secant = self._line_through(P_X, p_y, slope0)

        slope_txt = Text(f"斜率 = {slope0:.1f}",
                         font_size=22, color=ORANGE_D)
        slope_txt.to_edge(RIGHT, buff=0.8).shift(UP * 1.5)

        self._sub("取两个点 P 和 Q",
                  FadeIn(self.p_dot), Write(p_lbl),
                  FadeIn(q_dot), Write(q_lbl), rt=1.5)               # 1.5
        self._sub("连起来 — 割线",
                  Create(self.secant), rt=1.5)                        # 1.5
        self._sub("割线斜率 = 平均变化率",
                  Write(slope_txt), rt=1.5)                           # 1.5
        self.wait(4.13)                                              # 4.13
        self._sub_off(
            FadeOut(section), FadeOut(clabel),
            FadeOut(p_lbl), FadeOut(q_lbl), FadeOut(slope_txt),
            rt=1.5)                                                   # 1.5
        self.wait(0.5)                                                # 0.5
        # Total: 1.5+2.0+2.0+0.6+0.5+1.5+1.5+1.5+4.13+1.5+0.5 = 17.23s
        # Actually: 1.5+2.0+2.0+0.6+0.5+1.5+1.5+1.5+wait+1.5+0.5 = 13.1+wait
        # For 17.23: wait = 4.13

    # ──────────────────────────────────────────────────────
    # 第三幕：割线逼近切线（目标 22.39s）
    # ──────────────────────────────────────────────────────
    def _act3_approach(self):
        section = Text("割线逼近切线", font_size=36, color=WHITE)
        section.to_edge(UP, buff=0.6)

        slope_header = Text("斜率", font_size=22, color=GREY_A)
        slope_header.to_edge(RIGHT, buff=1.2).shift(UP * 1.8)

        self._sub("固定 P，让 Q 不断靠近",
                  Write(section), Write(slope_header), rt=1.5)        # 1.5

        p_y = P_X ** 2
        slope_entries = VGroup()
        old_q = None
        old_secant = self.secant

        sub_texts = [
            "Q 靠近，斜率 = 3.50",
            "继续靠近，斜率 = 3.00",
            "斜率 = 2.50",
            "斜率 = 2.20",
            "斜率 = 2.05，非常接近 2",
        ]

        for i, q_x in enumerate(Q_XS):
            q_y = q_x ** 2
            slope = (q_y - p_y) / (q_x - P_X)

            new_q = Dot(self.axes.c2p(q_x, q_y),
                        color=ORANGE_D, radius=0.07)
            new_secant = self._line_through(P_X, p_y, slope)

            entry = Text(f"= {slope:.2f}", font_size=20, color=ORANGE_D)
            entry.next_to(slope_header, DOWN,
                          buff=0.15 + i * 0.38).align_to(slope_header, LEFT)
            slope_entries.add(entry)

            fade_outs = []
            if old_q:
                fade_outs += [FadeOut(old_q)]
            if old_secant:
                fade_outs += [FadeOut(old_secant)]

            self._sub(
                sub_texts[i],
                *fade_outs,
                FadeIn(new_q), Create(new_secant), Write(entry),
                rt=1.2,
            )                                                        # 1.2
            self.wait(1.8)                                           # 1.8

            old_q = new_q
            old_secant = new_secant

        # 5 iterations: 5 × 3.0 = 15.0s
        # Cumulative: 1.5 + 15.0 = 16.5s

        # 切线
        tangent = self._line_through(P_X, p_y, 2.0, YELLOW_D, 3.5)
        t_label = Text("切线", font_size=22, color=YELLOW_D)
        t_label.next_to(self.axes.c2p(2.8, 2 * 2.8 - 1), UR, buff=0.1)

        final_entry = Text("= 2.00 \u2714", font_size=22, color=YELLOW_D)
        final_entry.next_to(slope_header, DOWN,
                            buff=0.15 + 5 * 0.38).align_to(slope_header, LEFT)

        self._sub(
            "割线变成切线，斜率 = 2",
            FadeOut(old_q), FadeOut(old_secant),
            Create(tangent), Write(t_label), Write(final_entry),
            rt=2.0,
        )                                                             # 2.0
        self.wait(1.89)                                               # 1.89
        # Cumulative: 16.5 + 2.0 + 1.89 = 20.39

        # 清场
        self._sub_off(
            FadeOut(section), FadeOut(slope_header),
            FadeOut(slope_entries), FadeOut(final_entry),
            FadeOut(tangent), FadeOut(t_label),
            FadeOut(self.axes), FadeOut(self.curve), FadeOut(self.p_dot),
            rt=1.5,
        )                                                             # 1.5
        self.wait(0.5)                                                # 0.5
        # Total: 1.5+15.0+2.0+1.89+1.5+0.5 = 22.39s

    # ──────────────────────────────────────────────────────
    # 第四幕：结论（目标 13.90s）
    # ──────────────────────────────────────────────────────
    def _act4_conclusion(self):
        formula = Text("f'(x\u2080) = 切线斜率",
                       font_size=48, color=BLUE_D)
        formula.shift(UP * 0.5)

        self._sub("导数的几何意义：切线的斜率",
                  Write(formula), rt=3.0)                             # 3.0
        self.wait(1.5)                                                # 1.5

        line1 = Text("割线斜率 \u2192 切线斜率 \u2192 f'(x\u2080)",
                     font_size=24, color=GREY_A)
        line1.next_to(formula, DOWN, buff=0.6)

        line2 = Text("瞬时变化率的几何直观",
                     font_size=24, color=GREEN_D)
        line2.next_to(line1, DOWN, buff=0.3)

        self._sub("割线逼近切线的过程就是求导",
                  Write(line1), rt=1.5)                               # 1.5
        self._sub("瞬时变化率的几何直观",
                  Write(line2), rt=1.5)                               # 1.5
        self.wait(1.9)                                                # 1.9

        box = SurroundingRectangle(formula, color=YELLOW_D, buff=0.2)
        insight = Text("这就是导数的几何本质",
                       font_size=26, color=YELLOW_D)
        insight.next_to(line2, DOWN, buff=0.6)

        self.play(Create(box), run_time=0.8)                          # 0.8
        self._sub("这就是导数的几何本质",
                  Write(insight), rt=1.2)                             # 1.2
        self.wait(1.5)                                                # 1.5

        self._sub_off(
            FadeOut(formula), FadeOut(line1), FadeOut(line2),
            FadeOut(box), FadeOut(insight),
            rt=1.0,
        )                                                             # 1.0
        # Total: 3.0+1.5+1.5+1.5+1.9+0.8+1.2+1.5+1.0 = 13.9s
