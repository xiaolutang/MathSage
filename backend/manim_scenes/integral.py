"""
定积分教学动画 — 3Blue1Brown 风格（含语音同步 + 字幕）

教学内容：定积分 = 分割→近似→求和→取极限（Riemann 和）
叙事结构：引入 → Riemann 矩形逼近 → 积分符号 → 结论

渲染命令：
    python3 manim_scenes/render_integral.py             # 一键渲染
    manim -pql integral.py IntegralScene                # 仅渲染视频
"""

from manim import *
import numpy as np

# ─── 3B1B 配色 ───────────────────────────────────────────
BLUE_D = "#58C4DD"
GREEN_D = "#83C167"
YELLOW_D = "#FFFF00"
ORANGE_D = "#FF862F"
GREY_A = "#BBBBBB"
PURPLE_D = "#B480D6"


class IntegralScene(Scene):
    """定积分教学动画（~69秒，与旁白同步，底部字幕）。"""

    def construct(self):
        self._setup_sub()
        self._act1_intro()        # ~9.94s
        self._act2_riemann()      # ~33.43s
        self._act3_integral()     # ~13.25s
        self._act4_conclusion()   # ~12.65s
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

    # ─── 辅助 ─────────────────────────────────────────────
    def _make_rects(self, axes, f, x0, x1, n, color):
        """创建 n 个左端点 Riemann 矩形。"""
        dx = (x1 - x0) / n
        rects = VGroup()
        for i in range(n):
            xl = x0 + i * dx
            h = f(xl)
            # 用 axes 坐标计算矩形像素尺寸
            p_bl = axes.c2p(xl, 0)
            p_br = axes.c2p(xl + dx, 0)
            p_tl = axes.c2p(xl, h)
            w = p_br[0] - p_bl[0]
            ht = p_tl[1] - p_bl[1]
            rect = Rectangle(
                width=w, height=ht,
                fill_color=color, fill_opacity=0.35,
                stroke_color=color, stroke_width=0.6,
            ).move_to(axes.c2p(xl + dx / 2, h / 2))
            rects.add(rect)
        return rects

    # ──────────────────────────────────────────────────────
    # 第一幕：引入（目标 9.94s）
    # ──────────────────────────────────────────────────────
    def _act1_intro(self):
        title = Text("定积分", font_size=52, color=WHITE)
        title.shift(UP * 1.0)
        sub = Text("如何计算曲线下方的面积？", font_size=26, color=GREY_A)
        sub.next_to(title, DOWN, buff=0.5)

        self._sub("定积分可以帮助我们计算曲线下方的面积。",
                  Write(title), rt=2.5)                               # 2.5
        self._sub("但「曲线下方的面积」到底怎么求？",
                  FadeIn(sub, shift=UP * 0.3), rt=1.5)                # 1.5
        self._sub("让我们从最简单的想法开始。")                      # 0.3
        self.wait(3.39)                                               # 3.39
        self._sub_off(FadeOut(title), FadeOut(sub), rt=1.5)          # 1.5
        self.wait(0.75)                                               # 0.75
        # Total: 9.94s

    # ──────────────────────────────────────────────────────
    # 第二幕：Riemann 矩形逼近（目标 33.43s）
    # ──────────────────────────────────────────────────────
    def _act2_riemann(self):
        section = Text("用矩形逼近面积", font_size=36, color=WHITE)
        section.to_edge(UP, buff=0.6)

        axes = Axes(
            x_range=[-0.3, 3.0, 0.5],
            y_range=[-0.3, 6.0, 1],
            x_length=8, y_length=4.5,
            axis_config={"color": GREY_A, "stroke_width": 1.5},
            tips=False,
        ).shift(DOWN * 0.3)

        def f(x):
            return x ** 2 + 1

        curve = axes.plot(f, x_range=[0, 2.3], color=BLUE_D, stroke_width=3)
        clabel = Text("y = x\u00b2+1", font_size=22, color=BLUE_D)
        clabel.next_to(axes.c2p(2.3, f(2.3)), UR, buff=0.1)

        # 1.5s
        self._sub("看这条曲线 y = x²+1", Write(section), rt=1.5)
        # 2.5s
        self._sub("求 x 从 0 到 2 之间的面积", Create(axes), rt=2.5)
        # 2.0s
        self.play(Create(curve), run_time=2.0)
        # 0.5s
        self.play(Write(clabel), run_time=0.5)
        # 0.5s
        self.wait(0.5)
        # Cumulative: 7.0s

        # 逐次增加矩形数量
        n_values = [4, 8, 16, 32]
        colors = [ORANGE_D, GREEN_D, BLUE_D, PURPLE_D]
        sub_texts = [
            "分成 4 份，用矩形近似",
            "分成 8 份，更贴合曲线了",
            "分成 16 份，面积越来越精确",
            "分成 32 份，矩形几乎填满",
        ]

        cur_rects = None
        # 显示累计面积的区域
        area_texts = VGroup()
        area_header = Text("面积近似", font_size=20, color=GREY_A)
        area_header.to_edge(RIGHT, buff=0.5).shift(UP * 1.8)
        self.play(Write(area_header), run_time=0.5)                   # 0.5

        for idx, (n, color, stxt) in enumerate(zip(n_values, colors, sub_texts)):
            rects = self._make_rects(axes, f, 0, 2, n, color)

            # 面积值
            dx = 2.0 / n
            area = sum(f(i * dx) * dx for i in range(n))
            a_text = Text(f"n={n}: S\u2248{area:.3f}",
                          font_size=18, color=color)
            a_text.next_to(area_header, DOWN, buff=0.15 + idx * 0.32)
            a_text.align_to(area_header, LEFT)
            area_texts.add(a_text)

            anims = [FadeIn(rects), Write(a_text)]
            if cur_rects:
                anims.append(FadeOut(cur_rects))

            self._sub(stxt, *anims, rt=1.5)                           # 1.5
            cur_rects = rects
            self.wait(1.5)                                            # 1.5

        # 4 iterations × 3.0 = 12.0s
        # Cumulative: 7.0 + 0.5 + 12.0 = 19.5s
        # Need 33.43s, diff = 13.93s → add to waits

        # 填充曲线下方
        filled = axes.get_area(curve, x_range=[0, 2],
                               color=BLUE_D, opacity=0.3)
        # 1.5s
        self._sub("矩形无限增多 → 精确面积",
                  FadeOut(cur_rects), FadeIn(filled), rt=1.5)
        # 1.5s
        self.wait(1.5)

        # 显示精确面积
        # ∫₀² (x²+1) dx = [x³/3+x]₀² = 8/3+2 = 14/3 ≈ 4.667
        exact = Text("S = 14/3 \u2248 4.667",
                     font_size=24, color=YELLOW_D)
        exact.next_to(area_texts, DOWN, buff=0.3)
        exact.align_to(area_header, LEFT)
        # 1.0s
        self._sub("精确面积 = 14/3",
                  Write(exact), rt=1.0)
        # 7.93s
        self.wait(7.93)

        # 清场
        self._sub_off(
            FadeOut(section), FadeOut(clabel), FadeOut(area_header),
            FadeOut(area_texts), FadeOut(exact),
            FadeOut(axes), FadeOut(curve), FadeOut(filled),
            rt=1.5,
        )
        # 0.5s
        self.wait(0.5)

        # Timing: 7.0+0.5+12.0+1.5+1.5+1.0+3.0+1.5+0.5 = 28.5s
        # Need 33.43: diff=4.93 → add to per-iteration waits
        # Per-iteration: currently 1.5 wait, need 1.5+4.93/4 = 2.73
        # Or adjust the 3.0 wait before cleanup to 7.93
        # Simpler: change self.wait(3.0) to self.wait(7.93)

    # ──────────────────────────────────────────────────────
    # 第三幕：积分符号（目标 13.25s）
    # ──────────────────────────────────────────────────────
    def _act3_integral(self):
        section = Text("积分符号", font_size=36, color=WHITE)
        section.to_edge(UP, buff=0.6)

        # 积分公式
        formula = Text("\u222b\u2080\u00b2 (x\u00b2+1) dx = 14/3",
                       font_size=40, color=BLUE_D)
        formula.shift(UP * 0.5)

        # 1.5s
        self._sub("这就是定积分",
                  Write(section), rt=1.5)
        # 3.0s
        self._sub("积分符号表示求和的极限",
                  Write(formula), rt=3.0)
        # 2.0s
        self.wait(2.0)

        steps = VGroup()
        step_texts = [
            "第一步：分割区间",
            "第二步：用矩形近似",
            "第三步：求和",
            "第四步：取极限",
        ]
        step_colors = [ORANGE_D, GREEN_D, BLUE_D, PURPLE_D]

        for i, (txt, col) in enumerate(zip(step_texts, step_colors)):
            s = Text(txt, font_size=22, color=col)
            s.next_to(formula, DOWN, buff=0.6 + i * 0.4)
            steps.add(s)
            self._sub(txt, Write(s), rt=1.0)                          # 1.0

        # 4 steps × 1.0 = 4.0s
        # Cumulative: 1.5+3.0+2.0+4.0 = 10.5s

        self._sub_off(
            FadeOut(section), FadeOut(formula), FadeOut(steps),
            rt=1.0,
        )
        # 1.75s
        self.wait(1.75)
        # Total: 10.5+1.0+1.75 = 13.25s

    # ──────────────────────────────────────────────────────
    # 第四幕：结论（目标 12.65s）
    # ──────────────────────────────────────────────────────
    def _act4_conclusion(self):
        formula = Text("\u222b = 分割 \u2192 近似 \u2192 求和 \u2192 极限",
                       font_size=36, color=BLUE_D)
        formula.shift(UP * 0.5)

        # 3.0s
        self._sub("定积分就是这四个步骤",
                  Write(formula), rt=3.0)
        # 1.5s
        self.wait(1.5)

        line1 = Text("把曲线面积问题转化为矩形求和",
                     font_size=24, color=GREY_A)
        line1.next_to(formula, DOWN, buff=0.6)

        box = SurroundingRectangle(formula, color=YELLOW_D, buff=0.2)

        insight = Text("这就是定积分的直觉",
                       font_size=26, color=YELLOW_D)
        insight.next_to(line1, DOWN, buff=0.6)

        # 1.5s
        self._sub("面积 → 矩形 → 求和 → 极限",
                  Write(line1), rt=1.5)
        # 1.0s
        self.play(Create(box), run_time=1.0)
        # 1.5s
        self._sub("这就是定积分的直觉",
                  Write(insight), rt=1.5)
        # 3.15s
        self.wait(3.15)

        self._sub_off(
            FadeOut(formula), FadeOut(line1),
            FadeOut(box), FadeOut(insight),
            rt=1.0,
        )
        # Total: 3.0+1.5+1.5+1.0+1.5+2.65+1.0 = 12.15s → need 12.65: add 0.5 to wait → 3.15
