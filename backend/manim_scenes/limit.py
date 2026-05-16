"""
函数极限教学动画 — 3Blue1Brown 风格（含语音同步 + 底部字幕）

教学内容：lim(x→0) sin(x)/x = 1
叙事结构：引入 → 数值逼近 → 图像直觉 → 结论

渲染命令：
    python3 manim_scenes/render_limit.py       # 一键渲染（含语音+字幕）
    manim -pql limit.py LimitScene              # 仅渲染视频
"""

from manim import *
import numpy as np

# ─── 3B1B 配色 ───────────────────────────────────────────
BLUE_D = "#58C4DD"
GREEN_D = "#83C167"
YELLOW_D = "#FFFF00"
GREY_A = "#BBBBBB"


class LimitScene(Scene):
    """函数极限完整教学动画（~90秒，与旁白同步，底部字幕）。"""

    def construct(self):
        self._setup_sub()
        self._act1_intro()        # ~10.75s
        self._act2_numerical()    # ~38.14s
        self._act3_graph()        # ~25.63s
        self._act4_conclusion()   # ~15.62s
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
        """切换字幕，可同时播放其他动画（并行，不额外耗时）。"""
        new = Text(text, font_size=20, color="#CCCCCC")
        new.move_to(DOWN * 3.5)
        all_a = list(anims)
        if self.cur_sub:
            all_a += [
                FadeOut(self.cur_sub, shift=DOWN * 0.05),
                FadeIn(new, shift=UP * 0.05),
            ]
        else:
            all_a.append(FadeIn(new))
        self.play(*all_a, run_time=rt)
        if self.cur_sub:
            self.remove(self.cur_sub)
        self.cur_sub = new

    def _sub_off(self, *anims, rt=0.3):
        """清除字幕，可同时播放其他动画。"""
        all_a = list(anims)
        if self.cur_sub:
            all_a.append(FadeOut(self.cur_sub))
        if all_a:
            self.play(*all_a, run_time=rt)
        if self.cur_sub:
            self.remove(self.cur_sub)
            self.cur_sub = None

    # ──────────────────────────────────────────────────────
    # 第一幕：引入（目标 10.75s）
    # ──────────────────────────────────────────────────────
    def _act1_intro(self):
        title = Text("函数的极限", font_size=52, color=WHITE)
        title.shift(UP * 1.0)

        subtitle = Text(
            "当 x 无限接近某个值时，函数值会趋近于什么？",
            font_size=26, color=GREY_A,
        )
        subtitle.next_to(title, DOWN, buff=0.5)

        # 2.5s  字幕与 Write 并行
        self._sub(
            "你好，今天我们来学习函数的极限。",
            Write(title),
            rt=2.5,
        )
        # 1.5s
        self._sub("什么是极限呢？", FadeIn(subtitle, shift=UP * 0.3), rt=1.5)
        # 0.3s  独立切换
        self._sub("当 x 无限接近某个值时，函数值会趋近于什么？")
        # 4.2s  静止展示
        self.wait(4.2)
        # 1.5s  清场 + 字幕消失
        self._sub_off(FadeOut(title), FadeOut(subtitle), rt=1.5)
        # 0.75s
        self.wait(0.75)
        # 合计: 2.5+1.5+0.3+4.2+1.5+0.75 = 10.75s

    # ──────────────────────────────────────────────────────
    # 第二幕：数值逼近（目标 38.14s）
    # ──────────────────────────────────────────────────────
    def _act2_numerical(self):
        section = Text("一个经典问题", font_size=36, color=WHITE)
        section.to_edge(UP, buff=0.6)

        formula = Text("lim  sin(x)/x  = ?", font_size=40, color=BLUE_D)
        formula.shift(UP * 1.2)

        x_values = [0.5, 0.1, 0.01, 0.001, 0.0001]
        results = [np.sin(x) / x for x in x_values]

        header_x = Text("x", font_size=24, color=GREY_A)
        header_y = Text("sin(x)/x", font_size=24, color=GREY_A)
        header_x.move_to(LEFT * 3.5 + DOWN * 0.4)
        header_y.move_to(RIGHT * 1.5 + DOWN * 0.4)

        # 1.5s
        self._sub(
            "当 x 趋近于 0 时，sin(x)/x 等于几？",
            Write(section), rt=1.5,
        )
        # 2.5s
        self._sub("让我们用数字来试探", Write(formula), rt=2.5)
        # 1.5s
        self.wait(1.5)
        # 1.5s
        self._sub(
            "来看看这些数值",
            Write(header_x), Write(header_y), rt=1.5,
        )
        # 0.5s
        self.wait(0.5)

        # 数值表 — 每行对应一段旁白
        rows = []
        sub_texts = [
            "x = 0.5, sin(x)/x ≈ 0.9589",
            "x = 0.1, sin(x)/x ≈ 0.9983",
            "x = 0.01, sin(x)/x ≈ 0.99998",
            "x = 0.001, sin(x)/x ≈ 0.9999999",
            "x = 0.0001, 几乎就是 1 了",
        ]
        for i, (xv, rv, st) in enumerate(zip(x_values, results, sub_texts)):
            x_text = Text(f"x = {xv}", font_size=22, color=WHITE)
            r_text = Text(f"≈ {rv:.8f}", font_size=22, color=GREEN_D)
            y_pos = DOWN * (0.8 + i * 0.42)
            x_text.move_to(LEFT * 3.5 + y_pos)
            r_text.move_to(RIGHT * 1.5 + y_pos)
            rows.append((x_text, r_text))
            self._sub(st, Write(x_text), Write(r_text), rt=1.5)
            self.wait(2.0)
        # 5 行 × 3.5s = 17.5s
        # 累计: 1.5+2.5+1.5+1.5+0.5+17.5 = 25.0s

        # 3.0s  整体展示
        self.wait(3.0)

        # 1.5s  趋近箭头
        arrow_text = Text("→ 1", font_size=36, color=YELLOW_D)
        arrow_text.next_to(rows[-1][1], RIGHT, buff=0.5)
        self._sub(
            "x 越接近 0，sin(x)/x 越接近 1",
            GrowFromCenter(arrow_text), rt=1.5,
        )

        # 6.0s  静止强调
        self.wait(6.0)

        # 1.5s  清场
        all_mobs = [section, formula, header_x, header_y, arrow_text]
        for x_t, r_t in rows:
            all_mobs += [x_t, r_t]
        self._sub_off(*[FadeOut(m) for m in all_mobs], rt=1.5)

        # 1.64s
        self.wait(1.64)
        # 合计: 25.0+3.0+1.5+6.0+1.5+1.64 = 38.14s

    # ──────────────────────────────────────────────────────
    # 第三幕：图像直觉（目标 25.63s）
    # ──────────────────────────────────────────────────────
    def _act3_graph(self):
        section = Text("图像上的直觉", font_size=36, color=WHITE)
        section.to_edge(UP, buff=0.6)

        axes = Axes(
            x_range=[-4, 4, 1],
            y_range=[-0.5, 1.5, 0.5],
            x_length=9,
            y_length=4,
            axis_config={"color": GREY_A, "stroke_width": 1.5},
            tips=False,
        ).shift(DOWN * 0.3)

        def func(x):
            if abs(x) < 1e-10:
                return 1.0
            return np.sin(x) / x

        graph_left = axes.plot(func, x_range=[-4, -0.02], color=BLUE_D, stroke_width=3)
        graph_right = axes.plot(func, x_range=[0.02, 4], color=BLUE_D, stroke_width=3)

        func_label = Text("y = sin(x)/x", font_size=24, color=BLUE_D)
        func_label.next_to(graph_right, RIGHT, buff=0.15).shift(UP * 0.4)

        # 1.5s
        self._sub("再从图像上直观感受一下", Write(section), rt=1.5)
        # 2.5s
        self._sub("这是 y = sin(x)/x 的图像", Create(axes), rt=2.5)
        # 3.0s  字幕保持
        self.play(Create(graph_left), Create(graph_right), run_time=3.0)
        # 1.0s
        self.play(Write(func_label), run_time=1.0)
        # 1.5s
        self.wait(1.5)

        # 空心圆
        hole = Circle(radius=0.07, color=WHITE, stroke_width=2.5)
        hole.move_to(axes.c2p(0, 1))
        # 0.8s
        self._sub("在 x = 0 处，函数没有定义", Create(hole), rt=0.8)
        # 1.5s
        self.wait(1.5)

        # 从右侧逼近
        approach_right = [3.0, 2.0, 1.0, 0.5, 0.2, 0.05]
        approach_left = [-3.0, -2.0, -1.0, -0.5, -0.2, -0.05]

        dots_right = VGroup()
        for xv in approach_right:
            dot = Dot(axes.c2p(xv, func(xv)), color=GREEN_D, radius=0.06)
            dots_right.add(dot)
            self.play(FadeIn(dot, scale=0.5), run_time=0.3)
        # 1.8s

        # 切换字幕
        self._sub("点从两侧逼近，纵坐标趋近于 1")
        # 0.3s

        # 从左侧逼近
        dots_left = VGroup()
        for xv in approach_left:
            dot = Dot(axes.c2p(xv, func(xv)), color=GREEN_D, radius=0.06)
            dots_left.add(dot)
            self.play(FadeIn(dot, scale=0.5), run_time=0.3)
        # 1.8s

        # 1.5s
        self.wait(1.5)

        # 填充空点
        fill_dot = Dot(axes.c2p(0, 1), color=YELLOW_D, radius=0.09)
        self.play(FadeIn(fill_dot, scale=2), FadeOut(hole), run_time=1.0)
        # 1.0s
        self.wait(1.0)

        # y=1 虚线
        dashed = DashedLine(
            axes.c2p(-3.5, 1), axes.c2p(3.5, 1),
            color=YELLOW_D, stroke_width=1.5, dash_length=0.15,
        )
        # 0.8s
        self._sub("极限值确定：等于 1", Create(dashed), rt=0.8)

        lim_label = Text("y = 1", font_size=24, color=YELLOW_D)
        lim_label.next_to(axes.c2p(3.5, 1), RIGHT, buff=0.2)
        # 0.8s
        self.play(Write(lim_label), run_time=0.8)
        # 3.33s
        self.wait(3.33)

        # 清场
        self._sub_off(
            *[FadeOut(m) for m in [
                section, axes,
                graph_left, graph_right, func_label,
                fill_dot, dashed, lim_label,
            ]],
            FadeOut(dots_right), FadeOut(dots_left),
            rt=1.0,
        )
        # 0.5s
        self.wait(0.5)
        # 合计: 1.5+2.5+3.0+1.0+1.5+0.8+1.5+1.8+0.3+1.8+1.5+1.0+1.0+0.8+0.8+3.33+1.0+0.5 = 25.63s

    # ──────────────────────────────────────────────────────
    # 第四幕：结论（目标 15.62s）
    # ──────────────────────────────────────────────────────
    def _act4_conclusion(self):
        final = Text("lim sin(x)/x = 1", font_size=48, color=BLUE_D)
        final.shift(UP * 0.5)

        # 3.0s
        self._sub("sin(x)/x 的极限等于 1", Write(final), rt=3.0)
        # 1.5s
        self.wait(1.5)

        line1 = Text(
            "x 从两侧无限趋近于 0",
            font_size=24, color=GREY_A,
        ).next_to(final, DOWN, buff=0.6)

        line2 = Text(
            "sin(x)/x 的值无限趋近于 1",
            font_size=24, color=GREEN_D,
        ).next_to(line1, DOWN, buff=0.25)

        # 1.5s
        self._sub("极限关注的是趋近的趋势", Write(line1), rt=1.5)
        # 1.5s
        self._sub("而不是某一点的值", Write(line2), rt=1.5)
        # 1.5s
        self.wait(1.5)

        insight_box = SurroundingRectangle(final, color=YELLOW_D, buff=0.2)

        insight1 = Text(
            "极限关注的是「趋近的趋势」",
            font_size=26, color=YELLOW_D,
        ).next_to(line2, DOWN, buff=0.6)

        insight2 = Text(
            "而不是 x=0 处的值",
            font_size=26, color=YELLOW_D,
        ).next_to(insight1, DOWN, buff=0.2)

        # 1.0s
        self.play(Create(insight_box), run_time=1.0)
        # 1.5s
        self._sub("这就是函数极限的本质", Write(insight1), rt=1.5)
        # 1.5s
        self.play(Write(insight2), run_time=1.5)
        # 1.62s
        self.wait(1.62)

        # 清场
        self._sub_off(
            *[FadeOut(m) for m in [
                final, line1, line2,
                insight_box, insight1, insight2,
            ]],
            rt=1.0,
        )
        # 合计: 3.0+1.5+1.5+1.5+1.5+1.0+1.5+1.5+1.62+1.0 = 15.62s
