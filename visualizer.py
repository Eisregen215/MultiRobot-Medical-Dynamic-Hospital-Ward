"""Tkinter visual demo for the hospital logistics simulation.

This module intentionally imports Tkinter here, not in simulator.py or main.py.
As long as callers only import this module for render=True, headless runs do not
depend on a GUI being available.
"""

import ctypes
import math
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import tkinter as tk
from PIL import ImageGrab

# Make the process DPI-aware so that tkinter coordinates match physical
# screen pixels.  Without this, ImageGrab.grab() captures the wrong region
# on any display with scaling > 100 % (very common on modern laptops).
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(1)  # PROCESS_SYSTEM_DPI_AWARE
except AttributeError:
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass
except Exception:
    pass

from agents import RobotController
from entities import Position, Robot
from environment import HospitalEnvironment

PALETTE = {
    "bg":            "#f0f2f5",
    "grid":          "#dce3ea",
    "grid_dot":      "#c8d0d9",
    "panel_bg":      "#141a22",
    "panel_bg2":     "#1b2433",
    "panel_text":    "#c9d6e4",
    "panel_heading": "#e2e8f2",
    "panel_accent":  "#5b8dee",
    "robot":         ["#4361ee", "#f72585", "#06d6a0", "#7209b7", "#fb8500", "#219ebc"],
    "robot_trail":   ["#8db5ff", "#ff8cb3", "#6fffd4", "#c48aee", "#ffb366", "#7fd6e8"],
    "nurse":         ("#2ec4b6", "#14a89a"),
    "doctor":        ("#3a86ff", "#1a6ae0"),
    "patient":       ("#ff006e", "#d00055"),
    "medicine":      ("#7209b7", "#9b5de5"),
    "lab":           ("#00a8a8", "#00d4d4"),
    "dock":          ("#fb8500", "#ffb703"),
    "obstacle":      ("#4a5568", "#5a6578"),
    "bed":           ("#a0c4ff", "#cae0ff"),
    "battery_high":  "#06d6a0",
    "battery_mid":   "#ffd166",
    "battery_low":   "#ef476f",
}

FLOOR_COLOR = "#eceff4"
PANEL_BG = "#141a22"


def _blend_light(hex_color: str, alpha_hex: str) -> str:
    return _blend(hex_color, alpha_hex, FLOOR_COLOR)


def _blend_dark(hex_color: str, alpha_hex: str) -> str:
    return _blend(hex_color, alpha_hex, PANEL_BG)


def _blend(hex_color: str, alpha_hex: str, bg: str) -> str:
    alpha = int(alpha_hex, 16) / 255
    r, g, b = int(hex_color[1:3], 16), int(hex_color[3:5], 16), int(hex_color[5:7], 16)
    br, bg_r, bb = int(bg[1:3], 16), int(bg[3:5], 16), int(bg[5:7], 16)
    r = int(r * alpha + br * (1 - alpha))
    g = int(g * alpha + bg_r * (1 - alpha))
    b = int(b * alpha + bb * (1 - alpha))
    return f"#{r:02x}{g:02x}{b:02x}"


def _darken(hex_colour: str, factor: float) -> str:
    r, g, b = int(hex_colour[1:3], 16), int(hex_colour[3:5], 16), int(hex_colour[5:7], 16)
    r = max(0, int(r * (1 - factor)))
    g = max(0, int(g * (1 - factor)))
    b = max(0, int(b * (1 - factor)))
    return f"#{r:02x}{g:02x}{b:02x}"


def _round_rect(canvas: tk.Canvas, x1: float, y1: float, x2: float, y2: float,
                r: float = 6, **kwargs) -> int:
    r = min(r, (x2 - x1) / 2, (y2 - y1) / 2)
    ids = []
    ids.append(canvas.create_polygon(
        x1 + r, y1, x2 - r, y1, x2, y1 + r, x2, y2 - r,
        x2 - r, y2, x1 + r, y2, x1, y2 - r, x1, y1 + r,
        **kwargs, smooth=True))
    return ids[0]


def _gradient_rect(canvas: tk.Canvas, x1: float, y1: float, x2: float, y2: float,
                   top: str, bottom: str, steps: int = 8) -> None:
    h = (y2 - y1) / steps
    for i in range(steps):
        t = i / steps
        r1, g1, b1 = int(top[1:3], 16), int(top[3:5], 16), int(top[5:7], 16)
        r2, g2, b2 = int(bottom[1:3], 16), int(bottom[3:5], 16), int(bottom[5:7], 16)
        rr = int(r1 + (r2 - r1) * t)
        gg = int(g1 + (g2 - g1) * t)
        bb = int(b1 + (b2 - b1) * t)
        canvas.create_rectangle(x1, y1 + i * h, x2, y1 + (i + 1) * h,
                                fill=f"#{rr:02x}{gg:02x}{bb:02x}", outline="")


def _drop_shadow(canvas: tk.Canvas, x1: float, y1: float, x2: float, y2: float,
                 r: float = 0) -> None:
    for dx, dy, color in ((2, 3, "#e0e4ea"), (3, 5, "#d5dae2"), (4, 7, "#cad0da")):
        if r:
            _round_rect(canvas, x1 + dx, y1 + dy, x2 + dx, y2 + dy,
                        r=r, fill=color, outline="")
        else:
            canvas.create_rectangle(x1 + dx, y1 + dy, x2 + dx, y2 + dy,
                                    fill=color, outline="")


class HospitalVisualizer:
    def __init__(
        self,
        env: HospitalEnvironment,
        controller: RobotController,
        summarize: Callable[[HospitalEnvironment], Dict[str, object]],
        delay_ms: int = 120,
        cell_size: int = 48,
    ):
        self.env = env
        self.controller = controller
        self.summarize = summarize
        self.delay_ms = delay_ms
        self.cell_size = cell_size
        self.panel_width = 320
        self.summary: Optional[Dict[str, object]] = None
        self.running = True
        self.final_image_saved = False

        self.root = tk.Tk()
        self.root.title("Adaptive Multi-Robot Medical Logistics")
        self.root.protocol("WM_DELETE_WINDOW", self._close)
        self.root.configure(bg=PALETTE["bg"])

        canvas_width = env.config.width * cell_size + self.panel_width
        canvas_height = env.config.height * cell_size
        self.canvas_width = canvas_width
        self.canvas_height = canvas_height
        self.canvas = tk.Canvas(
            self.root,
            width=canvas_width,
            height=canvas_height,
            bg=PALETTE["bg"],
            highlightthickness=0,
        )
        self.canvas.pack(fill=tk.BOTH, expand=True)

        self.trajectories: Dict[int, List[Position]] = {
            robot.robot_id: [robot.position] for robot in env.robots
        }

    def run(self) -> Dict[str, object]:
        self._draw()
        self.root.after(self.delay_ms, self._tick)
        self.root.mainloop()
        if self.summary is None:
            self.summary = self.summarize(self.env)
        return self.summary

    def _tick(self) -> None:
        if not self.running:
            return

        if self.env.all_tasks_completed() or self.env.time >= self.env.config.max_steps:
            self.summary = self.summarize(self.env)
            self._draw()
            self._save_final_image()
            self.running = False
            return

        self.env.move_staff()
        moves = self.controller.choose_moves(self.env)
        self.env.apply_robot_moves(moves)
        self.env.advance_time()

        for robot in self.env.robots:
            path = self.trajectories.setdefault(robot.robot_id, [])
            if not path or path[-1] != robot.position:
                path.append(robot.position)

        self._draw()
        self.root.after(self.delay_ms, self._tick)

    def _draw(self) -> None:
        self.canvas.delete("all")
        self._draw_floor()
        self._draw_obstacles()
        self._draw_beds()
        self._draw_locations()
        self._draw_tasks()
        self._draw_trajectories()
        self._draw_staff()
        self._draw_robots()
        self._draw_panel()

    def _save_final_image(self) -> None:
        if self.final_image_saved:
            return
        self.final_image_saved = True

        # Let Tk fully paint the last frame, then capture the
        # complete canvas (grid *and* right-hand status panel).
        self.root.update_idletasks()
        self.root.update()
        time.sleep(0.05)
        self.root.update()

        x = self.canvas.winfo_rootx()
        y = self.canvas.winfo_rooty()
        w = self.canvas.winfo_width()
        h = self.canvas.winfo_height()

        if w <= 1:
            w = self.canvas_width
        if h <= 1:
            h = self.canvas_height

        output_dir = Path("results")
        output_dir.mkdir(exist_ok=True)
        filename = (
            f"demo_final_{self.env.config.strategy}_"
            f"robots{self.env.config.num_robots}_staff{self.env.config.num_staff}_"
            f"noise{self.env.config.sensor_noise:g}_seed{self.env.config.seed}.png"
        )

        try:
            ImageGrab.grab(bbox=(x, y, x + w, y + h)).save(output_dir / filename)
            print(f"\n[Visualizer] Full interface screenshot saved: {output_dir / filename}")
        except Exception as exc:
            print(f"\n[Visualizer] Targeted grab failed, falling back to full-screen: {exc}")
            try:
                ImageGrab.grab().save(output_dir / filename)
                print(f"[Visualizer] Full-screen backup saved: {output_dir / filename}")
            except Exception as exc2:
                print(f"[Visualizer] Could not save screenshot: {exc2}")

    def _draw_floor(self) -> None:
        w = self.env.config.width * self.cell_size
        h = self.env.config.height * self.cell_size

        _gradient_rect(self.canvas, 0, 0, w, h, "#f6f8fb", "#eceff4", steps=12)

        for x in range(self.env.config.width + 1):
            px = x * self.cell_size
            self.canvas.create_line(px, 0, px, h, fill=PALETTE["grid"], width=1)
        for y in range(self.env.config.height + 1):
            py = y * self.cell_size
            self.canvas.create_line(0, py, w, py, fill=PALETTE["grid"], width=1)

        r_dot = max(1, self.cell_size // 20)
        for x in range(self.env.config.width + 1):
            for y in range(self.env.config.height + 1):
                px, py = x * self.cell_size, y * self.cell_size
                self.canvas.create_oval(
                    px - r_dot, py - r_dot, px + r_dot, py + r_dot,
                    fill=PALETTE["grid_dot"], outline="")

    def _draw_locations(self) -> None:
        c = self.env
        self._draw_location_icon(c.medicine_cabinet.position, PALETTE["medicine"],
                                  "MED", "💊")
        self._draw_location_icon(c.lab_dropoff.position, PALETTE["lab"],
                                  "LAB", "⚗")
        self._draw_location_icon(c.charging_dock.position, PALETTE["dock"],
                                  "CHG", "⚡")

    def _draw_location_icon(self, pos: Position, colors: Tuple[str, str],
                            short: str, emoji: str) -> None:
        cs = self.cell_size
        cx, cy = self._cell_center(pos)
        x1, y1 = cx - cs * 0.42, cy - cs * 0.42
        x2, y2 = cx + cs * 0.42, cy + cs * 0.42

        _drop_shadow(self.canvas, x1, y1, x2, y2, r=8)
        _gradient_rect(self.canvas, x1, y1, x2, y2, colors[1], colors[0], steps=6)
        _round_rect(self.canvas, x1, y1, x2, y2, r=8,
                    fill="", outline="#ffffff", width=2)

        icon_area = cs * 0.38
        self.canvas.create_text(cx, cy - icon_area * 0.32, text=emoji,
                                font=("Segoe UI Emoji", int(cs * 0.38)),
                                anchor="center")
        self.canvas.create_text(cx, cy + icon_area * 0.28, text=short,
                                fill="#ffffff", font=("Segoe UI", int(cs * 0.2), "bold"),
                                anchor="center")

    def _draw_obstacles(self) -> None:
        cs = self.cell_size
        for obs in self.env.obstacles:
            cx, cy = self._cell_center(obs)
            s = cs * 0.44
            x1, y1 = cx - s, cy - s
            x2, y2 = cx + s, cy + s

            _drop_shadow(self.canvas, x1, y1, x2, y2, r=4)
            _gradient_rect(self.canvas, x1, y1, x2, y2,
                           PALETTE["obstacle"][1], PALETTE["obstacle"][0], steps=6)
            _round_rect(self.canvas, x1, y1, x2, y2, r=5,
                        fill="", outline="#7a869a", width=1)

            gap = cs * 0.12
            for d in range(-2, 4):
                self.canvas.create_line(cx - s + d * gap, y1, cx + s + d * gap, y2,
                                        fill="#c0c7d0", width=1)
            self.canvas.create_text(cx, cy, text="🚧",
                                    font=("Segoe UI Emoji", int(cs * 0.26)),
                                    anchor="center")

    def _draw_beds(self) -> None:
        cs = self.cell_size
        for bed in self.env.patient_beds:
            cx, cy = self._cell_center(bed.position)
            bw = cs * 0.72
            bh = cs * 0.56
            x1, y1 = cx - bw / 2, cy - bh / 2
            x2, y2 = cx + bw / 2, cy + bh / 2

            _drop_shadow(self.canvas, x1, y1, x2, y2, r=6)
            _gradient_rect(self.canvas, x1, y1, x2, y2,
                           PALETTE["bed"][1], PALETTE["bed"][0], steps=5)
            _round_rect(self.canvas, x1, y1, x2, y2, r=6,
                        fill="", outline="#8899bb", width=1)

            pill_x1 = cx + bw * 0.15
            pill_y1 = cy - bh * 0.18
            pill_x2 = cx + bw * 0.42
            pill_y2 = cy + bh * 0.24
            _round_rect(self.canvas, pill_x1, pill_y1, pill_x2, pill_y2, r=4,
                        fill="#f0f4ff", outline="#a0b8d0", width=1)

            self.canvas.create_text(cx - bw * 0.16, cy, text=f"B{bed.bed_id}",
                                    fill="#2d3a50", font=("Segoe UI", int(cs * 0.18), "bold"),
                                    anchor="center")

    def _draw_tasks(self) -> None:
        cs = self.cell_size
        for task in self.env.tasks:
            if task.is_completed:
                continue
            pos = task.dropoff if task.picked_up else task.pickup
            cx, cy = self._cell_center(pos)

            if task.task_type == "medicine_delivery":
                col1, col2 = PALETTE["medicine"]
                label = "Rx"
            else:
                col1, col2 = PALETTE["lab"]
                label = "S"

            r_outer = cs * 0.34
            self.canvas.create_oval(cx - r_outer, cy - r_outer,
                                    cx + r_outer, cy + r_outer,
                                    fill=_blend_light(col2, "30"), outline="")
            r_mid = cs * 0.28
            self.canvas.create_oval(cx - r_mid, cy - r_mid,
                                    cx + r_mid, cy + r_mid,
                                    fill=_blend_light(col1, "50"), outline="")
            r_inner = cs * 0.22
            self.canvas.create_oval(cx - r_inner, cy - r_inner,
                                    cx + r_inner, cy + r_inner,
                                    fill=col1, outline="#ffffff", width=2)
            self.canvas.create_text(cx, cy, text=label, fill="white",
                                    font=("Segoe UI", int(cs * 0.22), "bold"),
                                    anchor="center")

            dot_r = cs * 0.06
            dot_ox = cx + r_inner * 0.68
            dot_oy = cy - r_inner * 0.68
            pulse = abs(math.sin(self.env.time * 0.4))
            pulse_r = dot_r + pulse * cs * 0.04
            self.canvas.create_oval(dot_ox - pulse_r, dot_oy - pulse_r,
                                    dot_ox + pulse_r, dot_oy + pulse_r,
                                    fill="#ffffff", outline="")

    def _draw_trajectories(self) -> None:
        for robot_id, path in self.trajectories.items():
            if len(path) < 2:
                continue
            idx = robot_id % len(PALETTE["robot"])
            color = PALETTE["robot_trail"][idx]
            points: List[float] = []
            for pos in path[-80:]:
                points.extend(self._cell_center(pos))
            if len(points) >= 4:
                self.canvas.create_line(*points, fill=_blend_light(color, "40"),
                                        width=5, smooth=True)
                self.canvas.create_line(*points, fill=_blend_light(color, "80"),
                                        width=2, smooth=True)

    def _draw_staff(self) -> None:
        cs = self.cell_size
        for staff in self.env.staff:
            cx, cy = self._cell_center(staff.position)
            role_colours = {
                "nurse": PALETTE["nurse"],
                "doctor": PALETTE["doctor"],
                "patient": PALETTE["patient"],
            }
            col1, col2 = role_colours.get(staff.role, (PALETTE["doctor"][0], PALETTE["doctor"][1]))
            label = staff.role[:1].upper()
            s = cs * 0.35

            bx1, by1 = cx - s * 0.55, cy
            bx2, by2 = cx + s * 0.55, cy + s * 0.85
            _gradient_rect(self.canvas, bx1, by1, bx2, by2, col1, col2, steps=4)
            _round_rect(self.canvas, bx1, by1, bx2, by2, r=5,
                        fill="", outline="#cbd5e1", width=1)

            head_r = s * 0.42
            head_cy = cy - s * 0.05
            self.canvas.create_oval(cx - head_r, head_cy - head_r,
                                    cx + head_r, head_cy + head_r,
                                    fill=col1, outline="#cbd5e1", width=1)
            self.canvas.create_text(cx, head_cy, text=label, fill="white",
                                    font=("Segoe UI", int(cs * 0.16), "bold"),
                                    anchor="center")

    def _draw_robots(self) -> None:
        cs = self.cell_size
        for robot in self.env.robots:
            idx = robot.robot_id % len(PALETTE["robot"])
            col = PALETTE["robot"][idx]
            cx, cy = self._cell_center(robot.position)
            s = cs * 0.37

            bx1, by1 = cx - s, cy - s * 0.45
            bx2, by2 = cx + s, cy + s * 0.65
            _drop_shadow(self.canvas, bx1 - 1, by1 - 1, bx2 + 1, by2 + 1, r=4)
            _gradient_rect(self.canvas, bx1, by1, bx2, by2, col, _darken(col, 0.3), steps=5)
            _round_rect(self.canvas, bx1, by1, bx2, by2, r=5,
                        fill="", outline="#cbd5e1", width=1)

            ww, wh = s * 0.22, s * 0.32
            wx1 = cx - s * 0.72
            wy1 = cy - wh / 2
            _round_rect(self.canvas, wx1, wy1, wx1 + ww, wy1 + wh, r=3,
                        fill="#1a2233", outline="#374151", width=1)

            wx1 = cx + s * 0.72 - ww
            _round_rect(self.canvas, wx1, wy1, wx1 + ww, wy1 + wh, r=3,
                        fill="#1a2233", outline="#374151", width=1)

            self.canvas.create_text(cx, cy - s * 0.05, text=str(robot.robot_id),
                                    fill="white", font=("Segoe UI", int(cs * 0.22), "bold"),
                                    anchor="center")

            battery_pct = max(0.0, robot.battery / self.env.config.robot_battery)
            bar_w = cs * 0.62
            bar_h = cs * 0.08
            bar_y = cy + s * 0.62
            bx1 = cx - bar_w / 2

            _round_rect(self.canvas, bx1, bar_y, bx1 + bar_w, bar_y + bar_h, r=3,
                        fill="#374151", outline="")

            if battery_pct > 0.5:
                bar_col = PALETTE["battery_high"]
            elif battery_pct > 0.2:
                bar_col = PALETTE["battery_mid"]
            else:
                bar_col = PALETTE["battery_low"]

            fill_w = bar_w * battery_pct
            if fill_w > 1:
                _round_rect(self.canvas, bx1 + 1, bar_y + 1,
                            bx1 + fill_w, bar_y + bar_h - 1, r=2,
                            fill=bar_col, outline="")

            pct_text = f"{int(round(battery_pct * 100))}%"
            self.canvas.create_text(cx, bar_y + bar_h / 2, text=pct_text,
                                    fill="#ffffff",
                                    font=("Segoe UI", int(cs * 0.12), "bold"),
                                    anchor="center")

    def _draw_panel(self) -> None:
        x0 = self.env.config.width * self.cell_size
        h = self.env.config.height * self.cell_size
        pw = self.panel_width

        _gradient_rect(self.canvas, x0, 0, x0 + pw, h,
                       PALETTE["panel_bg2"], PALETTE["panel_bg"], steps=30)

        self.canvas.create_line(x0, 0, x0, h, fill=PALETTE["panel_accent"], width=3)

        px = x0 + 20
        self.canvas.create_text(px, 26, text="HOSPITAL LOGISTICS",
                                fill=PALETTE["panel_heading"],
                                font=("Segoe UI", 14, "bold"), anchor="w")

        self.canvas.create_line(px, 44, x0 + pw - 16, 44,
                                fill=_blend_dark(PALETTE["panel_accent"], "50"), width=1)

        completed = len([t for t in self.env.tasks if t.is_completed])
        total_tasks = len(self.env.tasks)
        progress = completed / max(1, total_tasks)
        step_progress = self.env.time / max(1, self.env.config.max_steps)

        stats = [
            ("Strategy", self.env.config.strategy),
        ]
        y = 64
        for label, value in stats:
            self.canvas.create_text(px, y, text=label,
                                    fill=_blend_dark(PALETTE["panel_accent"], "cc"),
                                    font=("Segoe UI", 9, "bold"), anchor="w")
            self.canvas.create_text(px + 70, y, text=str(value),
                                    fill=PALETTE["panel_text"],
                                    font=("Segoe UI", 9), anchor="w")
            y += 20

        y += 6
        self._draw_progress_bar(px, y, pw - 40, "Steps", step_progress, self.env.time,
                                self.env.config.max_steps, "#5b8dee")
        y += 38
        self._draw_progress_bar(px, y, pw - 40, "Tasks", progress, completed,
                                total_tasks, "#06d6a0")
        y += 38

        y += 10
        self.canvas.create_text(px, y, text="Collisions", fill="#ff595e",
                                font=("Segoe UI", 9, "bold"), anchor="w")
        self.canvas.create_text(x0 + pw - 20, y, text=str(self.env.collision_count),
                                fill=PALETTE["panel_text"],
                                font=("Segoe UI", 10, "bold"), anchor="e")
        y += 22
        self.canvas.create_text(px, y, text="Near Misses", fill="#ffd166",
                                font=("Segoe UI", 9, "bold"), anchor="w")
        self.canvas.create_text(x0 + pw - 20, y, text=str(self.env.near_miss_count),
                                fill=PALETTE["panel_text"],
                                font=("Segoe UI", 10, "bold"), anchor="e")

        y += 34
        self.canvas.create_line(px, y, x0 + pw - 16, y,
                                fill=_blend_dark(PALETTE["panel_accent"], "30"), width=1)
        y += 12
        self.canvas.create_text(px + 4, y, text="ROBOTS",
                                fill=PALETTE["panel_heading"],
                                font=("Segoe UI", 10, "bold"), anchor="w")
        y += 22
        for robot in self.env.robots:
            idx = robot.robot_id % len(PALETTE["robot"])
            state = self._robot_state(robot)
            battery_pct = int(round(100 * robot.battery / self.env.config.robot_battery))

            dot_y = y + 2
            self.canvas.create_oval(px, dot_y, px + 8, dot_y + 8,
                                    fill=PALETTE["robot"][idx], outline="")

            text = f"R{robot.robot_id}  {battery_pct:3d}%  {state}"
            self.canvas.create_text(px + 16, y, text=text,
                                    fill=PALETTE["panel_text"],
                                    font=("Consolas", 9), anchor="w")
            y += 18

        if self.summary is not None:
            y += 16
            self.canvas.create_line(px, y, x0 + pw - 16, y,
                                    fill=_blend_dark(PALETTE["panel_accent"], "30"), width=1)
            y += 14
            status = "COMPLETE" if self.summary["success"] else "STOPPED"
            status_col = "#8ef6b1" if self.summary["success"] else "#ffd166"
            self.canvas.create_text(x0 + pw / 2, y, text=status,
                                    fill=status_col,
                                    font=("Segoe UI", 16, "bold"), anchor="center")

    def _draw_progress_bar(self, x: float, y: float, width: float,
                           label: str, fraction: float, current: int,
                           total: int, colour: str) -> None:
        bar_h = 18
        _round_rect(self.canvas, x, y, x + width, y + bar_h, r=4,
                    fill="#1f2937", outline="")
        fill_w = max(bar_h, width * min(fraction, 1.0))
        _round_rect(self.canvas, x, y, x + fill_w, y + bar_h, r=4,
                    fill=colour, outline="")

        self.canvas.create_text(x + 8, y + bar_h / 2, text=label,
                                fill="#ffffff", font=("Segoe UI", 9, "bold"),
                                anchor="w")
        self.canvas.create_text(x + width - 8, y + bar_h / 2,
                                text=f"{current}/{total}",
                                fill="#ffffff", font=("Segoe UI", 9),
                                anchor="e")

    def _robot_state(self, robot: Robot) -> str:
        task = self.env.get_task(robot.assigned_task_id)
        if task is None:
            if robot.position == self.env.charging_dock.position:
                return "at dock"
            return "returning"
        if not task.picked_up:
            return "to pickup"
        if task.task_type == "medicine_delivery":
            return "delivering"
        return "to lab"

    def _cell_box(self, pos: Position, inset: int = 0) -> Tuple[int, int, int, int]:
        x, y = pos
        return (
            x * self.cell_size + inset,
            y * self.cell_size + inset,
            (x + 1) * self.cell_size - inset,
            (y + 1) * self.cell_size - inset,
        )

    def _cell_center(self, pos: Position) -> Tuple[float, float]:
        x, y = pos
        return ((x + 0.5) * self.cell_size, (y + 0.5) * self.cell_size)

    def _close(self) -> None:
        self.summary = self.summarize(self.env)
        self.running = False
        self.root.destroy()
