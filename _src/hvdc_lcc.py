from __future__ import annotations

import math
import tkinter as tk
from dataclasses import dataclass, replace
from tkinter import ttk

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.patches import FancyArrowPatch


@dataclass
class Params:
    i_max: float = 1.80
    v_min: float = 0.00
    v_max: float = 1.10

    # Rectifier (red)
    vac_rec: float = 1.00
    tap_rec: float = 1.00
    alpha_deg: float = 15.0
    id_ref_rec: float = 1.00
    slope_rec_upper: float = 0.12
    dx_rec: float = 0.28
    vdrop_rec: float = 0.34
    vlow_rec: float = 0.14

    # Inverter (blue)
    vac_inv: float = 1.00
    tap_inv: float = 1.00
    gamma_deg: float = 18.0
    id_ref_inv: float = 0.78
    slope_inv_upper: float = 0.10
    dx_inv: float = 0.34
    vrise_inv: float = 0.28
    vlow_inv: float = 0.14


def vd0(vac: float, tap: float) -> float:
    return vac * tap


def rectifier_polyline(p: Params) -> np.ndarray:
    x_ref = min(max(0.15, p.id_ref_rec), p.i_max - 0.15)
    x_low = max(0.05, x_ref - p.dx_rec)

    y_top = vd0(p.vac_rec, p.tap_rec) * math.cos(math.radians(p.alpha_deg))
    y_top_ref = y_top - p.slope_rec_upper * x_ref
    y_mid = max(p.vlow_rec + 0.06, y_top_ref - p.vdrop_rec)
    y_low = max(p.v_min + 0.02, p.vlow_rec)

    return np.array([
        [0.0, y_top],
        [x_ref, y_top_ref],
        [x_ref, y_mid],
        [x_low, y_low],
        [x_low, p.v_min + 0.02],
    ], dtype=float)


def inverter_polyline(p: Params) -> np.ndarray:
    x_mid = min(max(0.12, p.id_ref_inv), p.i_max - 0.18)
    x_low = max(0.04, x_mid - p.dx_inv)

    y_upper_start = vd0(p.vac_inv, p.tap_inv) * math.cos(math.radians(p.gamma_deg))
    y_mid = max(p.vlow_inv + 0.10, y_upper_start - p.vrise_inv)
    y_upper_at_mid = y_mid + p.vrise_inv
    y_upper_end = y_upper_at_mid - p.slope_inv_upper * (p.i_max - x_mid)

    return np.array([
        [x_low, p.v_min + 0.02],
        [x_low, max(p.v_min + 0.02, p.vlow_inv)],
        [x_mid, y_mid],
        [x_mid, y_upper_at_mid],
        [p.i_max, y_upper_end],
    ], dtype=float)


def poly_segments(poly: np.ndarray):
    for a, b in zip(poly[:-1], poly[1:]):
        yield a, b


def segment_intersection(a1, a2, b1, b2):
    x1, y1 = a1
    x2, y2 = a2
    x3, y3 = b1
    x4, y4 = b2

    den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(den) < 1e-12:
        return None

    px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / den
    py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / den

    def within(p, q1, q2):
        return (
            min(q1[0], q2[0]) - 1e-9 <= p[0] <= max(q1[0], q2[0]) + 1e-9
            and min(q1[1], q2[1]) - 1e-9 <= p[1] <= max(q1[1], q2[1]) + 1e-9
        )

    p = (px, py)
    if within(p, a1, a2) and within(p, b1, b2):
        return p
    return None


def find_intersection(poly_r: np.ndarray, poly_b: np.ndarray):
    candidates = []
    for a1, a2 in poly_segments(poly_r):
        for b1, b2 in poly_segments(poly_b):
            inter = segment_intersection(a1, a2, b1, b2)
            if inter is not None:
                candidates.append(inter)

    if not candidates:
        return None

    candidates.sort(key=lambda p: (-p[1], p[0]))
    return candidates[0]


class ExplorerApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("HVDC LCC Characteristic Explorer")
        self.root.geometry("1550x930")

        self.p = Params()
        self.p_ref = replace(self.p)
        self.vars = {}

        self._build_ui()
        self._update_plot()

    def _build_ui(self):
        container = ttk.Frame(self.root, padding=8)
        container.pack(fill="both", expand=True)

        left = ttk.Frame(container, width=430)
        left.pack(side="left", fill="y")
        right = ttk.Frame(container)
        right.pack(side="right", fill="both", expand=True)

        ttk.Label(left, text="HVDC LCC controls", font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(0, 8))

        btn_row = ttk.Frame(left)
        btn_row.pack(fill="x", pady=(0, 8))
        ttk.Button(
            btn_row,
            text="Save current as reference",
            command=self._save_reference
        ).pack(side="left", fill="x", expand=True, padx=(0, 4))
        ttk.Button(
            btn_row,
            text="Reset to reference",
            command=self._reset_to_reference
        ).pack(side="left", fill="x", expand=True)

        self.status_var = tk.StringVar(value="Ready.")
        ttk.Label(left, textvariable=self.status_var, foreground="#1f4e79", wraplength=400).pack(anchor="w", pady=(0, 8))

        canvas = tk.Canvas(left, borderwidth=0, highlightthickness=0, width=410)
        scrollbar = ttk.Scrollbar(left, orient="vertical", command=canvas.yview)
        scroll_frame = ttk.Frame(canvas)
        scroll_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=scroll_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        sections = [
            ("Rectifier (red)", [
                ("V_ac rectifier (pu)", "vac_rec", 0.80, 1.20, 0.01),
                ("Tap rectifier (pu)", "tap_rec", 0.90, 1.10, 0.005),
                ("Alpha (deg)", "alpha_deg", 2.0, 35.0, 0.5),
                ("Id_ref rectifier", "id_ref_rec", 0.20, 1.60, 0.01),
                ("Upper slope rectifier", "slope_rec_upper", 0.02, 0.25, 0.005),
                ("Lower offset dx rectifier", "dx_rec", 0.08, 0.60, 0.01),
                ("Vertical drop rectifier", "vdrop_rec", 0.10, 0.60, 0.01),
                ("Lower voltage rectifier", "vlow_rec", 0.04, 0.40, 0.01),
            ]),
            ("Inverter (blue)", [
                ("V_ac inverter (pu)", "vac_inv", 0.80, 1.20, 0.01),
                ("Tap inverter (pu)", "tap_inv", 0.90, 1.10, 0.005),
                ("Gamma (deg)", "gamma_deg", 5.0, 35.0, 0.5),
                ("Id_ref inverter", "id_ref_inv", 0.10, 1.50, 0.01),
                ("Upper slope inverter", "slope_inv_upper", 0.02, 0.25, 0.005),
                ("Lower offset dx inverter", "dx_inv", 0.08, 0.70, 0.01),
                ("Vertical rise inverter", "vrise_inv", 0.10, 0.60, 0.01),
                ("Lower voltage inverter", "vlow_inv", 0.04, 0.40, 0.01),
            ]),
            ("Axes", [
                ("Id max", "i_max", 1.00, 2.50, 0.01),
                ("Vd min", "v_min", 0.00, 0.30, 0.01),
                ("Vd max", "v_max", 0.70, 1.40, 0.01),
            ]),
        ]

        for section_title, items in sections:
            lf = ttk.LabelFrame(scroll_frame, text=section_title, padding=6)
            lf.pack(fill="x", pady=5)
            for label, attr, lo, hi, res in items:
                self._add_slider(lf, label, attr, lo, hi, res)

        top = ttk.Frame(right)
        top.pack(fill="x")
        ttk.Label(
            top,
            text="Red = rectifier characteristic, blue = inverter characteristic, black dot = intersection. Transparent curves = saved reference.",
        ).pack(anchor="w", pady=(0, 4))

        self.fig = plt.Figure(figsize=(11.5, 8.2), dpi=115)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        toolbar = NavigationToolbar2Tk(self.canvas, right, pack_toolbar=False)
        toolbar.update()
        toolbar.pack(fill="x")

    def _add_slider(self, parent, text, attr, lo, hi, res):
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=2)
        ttk.Label(row, text=text).pack(anchor="w")
        var = tk.DoubleVar(value=getattr(self.p, attr))
        value_label = ttk.Label(row, text=f"{var.get():.3f}")
        value_label.pack(anchor="e")
        scale = tk.Scale(
            row,
            from_=lo,
            to=hi,
            resolution=res,
            orient="horizontal",
            variable=var,
            length=350,
            command=lambda _=None, a=attr, v=var, lbl=value_label: self._on_slider(a, v, lbl),
        )
        scale.pack(fill="x")
        self.vars[attr] = (var, value_label)

    def _on_slider(self, attr, var, value_label):
        setattr(self.p, attr, float(var.get()))
        value_label.configure(text=f"{float(var.get()):.3f}")
        self._sanitize_params()
        self._update_plot()

    def _sanitize_params(self):
        if self.p.v_max <= self.p.v_min + 0.10:
            self.p.v_max = self.p.v_min + 0.10
            self.vars["v_max"][0].set(self.p.v_max)
            self.vars["v_max"][1].configure(text=f"{self.p.v_max:.3f}")

        self.p.id_ref_rec = min(max(0.20, self.p.id_ref_rec), self.p.i_max - 0.12)
        self.p.id_ref_inv = min(max(0.10, self.p.id_ref_inv), self.p.i_max - 0.18)

        for name in ("id_ref_rec", "id_ref_inv"):
            self.vars[name][0].set(getattr(self.p, name))
            self.vars[name][1].configure(text=f"{getattr(self.p, name):.3f}")

    def _save_reference(self):
        self.p_ref = replace(self.p)
        self._update_plot()

    def _reset_to_reference(self):
        self.p = replace(self.p_ref)
        for attr, (var, label) in self.vars.items():
            value = getattr(self.p, attr)
            var.set(value)
            label.configure(text=f"{value:.3f}")
        self._update_plot()

    def _update_plot(self):
        poly_r_ref = rectifier_polyline(self.p_ref)
        poly_b_ref = inverter_polyline(self.p_ref)
        inter_ref = find_intersection(poly_r_ref, poly_b_ref)

        poly_r = rectifier_polyline(self.p)
        poly_b = inverter_polyline(self.p)
        inter = find_intersection(poly_r, poly_b)

        self.ax.clear()
        self.ax.set_xlim(0.0, self.p.i_max)
        self.ax.set_ylim(self.p.v_min, self.p.v_max)

        for spine in self.ax.spines.values():
            spine.set_visible(False)
        self.ax.set_xticks([])
        self.ax.set_yticks([])

        self.ax.add_patch(FancyArrowPatch(
            (0.0, self.p.v_min),
            (self.p.i_max * 1.01, self.p.v_min),
            arrowstyle='-|>',
            mutation_scale=18,
            linewidth=1.8,
            color='black'
        ))
        self.ax.add_patch(FancyArrowPatch(
            (0.0, self.p.v_min),
            (0.0, self.p.v_max * 1.01),
            arrowstyle='-|>',
            mutation_scale=18,
            linewidth=1.8,
            color='black'
        ))

        # Reference curves (transparent)
        self.ax.plot(poly_r_ref[:, 0], poly_r_ref[:, 1], color="red", linewidth=2.0, alpha=0.25, zorder=2)
        self.ax.plot(poly_b_ref[:, 0], poly_b_ref[:, 1], color="blue", linewidth=2.0, alpha=0.25, zorder=2)
        if inter_ref is not None:
            self.ax.plot(inter_ref[0], inter_ref[1], marker="o", color="black", alpha=0.20, markersize=5, zorder=2)

        # Current curves
        self.ax.plot(poly_r[:, 0], poly_r[:, 1], color="red", linewidth=2.2, zorder=3)
        self.ax.plot(poly_b[:, 0], poly_b[:, 1], color="blue", linewidth=2.2, zorder=3)

        if inter is not None:
            self.ax.plot(inter[0], inter[1], marker="o", color="black", markersize=6, zorder=5)
            self.status_var.set(f"Intersection: Id = {inter[0]:.3f} pu, Vd = {inter[1]:.3f} pu")
        else:
            self.status_var.set("No intersection found in the visible characteristic segments.")

        self.ax.text(-0.06 * self.p.i_max, self.p.v_max * 0.97, "Vdr", fontsize=20)
        self.ax.text(
            self.p.i_max * 0.97,
            self.p.v_min - 0.03 * (self.p.v_max - self.p.v_min),
            "Id",
            fontsize=20,
            ha="right"
        )

        self.fig.tight_layout()
        self.canvas.draw_idle()


def main():
    root = tk.Tk()
    try:
        ttk.Style().theme_use("clam")
    except Exception:
        pass
    ExplorerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
