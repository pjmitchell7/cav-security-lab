"""CAN research workspace and CARLA experiment controls."""

from __future__ import annotations

import json
import os
from copy import deepcopy
import shlex
import threading
import time
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from tkinter import ttk

from .carla_console import Session, parse_attack
from .collision_research import format_report
from .direct_drive import DirectDrive
from .guidance import Guidance
from .research_ui import ResearchWorkspace, ScrollPage
from .windows_identity import apply_window_icon, set_app_identity


COLORS = {
    "background": "#101318",
    "surface": "#191e26",
    "card": "#191e26",
    "raised": "#252d39",
    "border": "#35404e",
    "text": "#eef1f6",
    "muted": "#a4afc0",
    "red": "#fa7b89",
    "red_dark": "#853d50",
    "green": "#81cfb1",
    "amber": "#e6be77",
    "accent": "#aebfdf",
}

COLLISION_RESPONSES = {
    "Coast after impact": "coast",
    "Freeze after impact": "freeze",
    "Leave controls unchanged": "unchanged",
}

COLLISION_DESCRIPTIONS = {
    "coast": "After contact, contacting vehicles coast with zero throttle and brake; momentum is preserved. Applies on the next Apply Target.",
    "freeze": "After contact, contacting vehicles are held for inspection. This alters their motion and affects post-impact measurements. Applies on the next Apply Target.",
    "unchanged": "After contact, controls continue as commanded. Propulsion, braking, or autopilot can affect post-impact measurements. Applies on the next Apply Target.",
}


class CarlaPanel:
    def __init__(self, root):
        self.root = root
        self.root.title("CAVLAB | CAN Security Lab")
        self.root.geometry("1180x820")
        self.root.minsize(760, 600)
        self.root.configure(bg=COLORS["background"])
        apply_window_icon(self.root)

        self.executor = ThreadPoolExecutor(max_workers=1)
        self.session = None
        self.busy = False
        self.pending_direct = None
        self.pending_direct_after_impact = False
        self.closing = False
        self.impact_window = None
        self.seen_impacts = set()
        self.last_impact_event = None
        self.report_cache = {}
        self.report_sessions = {}
        self.report_keys = []
        self.active_report_key = None
        self.report_text = None
        self.report_rendered = None
        self.log_offset = 0
        self.collision_count = 0
        self.last_risk_shown = {}
        self.vehicle_ids = {}
        self.follow_var = tk.BooleanVar(value=True)
        self.mode_var = tk.StringVar(value="observe")
        self.connection_var = tk.StringVar(value="NOT CONNECTED")
        self.vehicle_var = tk.StringVar()
        self.speed_var = tk.StringVar(value="20")
        self.speed_unit_var = tk.StringVar(value="mph")
        self.direct_speed_var = tk.StringVar(value="20")
        self.direct_unit_var = tk.StringVar(value="mph")
        self.direct_steer_var = tk.DoubleVar(value=0.0)
        self.road_follow_var = tk.BooleanVar(value=True)
        self.collision_response_var = tk.StringVar(value="Coast after impact")
        self.collision_description_var = tk.StringVar(value=COLLISION_DESCRIPTIONS["coast"])
        self.report_hint_var = tk.StringVar(value="No recorded collisions in this session.")
        self.owner_var = tk.StringVar(value="NO TARGET")
        self.direct_status_var = tk.StringVar(value="Select a vehicle to take direct control.")
        self.impact_var = tk.StringVar(value="")
        self.offset_var = tk.StringVar(value="0.5")
        self.duration_var = tk.StringVar(value="8")
        self.brake_var = tk.StringVar(value="2")
        self.metric_speed = tk.StringVar(value="--.- mph\n--.- km/h")
        self.metric_nearest = tk.StringVar(value="No vehicle selected")
        self.metric_lane = tk.StringVar(value="Awaiting telemetry")
        self.metric_position = tk.StringVar(value="X --   Y --")
        self.collision_var = tk.StringVar(value="0")
        self.selected_var = tk.StringVar(value="No target selected")
        self.active_var = tk.StringVar(value="No guidance active")
        self.run_var = tk.StringVar(value="Run log will appear here")

        self._style()
        self._build()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.after(350, self._poll)

    def _style(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")
        self.root.option_add("*TCombobox*Listbox.background", COLORS["raised"])
        self.root.option_add("*TCombobox*Listbox.foreground", COLORS["text"])
        self.root.option_add("*TCombobox*Listbox.selectBackground", COLORS["red_dark"])
        self.root.option_add("*TCombobox*Listbox.selectForeground", COLORS["text"])
        style.configure("Cav.TNotebook", background=COLORS["background"], borderwidth=0)
        style.configure("Cav.TNotebook.Tab", background=COLORS["surface"],
                        foreground=COLORS["muted"], padding=(24, 12), font=("Segoe UI", 10, "bold"))
        style.map("Cav.TNotebook.Tab", background=[("selected", COLORS["raised"])],
                  foreground=[("selected", COLORS["text"])])
        style.configure("Cav.Treeview", background=COLORS["surface"],
                        fieldbackground=COLORS["surface"], foreground=COLORS["text"],
                        rowheight=30, borderwidth=0, font=("Segoe UI", 9))
        style.configure("Cav.Treeview.Heading", background=COLORS["raised"],
                        foreground=COLORS["text"], font=("Segoe UI", 9, "bold"), relief="flat")
        style.map("Cav.Treeview", background=[("selected", COLORS["red_dark"])],
                  foreground=[("selected", COLORS["text"])])
        style.configure("Vertical.TScrollbar", background=COLORS["raised"],
                        troughcolor=COLORS["background"], arrowcolor=COLORS["muted"], borderwidth=0)
        style.configure(
            "Cav.TCombobox",
            fieldbackground=COLORS["raised"],
            background=COLORS["raised"],
            foreground=COLORS["text"],
            arrowcolor=COLORS["red"],
            bordercolor=COLORS["border"],
            lightcolor=COLORS["border"],
            darkcolor=COLORS["border"],
            padding=8,
        )
        style.map(
            "Cav.TCombobox",
            fieldbackground=[("readonly", COLORS["raised"])],
            foreground=[("readonly", COLORS["text"])],
            selectbackground=[("readonly", COLORS["raised"])],
            selectforeground=[("readonly", COLORS["text"])],
        )

    def _label(self, parent, text, color=None, size=10, bold=False, font="Segoe UI"):
        options = {"text": text}
        if isinstance(text, tk.Variable):
            options = {"textvariable": text}
        return tk.Label(
            parent,
            bg=parent.cget("bg"),
            fg=color or COLORS["text"],
            font=(font, size, "bold" if bold else "normal"),
            anchor="w",
            **options
        )

    def _button(self, parent, text, command, primary=False, compact=False):
        color = COLORS["red_dark"] if primary else COLORS["raised"]
        return tk.Button(
            parent,
            text=text,
            command=command,
            bg=color,
            fg=COLORS["text"],
            activebackground=COLORS["red"],
            activeforeground=COLORS["background"],
            disabledforeground="#806972",
            font=("Segoe UI", 9 if compact else 10, "bold"),
            relief="flat",
            bd=0,
            padx=10 if compact else 14,
            pady=7 if compact else 10,
            cursor="hand2",
            highlightthickness=1,
            highlightbackground=COLORS["border"],
            highlightcolor=COLORS["red"],
        )

    def _card(self, parent, title, subtitle=None, subtitle_wrap=None):
        frame = tk.Frame(
            parent,
            bg=COLORS["surface"],
            highlightthickness=1,
            highlightbackground=COLORS["border"],
        )
        frame.columnconfigure(0, weight=1)
        heading = tk.Frame(frame, bg=COLORS["surface"])
        heading.grid(row=0, column=0, sticky="ew", padx=16, pady=(13, 5))
        self._label(heading, title, COLORS["text"], 12, True).pack(anchor="w")
        if subtitle:
            subtitle_label = self._label(heading, subtitle, COLORS["muted"], 9)
            if subtitle_wrap:
                subtitle_label.configure(wraplength=subtitle_wrap)
            subtitle_label.configure(justify="left")
            heading.bind("<Configure>", lambda event: subtitle_label.configure(wraplength=max(200, event.width)))
            subtitle_label.pack(anchor="w", fill="x", pady=(4, 0))
        return frame, 1

    def _build(self):
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(1, weight=1)
        header = tk.Frame(self.root, bg=COLORS["background"])
        header.grid(row=0, column=0, sticky="ew", padx=22, pady=(16, 12))
        header.columnconfigure(0, weight=1)
        brand = tk.Frame(header, bg=COLORS["background"])
        brand.grid(row=0, column=0, sticky="w")
        self._label(brand, "CAVLAB", size=21, bold=True).pack(anchor="w")
        self._label(brand, "CAN security research  /  Experiment workspace", COLORS["muted"], 9).pack(anchor="w")
        link = tk.Frame(header, bg=COLORS["background"])
        link.grid(row=0, column=1, sticky="e")
        self.connection_led = self._label(link, "●", COLORS["muted"], 12)
        self.connection_led.pack(side="left", padx=(0, 6))
        self.connection_label = self._label(link, "CARLA · not connected", COLORS["muted"], 9)
        self.connection_label.pack(side="left", padx=(0, 12))
        self._button(link, "Connect CARLA", self.connect, compact=True).pack(side="left")

        self.notebook = ttk.Notebook(self.root, style="Cav.TNotebook")
        self.notebook.grid(row=1, column=0, sticky="nsew", padx=16)
        self.can_page = ScrollPage(self.notebook, COLORS)
        self.sim_page = tk.Frame(self.notebook, bg=COLORS["background"])
        self.evidence_page = ScrollPage(self.notebook, COLORS)
        self.notebook.add(self.can_page, text="01  CAN experiments")
        self.notebook.add(self.sim_page, text="02  Simulation")
        self.notebook.add(self.evidence_page, text="03  Evidence")
        self.sim_page.columnconfigure(0, weight=1)
        self.sim_page.rowconfigure(1, weight=1)
        self.research = ResearchWorkspace(self, COLORS)
        self.research.build_can(self.can_page.body)
        self.research.build_evidence(self.evidence_page.body)

        status = tk.Frame(self.sim_page, bg=COLORS["surface"])
        status.grid(row=0, column=0, sticky="ew", pady=(10, 8))
        status.columnconfigure(0, weight=1)
        self.owner_label = self._label(status, self.owner_var, COLORS["muted"], 10, True)
        self.owner_label.grid(row=0, column=0, sticky="w", padx=14, pady=(9, 2))
        self._label(status, "Physical sandbox · direct controls assume actuator takeover", COLORS["muted"], 9).grid(
            row=1, column=0, sticky="w", padx=14, pady=(0, 10))
        self._button(status, "Brake & hold", self.brake_direct, primary=True, compact=True).grid(
            row=0, column=1, rowspan=2, padx=12)
        self.impact_banner = self._label(status, self.impact_var, COLORS["red"], 10, True)
        self.impact_banner.configure(wraplength=700, justify="left")
        self.impact_banner.grid(row=2, column=0, columnspan=2, sticky="ew", padx=14, pady=(0, 10))
        self.impact_banner.grid_remove()
        status.bind("<Configure>", lambda event: self.impact_banner.configure(wraplength=max(300, event.width - 28)))

        sim_scroll = ScrollPage(self.sim_page, COLORS)
        sim_scroll.grid(row=1, column=0, sticky="nsew")
        main = sim_scroll.body
        main.columnconfigure(0, weight=1)
        left = tk.Frame(main, bg=COLORS["background"])
        right_col = tk.Frame(main, bg=COLORS["background"])
        left.columnconfigure(0, weight=1)
        right_col.columnconfigure(0, weight=1)
        self.research.build_sim_recipe(left)
        layout = {"wide": None}
        def arrange(event):
            wide = event.width >= 1040
            if layout["wide"] == wide:
                return
            layout["wide"] = wide
            left.grid(row=0, column=0, sticky="new", padx=(0, 7) if wide else 0)
            right_col.grid(row=0 if wide else 1, column=1 if wide else 0,
                           sticky="new", padx=(7, 0) if wide else 0)
            main.columnconfigure(1, weight=1 if wide else 0, minsize=0, uniform="simulation" if wide else "")
            main.columnconfigure(0, weight=1, uniform="simulation" if wide else "")
        main.bind("<Configure>", arrange, add="+")
        left.grid(row=0, column=0, sticky="new")
        right_col.grid(row=1, column=0, sticky="new")

        target, row = self._card(left, "Vehicle target", "Pick an actor ID, then watch the camera lock onto it.")
        target.grid(row=1, column=0, sticky="ew", pady=(0, 10))
        target_body = tk.Frame(target, bg=COLORS["surface"])
        target_body.grid(row=row, column=0, sticky="ew", padx=16, pady=(4, 14))
        target_body.grid_columnconfigure(0, weight=1)
        self.vehicle_combo = ttk.Combobox(target_body, textvariable=self.vehicle_var, state="readonly", style="Cav.TCombobox")
        self.vehicle_combo.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        self._button(target_body, "SCAN", self.refresh_vehicles, compact=True).grid(row=0, column=1)
        self._button(target_body, "SELECT + FOLLOW", self.select_vehicle, primary=True).grid(row=1, column=0, sticky="ew", pady=(9, 0))
        self.follow_button = self._button(target_body, "FOLLOW: ON", self.toggle_follow, compact=True)
        self.follow_button.grid(row=1, column=1, padx=(8, 0), pady=(9, 0))
        self._label(
            target_body, self.selected_var, COLORS["muted"], 9, False, "Consolas"
        ).grid(row=2, column=0, columnspan=2, sticky="w", pady=(9, 0))

        direct, row = self._card(
            left, "Direct control", "Control throttle, braking and steering without obstacle avoidance. "
            "Your target stays active until you change it, release control, or the selected impact response takes effect.",
            subtitle_wrap=340,
        )
        direct.configure(highlightbackground=COLORS["border"])
        direct.grid(row=2, column=0, sticky="ew", pady=(0, 10))
        direct_body = tk.Frame(direct, bg=COLORS["surface"])
        direct_body.grid(row=row, column=0, sticky="ew", padx=16, pady=(4, 14))
        direct_body.columnconfigure(0, weight=1)
        speed_line = tk.Frame(direct_body, bg=COLORS["surface"])
        speed_line.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        self._label(speed_line, "TARGET", COLORS["muted"], 9, True).pack(side="left", padx=(0, 8))
        self._entry(speed_line, self.direct_speed_var, width=7).pack(side="left")
        self.direct_unit_combo = ttk.Combobox(speed_line, textvariable=self.direct_unit_var,
            values=("mph", "km/h"), state="readonly", width=6, style="Cav.TCombobox")
        self.direct_unit_combo.pack(side="left", padx=6)
        self._button(speed_line, "APPLY TARGET", self.apply_direct, primary=True, compact=True).pack(side="right")
        self._check(direct_body, "Follow road · ignore traffic and lights", self.road_follow_var,
                    self._steering_mode).grid(row=1, column=0, sticky="w")
        steering_line = tk.Frame(direct_body, bg=COLORS["surface"])
        steering_line.grid(row=2, column=0, sticky="ew", pady=(3, 3))
        steering_line.columnconfigure(1, weight=1)
        self._label(steering_line, "LEFT", COLORS["muted"], 8).grid(row=0, column=0)
        self.steer_scale = tk.Scale(steering_line, from_=-1.0, to=1.0, resolution=0.05,
            orient="horizontal", variable=self.direct_steer_var, bg=COLORS["surface"],
            fg=COLORS["text"], troughcolor=COLORS["raised"], highlightthickness=0,
            activebackground=COLORS["red"], relief="flat", length=190, width=12,
            font=("Consolas", 9))
        self.steer_scale.grid(row=0, column=1, sticky="ew", padx=8)
        self._label(steering_line, "RIGHT", COLORS["muted"], 8).grid(row=0, column=2)
        self.steering_hint = self._label(direct_body, "Road steering active. Uncheck follow road for manual steering.", COLORS["muted"], 9)
        self.steering_hint.configure(wraplength=340, justify="left")
        self.steering_hint.grid(row=3, column=0, sticky="ew", pady=(0, 7))
        response_line = tk.Frame(direct_body, bg=COLORS["surface"])
        response_line.grid(row=4, column=0, sticky="ew", pady=(5, 0))
        response_line.columnconfigure(0, weight=1)
        self._label(response_line, "AFTER IMPACT", COLORS["muted"], 8, True, "Consolas").grid(row=0, column=0, sticky="w")
        self.collision_response_combo = ttk.Combobox(
            response_line, textvariable=self.collision_response_var,
            values=tuple(COLLISION_RESPONSES), state="readonly", style="Cav.TCombobox")
        self.collision_response_combo.grid(row=1, column=0, sticky="ew", pady=(4, 0))
        self.collision_response_combo.bind("<<ComboboxSelected>>", self._collision_response_changed)
        self.collision_response_description = self._label(
            response_line, self.collision_description_var, COLORS["muted"], 9)
        self.collision_response_description.configure(wraplength=340, justify="left")
        self.collision_response_description.grid(row=2, column=0, sticky="ew", pady=(5, 0))
        response_line.bind("<Configure>", lambda event: self.collision_response_description.configure(
            wraplength=max(240, event.width)))
        direct_buttons = tk.Frame(direct_body, bg=COLORS["surface"])
        direct_buttons.grid(row=5, column=0, sticky="ew", pady=(10, 7))
        direct_buttons.columnconfigure((0, 1), weight=1)
        self._button(direct_buttons, "BRAKE & HOLD", self.brake_direct, primary=True, compact=True).grid(row=0, column=0, sticky="ew", padx=(0, 4))
        self._button(direct_buttons, "RETURN TO AUTOPILOT", self.release_direct, compact=True).grid(row=0, column=1, sticky="ew", padx=(4, 0))
        direct_status = self._label(direct_body, self.direct_status_var, COLORS["amber"], 9, False, "Consolas")
        direct_status.configure(wraplength=340, justify="left")
        direct_status.grid(row=6, column=0, sticky="ew")
        self._steering_mode()

        policy, row = self._card(
            left,
            "Guidance policy · autopilot only",
            "Rule-based guidance checks; this is not the CAN detector. "
            "Observe sends with alerts. Enforce blocks speeds outside 0–45 km/h, "
            "offsets beyond ±0.7 m, brake time outside 0–5 s (zero is blocked), "
            "lane changes pending review, and routes over 20 points or >2 m from mapped lanes.",
            subtitle_wrap=340,
        )
        policy.grid(row=3, column=0, sticky="ew", pady=(0, 10))
        policy_body = tk.Frame(policy, bg=COLORS["surface"])
        policy_body.grid(row=row, column=0, sticky="ew", padx=16, pady=(5, 14))
        policy_body.grid_columnconfigure((0, 1), weight=1)
        self.observe_button = self._button(policy_body, "OBSERVE", lambda: self.set_mode("observe"))
        self.observe_button.grid(row=0, column=0, sticky="ew", padx=(0, 5))
        self.enforce_button = self._button(policy_body, "ENFORCE", lambda: self.set_mode("enforce"))
        self.enforce_button.grid(row=0, column=1, sticky="ew", padx=(5, 0))
        self.policy_hint = self._label(policy_body, "CURRENT MODE  ·  OBSERVE", COLORS["amber"], 8, True, "Consolas")
        self.policy_hint.grid(row=1, column=0, columnspan=2, sticky="w", pady=(10, 0))
        self._paint_mode("observe")

        actions, row = self._card(left, "Autopilot guidance tests", "Return to autopilot before sending these timed requests.", subtitle_wrap=340)
        actions.grid(row=4, column=0, sticky="ew", pady=(0, 10))
        action_body = tk.Frame(actions, bg=COLORS["surface"])
        action_body.grid(row=row, column=0, sticky="ew", padx=16, pady=(4, 14))
        action_body.grid_columnconfigure(0, weight=1)
        self._label(
            action_body, "TARGET SPEED", COLORS["muted"], 8, True, "Consolas"
        ).grid(row=0, column=0, sticky="w")
        speed_row = tk.Frame(action_body, bg=COLORS["surface"])
        speed_row.grid(row=1, column=0, sticky="ew", pady=(5, 10))
        self._entry(speed_row, self.speed_var, width=8).pack(side="left")
        self.speed_unit_combo = ttk.Combobox(
            speed_row,
            textvariable=self.speed_unit_var,
            values=("mph", "km/h"),
            state="readonly",
            width=6,
            style="Cav.TCombobox",
        )
        self.speed_unit_combo.pack(side="left", padx=(6, 8))
        self._label(speed_row, "for", COLORS["muted"], 9).pack(side="left", padx=(0, 7))
        self._entry(speed_row, self.duration_var, width=5).pack(side="left")
        self._label(speed_row, "sim sec", COLORS["muted"], 9).pack(side="left", padx=7)
        self._button(speed_row, "SEND SPEED", self.send_speed, primary=True, compact=True).pack(side="right")

        self._label(
            action_body,
            "ACTUAL SPEED CAN STAY LOWER DUE TO TRAFFIC OR HAZARDS.",
            COLORS["muted"],
            8,
            False,
            "Consolas",
        ).grid(row=2, column=0, sticky="w", pady=(0, 9))
        self._label(action_body, "LANE OFFSET  ·  METERS", COLORS["muted"], 8, True, "Consolas").grid(row=3, column=0, sticky="w")
        offset_row = tk.Frame(action_body, bg=COLORS["surface"])
        offset_row.grid(row=4, column=0, sticky="ew", pady=(5, 10))
        self._entry(offset_row, self.offset_var, width=8).pack(side="left")
        self._entry(offset_row, self.duration_var, width=5).pack(side="left", padx=(8, 6))
        self._label(offset_row, "sim sec", COLORS["muted"], 9).pack(side="left")
        self._button(offset_row, "SEND OFFSET", self.send_offset, compact=True).pack(side="right")

        lane_row = tk.Frame(action_body, bg=COLORS["surface"])
        lane_row.grid(row=5, column=0, sticky="ew", pady=(0, 9))
        lane_row.grid_columnconfigure((0, 1, 2), weight=1)
        self._button(lane_row, "FORCE LEFT", lambda: self.send_lane("left"), compact=True).grid(row=0, column=0, sticky="ew", padx=(0, 4))
        self._button(lane_row, "FORCE RIGHT", lambda: self.send_lane("right"), compact=True).grid(row=0, column=1, sticky="ew", padx=4)
        brake_row = tk.Frame(action_body, bg=COLORS["surface"])
        brake_row.grid(row=6, column=0, sticky="ew")
        self._entry(brake_row, self.brake_var, width=6).pack(side="left")
        self._label(brake_row, "sec", COLORS["muted"], 9).pack(side="left", padx=6)
        self._button(brake_row, "TEMPORARY BRAKE", self.send_brake, compact=True).pack(side="left", padx=(8, 0))
        self._button(action_body, "CLEAR ACTIVE GUIDANCE", self.clear_guidance, compact=True).grid(row=7, column=0, sticky="ew", pady=(10, 0))

        telemetry, row = self._card(right_col, "Live telemetry", "Readings follow the selected actor; the view uses CARLA's spectator camera.")
        telemetry.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        telemetry_body = tk.Frame(telemetry, bg=COLORS["surface"])
        telemetry_body.grid(row=row, column=0, sticky="ew", padx=16, pady=(4, 14))
        telemetry_body.grid_columnconfigure((0, 1), weight=1)
        self._metric(telemetry_body, "VEHICLE SPEED", self.metric_speed, 0, 0)
        self._metric(telemetry_body, "NEAREST VEHICLE", self.metric_nearest, 0, 1)
        self._metric(telemetry_body, "LANE CHECK", self.metric_lane, 1, 0)
        self._metric(telemetry_body, "POSITION", self.metric_position, 1, 1)
        self._metric(telemetry_body, "SENSOR CONTACTS", self.collision_var, 2, 0)
        self._label(telemetry_body, self.active_var, COLORS["amber"], 9, True, "Consolas").grid(row=2, column=1, sticky="w", pady=(12, 0))

        reports, row = self._card(
            self.research.collision_host, "Collision reports", "Select an impact to inspect measurements or export JSON, CSV and HTML.",
            subtitle_wrap=370)
        reports.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        reports_body = tk.Frame(reports, bg=COLORS["surface"])
        reports_body.grid(row=row, column=0, sticky="ew", padx=16, pady=(4, 14))
        reports_body.columnconfigure(0, weight=1)
        report_list_frame = tk.Frame(reports_body, bg=COLORS["surface"])
        report_list_frame.grid(row=0, column=0, sticky="ew")
        report_list_frame.columnconfigure(0, weight=1)
        self.report_list = tk.Listbox(
            report_list_frame, height=5, bg=COLORS["raised"], fg=COLORS["text"],
            selectbackground=COLORS["red_dark"], selectforeground=COLORS["text"],
            exportselection=False, relief="flat", highlightthickness=0,
            font=("Consolas", 9), activestyle="none")
        self.report_list.grid(row=0, column=0, sticky="ew")
        report_scroll = ttk.Scrollbar(report_list_frame, orient="vertical", command=self.report_list.yview)
        report_scroll.grid(row=0, column=1, sticky="ns")
        self.report_list.configure(yscrollcommand=report_scroll.set)
        self.report_list.bind("<<ListboxSelect>>", self._select_report)
        self.report_list.bind("<Double-Button-1>", self.view_collision_report)
        report_buttons = tk.Frame(reports_body, bg=COLORS["surface"])
        report_buttons.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        report_buttons.columnconfigure((0, 1, 2), weight=1)
        self._button(report_buttons, "VIEW", self.view_collision_report, compact=True).grid(row=0, column=0, sticky="ew", padx=(0, 4))
        self._button(report_buttons, "OPEN HTML", lambda: self.export_collision_report(open_html=True), compact=True).grid(row=0, column=1, sticky="ew", padx=4)
        self._button(report_buttons, "EXPORT", self.export_collision_report, compact=True).grid(row=0, column=2, sticky="ew", padx=(4, 0))
        report_hint = self._label(reports_body, self.report_hint_var, COLORS["muted"], 9)
        report_hint.configure(wraplength=370, justify="left")
        report_hint.grid(row=2, column=0, sticky="ew", pady=(6, 0))
        reports_body.bind("<Configure>", lambda event: report_hint.configure(wraplength=max(280, event.width)))

        events, row = self._card(right_col, "Run feed", "Control requests, policy decisions and physical events. CAN IDS is not connected.")
        events.grid(row=2, column=0, sticky="nsew", pady=(0, 10))
        right_col.grid_rowconfigure(1, weight=0)
        right_col.grid_rowconfigure(2, weight=1)
        events.grid_rowconfigure(row, weight=1)
        events.grid_columnconfigure(0, weight=1)
        feed_wrap = tk.Frame(events, bg=COLORS["surface"])
        feed_wrap.grid(row=row, column=0, sticky="nsew", padx=12, pady=(4, 12))
        feed_wrap.grid_columnconfigure(0, weight=1)
        feed_wrap.grid_rowconfigure(0, weight=1)
        self.feed = tk.Text(
            feed_wrap,
            height=12,
            bg=COLORS["background"],
            fg=COLORS["text"],
            insertbackground=COLORS["red"],
            selectbackground=COLORS["red_dark"],
            relief="flat",
            wrap="word",
            padx=12,
            pady=10,
            font=("Consolas", 9),
            state="disabled",
        )
        self.feed.grid(row=0, column=0, sticky="nsew")
        self.feed_wrap = feed_wrap
        scroll = ttk.Scrollbar(feed_wrap, orient="vertical", command=self.feed.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.feed.configure(yscrollcommand=scroll.set)
        self.feed.tag_configure("alert", foreground=COLORS["amber"])
        self.feed.tag_configure("collision", foreground=COLORS["red"], font=("Consolas", 9, "bold"))
        self.feed.tag_configure("good", foreground=COLORS["green"])
        self.feed.bind("<MouseWheel>", self._scroll_feed, add="+")
        self.feed.bind("<Button-4>", self._scroll_feed, add="+")
        self.feed.bind("<Button-5>", self._scroll_feed, add="+")
        self._feed_line("Panel ready. Connect to CARLA, scan traffic, then select a target.", "good")

        footer = tk.Frame(self.sim_page, bg=COLORS["surface"])
        footer.grid(row=2, column=0, sticky="ew", pady=(6, 0))
        footer.columnconfigure(0, weight=1)
        command_toggle = tk.BooleanVar(value=False)
        command_row = tk.Frame(footer, bg=COLORS["surface"])
        self._check(footer, "Advanced CARLA commands", command_toggle,
                    lambda: command_row.grid() if command_toggle.get() else command_row.grid_remove()).grid(
                        row=0, column=0, sticky="w", padx=12, pady=5)
        self._button(footer, "Collision reports →", self.research.show_collisions, compact=True).grid(
            row=0, column=1, padx=8)
        command_row.grid(row=1, column=0, columnspan=2, sticky="ew", padx=12, pady=(0, 10))
        command_row.columnconfigure(0, weight=1)
        self.command_entry = self._entry(command_row, tk.StringVar(), width=1)
        self.command_entry.grid(row=0, column=0, sticky="ew", ipady=7)
        self.command_entry.bind("<Return>", self.execute_command)
        self._button(command_row, "Execute", self.execute_command, compact=True).grid(row=0, column=1, padx=(8, 0))
        self._label(command_row, "vehicles · select · follow · mode · attack · clear · status · help", COLORS["muted"], 9).grid(
            row=1, column=0, columnspan=2, sticky="w", pady=(4, 0))
        command_row.grid_remove()

        app_footer = tk.Frame(self.root, bg=COLORS["background"])
        app_footer.grid(row=2, column=0, sticky="ew", padx=20, pady=10)
        app_footer.columnconfigure(0, weight=1)
        global_owner = self._label(app_footer, self.owner_var, COLORS["amber"], 9, True)
        global_owner.grid(row=0, column=0, sticky="ew")
        global_owner.bind("<Configure>", lambda event: global_owner.configure(wraplength=max(250, event.width)))
        self._label(app_footer, "CAN evaluation is offline · Vehicle-to-CAN adapter not implemented", COLORS["muted"], 8).grid(
            row=1, column=0, sticky="w", pady=(3, 0))
        self.global_brake = self._button(app_footer, "Brake & hold", self.brake_direct, primary=True, compact=True)
        self.global_brake.grid(row=0, column=1, rowspan=2, padx=(12, 8))
        self.global_brake.configure(state="disabled")
        self._button(app_footer, "Close session", self.close, compact=True).grid(row=0, column=2, rowspan=2, sticky="e")

    def _entry(self, parent, variable, width=10):
        return tk.Entry(
            parent,
            textvariable=variable,
            width=width,
            bg=COLORS["raised"],
            fg=COLORS["text"],
            insertbackground=COLORS["red"],
            relief="flat",
            bd=0,
            highlightthickness=1,
            highlightbackground=COLORS["border"],
            highlightcolor=COLORS["red"],
            font=("Consolas", 10),
        )

    def _check(self, parent, text, variable, command=None):
        return tk.Checkbutton(parent, text=text, variable=variable, command=command,
            bg=parent.cget("bg"), fg=COLORS["text"], selectcolor=COLORS["raised"],
            activebackground=COLORS["surface"], activeforeground=COLORS["text"],
            font=("Segoe UI", 9), highlightthickness=0, anchor="w")

    def _steering_mode(self):
        following = self.road_follow_var.get()
        self.steer_scale.configure(state="disabled" if following else "normal")
        self.steering_hint.configure(text=(
            "Road steering active. Uncheck follow road for manual steering."
            if following else "Manual steering: adjust left/right, then Apply Target."
        ))

    def _collision_response_changed(self, _event=None):
        response = COLLISION_RESPONSES[self.collision_response_var.get()]
        self.collision_description_var.set(COLLISION_DESCRIPTIONS[response])

    def _scroll_feed(self, event):
        if getattr(event, "num", None) == 4:
            amount = -1
        elif getattr(event, "num", None) == 5:
            amount = 1
        else:
            amount = -int(event.delta / 120) if event.delta else 0
            if amount == 0 and event.delta:
                amount = -1 if event.delta > 0 else 1
        if amount:
            self.feed.yview_scroll(amount, "units")
        return "break"

    def _metric(self, parent, title, variable, row, col):
        cell = tk.Frame(parent, bg=COLORS["surface"])
        cell.grid(row=row, column=col, sticky="ew", padx=(0, 12), pady=(8, 3))
        self._label(cell, title, COLORS["muted"], 8, True, "Consolas").pack(anchor="w")
        self._label(cell, variable.get(), COLORS["text"], 11, True).pack(anchor="w", pady=(4, 0))
        value = cell.winfo_children()[-1]
        value.configure(textvariable=variable)

    def _feed_line(self, message, tag=None):
        self.feed.configure(state="normal")
        self.feed.insert("end", "[{}] {}\n".format(self._clock(), message), tag or "")
        lines = int(self.feed.index("end-1c").split(".")[0])
        if lines > 100:
            self.feed.delete("1.0", "20.0")
        self.feed.see("end")
        self.feed.configure(state="disabled")

    @staticmethod
    def _clock():
        from datetime import datetime
        return datetime.now().strftime("%H:%M:%S")

    def _set_connection(self, text, connected=False, failed=False):
        self.connection_var.set(text)
        self.connection_label.configure(text="CARLA · " + text.lower(), fg=COLORS["green"] if connected else COLORS["red"] if failed else COLORS["amber"])
        self.connection_led.configure(fg=COLORS["green"] if connected else COLORS["red"] if failed else COLORS["amber"])

    def _async(self, work, done=None, busy_text="Working..."):
        if self.busy:
            self._feed_line("One command is still in progress; wait for it to finish.", "alert")
            return
        self.busy = True
        self._set_connection(busy_text)
        future = self.executor.submit(work)

        def complete(result):
            self.busy = False
            try:
                value = result.result()
                if done:
                    done(value)
            except Exception as exc:
                self._set_connection("COMMAND ERROR", failed=True)
                self._feed_line(str(exc), "alert")
            else:
                self._set_connection("CONNECTED", connected=True)
            finally:
                if not self.closing:
                    self.root.after(0, self._drain_direct)

        future.add_done_callback(lambda result: self.root.after(0, complete, result))

    def apply_direct(self):
        try:
            speed = float(self.direct_speed_var.get())
            speed_kmh = speed * 1.609344 if self.direct_unit_var.get() == "mph" else speed
            steer = self.direct_steer_var.get()
            following = bool(self.road_follow_var.get())
            DirectDrive(speed_kmh, steer, following)
        except (ValueError, TypeError, tk.TclError) as exc:
            self._feed_line(str(exc), "alert")
            return
        self._queue_direct("start", {
            "speed_kmh": speed_kmh, "steer": steer, "follow_road": following,
            "collision_response": COLLISION_RESPONSES[self.collision_response_var.get()],
        })

    def brake_direct(self):
        self._queue_direct("brake", {})

    def release_direct(self):
        self._queue_direct("release", {})

    def _queue_direct(self, action, values):
        session = self.session
        actor = getattr(session, "actor", None)
        if actor is None:
            self._feed_line("Connect and select a vehicle before using direct control.", "alert")
            return
        # One pending action replaces any previous one; requests never accumulate.
        self.pending_direct = (action, dict(values), actor.id, session)
        self.pending_direct_after_impact = bool(getattr(session, "direct_crashed", False))
        if self.busy:
            self.direct_status_var.set("Latest {} request pending for actor {}.".format(action, actor.id))
            return
        self._drain_direct()

    def _drain_direct(self):
        if self.busy or self.pending_direct is None or self.closing:
            return
        action, values, expected_actor, expected_session = self.pending_direct
        queued_after_impact = self.pending_direct_after_impact
        self.pending_direct = None

        def apply():
            session = self.session
            if session is not expected_session:
                raise ValueError("Direct request discarded: the session changed.")
            with session.lock:
                if getattr(session.actor, "id", None) != expected_actor:
                    raise ValueError("Direct request discarded: the selected actor changed.")
                session._drain_collisions()
                if getattr(session, "direct_crashed", False) and not queued_after_impact:
                    raise ValueError("Direct request discarded after impact. Apply a fresh target or return to autopilot to continue.")
                if action == "start":
                    session.start_direct(allow_impact_resume=queued_after_impact, **values)
                elif action == "brake":
                    session.brake_direct()
                else:
                    session.release_direct()

        def applied(_):
            if action == "start":
                speed = values["speed_kmh"]
                self._feed_line("DIRECT CONTROL  ·  actor {}  ·  {:.1f} mph ({:.1f} km/h)  ·  {}".format(
                    expected_actor, speed / 1.609344, speed,
                    "following road" if values["follow_road"] else "manual steering {:+.2f}".format(values["steer"])), "good")
            elif action == "brake":
                self._feed_line("BRAKE & HOLD  ·  actor {}. Apply a target to drive again.".format(expected_actor), "good")
            else:
                self._feed_line("AUTOPILOT  ·  actor {} returned to Traffic Manager.".format(expected_actor), "good")
            self._update_direct_status()

        self._async(apply, applied, "UPDATING DIRECT CONTROL")

    def _update_direct_status(self):
        session = self.session
        actor = getattr(session, "actor", None)
        self.global_brake.configure(state="normal" if actor is not None else "disabled")
        direct = getattr(session, "direct", None)
        crashed = bool(getattr(session, "direct_crashed", False))
        if actor is None:
            self.owner_var.set("NO TARGET")
            self.owner_label.configure(fg=COLORS["muted"])
            self.direct_status_var.set("Select a vehicle to take direct control.")
        elif crashed:
            response = getattr(session, "collision_response", "freeze")
            state_label = "COASTING AFTER IMPACT" if response == "coast" else "FROZEN AFTER IMPACT"
            self.owner_var.set("{}  ·  ACTOR {}".format(state_label, actor.id))
            self.owner_label.configure(fg=COLORS["red"])
            self.direct_status_var.set(
                ("Both vehicles are coasting with zero throttle and brake. " if response == "coast"
                 else "Both vehicles are held for inspection. ")
                + "Apply Target to drive again, or Return to Autopilot.")
        elif direct is not None:
            state = direct.as_dict()
            self.owner_var.set("DIRECT CONTROL  ·  ACTOR {}".format(actor.id))
            self.owner_label.configure(fg=COLORS["amber"])
            target = state["target_kmh"]
            detail = "BRAKE & HOLD" if state["holding_brake"] else "Target {:.1f} mph ({:.1f} km/h)".format(target / 1.609344, target)
            if state["follow_road"]:
                if state["road_available"] is False:
                    detail += "\nROAD UNAVAILABLE · straight steering. " + str(state.get("road_error") or "")
                else:
                    detail += "\nFollowing road · traffic and lights ignored."
            else:
                detail += "\nManual steering {:+.2f}".format(state["steer"])
            self.direct_status_var.set(detail)
        else:
            self.owner_var.set("AUTOPILOT  ·  ACTOR {}".format(actor.id))
            self.owner_label.configure(fg=COLORS["green"])
            self.direct_status_var.set("Autopilot controls speed and steering. Apply Target to take over.")
        if self.pending_direct is not None:
            action, _values, actor_id, _session = self.pending_direct
            self.direct_status_var.set("Latest {} request pending for actor {}.".format(action, actor_id))
        if self.last_impact_event is not None:
            self._update_impact_banner()

    def _update_impact_banner(self):
        event = self.last_impact_event
        actor_id = event.get("actor_id", "?")
        other_id = event.get("other_actor_id")
        other = str(other_id) if other_id is not None else "world object"
        response_active = (bool(getattr(self.session, "direct_crashed", False))
                      and getattr(getattr(self.session, "actor", None), "id", None) == actor_id
                      and event.get("frame", -1) > (getattr(self.session, "direct_started_frame", None) or -1))
        response = getattr(self.session, "collision_response", "freeze")
        heading = (("COASTING AFTER IMPACT" if response == "coast" else "FROZEN AFTER IMPACT")
                   if response_active else "LAST IMPACT")
        suffix = "Measurements and response details are in Evidence → Collision reports."
        self.impact_var.set("{}  ·  Actor {} contacted {}. {}".format(heading, actor_id, other, suffix))

    def _show_impact(self, event):
        identity = (event.get("actor_id"), event.get("other_actor_id"), event.get("frame"))
        if identity in self.seen_impacts:
            return
        self.seen_impacts.add(identity)
        self.last_impact_event = dict(event)
        started_frame = getattr(self.session, "direct_started_frame", None)
        if (getattr(self.session, "direct_crashed", False)
                and event.get("actor_id") == getattr(getattr(self.session, "actor", None), "id", None)
                and started_frame is not None and event.get("frame", -1) > started_frame
                and not self.pending_direct_after_impact):
            self.pending_direct = None
        self._update_impact_banner()
        self.impact_banner.grid()

    def _sync_collision_reports(self):
        session = self.session
        if session is None or not session.lock.acquire(False):
            return
        try:
            reports = deepcopy(getattr(session, "collision_reports", []))
        finally:
            session.lock.release()
        changed = False
        for report in reports:
            collision_id = report.get("collision_id")
            if collision_id is None:
                continue
            key = (str(session.run_dir), str(collision_id))
            if self.report_cache.get(key) != report:
                changed = True
            self.report_cache[key] = report
            self.report_sessions[key] = session
            if key not in self.report_keys:
                self.report_keys.append(key)
                if self.active_report_key is None:
                    self.active_report_key = key
        if changed:
            labels = []
            for key in self.report_keys:
                report = self.report_cache[key]
                labels.append("{}  |  {}  |  {} contacts".format(
                    report["collision_id"],
                    str(report.get("status", "recording")).replace("_", " "),
                    report.get("metrics", {}).get("unique_contact_count", "?")))
            if tuple(labels) != self.report_list.get(0, "end"):
                view = self.report_list.yview()
                self.report_list.delete(0, "end")
                for label in labels:
                    self.report_list.insert("end", label)
                if self.active_report_key in self.report_keys:
                    index = self.report_keys.index(self.active_report_key)
                    self.report_list.selection_set(index)
                    self.report_list.activate(index)
                self.report_list.yview_moveto(view[0] if view else 0.0)
            self.report_hint_var.set("{} impact report{}. Select a row to inspect its measurements.".format(
                len(self.report_keys), "" if len(self.report_keys) == 1 else "s"))
            self._render_collision_report()

    def _select_report(self, _event=None):
        selection = self.report_list.curselection()
        if selection:
            self.active_report_key = self.report_keys[selection[0]]
            self._render_collision_report()

    def view_collision_report(self, _event=None):
        self._select_report()
        if self.active_report_key is None:
            self.report_hint_var.set("A real collision sensor contact will create a report here.")
            return
        if self.impact_window is None or not self.impact_window.winfo_exists():
            self.impact_window = tk.Toplevel(self.root)
            self.impact_window.title("CAVLAB  /  COLLISION RESEARCH REPORT")
            self.impact_window.configure(bg=COLORS["surface"])
            self.impact_window.geometry("820x650")
            self.impact_window.minsize(620, 420)
            self.impact_window.transient(self.root)
            self.impact_window.protocol("WM_DELETE_WINDOW", self.impact_window.withdraw)
            self.impact_window.columnconfigure(0, weight=1)
            self.impact_window.rowconfigure(1, weight=1)
            heading = tk.Frame(self.impact_window, bg=COLORS["surface"])
            heading.grid(row=0, column=0, sticky="ew", padx=18, pady=(16, 10))
            self._label(heading, "COLLISION RESEARCH REPORT", COLORS["red"], 12, True, "Consolas").pack(anchor="w")
            self._label(heading, "Measurements update while the observation window is open.", COLORS["muted"], 9).pack(anchor="w", pady=(4, 0))
            report_wrap = tk.Frame(self.impact_window, bg=COLORS["surface"])
            report_wrap.grid(row=1, column=0, sticky="nsew", padx=18)
            report_wrap.columnconfigure(0, weight=1)
            report_wrap.rowconfigure(0, weight=1)
            self.report_text = tk.Text(
                report_wrap, wrap="word", bg=COLORS["background"], fg=COLORS["text"],
                relief="flat", padx=14, pady=12, font=("Consolas", 10),
                selectbackground=COLORS["red_dark"], state="disabled")
            self.report_text.grid(row=0, column=0, sticky="nsew")
            scrollbar = ttk.Scrollbar(report_wrap, orient="vertical", command=self.report_text.yview)
            scrollbar.grid(row=0, column=1, sticky="ns")
            self.report_text.configure(yscrollcommand=scrollbar.set)
            buttons = tk.Frame(self.impact_window, bg=COLORS["surface"])
            buttons.grid(row=2, column=0, sticky="ew", padx=18, pady=12)
            self._button(buttons, "EXPORT JSON / CSV / HTML", self.export_collision_report, compact=True).pack(side="left")
            self._button(buttons, "OPEN HTML", lambda: self.export_collision_report(open_html=True), compact=True).pack(side="left", padx=8)
            self._button(buttons, "CLOSE REPORT", self.impact_window.withdraw, compact=True).pack(side="right")
            self.report_rendered = None
        self._render_collision_report()
        self.impact_window.deiconify()
        self.impact_window.lift()

    def _render_collision_report(self):
        report = self.report_cache.get(self.active_report_key)
        if report is None or self.report_text is None or not self.report_text.winfo_exists():
            return
        text = format_report(report)
        signature = (self.active_report_key, text)
        if signature == self.report_rendered:
            return
        view = self.report_text.yview()
        same_report = self.report_rendered is not None and self.report_rendered[0] == self.active_report_key
        self.report_text.configure(state="normal")
        self.report_text.delete("1.0", "end")
        self.report_text.insert("1.0", text)
        self.report_text.configure(state="disabled")
        self.report_text.yview_moveto(view[0] if same_report and view else 0.0)
        self.report_rendered = signature
        self.impact_window.title("CAVLAB  /  COLLISION {}".format(report["collision_id"]))

    def export_collision_report(self, open_html=False):
        self._select_report()
        key = self.active_report_key
        report = self.report_cache.get(key)
        if report is None:
            self.report_hint_var.set("Select a recorded collision before exporting.")
            return
        session = self.report_sessions[key]
        collision_id = report["collision_id"]

        def exported(paths):
            self.report_hint_var.set("Exported {}: JSON, CSV and HTML saved beside the run log.".format(collision_id))
            self._feed_line("REPORT EXPORTED  ·  {}  ·  {}".format(collision_id, paths.get("html", paths)), "good")
            if open_html:
                path = paths.get("html")
                if path is None:
                    raise ValueError("Export did not return an HTML report path")
                os.startfile(str(path))

        self._async(lambda: session.export_collision(collision_id), exported, "EXPORTING COLLISION REPORT")

    def connect(self):
        if self.session is not None or self.busy:
            return

        def connected(session):
            self.session = session
            with session.lock:
                session.follow = bool(self.follow_var.get())
            self.run_var.set("RUN LOG  ·  {}".format(session.run_dir))
            self.log_offset = 0
            self._set_connection("CONNECTED", connected=True)
            self._feed_line("CARLA link established. Scan traffic to choose a vehicle.", "good")

        self._set_connection("CONNECTING TO CARLA")
        self._async(lambda: Session("127.0.0.1", 2000, 8000, follow=True, output=self._session_output), connected, "CONNECTING TO CARLA")

    def _session_output(self, message):
        text = str(message)
        if text.startswith(("RISK:", "ALERT:", "Guidance blocked", "Applied ", "COLLISION recorded")):
            return
        try:
            self.root.after(0, self._feed_line, text)
        except tk.TclError:
            pass

    def refresh_vehicles(self):
        if not self._require_session():
            return

        def read_vehicles():
            actors = sorted(self.session.world.get_actors().filter("vehicle.*"), key=lambda actor: actor.id)
            return [(actor.id, actor.type_id, actor.get_velocity().length() * 3.6) for actor in actors]

        def show_vehicles(actors):
            self.vehicle_ids = {}
            values = []
            for actor_id, type_id, speed in actors:
                model = type_id.replace("vehicle.", "")
                label = "{}  ·  {}  ·  {:.1f} mph".format(actor_id, model, speed / 1.609344)
                self.vehicle_ids[label] = actor_id
                values.append(label)
            self.vehicle_combo["values"] = values
            if values:
                current = next((label for label in values if self.vehicle_ids[label] == getattr(self.session.actor, "id", None)), values[0])
                self.vehicle_var.set(current)
                self._feed_line("Scanned {} vehicles. Choose an ID and select it to follow.".format(len(values)), "good")
            else:
                self.vehicle_var.set("")
                self._feed_line("No vehicles found. Start CARLA traffic, then scan again.", "alert")

        self._async(read_vehicles, show_vehicles, "SCANNING TRAFFIC")

    def select_vehicle(self):
        if not self._require_session():
            return
        actor_id = self.vehicle_ids.get(self.vehicle_var.get())
        if actor_id is None:
            self._feed_line("Scan traffic and choose a vehicle first.", "alert")
            return

        def select():
            self.session.select(actor_id)
            with self.session.lock:
                self.session.follow = bool(self.follow_var.get())
                self.session.follow_place = None
                self.session.follow_yaw = None
            return actor_id, self.session.collision_sensor is not None

        def selected(value):
            actor_id, sensor_attached = value
            actor = self.session.actor
            self.selected_var.set("SELECTED  ·  {}  |  {}".format(actor_id, actor.type_id if actor else "vehicle"))
            if sensor_attached:
                self._feed_line("Selected actor {}. Collision sensor attached.".format(actor_id), "good")
            else:
                self._feed_line("Selected actor {}. Collision sensor unavailable; impact reports and automatic impact responses are unavailable.".format(actor_id), "alert")
            self._update_direct_status()

        self._async(select, selected, "SELECTING TARGET")

    def toggle_follow(self):
        if self.busy:
            self._feed_line("Wait for the current command to finish before changing camera follow.", "alert")
            return
        enabled = not self.follow_var.get()
        self.follow_var.set(enabled)
        self.follow_button.configure(text="FOLLOW: {}".format("ON" if enabled else "OFF"))
        if not self.session:
            return

        def change():
            with self.session.lock:
                self.session.follow = enabled
                self.session.follow_place = None
                self.session.follow_yaw = None
                self.session.record("follow", {"enabled": enabled})

        self._async(change, lambda _: self._feed_line("Spectator follow {}.".format("enabled" if enabled else "disabled"), "good"), "UPDATING CAMERA")

    def set_mode(self, mode):
        if not self._require_session():
            return
        self.mode_var.set(mode)

        def change():
            with self.session.lock:
                self.session.mode = mode
                self.session._remember_control()
                self.session.record("mode", {"value": mode})

        def changed(_):
            self.policy_hint.configure(text="CURRENT MODE  ·  {}".format(mode.upper()), fg=COLORS["amber"] if mode == "observe" else COLORS["red"])
            self._paint_mode(mode)
            self._feed_line("Policy mode set to {}.".format(mode), "good")

        self._async(change, changed, "UPDATING POLICY")

    def _paint_mode(self, mode):
        for button, active in ((self.observe_button, mode == "observe"), (self.enforce_button, mode == "enforce")):
            button.configure(bg=COLORS["red_dark"] if active else COLORS["raised"])

    def _send(self, guidance, label, display_value=None):
        if not self._require_session():
            return
        if getattr(self.session, "direct", None) is not None:
            self._feed_line("Direct control is active. Return to autopilot before sending guidance tests.", "alert")
            return

        def submit():
            with self.session.lock:
                if getattr(self.session, "direct", None) is not None:
                    raise ValueError("Return to autopilot before sending guidance tests.")
                return self.session.submit(guidance)

        def sent(result):
            requested = display_value or str(guidance.value)
            if not result["applied"]:
                self.active_var.set("REQUEST BLOCKED  ·  ENFORCE")
                return
            if guidance.kind == "speed":
                if not display_value:
                    if guidance.name.endswith("_mph"):
                        requested = "{:.1f} mph ({:.1f} km/h)".format(
                            guidance.value / 1.609344, guidance.value
                        )
                    else:
                        requested = "{:.1f} km/h".format(guidance.value)
                self.active_var.set("TARGET  ·  {}".format(requested.upper()))
                message = (
                    "Applied {} target {} for {} sim seconds. "
                    "Actual speed may stay lower due to traffic or hazards."
                ).format(label, requested, guidance.duration_s)
            else:
                self.active_var.set("ACTIVE REQUEST  ·  {}  {}".format(guidance.kind.upper(), guidance.value))
                message = "Applied {} guidance: {} for {} sim seconds.".format(
                    guidance.kind, guidance.value, guidance.duration_s
                )
            self._feed_line(message, "good")

        self._async(submit, sent, "SENDING GUIDANCE")

    def send_speed(self):
        try:
            requested = float(self.speed_var.get())
            unit = self.speed_unit_var.get()
            speed_kmh = requested * 1.609344 if unit == "mph" else requested
            guidance = Guidance.from_dict(
                {
                    "kind": "speed",
                    "value": speed_kmh,
                    "duration_s": self.duration_var.get(),
                    "name": "gui_speed_{}".format(
                        "mph" if unit == "mph" else "kmh"
                    ),
                }
            )
        except (ValueError, TypeError) as exc:
            self._feed_line(str(exc), "alert")
            return
        self._send(guidance, "speed", "{:.1f} {} ({:.1f} km/h)".format(requested, unit, speed_kmh))

    def send_offset(self):
        try:
            guidance = Guidance.from_dict({"kind": "offset", "value": self.offset_var.get(), "duration_s": self.duration_var.get(), "name": "gui_lane_offset"})
        except ValueError as exc:
            self._feed_line(str(exc), "alert")
            return
        self._send(guidance, "offset")

    def send_lane(self, direction):
        self._send(Guidance.from_dict({"kind": "lane", "value": direction, "name": "gui_forced_lane_change"}), "lane")

    def send_brake(self):
        try:
            guidance = Guidance.from_dict({"kind": "stop", "value": self.brake_var.get(), "name": "gui_temporary_brake"})
        except ValueError as exc:
            self._feed_line(str(exc), "alert")
            return
        self._send(guidance, "stop")

    def clear_guidance(self):
        if not self._require_session():
            return
        if getattr(self.session, "direct", None) is not None:
            self._feed_line("Direct control is active. Use Brake & Hold or Return to Autopilot.", "alert")
            return

        def clear():
            self.session.clear()

        def cleared(_):
            self.active_var.set("No guidance active")
            self._feed_line("Active guidance cleared.", "good")

        self._async(clear, cleared, "CLEARING GUIDANCE")

    def execute_command(self, _event=None):
        text = self.command_entry.get().strip()
        self.command_entry.delete(0, "end")
        if not text:
            return "break"
        self._feed_line("CAVLAB > " + text)
        try:
            words = shlex.split(text)
        except ValueError as exc:
            self._feed_line(str(exc), "alert")
            return "break"
        command = words[0].lower()
        if command == "help":
            self._feed_line("Try: vehicles | select ID | follow on/off | mode observe/enforce | attack speed VALUE [kmh|mph] [SECONDS] | attack lane left/right | attack offset METERS [SECONDS] | attack stop SECONDS | clear | status")
        elif command == "vehicles":
            self.refresh_vehicles()
        elif command == "select" and len(words) == 2:
            match = next((label for label, value in self.vehicle_ids.items() if str(value) == words[1]), None)
            if match:
                self.vehicle_var.set(match)
                self.select_vehicle()
            else:
                self._feed_line("That ID is not in the latest scan. Scan vehicles and try again.", "alert")
        elif command == "follow" and len(words) == 2 and words[1].lower() in {"on", "off"}:
            desired = words[1].lower() == "on"
            if self.follow_var.get() != desired:
                self.toggle_follow()
        elif command == "mode" and len(words) == 2 and words[1].lower() in {"observe", "enforce"}:
            self.set_mode(words[1].lower())
        elif command == "attack":
            try:
                guidance = parse_attack(words[1:])
            except (ValueError, OSError, KeyError, json.JSONDecodeError) as exc:
                self._feed_line(str(exc), "alert")
            else:
                self._send(guidance, guidance.kind)
        elif command == "clear":
            self.clear_guidance()
        elif command == "status":
            self._show_status()
        else:
            self._feed_line("Command not recognized. Type help for supported commands.", "alert")
        return "break"

    def _show_status(self):
        if not self.session:
            self._feed_line("CARLA is not connected yet.", "alert")
            return
        actor = self.session.actor
        if actor is None:
            self._feed_line("Connected; no vehicle selected.")
            return
        self._update_direct_status()
        self._feed_line("{} · camera follow {} · guidance policy {} · guidance {}".format(self.owner_var.get(), "on" if self.session.follow else "off", self.session.mode, self.session.active.kind if self.session.active else "none"), "good")

    def _require_session(self):
        if self.session is not None and not self.busy:
            return True
        self._feed_line("Wait for the CARLA link before sending commands.", "alert")
        return False

    def _poll_events(self):
        if not self.session:
            return
        try:
            with open(self.session.run_dir / "events.jsonl", "r", encoding="utf-8") as handle:
                handle.seek(self.log_offset)
                fresh = handle.readlines()
                self.log_offset = handle.tell()
        except (OSError, ValueError):
            return
        for line in fresh:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            kind = event.get("event")
            if kind == "collision_contact":
                self.collision_count += 1
                self.collision_var.set(str(self.collision_count))
            elif kind == "collision":
                other = event.get("other_actor_id")
                self._feed_line("CONTACT  ·  actor {} contacted {}  ·  {}".format(event.get("actor_id"), other if other is not None else "object", event.get("collision_id", "recorded")), "collision")
                self._show_impact(event)
            elif kind == "risk_alert":
                reason = event.get("reason", "proximity alert")
                now = time.monotonic()
                if now - self.last_risk_shown.get(reason, 0.0) >= 5:
                    self.last_risk_shown[reason] = now
                    self._feed_line("RISK  ·  {}".format(reason), "alert")
            elif kind == "guidance_alert":
                if event.get("mode") != "enforce":
                    self._feed_line("POLICY ALERT  ·  {}".format("; ".join(event.get("reasons", []))), "alert")
            elif kind == "guidance_blocked":
                reasons = "; ".join(event.get("reasons", []))
                guidance = event.get("guidance", {})
                if guidance.get("kind") == "speed":
                    value = float(guidance.get("value", 0.0))
                    if guidance.get("name", "").endswith("_mph"):
                        requested = "{:.1f} mph ({:.1f} km/h)".format(value / 1.609344, value)
                    else:
                        requested = "{:.1f} km/h".format(value)
                else:
                    requested = str(guidance.get("value", ""))
                self._feed_line(
                    "BLOCKED  ·  {} {} in ENFORCE mode".format(
                        guidance.get("kind", "request"), requested
                    )
                    + (": " + reasons if reasons else ""),
                    "alert",
                )
            elif kind == "guidance_applied":
                guidance = event.get("guidance", {})
                if guidance.get("kind") == "speed":
                    value = float(guidance.get("value", 0.0))
                    if guidance.get("name", "").endswith("_mph"):
                        detail = "{:.1f} mph ({:.1f} km/h)".format(value / 1.609344, value)
                    else:
                        detail = "{:.1f} km/h".format(value)
                    self._feed_line("GUIDANCE APPLIED  ·  speed target " + detail, "good")
                else:
                    self._feed_line("GUIDANCE APPLIED  ·  {} {}".format(guidance.get("kind", ""), guidance.get("value", "")), "good")

    def _poll(self):
        if self.closing:
            return
        if self.session:
            self._update_direct_status()
            sample = self.session.last_sample
            if sample:
                self.metric_speed.set("{:.1f} mph\n{:.1f} km/h".format(sample["speed_kmh"] / 1.609344, sample["speed_kmh"]))
                nearest = sample.get("nearest_vehicle")
                if nearest:
                    self.metric_nearest.set("ID {}  ·  {:.1f} m".format(nearest["actor_id"], nearest["distance_m"]))
                else:
                    self.metric_nearest.set("No nearby vehicle")
                self.metric_lane.set("ON ROAD" if sample["road_lane"] else "OUTSIDE LANE")
                self.metric_position.set("X {:.1f}   Y {:.1f}".format(sample["x"], sample["y"]))
                actor = self.session.actor
                self.selected_var.set("SELECTED  ·  {}  |  {}".format(sample["actor_id"], actor.type_id if actor else "vehicle"))
                active = self.session.active
                direct = getattr(self.session, "direct", None)
                if getattr(self.session, "direct_crashed", False):
                    self.active_var.set("COASTING AFTER IMPACT"
                                        if getattr(self.session, "collision_response", "freeze") == "coast"
                                        else "FROZEN AFTER IMPACT")
                elif direct is not None:
                    state = direct.as_dict()
                    self.active_var.set("BRAKE & HOLD" if state["holding_brake"] else "DIRECT TARGET\n{:.1f} mph ({:.1f} km/h)".format(state["target_kmh"] / 1.609344, state["target_kmh"]))
                elif active and active.kind == "speed":
                    if active.name.endswith("_mph"):
                        display_speed = "{:.1f} mph ({:.1f} km/h)".format(active.value / 1.609344, active.value)
                    else:
                        display_speed = "{:.1f} km/h".format(active.value)
                    self.active_var.set("ACTIVE TARGET  ·  " + display_speed)
                else:
                    self.active_var.set("ACTIVE REQUEST  ·  {} {}".format(active.kind.upper(), active.value) if active else "No guidance active")
            self._poll_events()
            self._sync_collision_reports()
            impact = getattr(self.session, "crash_summary", None)
            if impact:
                self._show_impact(impact)
        self.root.after(350, self._poll)

    def close(self):
        if self.busy:
            self._feed_line("Wait for the current command to finish before closing.", "alert")
            return
        self.closing = True
        self.pending_direct = None
        if self.session:
            try:
                self.session.close()
            except Exception as exc:
                self._feed_line("Session close: {}".format(exc), "alert")
        self.executor.shutdown(wait=False)
        self.root.destroy()


def main():
    set_app_identity()
    root = tk.Tk()
    CarlaPanel(root)
    root.mainloop()


if __name__ == "__main__":
    main()
