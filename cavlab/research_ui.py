"""Research forms, reusable setups, and local evidence browsing for CAVLAB."""

import json
import os
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, ttk

from . import research_workspace as workspace


class ScrollPage(tk.Frame):
    """A page that scrolls over its content without stealing nested input."""

    def __init__(self, parent, colors):
        super().__init__(parent, bg=colors["background"])
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        self.canvas = tk.Canvas(self, bg=colors["background"], highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(self, command=self.canvas.yview)
        scrollbar.grid(row=0, column=1, sticky="ns", padx=(6, 0))
        self.canvas.configure(yscrollcommand=scrollbar.set)
        self.body = tk.Frame(self.canvas, bg=colors["background"])
        self.body.columnconfigure(0, weight=1)
        window = self.canvas.create_window(0, 0, window=self.body, anchor="nw")
        self.body.bind("<Configure>", lambda _e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(window, width=e.width))
        for event in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self.bind_all(event, self._wheel, add="+")

    def _wheel(self, event):
        current = self.winfo_containing(event.x_root, event.y_root)
        while current is not None and current is not self:
            if current.winfo_class() in {"Text", "Listbox", "Treeview", "TCombobox",
                                         "Scale", "TScale", "Scrollbar", "TScrollbar"}:
                return
            current = getattr(current, "master", None)
        if current is not self or not self.winfo_ismapped():
            return
        region = self.canvas.bbox("all")
        if region is None or region[3] <= self.canvas.winfo_height():
            return
        number = getattr(event, "num", None)
        if number in (4, 5):
            amount = -1 if number == 4 else 1
        else:
            delta = getattr(event, "delta", 0)
            amount = -int(delta / 120) or (-1 if delta > 0 else 1 if delta < 0 else 0)
        self.canvas.yview_scroll(amount, "units")
        return "break"


class ResearchWorkspace:
    def __init__(self, panel, colors):
        self.panel, self.colors = panel, colors
        self.root = panel.root
        self.repo = Path(__file__).resolve().parents[1]
        self.can_status = tk.StringVar(value="Choose a dataset and configuration, then generate a command.")
        self.dataset_info = tk.StringVar(value="Dataset inventory has not been refreshed.")
        self.sim_status = tk.StringVar(value="Save a setup to record your experiment settings.")
        self.evidence_status = tk.StringVar(value="Refresh to find local runs.")
        self.can_name = tk.StringVar(value="CAN comparison")
        self.can_question = tk.StringVar(value="Does timing improve attack recall at the calibrated threshold?")
        self.can_notes = tk.StringVar()
        self.sim_name = tk.StringVar(value="Vehicle response trial")
        self.sim_question = tk.StringVar(value="How does the requested control affect the measured outcome?")
        self.sim_notes = tk.StringVar()
        self.sim_path = tk.StringVar(value="direct")
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        defaults = {
            "action": "run", "data": str(self.repo / "data/processed/car_hacking"),
            "manifest": str(self.repo / "examples/car_hacking_manifest.json"),
            "prepare_out": str(self.repo / "data/processed/new_capture"),
            "variant": "combined", "seeds": "42 43 44", "epochs": "30", "batch_size": "256",
            "learning_rate": "0.001", "device": "auto", "threads": "2",
            "out": str(self.repo / "runs/can" / stamp),
            "runs": str(self.repo / "runs/can/car_hacking/combined"),
        }
        self.form = {name: tk.StringVar(value=value) for name, value in defaults.items()}
        self.form["allow_legacy"] = tk.BooleanVar(value=False)
        self.command = ""
        self.evidence_rows = {}
        self.loaded_recipes = {}

    def label(self, parent, text, muted=False, size=10, bold=False):
        widget = self.panel._label(parent, text, self.colors["muted"] if muted else None, size, bold)
        widget.configure(justify="left", wraplength=650)
        widget.bind("<Configure>", lambda e: widget.configure(wraplength=max(180, e.width)))
        return widget

    def card(self, parent, title, subtitle=None):
        card, row = self.panel._card(parent, title, subtitle, subtitle_wrap=660)
        body = tk.Frame(card, bg=self.colors["surface"])
        body.grid(row=row, column=0, sticky="nsew", padx=16, pady=(6, 16))
        body.columnconfigure(0, weight=1)
        return card, body

    def entry(self, parent, text, variable, row, browse=None):
        line = tk.Frame(parent, bg=parent.cget("bg"))
        line.grid(row=row, column=0, sticky="ew", pady=(0, 9))
        line.columnconfigure(0, weight=1)
        self.label(line, text, muted=True, size=9).grid(row=0, column=0, sticky="ew", pady=(0, 4))
        field = self.panel._entry(line, variable, width=1)
        field.grid(row=1, column=0, sticky="ew", ipady=6)
        if browse:
            self.panel._button(line, "Browse", browse, compact=True).grid(row=1, column=1, padx=(8, 0))
        return field

    def buttons(self, parent, items, row):
        line = tk.Frame(parent, bg=parent.cget("bg"))
        line.grid(row=row, column=0, sticky="ew", pady=(4, 6))
        for col, (label, action, primary) in enumerate(items):
            self.panel._button(line, label, action, primary=primary, compact=True).grid(
                row=0, column=col, sticky="w", padx=(0, 8))
        return line

    def _pick(self, variable, file=False):
        path = filedialog.askopenfilename(parent=self.root, initialdir=str(self.repo),
                                         filetypes=[("JSON files", "*.json"), ("All files", "*.*")]) if file else filedialog.askdirectory(
                                             parent=self.root, initialdir=str(self.repo))
        if path:
            variable.set(path)

    def build_can(self, parent):
        intro = tk.Frame(parent, bg=self.colors["background"])
        intro.grid(row=0, column=0, sticky="ew", pady=(18, 14))
        intro.columnconfigure(0, weight=1)
        self.label(intro, "From captured bus traffic to measured detection", size=18, bold=True).grid(row=0, column=0, sticky="ew")
        self.label(intro, "Prepare captures, compare five detector configurations, and keep the settings behind every result.", muted=True).grid(
            row=1, column=0, sticky="ew", pady=(5, 0))
        brief, body = self.card(parent, "Experiment brief", "Name the comparison before choosing its model and data.")
        brief.grid(row=1, column=0, sticky="ew", pady=(0, 12))
        self.entry(body, "Study name", self.can_name, 0)
        self.entry(body, "Research question", self.can_question, 1)
        self.entry(body, "Notes / assumptions", self.can_notes, 2)
        self.buttons(body, [("Save recipe", self.save_can, False), ("Load recipe", self.load_recipe, False)], 3)

        setup, body = self.card(parent, "CAN configuration", "Commands use the separate CAN Python environment. Training starts only when you run the command in PowerShell.")
        setup.grid(row=2, column=0, sticky="ew", pady=(0, 12))
        toolbar = tk.Frame(body, bg=self.colors["surface"])
        toolbar.grid(row=0, column=0, sticky="ew", pady=(0, 14))
        self.label(toolbar, "Workflow", muted=True).pack(side="left", padx=(0, 12))
        action = ttk.Combobox(toolbar, textvariable=self.form["action"], values=("run", "prepare", "summarize"),
                              width=15, state="readonly", style="Cav.TCombobox")
        action.pack(side="left")
        self.panel._button(toolbar, "Refresh dataset", self.refresh_dataset, compact=True).pack(side="right")

        self.action_frames = {}
        for name in ("run", "prepare", "summarize"):
            frame = tk.Frame(body, bg=self.colors["surface"])
            frame.grid(row=1, column=0, sticky="ew")
            frame.columnconfigure(0, weight=1)
            self.action_frames[name] = frame
        run = self.action_frames["run"]
        self.entry(run, "Prepared dataset folder", self.form["data"], 0, lambda: self._pick(self.form["data"]))
        model = tk.Frame(run, bg=self.colors["surface"])
        model.grid(row=1, column=0, sticky="ew", pady=(0, 10))
        model.columnconfigure(1, weight=1)
        ttk.Combobox(model, textvariable=self.form["variant"], values=workspace.VARIANTS, width=14,
                     state="readonly", style="Cav.TCombobox").grid(row=0, column=0, sticky="w")
        self.variant_info = tk.StringVar()
        self.label(model, self.variant_info, muted=True, size=9).grid(row=0, column=1, sticky="ew", padx=(12, 0))
        fields = tk.Frame(run, bg=self.colors["surface"])
        fields.grid(row=2, column=0, sticky="ew")
        for col, (name, title) in enumerate((("seeds", "Seeds"), ("epochs", "Epochs"), ("batch_size", "Batch size"))):
            fields.columnconfigure(col, weight=1, uniform="training")
            cell = tk.Frame(fields, bg=self.colors["surface"])
            cell.grid(row=0, column=col, sticky="ew", padx=(0, 10) if col < 2 else 0)
            cell.columnconfigure(0, weight=1)
            self.entry(cell, title, self.form[name], 0)
        second = tk.Frame(run, bg=self.colors["surface"])
        second.grid(row=3, column=0, sticky="ew", pady=(0, 8))
        second.columnconfigure(0, weight=1)
        rate = tk.Frame(second, bg=self.colors["surface"])
        rate.grid(row=0, column=0, sticky="ew", padx=(0, 12))
        rate.columnconfigure(0, weight=1)
        self.entry(rate, "Learning rate", self.form["learning_rate"], 0)
        device = tk.Frame(second, bg=self.colors["surface"])
        device.grid(row=0, column=1, sticky="ew")
        self.label(device, "Compute device", muted=True, size=9).pack(anchor="w", pady=(0, 4))
        ttk.Combobox(device, textvariable=self.form["device"], values=("auto", "cpu", "cuda"),
                     width=15, state="readonly", style="Cav.TCombobox").pack(fill="x")
        self.entry(run, "New output root  ·  each seed gets its own folder", self.form["out"], 4,
                   lambda: self._pick(self.form["out"]))
        prep = self.action_frames["prepare"]
        self.entry(prep, "Capture manifest (JSON)", self.form["manifest"], 0, lambda: self._pick(self.form["manifest"], file=True))
        self.entry(prep, "New prepared dataset folder", self.form["prepare_out"], 1, lambda: self._pick(self.form["prepare_out"]))
        self.entry(self.action_frames["summarize"], "Variant folder containing seed-* runs", self.form["runs"], 0,
                   lambda: self._pick(self.form["runs"]))
        self.panel._check(self.action_frames["summarize"], "Include older runs with incomplete provenance",
                          self.form["allow_legacy"]).grid(row=1, column=0, sticky="w", pady=(0, 6))
        self.entry(run, "CPU compute threads", self.form["threads"], 5)
        self.dataset_label = self.label(body, self.dataset_info, muted=True, size=9)
        self.dataset_label.grid(row=2, column=0, sticky="ew", pady=(3, 8))
        self.label(body, "Evaluation: threshold from benign calibration; compare per-family recall, false alerts and detection delay.", muted=True, size=9).grid(
            row=3, column=0, sticky="ew")

        command_card, body = self.card(parent, "Run command", "Generate from the current form, save its recipe, then copy into PowerShell. No training runs inside this panel.")
        command_card.grid(row=3, column=0, sticky="ew", pady=(0, 12))
        command_wrap = tk.Frame(body, bg=self.colors["surface"])
        command_wrap.grid(row=0, column=0, sticky="ew")
        command_wrap.columnconfigure(0, weight=1)
        self.command_text = self._text(command_wrap, height=6)
        self.command_text.grid(row=0, column=0, sticky="ew")
        command_scroll = ttk.Scrollbar(command_wrap, command=self.command_text.yview)
        command_scroll.grid(row=0, column=1, sticky="ns")
        self.command_text.configure(yscrollcommand=command_scroll.set)
        self.buttons(body, [("Generate command", self.generate, True), ("Copy command", self.copy_command, False),
                            ("View saved runs →", lambda: self.panel.notebook.select(self.panel.evidence_page), False)], 1)
        self.label(body, self.can_status, muted=True, size=9).grid(row=2, column=0, sticky="ew", pady=(4, 0))
        for variable in self.form.values():
            variable.trace_add("write", self._form_changed)
        self.form["data"].trace_add("write", lambda *_args: self.dataset_info.set(
            "Dataset path changed. Refresh dataset to inspect this folder."))
        self._form_changed()
        self.refresh_dataset()
        layout = {"wide": None}
        def arrange(event):
            wide = event.width >= 1040
            if layout["wide"] == wide:
                return
            layout["wide"] = wide
            parent.columnconfigure(0, weight=1, uniform="can" if wide else "")
            parent.columnconfigure(1, weight=1 if wide else 0, uniform="can" if wide else "")
            intro.grid(columnspan=2 if wide else 1)
            brief.grid(row=1, column=0, padx=(0, 7) if wide else 0, sticky="new")
            setup.grid(row=1 if wide else 2, column=1 if wide else 0, rowspan=2 if wide else 1,
                       padx=(7, 0) if wide else 0, sticky="new")
            command_card.grid(row=2 if wide else 3, column=0, padx=(0, 7) if wide else 0, sticky="new")
        parent.bind("<Configure>", arrange, add="+")

    def _text(self, parent, height=10):
        return tk.Text(parent, height=height, width=1, wrap="word", state="disabled",
                       bg=self.colors["background"], fg=self.colors["text"], font=("Consolas", 10),
                       selectbackground=self.colors["red_dark"], relief="flat", padx=12, pady=12)

    @staticmethod
    def _set_text(widget, text):
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", text)
        widget.configure(state="disabled")

    def _form_changed(self, *_args):
        for name, frame in self.action_frames.items():
            frame.grid() if name == self.form["action"].get() else frame.grid_remove()
        self.dataset_label.grid() if self.form["action"].get() == "run" else self.dataset_label.grid_remove()
        descriptions = {item["id"]: item["description"] for item in workspace.available_variants()}
        self.variant_info.set(descriptions.get(self.form["variant"].get(), ""))
        self.command = ""
        self._set_text(self.command_text, "Generate a command from the current configuration.")
        self.can_status.set("Configuration changed. Generate a fresh command before running.")

    def _settings(self):
        result = {name: variable.get() for name, variable in self.form.items()}
        if result["action"] == "prepare":
            result["out"] = result.pop("prepare_out")
        else:
            result.pop("prepare_out")
        return result

    def refresh_dataset(self):
        try:
            status = workspace.dataset_status(self.form["data"].get(), root=self.repo)
            self.dataset_info.set(self._dataset_description(status))
        except (OSError, ValueError, TypeError) as exc:
            self.dataset_info.set("Dataset unavailable: {}".format(exc))

    @staticmethod
    def _dataset_description(status):
        if not status.get("ready"):
            return "Dataset unavailable or incomplete. " + "; ".join(status.get("errors", []))
        splits = status.get("splits", {})
        counts = " · ".join("{} {:,}".format(name, splits.get(key, {}).get("windows", 0))
                            for key, name in (("train", "Train"), ("cal", "Calibration"), ("test", "Test")))
        lines = ["{} · {} prepared segments · {}-frame windows / hop {}".format(
                    status["dataset"], status["segment_count"], status["window"], status["hop"]),
                 counts, "Families: " + ", ".join(status.get("families", [])),
                 "Metadata SHA-256: " + str(status.get("metadata_sha256") or "unavailable"),
                 "Readiness reflects metadata and file presence; source captures have not been rechecked."]
        lines.extend(status.get("warnings", []))
        return "\n".join(lines)

    def generate(self):
        try:
            self.command = workspace.build_can_command(self.form["action"].get(), self._settings(), root=self.repo)
            self._set_text(self.command_text, self.command)
            self.can_status.set("Ready to copy. Save a recipe to retain the question, settings and source revision.")
        except (OSError, ValueError, TypeError) as exc:
            self.command = ""
            self._set_text(self.command_text, "Command unavailable: {}".format(exc))
            self.can_status.set("Check the fields above. Nothing has been started.")

    def copy_command(self):
        self.generate()
        if self.command:
            self.root.clipboard_clear()
            self.root.clipboard_append(self.command)
            self.can_status.set("Command copied. Paste into PowerShell to start the selected workflow.")

    def save_can(self):
        self._save({"schema_version": 1, "kind": "can", "name": self.can_name.get(),
                    "hypothesis": self.can_question.get(), "notes": self.can_notes.get(),
                    "settings": self._settings()}, self.can_status)

    def build_sim_recipe(self, parent):
        card, body = self.card(parent, "Trial record", "Save the question and controls. Loading a setup fills the form; select a live vehicle and apply it separately.")
        card.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        self.entry(body, "Trial name", self.sim_name, 0)
        self.entry(body, "Research question", self.sim_question, 1)
        self.entry(body, "Notes / assumptions", self.sim_notes, 2)
        path = tk.Frame(body, bg=self.colors["surface"])
        path.grid(row=3, column=0, sticky="ew", pady=(0, 8))
        self.label(path, "Planned control path", muted=True, size=9).pack(side="left", padx=(0, 12))
        ttk.Combobox(path, textvariable=self.sim_path, values=("direct", "guidance"), state="readonly",
                     width=14, style="Cav.TCombobox").pack(side="left")
        self.buttons(body, [("Save setup", self.save_sim, False), ("Load setup", self.load_recipe, False)], 4)
        self.label(body, self.sim_status, muted=True, size=9).grid(row=5, column=0, sticky="ew")

    def save_sim(self):
        p = self.panel
        try:
            speed = float(p.direct_speed_var.get()) * (1.609344 if p.direct_unit_var.get() == "mph" else 1)
            guidance_speed = float(p.speed_var.get()) * (1.609344 if p.speed_unit_var.get() == "mph" else 1)
            settings = {"speed_kmh": speed, "steer": p.direct_steer_var.get(),
                        "follow_road": p.road_follow_var.get(), "response": {
                            "Coast after impact": "coast", "Freeze after impact": "freeze",
                            "Leave controls unchanged": "unchanged"}[p.collision_response_var.get()],
                        "policy_mode": p.mode_var.get(), "follow_camera": p.follow_var.get(),
                        "control_path": self.sim_path.get(), "guidance_speed_kmh": guidance_speed,
                        "duration": float(p.duration_var.get()), "lane_offset": float(p.offset_var.get()),
                        "brake_seconds": float(p.brake_var.get())}
            if p.session:
                settings["actor_id"] = getattr(p.session.actor, "id", None)
                settings["map"] = p.session.road_map.name
            recipe = {"schema_version": 1, "kind": "carla", "name": self.sim_name.get(),
                      "hypothesis": self.sim_question.get(), "notes": self.sim_notes.get(), "settings": settings}
            path = self._save(recipe, self.sim_status)
            if path and p.session:
                session = p.session
                if p.busy:
                    self.sim_status.set("Saved {}. A vehicle command is in progress, so this setup was not linked to the session. Save again when idle to link it.".format(path))
                else:
                    saved = self.loaded_recipes["carla"]
                    p._async(lambda: session.record("experiment_recipe", {"path": str(path), "recipe": saved,
                                    "role": "planned settings; actual commands are logged separately"}),
                             done=lambda _value: self.sim_status.set("Saved {} and linked to {}. This records planned settings; actual commands remain separate events.".format(
                                 path, session.run_dir.name)), busy_text="LINKING RECIPE")
        except (ValueError, TypeError, tk.TclError) as exc:
            self.sim_status.set("Could not save setup: {}".format(exc))

    def _save(self, recipe, status):
        try:
            previous = self.loaded_recipes.get(recipe["kind"], {})
            if previous:
                recipe["provenance"] = previous.get("provenance", {})
                recipe["created_at"] = previous.get("created_at")
            path = workspace.save_recipe(recipe, directory=self.repo / "runs/recipes", root=self.repo)
            self.loaded_recipes[recipe["kind"]] = json.loads(Path(path).read_text(encoding="utf-8"))
            note = " Settings only; CARLA traffic and world state are not reset." if recipe["kind"] == "carla" else " Includes settings, source revision and dataset identity."
            status.set("Saved {}.{}".format(path, note))
            return path
        except (OSError, ValueError, TypeError) as exc:
            status.set("Could not save recipe: {}".format(exc))
            return None

    def load_recipe(self):
        recipe_dir = self.repo / "runs/recipes"
        path = filedialog.askopenfilename(parent=self.root, initialdir=str(recipe_dir if recipe_dir.is_dir() else self.repo / "runs"),
                                         title="Reuse an experiment recipe", filetypes=[("Recipe JSON", "*.json")])
        if not path:
            return
        try:
            recipe = workspace.load_recipe(path, root=self.repo)
            self.loaded_recipes[recipe["kind"]] = recipe
            settings = recipe["settings"]
            provenance_note = " ".join(recipe.get("provenance_warnings", []))
            if recipe["kind"] == "can":
                self.can_name.set(recipe["name"])
                self.can_question.set(recipe.get("hypothesis", ""))
                self.can_notes.set(recipe.get("notes", ""))
                for name, variable in self.form.items():
                    if name == "out" and settings.get("action") == "prepare":
                        continue
                    key = "out" if name == "prepare_out" and settings.get("action") == "prepare" else name
                    if key in settings:
                        value = settings[key]
                        variable.set(" ".join(str(seed) for seed in value) if name == "seeds" and isinstance(value, list) else value)
                self.can_status.set("Loaded {}. Review the output location before generating a command. {}".format(recipe["name"], provenance_note))
                self.refresh_dataset()
                self.panel.notebook.select(self.panel.can_page)
            else:
                p = self.panel
                # Recipe load is a form operation: do not select actors or alter session policy.
                self.sim_name.set(recipe["name"])
                self.sim_question.set(recipe.get("hypothesis", ""))
                self.sim_notes.set(recipe.get("notes", ""))
                self.sim_path.set(settings.get("control_path", "direct"))
                p.direct_speed_var.set("{:g}".format(settings["speed_kmh"]))
                p.direct_unit_var.set("km/h")
                p.direct_steer_var.set(settings["steer"])
                p.road_follow_var.set(settings["follow_road"])
                p.collision_response_var.set({"coast": "Coast after impact", "freeze": "Freeze after impact",
                                               "unchanged": "Leave controls unchanged"}[settings["response"]])
                p._collision_response_changed()
                p._steering_mode()
                for key, variable in (("guidance_speed_kmh", p.speed_var), ("duration", p.duration_var),
                                      ("lane_offset", p.offset_var), ("brake_seconds", p.brake_var)):
                    if key in settings:
                        variable.set(settings[key])
                if "guidance_speed_kmh" in settings:
                    p.speed_unit_var.set("km/h")
                self.sim_status.set("Loaded {}. Planned policy: {}. Camera follow: {}. Set those buttons explicitly; select a vehicle and Apply. World state is unchanged. {}".format(
                    recipe["name"], settings["policy_mode"], "on" if settings["follow_camera"] else "off", provenance_note))
                p.notebook.select(p.sim_page)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            self.can_status.set("Could not load recipe: {}".format(exc))
            self.sim_status.set("Could not load recipe: {}".format(exc))

    def build_evidence(self, parent):
        intro = tk.Frame(parent, bg=self.colors["background"])
        intro.grid(row=0, column=0, sticky="ew", pady=(18, 14))
        intro.columnconfigure(0, weight=1)
        self.label(intro, "Evidence, with its context attached", size=18, bold=True).grid(row=0, column=0, sticky="ew")
        self.label(intro, "Inspect local outputs. Development runs remain labeled; a saved result does not establish detector quality.", muted=True).grid(
            row=1, column=0, sticky="ew", pady=(5, 0))
        runs, body = self.card(parent, "Saved CAN runs", "Local outputs from runs/can and runs/dev. Select a run to inspect its configuration, attack recall and false-alert measurements.")
        runs.grid(row=1, column=0, sticky="ew", pady=(0, 12))
        table = tk.Frame(body, bg=self.colors["surface"])
        table.grid(row=0, column=0, sticky="ew")
        table.columnconfigure(0, weight=1)
        self.run_tree = ttk.Treeview(table, columns=("track", "model", "seed", "state"), show="headings",
                                    selectmode="browse", height=5, style="Cav.Treeview")
        for key, title, width in (("track", "Use", 130), ("model", "Configuration", 180),
                                  ("seed", "Seed", 70), ("state", "Artifacts", 250)):
            self.run_tree.heading(key, text=title)
            self.run_tree.column(key, width=width, minwidth=60, stretch=True)
        self.run_tree.grid(row=0, column=0, sticky="ew")
        scrollbar = ttk.Scrollbar(table, command=self.run_tree.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.run_tree.configure(yscrollcommand=scrollbar.set)
        self.run_tree.bind("<<TreeviewSelect>>", self.select_run)
        details = tk.Frame(body, bg=self.colors["surface"])
        details.grid(row=1, column=0, sticky="ew", pady=(10, 0))
        details.columnconfigure(0, weight=1)
        self.run_detail = self._text(details, height=12)
        self.run_detail.grid(row=0, column=0, sticky="ew")
        detail_scroll = ttk.Scrollbar(details, command=self.run_detail.yview)
        detail_scroll.grid(row=0, column=1, sticky="ns")
        self.run_detail.configure(yscrollcommand=detail_scroll.set)
        self._set_text(self.run_detail, "Select a saved run to inspect its evidence.")
        self.buttons(body, [("Refresh", self.refresh_evidence, False), ("Open run folder", self.open_selected_run, False),
                            ("Open recipes", lambda: self.open_path(self.repo / "runs/recipes"), False)], 2)
        self.label(body, self.evidence_status, muted=True, size=9).grid(row=3, column=0, sticky="ew")
        self.collision_host = tk.Frame(parent, bg=self.colors["background"])
        self.collision_host.grid(row=2, column=0, sticky="ew", pady=(0, 12))
        self.collision_host.columnconfigure(0, weight=1)
        history, body = self.card(parent, "CARLA session archive", "Current collision reports appear above. Earlier run folders retain their event logs and exported reports.")
        history.grid(row=3, column=0, sticky="ew", pady=(0, 12))
        self.carla_history = ttk.Combobox(body, state="readonly", style="Cav.TCombobox")
        self.carla_history.grid(row=0, column=0, sticky="ew")
        self.buttons(body, [("Open archived session", self.open_carla_history, False),
                            ("Open current session", self.open_current_session, False)], 1)
        self.label(body, self.panel.run_var, muted=True, size=9).grid(row=2, column=0, sticky="ew")
        self.refresh_evidence()

    def refresh_evidence(self):
        try:
            rows = workspace.list_run_summaries(root=self.repo)
            self.evidence_rows = {str(i): row for i, row in enumerate(rows)}
            self.run_tree.delete(*self.run_tree.get_children())
            for key, row in self.evidence_rows.items():
                config = row.get("config", {})
                self.run_tree.insert("", "end", iid=key, values=(
                    "Development" if row.get("development") else "Study",
                    "{} · {} epochs".format(row.get("variant", "—"), row.get("epochs", "—")), row.get("seed", config.get("seed", "—")),
                    row.get("execution_state", "unrecorded")))
            self.evidence_status.set("{} local CAN run(s). Refresh after a training process finishes.".format(len(rows)))
            sessions = workspace.list_carla_sessions(root=self.repo, limit=40)
            self.carla_paths = [Path(row["path"]) for row in sessions]
            self.carla_history["values"] = ["{} · {} exported reports".format(row["name"], row["collision_report_count"]) for row in sessions]
            if self.carla_paths:
                self.carla_history.current(0)
            if rows:
                self.run_tree.selection_set("0")
                self.select_run()
        except (OSError, ValueError, TypeError) as exc:
            self.evidence_status.set("Could not refresh evidence: {}".format(exc))

    def select_run(self, _event=None):
        selection = self.run_tree.selection()
        if selection:
            row = self.evidence_rows.get(selection[0], {})
            self._set_text(self.run_detail, self._format_run(row))

    @staticmethod
    def _format_run(row):
        config = row.get("config", {})
        metrics = row.get("metrics", {})
        def number(value, suffix="", percent=False):
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                return "unavailable"
            return "{:.4g}{}".format(value * (100 if percent else 1), "%" if percent else suffix)
        lines = ["DEVELOPMENT RUN · exploratory evidence" if row.get("development") else "SAVED CAN EXPERIMENT",
                 "{} · seed {} · {} epochs · {}".format(row.get("variant", "—"), row.get("seed", "—"),
                                                        row.get("epochs", "—"), config.get("device", "—")),
                 "State: {} · phase: {}".format(row.get("execution_state", "unrecorded"), row.get("phase", "—")),
                 "Recorded: {}".format(row.get("run_time") or "unavailable"), "", "RECALL BY ATTACK FAMILY"]
        families = metrics.get("per_family") if isinstance(metrics.get("per_family"), dict) else {}
        for family, values in sorted(families.items()):
            if isinstance(values, dict) and values.get("recall") is not None:
                lines.append("  {:18} {}".format(family, number(values["recall"], percent=True)))
        if not families:
            lines.append("  No per-family metrics saved.")
        episodes = metrics.get("episodes") if isinstance(metrics.get("episodes"), dict) else {}
        normal = metrics.get("normal_holdout") if isinstance(metrics.get("normal_holdout"), dict) else (
            families.get("normal") if isinstance(families.get("normal"), dict) else {})
        latency = metrics.get("latency") if isinstance(metrics.get("latency"), dict) else {}
        lines += ["", "FALSE ALERTS & DETECTION",
                  "  Calibration FPR: " + number(metrics.get("calibration_fpr"), percent=True),
                  "  Normal-capture test FPR: " + number(normal.get("fpr"), percent=True),
                  "  False-alert episodes / benign test hour: " + number(episodes.get("false_alert_episodes_per_hour")),
                  "  Benign test exposure: " + number(episodes.get("benign_test_hours"), " h"),
                  "  Detected attack episodes: " + number(episodes.get("attack_episode_detection_rate"), percent=True),
                  "  Median delay, detected episodes: " + number(episodes.get("detection_delay_s_median"), " s"),
                  "  Forward-pass median only: " + number(latency.get("forward_median_ms"), " ms"),
                  "", "CONFIGURATION & PROVENANCE",
                  "  Threshold: " + number(metrics.get("threshold")),
                  "  Batch size: {} · learning rate: {}".format(config.get("batch_size", "—"), config.get("learning_rate", "—")),
                  "  Dataset: " + str(config.get("processed_dir", "unavailable")),
                  "  Manifest SHA-256: " + str(config.get("data_manifest_sha256", "unavailable")),
                  "  PyTorch: {} · NumPy: {}".format(config.get("torch_version", "—"), config.get("numpy_version", "—")),
                  "", "Folder: " + row.get("path", "unavailable"),
                  "Open the run folder for complete JSON metrics, configuration and score arrays."]
        lines += ["Artifact issue: " + error for error in row.get("errors", [])]
        return "\n".join(lines)

    def open_selected_run(self):
        selection = self.run_tree.selection()
        if not selection:
            self.evidence_status.set("Select a saved CAN run first.")
            return
        row = self.evidence_rows[selection[0]]
        path = row.get("path") or row.get("run_dir")
        if path:
            self.open_path(path)

    def open_carla_history(self):
        index = self.carla_history.current()
        if 0 <= index < len(self.carla_paths):
            self.open_path(self.carla_paths[index])

    def open_current_session(self):
        if self.panel.session:
            self.open_path(self.panel.session.run_dir)
        else:
            self.evidence_status.set("Connect CARLA to create a simulation session.")

    def show_collisions(self):
        page = self.panel.evidence_page
        self.panel.notebook.select(page)
        def scroll_to_reports():
            region = page.canvas.bbox("all")
            if region and region[3]:
                page.canvas.yview_moveto(self.collision_host.winfo_y() / float(region[3]))
        self.root.after_idle(scroll_to_reports)

    def open_path(self, path):
        try:
            path = Path(path)
            if not path.exists():
                raise ValueError("No saved output at {}".format(path))
            os.startfile(str(path))
        except (OSError, ValueError) as exc:
            self.evidence_status.set(str(exc))
