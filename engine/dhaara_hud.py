"""
dhaara_hud.py — Native Windows Robotic Sci-Fi HUD (Tkinter Canvas)
==================================================================
Standalone .exe-style futuristic robotic interface:
- Rotating segmented HUD targeting rings, corner brackets & telemetry bars
- Central robotic reactor core + 48 radial frequency bars + visor waveform
- Reactive states: standby | listening | thinking | speaking
- Collapsible right-side Commands & Live Logs drawer (HIDDEN by default)
"""

import math
import queue
import tkinter as tk
from typing import Callable, Optional


COMMANDS_HELP = (
    "DHAARA WAKE & CONTROL COMMANDS\n"
    "────────────────────────────────────\n"
    "• 'Dhaara' bolkar baat shuru karein\n"
    "• Mausam: 'Dhaara aaj mausam kaisa hai?'\n"
    "• Shayari: 'Dhaara koi funny shayari sunao'\n"
    "• Gaane: 'Dhaara 90s ke Bollywood gaane chalao'\n"
    "• Song Control:\n"
    "   - 'gaana pause karo' / 'wapas chalao'\n"
    "   - 'gaana band karo' / 'next song chalao'\n"
    "   - 'awaz 50 par kar do' / 'awaz kam karo'\n"
    "• Share Market: 'Nifty 50 / Reliance ka bhav batao'\n"
    "• India News: 'Aaj ki India news sunao'\n"
    "• Trends: 'Instagram / India me kya trend hai?'\n"
    "• YouTube: '2 shorts aur 1 long video banao'\n"
    "• Hotkey: F4 = Pause/Resume Mic\n"
)


class DhaaraHUD:
    def __init__(
        self,
        owner_name: str = "Pawan Joshi",
        on_close: Optional[Callable[[], None]] = None,
        on_text_submit: Optional[Callable[[str], None]] = None,
    ):
        self.owner_name = owner_name
        self.on_close = on_close
        self.on_text_submit = on_text_submit
        self.ui_q: queue.Queue = queue.Queue()

        self.state = "standby"
        self.level = 0.0
        self.caption = f"नमस्ते {owner_name} जी! मैं धारा हूँ।"
        self.status_sub = "STANDBY • 'Dhaara' बोलकर शुरू करें"
        self.drawer_open = False
        self._phase = 0.0
        self._running = True

        self.root = tk.Tk()
        self.root.title("DHAARA // ROBOTIC AI CORE")
        self.root.geometry("880x600")
        self.root.minsize(680, 500)
        self.root.configure(bg="#030712")
        self.root.protocol("WM_DELETE_WINDOW", self._handle_close)

        # Top Robotic Telemetry Header
        top_bar = tk.Frame(self.root, bg="#060d1f", height=46, highlightbackground="#0e7490", highlightthickness=1)
        top_bar.pack(fill=tk.X, side=tk.TOP)
        top_bar.pack_propagate(False)

        self.brand_lbl = tk.Label(
            top_bar,
            text="  ◈  DHAARA OS v2.4   |   NEURAL VOICE UNIT   |   STATUS: ONLINE",
            fg="#22d3ee",
            bg="#060d1f",
            font=("Consolas", 10, "bold"),
        )
        self.brand_lbl.pack(side=tk.LEFT, padx=10)

        self.toggle_btn = tk.Button(
            top_bar,
            text="☰ COMMANDS & LOGS",
            command=self.toggle_drawer,
            fg="#22d3ee",
            bg="#0b1730",
            activebackground="#164e63",
            activeforeground="#ffffff",
            relief=tk.FLAT,
            bd=1,
            padx=12,
            pady=4,
            font=("Consolas", 9, "bold"),
            cursor="hand2",
        )
        self.toggle_btn.pack(side=tk.RIGHT, padx=12, pady=7)

        self.body = tk.Frame(self.root, bg="#030712")
        self.body.pack(fill=tk.BOTH, expand=True)

        self.canvas = tk.Canvas(self.body, bg="#030712", highlightthickness=0)
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Right collapsible drawer (hidden by default)
        self.drawer = tk.Frame(self.body, bg="#071024", width=320, highlightbackground="#0e7490", highlightthickness=1)
        self.drawer.pack_propagate(False)

        tk.Label(
            self.drawer,
            text="◈ COMMAND MATRIX",
            fg="#22d3ee",
            bg="#071024",
            font=("Consolas", 9, "bold"),
            anchor="w",
        ).pack(fill=tk.X, padx=12, pady=(10, 4))

        cmd_box = tk.Text(
            self.drawer,
            height=13,
            bg="#040917",
            fg="#cbd5e1",
            font=("Consolas", 8),
            relief=tk.FLAT,
            wrap=tk.WORD,
            padx=8,
            pady=6,
        )
        cmd_box.insert("1.0", COMMANDS_HELP)
        cmd_box.configure(state=tk.DISABLED)
        cmd_box.pack(fill=tk.X, padx=10, pady=(0, 8))

        tk.Label(
            self.drawer,
            text="◈ LIVE TELEMETRY LOG",
            fg="#f97316",
            bg="#071024",
            font=("Consolas", 9, "bold"),
            anchor="w",
        ).pack(fill=tk.X, padx=12, pady=(2, 4))

        self.log_box = tk.Text(
            self.drawer,
            bg="#040917",
            fg="#94a3b8",
            font=("Consolas", 8),
            relief=tk.FLAT,
            wrap=tk.WORD,
            padx=8,
            pady=6,
            state=tk.DISABLED,
        )
        self.log_box.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))

        # Bottom Robotic Chat Input Bar (for fast typed commands anytime)
        chat_bar = tk.Frame(self.root, bg="#060d1f", height=48, highlightbackground="#0e7490", highlightthickness=1)
        chat_bar.pack(fill=tk.X, side=tk.BOTTOM)
        chat_bar.pack_propagate(False)

        self.chat_entry = tk.Entry(
            chat_bar,
            bg="#0b1730",
            fg="#f8fafc",
            insertbackground="#22d3ee",
            relief=tk.FLAT,
            font=("Nirmala UI", 11),
            bd=6,
        )
        self.chat_entry.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(10, 6), pady=7)
        self.chat_entry.bind("<Return>", lambda _e: self._submit_chat())

        self.send_btn = tk.Button(
            chat_bar,
            text="SEND ➤",
            command=self._submit_chat,
            fg="#030712",
            bg="#22d3ee",
            activebackground="#67e8f9",
            activeforeground="#030712",
            relief=tk.FLAT,
            padx=14,
            font=("Consolas", 10, "bold"),
            cursor="hand2",
        )
        self.send_btn.pack(side=tk.RIGHT, padx=(0, 10), pady=7)

        self._animate()

    def _submit_chat(self) -> None:
        txt = (self.chat_entry.get() or "").strip()
        if not txt:
            return
        self.chat_entry.delete(0, tk.END)
        if self.on_text_submit:
            self.on_text_submit(txt)

    def toggle_drawer(self) -> None:
        if self.drawer_open:
            self.drawer.pack_forget()
            self.drawer_open = False
            self.toggle_btn.configure(text="☰ COMMANDS & LOGS", fg="#22d3ee")
        else:
            self.drawer.pack(side=tk.RIGHT, fill=tk.Y)
            self.drawer_open = True
            self.toggle_btn.configure(text="✕ HIDE PANEL", fg="#f97316")

    def push_state(self, state: str, level: float = 0.0, caption: Optional[str] = None, status_sub: Optional[str] = None) -> None:
        self.ui_q.put(("state", state, float(level), caption, status_sub))

    def push_log(self, line: str) -> None:
        self.ui_q.put(("log", line))

    def _drain_queue(self) -> None:
        while not self.ui_q.empty():
            try:
                item = self.ui_q.get_nowait()
            except queue.Empty:
                break
            if item[0] == "state":
                _, st, lvl, cap, sub = item
                self.state = st
                self.level = max(0.0, min(1.0, lvl))
                if cap is not None:
                    self.caption = cap
                if sub is not None:
                    self.status_sub = sub
            elif item[0] == "log":
                _, line = item
                self.log_box.configure(state=tk.NORMAL)
                self.log_box.insert(tk.END, line + "\n")
                self.log_box.see(tk.END)
                self.log_box.configure(state=tk.DISABLED)

    def _draw_corner_brackets(self, c: tk.Canvas, w: int, h: int, color: str) -> None:
        pad, ln = 18, 28
        for (x, y, dx, dy) in [
            (pad, pad, 1, 1),
            (w - pad, pad, -1, 1),
            (pad, h - pad, 1, -1),
            (w - pad, h - pad, -1, -1),
        ]:
            c.create_line(x, y, x + dx * ln, y, fill=color, width=2)
            c.create_line(x, y, x, y + dy * ln, fill=color, width=2)

    def _animate(self) -> None:
        if not self._running:
            return
        self._drain_queue()
        self._phase += 0.12 if self.state in ("speaking", "thinking") else 0.05

        c = self.canvas
        c.delete("all")
        w = max(320, c.winfo_width())
        h = max(280, c.winfo_height())
        cx, cy = w // 2, int(h * 0.42)

        if self.state == "speaking":
            primary, secondary, core = "#22d3ee", "#f43f5e", "#67e8f9"
            amp = 0.48 + 0.52 * abs(math.sin(self._phase * 2.4))
        elif self.state == "listening":
            primary, secondary, core = "#10b981", "#22d3ee", "#6ee7b7"
            amp = max(0.20, self.level)
        elif self.state == "ready":
            primary, secondary, core = "#22c55e", "#10b981", "#86efac"
            amp = 0.14 + 0.06 * math.sin(self._phase * 1.5)
        elif self.state == "thinking":
            primary, secondary, core = "#f97316", "#a855f7", "#fdba74"
            amp = 0.38
        else:
            primary, secondary, core = "#0ea5e9", "#1d4ed8", "#38bdf8"
            amp = 0.07 + 0.05 * math.sin(self._phase)

        # Subtle HUD grid & corner targeting brackets
        grid_col = "#081226"
        for gx in range(40, w, 60):
            c.create_line(gx, 0, gx, h, fill=grid_col, width=1)
        for gy in range(40, h, 60):
            c.create_line(0, gy, w, gy, fill=grid_col, width=1)
        self._draw_corner_brackets(c, w, h, primary)

        # Top telemetry tags + glowing status LED dot
        c.create_text(34, 34, anchor="w", text=f"UNIT: DHAARA-AI  |  OWNER: {self.owner_name.upper()}", fill="#38bdf8", font=("Consolas", 8))
        led_col = "#22c55e" if self.state in ("ready", "listening") else primary
        c.create_oval(w - 135, 28, w - 123, 40, fill=led_col, outline="#bbf7d0" if self.state == "ready" else led_col, width=1.5)
        c.create_text(w - 34, 34, anchor="e", text=f"MODE: {self.state.upper()}", fill=led_col, font=("Consolas", 8, "bold"))

        base_r = min(w, h) * 0.165

        # Rotating Segmented Robotic Reticle Rings
        for ring_idx, (mult, segs, spd, col, wd) in enumerate([
            (1.95, 6, 22, "#164e63", 2),
            (1.65, 4, -38, primary, 2.5),
            (1.38, 8, 52, secondary, 2),
        ]):
            rr = base_r * mult + amp * (10 - ring_idx * 2)
            base_deg = (self._phase * spd) % 360
            span = 360.0 / segs
            for s in range(segs):
                c.create_arc(
                    cx - rr, cy - rr, cx + rr, cy + rr,
                    start=(base_deg + s * span) % 360,
                    extent=span * 0.62,
                    style=tk.ARC,
                    outline=col,
                    width=wd,
                )

        # 48 Radial Frequency Bars
        bars = 48
        for idx in range(bars):
            ang = (2 * math.pi * idx) / bars
            wave = abs(math.sin(self._phase * 2.8 + idx * 0.55))
            bar_len = 6 + amp * (44 * wave + 10)
            r1 = base_r * 1.02
            r2 = r1 + bar_len
            c.create_line(
                cx + r1 * math.cos(ang), cy + r1 * math.sin(ang),
                cx + r2 * math.cos(ang), cy + r2 * math.sin(ang),
                fill=primary if idx % 3 else secondary,
                width=2.5,
                capstyle=tk.ROUND,
            )

        # Central Robotic Reactor Core + Horizontal Voice Visor Waveform
        core_r = base_r * (0.90 + 0.10 * amp)
        c.create_oval(cx - core_r, cy - core_r, cx + core_r, cy + core_r, fill="#061024", outline=primary, width=3)
        c.create_oval(cx - core_r * 0.72, cy - core_r * 0.72, cx + core_r * 0.72, cy + core_r * 0.72, outline=secondary, width=1.5)

        # Robotic voice equalizer bars inside core visor
        visor_bars = 9
        spacing = (core_r * 1.05) / visor_bars
        start_x = cx - ((visor_bars - 1) * spacing) / 2
        for vb in range(visor_bars):
            vx = start_x + vb * spacing
            vh = 6 + amp * (core_r * 0.45) * abs(math.sin(self._phase * 3.5 + vb * 0.9))
            c.create_line(vx, cy - vh, vx, cy + vh, fill=core, width=3, capstyle=tk.ROUND)

        # Status + Live Hindi Caption Plate
        c.create_text(cx, int(h * 0.74), text=f"[ {self.status_sub} ]", fill=primary, font=("Consolas", 10, "bold"))
        c.create_text(
            cx,
            int(h * 0.85),
            text=self.caption,
            fill="#f8fafc",
            font=("Nirmala UI", 13, "bold"),
            width=int(w * 0.84),
            justify=tk.CENTER,
        )

        self.root.after(33, self._animate)

    def _handle_close(self) -> None:
        self._running = False
        if self.on_close:
            try:
                self.on_close()
            except Exception:
                pass
        self.root.destroy()

    def mainloop(self) -> None:
        self.root.mainloop()
