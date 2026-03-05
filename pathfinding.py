import tkinter as tk
from tkinter import messagebox
import heapq
import random
import math
import time


CELL_SIZE = 34
PAD = 2

COLORS = {
    "free"      : "#1e2d40",
    "wall"      : "#0d1117",
    "start"     : "#00c896",
    "goal"      : "#ff5f87",
    "visited"   : "#2d6db5",
    "path"      : "#ff3355",
    "agent"     : "#f5c842",
    "new_wall"  : "#ff5500",
    "bg"        : "#0d1117",
    "sidebar_bg": "#f0f4f8",
    "sidebar_fg": "#1a202c",
    "section_bg": "#2d3748",
    "card_bg"   : "#ffffff",
    "card_border":"#cbd5e0",
    "accent"    : "#3182ce",
    "muted"     : "#718096",
}


def manhattan(r1, c1, r2, c2):
    return abs(r1 - r2) + abs(c1 - c2)

def euclidean(r1, c1, r2, c2):
    return math.sqrt((r1 - r2)**2 + (c1 - c2)**2)

MOVES_4 = [(-1,0),(0,1),(1,0),(0,-1)]
MOVES_8 = [(-1,0),(0,1),(1,0),(0,-1),(-1,1),(1,1),(1,-1),(-1,-1)]

def neighbors(grid, rows, cols, r, c, diag=False):
    moves = MOVES_8 if diag else MOVES_4
    out = []
    for dr, dc in moves:
        nr, nc = r+dr, c+dc
        if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] != 1:
            out.append((nr, nc))
    return out

def run_greedy(grid, rows, cols, start, goal, h_fn, diag=False):
    gr, gc = goal
    heap = [(h_fn(start[0], start[1], gr, gc), start[0], start[1])]
    came = {start: None}
    seen = []
    while heap:
        _, r, c = heapq.heappop(heap)
        seen.append((r, c))
        if (r, c) == goal:
            path, node = [], goal
            while node:
                path.append(node); node = came[node]
            return list(reversed(path)), seen
        for nr, nc in neighbors(grid, rows, cols, r, c, diag):
            if (nr, nc) not in came:
                came[(nr, nc)] = (r, c)
                heapq.heappush(heap, (h_fn(nr, nc, gr, gc), nr, nc))
    return [], seen

def run_astar(grid, rows, cols, start, goal, h_fn, diag=False):
    gr, gc = goal
    g = {start: 0}
    heap = [(h_fn(start[0], start[1], gr, gc), 0, start[0], start[1])]
    came = {start: None}
    closed = set()
    seen = []
    while heap:
        f, cost, r, c = heapq.heappop(heap)
        if (r, c) in closed: continue
        closed.add((r, c)); seen.append((r, c))
        if (r, c) == goal:
            path, node = [], goal
            while node:
                path.append(node); node = came[node]
            return list(reversed(path)), seen
        for nr, nc in neighbors(grid, rows, cols, r, c, diag):
            if (nr, nc) in closed: continue
            step = 1.414 if (nr != r and nc != c) else 1.0
            ng = g[(r, c)] + step
            if (nr, nc) not in g or ng < g[(nr, nc)]:
                g[(nr, nc)] = ng
                came[(nr, nc)] = (r, c)
                heapq.heappush(heap, (ng + h_fn(nr, nc, gr, gc), ng, nr, nc))
    return [], seen


class PathfinderApp:

    def __init__(self, root):
        self.root = root
        self.root.title("Dynamic Pathfinding Agent  —  AI2002 Assignment 2")
        self.root.configure(bg=COLORS["bg"])
        self.root.resizable(True, True)

        self.rows = 14
        self.cols = 20
        self.grid = [[0]*self.cols for _ in range(self.rows)]
        self.start = (1, 1)
        self.goal  = (self.rows-2, self.cols-2)

        self.path = []; self.visited = []
        self.agent_pos = None; self.agent_step = 0
        self.is_moving = False; self.replan_count = 0

        self.edit_mode   = tk.StringVar(value="wall")
        self.algorithm   = tk.StringVar(value="A*")
        self.heuristic   = tk.StringVar(value="Manhattan")
        self.diagonal    = tk.BooleanVar(value=False)
        self.dynamic_var = tk.BooleanVar(value=False)
        self.spawn_prob  = tk.DoubleVar(value=0.08)
        self.density_var = tk.DoubleVar(value=0.28)
        self.rows_var    = tk.IntVar(value=self.rows)
        self.cols_var    = tk.IntVar(value=self.cols)
        self.speed_var   = tk.IntVar(value=100)

        self.sv_visited = tk.StringVar(value="—")
        self.sv_path    = tk.StringVar(value="—")
        self.sv_time    = tk.StringVar(value="—")
        self.sv_replans = tk.StringVar(value="—")
        self.sv_status  = tk.StringVar(value="  Ready — configure settings and press  ▶ Run Search")

        self._build_ui()
        self.draw_grid()

    def _build_ui(self):
        sidebar = tk.Frame(self.root, bg=COLORS["sidebar_bg"], width=300)
        sidebar.pack(side=tk.LEFT, fill=tk.Y)
        sidebar.pack_propagate(False)

        canvas_area = tk.Frame(self.root, bg=COLORS["bg"])
        canvas_area.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        sc = tk.Canvas(sidebar, bg=COLORS["sidebar_bg"], highlightthickness=0)
        sb = tk.Scrollbar(sidebar, orient=tk.VERTICAL, command=sc.yview)
        sc.configure(yscrollcommand=sb.set)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        sc.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        inner = tk.Frame(sc, bg=COLORS["sidebar_bg"])
        wid = sc.create_window((0,0), window=inner, anchor="nw")

        def _cfg(e): sc.configure(scrollregion=sc.bbox("all")); sc.itemconfig(wid, width=sc.winfo_width())
        inner.bind("<Configure>", _cfg)
        sc.bind("<Configure>", lambda e: sc.itemconfig(wid, width=e.width))
        sc.bind_all("<MouseWheel>", lambda e: sc.yview_scroll(int(-1*(e.delta/120)), "units"))

        self._header(inner)
        self._grid_section(inner)
        self._editor_section(inner)
        self._algo_section(inner)
        self._dynamic_section(inner)
        self._controls_section(inner)
        self._metrics_section(inner)
        self._legend_section(inner)
        tk.Frame(inner, bg=COLORS["sidebar_bg"], height=20).pack()

        self.grid_canvas = tk.Canvas(canvas_area, bg=COLORS["bg"],
                                     highlightthickness=0, cursor="crosshair")
        self.grid_canvas.pack(fill=tk.BOTH, expand=True, padx=10, pady=(10,4))
        self.grid_canvas.bind("<Button-1>", self.on_click)
        self.grid_canvas.bind("<B1-Motion>", self.on_drag)

        tk.Label(canvas_area, textvariable=self.sv_status,
                 bg="#1a2332", fg="#7ec8e3",
                 font=("Segoe UI", 10), anchor=tk.W,
                 padx=12, pady=6).pack(fill=tk.X, padx=10, pady=(0,10))

    def _header(self, p):
        h = tk.Frame(p, bg=COLORS["section_bg"], pady=14)
        h.pack(fill=tk.X)
        tk.Label(h, text="🤖  AI Pathfinder",
                 bg=COLORS["section_bg"], fg="#ffffff",
                 font=("Segoe UI", 14, "bold")).pack()
        tk.Label(h, text="AI2002  —  Assignment 2",
                 bg=COLORS["section_bg"], fg="#a0aec0",
                 font=("Segoe UI", 9)).pack(pady=(2,0))

    def _sec(self, p, title):
        f = tk.Frame(p, bg="#e2e8f0", pady=5)
        f.pack(fill=tk.X, padx=10, pady=(14,4))
        tk.Label(f, text=f"  {title}", bg="#e2e8f0", fg="#2d3748",
                 font=("Segoe UI", 10, "bold")).pack(anchor=tk.W)

    def _card(self, p):
        f = tk.Frame(p, bg=COLORS["card_bg"],
                     highlightbackground=COLORS["card_border"],
                     highlightthickness=1)
        f.pack(fill=tk.X, padx=10, pady=3)
        return f

    def _btn(self, p, text, cmd, bg="#ebf8ff", fg="#2b6cb0"):
        return tk.Button(p, text=text, command=cmd, bg=bg, fg=fg,
                         font=("Segoe UI", 9, "bold"), relief=tk.FLAT,
                         padx=8, pady=5, cursor="hand2",
                         activebackground=bg, activeforeground=fg)

    def _grid_section(self, p):
        self._sec(p, "⚙️  Grid Settings")
        card = self._card(p)
        inner = tk.Frame(card, bg=COLORS["card_bg"], padx=12, pady=10)
        inner.pack(fill=tk.X)

        row1 = tk.Frame(inner, bg=COLORS["card_bg"])
        row1.pack(fill=tk.X, pady=(0,6))
        for label, var, lo, hi in [("Rows:", self.rows_var, 5, 30),
                                    ("Cols:", self.cols_var, 5, 40)]:
            tk.Label(row1, text=label, bg=COLORS["card_bg"], fg=COLORS["sidebar_fg"],
                     font=("Segoe UI", 10), width=6, anchor=tk.W).pack(side=tk.LEFT)
            tk.Spinbox(row1, from_=lo, to=hi, textvariable=var, width=4,
                       font=("Segoe UI", 10), bg="white", fg=COLORS["sidebar_fg"],
                       relief=tk.SOLID, bd=1).pack(side=tk.LEFT, padx=(0,12))

        row2 = tk.Frame(inner, bg=COLORS["card_bg"])
        row2.pack(fill=tk.X, pady=(0,10))
        tk.Label(row2, text="Wall density:", bg=COLORS["card_bg"], fg=COLORS["sidebar_fg"],
                 font=("Segoe UI", 10)).pack(side=tk.LEFT)
        tk.Scale(row2, from_=0.1, to=0.6, resolution=0.05, orient=tk.HORIZONTAL,
                 variable=self.density_var, bg=COLORS["card_bg"], fg=COLORS["sidebar_fg"],
                 troughcolor="#bee3f8", highlightthickness=0,
                 length=110, font=("Segoe UI", 8)).pack(side=tk.LEFT, padx=6)

        btn_row = tk.Frame(inner, bg=COLORS["card_bg"])
        btn_row.pack(fill=tk.X)
        self._btn(btn_row, "Apply Size", self.resize_grid,
                  "#ebf8ff", "#2b6cb0").pack(side=tk.LEFT, padx=(0,5))
        self._btn(btn_row, "Random Map", self.generate_random,
                  "#faf5ff", "#6b46c1").pack(side=tk.LEFT, padx=(0,5))
        self._btn(btn_row, "Clear Walls", self.clear_walls,
                  "#fff5f5", "#c53030").pack(side=tk.LEFT)

    def _editor_section(self, p):
        self._sec(p, "🖊️  Map Editor  (Click on Grid)")
        card = self._card(p)
        inner = tk.Frame(card, bg=COLORS["card_bg"], padx=12, pady=10)
        inner.pack(fill=tk.X)

        for val, label, hint in [
            ("wall",  "🧱  Place / Remove Wall",   "Click or drag to toggle walls"),
            ("start", "🟢  Move Start Node",        "Click empty cell to move Start"),
            ("goal",  "🎯  Move Goal Node",          "Click empty cell to move Goal"),
        ]:
            f = tk.Frame(inner, bg=COLORS["card_bg"])
            f.pack(fill=tk.X, pady=3)
            tk.Radiobutton(f, text=label, variable=self.edit_mode, value=val,
                           bg=COLORS["card_bg"], fg=COLORS["sidebar_fg"],
                           selectcolor="#bee3f8", activebackground=COLORS["card_bg"],
                           font=("Segoe UI", 10)).pack(anchor=tk.W)
            tk.Label(f, text=f"    ↳ {hint}", bg=COLORS["card_bg"], fg=COLORS["muted"],
                     font=("Segoe UI", 8)).pack(anchor=tk.W)

    def _algo_section(self, p):
        self._sec(p, "🧠  Algorithm & Heuristic")
        card = self._card(p)
        inner = tk.Frame(card, bg=COLORS["card_bg"], padx=12, pady=10)
        inner.pack(fill=tk.X)

        tk.Label(inner, text="Search Algorithm:", bg=COLORS["card_bg"],
                 fg=COLORS["sidebar_fg"], font=("Segoe UI", 10, "bold")).pack(anchor=tk.W)
        for val, desc in [
            ("A*",         "f(n) = g(n) + h(n)  —  Optimal & Complete"),
            ("Greedy BFS", "f(n) = h(n) only  —  Fast but not always optimal"),
        ]:
            f = tk.Frame(inner, bg=COLORS["card_bg"])
            f.pack(fill=tk.X, pady=3)
            tk.Radiobutton(f, text=val, variable=self.algorithm, value=val,
                           bg=COLORS["card_bg"], fg=COLORS["sidebar_fg"],
                           selectcolor="#c6f6d5", activebackground=COLORS["card_bg"],
                           font=("Segoe UI", 10, "bold")).pack(anchor=tk.W)
            tk.Label(f, text=f"    ↳ {desc}", bg=COLORS["card_bg"], fg=COLORS["muted"],
                     font=("Segoe UI", 8)).pack(anchor=tk.W)

        tk.Frame(inner, bg="#e2e8f0", height=1).pack(fill=tk.X, pady=8)

        tk.Label(inner, text="Heuristic Function:", bg=COLORS["card_bg"],
                 fg=COLORS["sidebar_fg"], font=("Segoe UI", 10, "bold")).pack(anchor=tk.W)
        for val, desc in [
            ("Manhattan", "|r1−r2| + |c1−c2|  —  Best for 4-direction"),
            ("Euclidean", "√((Δr)²+(Δc)²)  —  Best with diagonals"),
        ]:
            f = tk.Frame(inner, bg=COLORS["card_bg"])
            f.pack(fill=tk.X, pady=3)
            tk.Radiobutton(f, text=val, variable=self.heuristic, value=val,
                           bg=COLORS["card_bg"], fg=COLORS["sidebar_fg"],
                           selectcolor="#fefcbf", activebackground=COLORS["card_bg"],
                           font=("Segoe UI", 10, "bold")).pack(anchor=tk.W)
            tk.Label(f, text=f"    ↳ {desc}", bg=COLORS["card_bg"], fg=COLORS["muted"],
                     font=("Segoe UI", 8)).pack(anchor=tk.W)

        tk.Frame(inner, bg="#e2e8f0", height=1).pack(fill=tk.X, pady=8)
        f = tk.Frame(inner, bg=COLORS["card_bg"])
        f.pack(fill=tk.X)
        tk.Checkbutton(f, text="Allow Diagonal Movement", variable=self.diagonal,
                       bg=COLORS["card_bg"], fg=COLORS["sidebar_fg"],
                       selectcolor="#bee3f8", activebackground=COLORS["card_bg"],
                       font=("Segoe UI", 10)).pack(anchor=tk.W)
        tk.Label(f, text="    ↳ Enables 8-direction movement (adds diagonals)",
                 bg=COLORS["card_bg"], fg=COLORS["muted"],
                 font=("Segoe UI", 8)).pack(anchor=tk.W, pady=(0,2))

    def _dynamic_section(self, p):
        self._sec(p, "⚡  Dynamic Mode")
        card = self._card(p)
        inner = tk.Frame(card, bg=COLORS["card_bg"], padx=12, pady=10)
        inner.pack(fill=tk.X)

        f = tk.Frame(inner, bg=COLORS["card_bg"])
        f.pack(fill=tk.X)
        tk.Checkbutton(f, text="Enable Dynamic Obstacles", variable=self.dynamic_var,
                       bg=COLORS["card_bg"], fg=COLORS["sidebar_fg"],
                       selectcolor="#fed7d7", activebackground=COLORS["card_bg"],
                       font=("Segoe UI", 10, "bold")).pack(anchor=tk.W)
        tk.Label(f, text="    ↳ New walls spawn randomly while agent moves.\n"
                         "    ↳ Agent re-plans if its path is blocked.",
                 bg=COLORS["card_bg"], fg=COLORS["muted"],
                 font=("Segoe UI", 8), justify=tk.LEFT).pack(anchor=tk.W, pady=(0,8))

        for label, var, lo, hi, res, trough in [
            ("Spawn probability:", self.spawn_prob, 0.01, 0.3,  0.01, "#fed7d7"),
            ("Animation speed (ms):", self.speed_var, 20, 500, 20,  "#bee3f8"),
        ]:
            row = tk.Frame(inner, bg=COLORS["card_bg"])
            row.pack(fill=tk.X, pady=2)
            tk.Label(row, text=label, bg=COLORS["card_bg"], fg=COLORS["sidebar_fg"],
                     font=("Segoe UI", 9), anchor=tk.W, width=22).pack(side=tk.LEFT)
            tk.Scale(row, from_=lo, to=hi, resolution=res, orient=tk.HORIZONTAL,
                     variable=var, bg=COLORS["card_bg"], fg=COLORS["sidebar_fg"],
                     troughcolor=trough, highlightthickness=0,
                     length=100, font=("Segoe UI", 8)).pack(side=tk.LEFT)

    def _controls_section(self, p):
        self._sec(p, "▶  Controls")
        card = self._card(p)
        inner = tk.Frame(card, bg=COLORS["card_bg"], padx=12, pady=12)
        inner.pack(fill=tk.X)

        tk.Button(inner, text="▶   Run Search", command=self.run_search,
                  bg="#276749", fg="#ffffff", font=("Segoe UI", 12, "bold"),
                  relief=tk.FLAT, pady=10, cursor="hand2",
                  activebackground="#22543d", activeforeground="white"
                  ).pack(fill=tk.X, pady=(0,6))

        tk.Button(inner, text="⟳   Reset Visualization", command=self.reset_viz,
                  bg="#744210", fg="#fefcbf", font=("Segoe UI", 10),
                  relief=tk.FLAT, pady=7, cursor="hand2",
                  activebackground="#5f370e", activeforeground="white"
                  ).pack(fill=tk.X)

    def _metrics_section(self, p):
        self._sec(p, "📊  Live Metrics")
        card = self._card(p)
        inner = tk.Frame(card, bg=COLORS["card_bg"], padx=12, pady=10)
        inner.pack(fill=tk.X)

        for label, var, fg, bg in [
            ("Nodes Visited",  self.sv_visited,  "#2b6cb0", "#ebf8ff"),
            ("Path Length",    self.sv_path,     "#276749", "#f0fff4"),
            ("Compute Time",   self.sv_time,     "#744210", "#fffff0"),
            ("Re-plans Made",  self.sv_replans,  "#742a2a", "#fff5f5"),
        ]:
            row = tk.Frame(inner, bg=bg,
                           highlightbackground="#e2e8f0", highlightthickness=1)
            row.pack(fill=tk.X, pady=2)
            tk.Label(row, text=f"  {label}", bg=bg, fg="#4a5568",
                     font=("Segoe UI", 9), anchor=tk.W, width=16
                     ).pack(side=tk.LEFT, ipady=7)
            tk.Label(row, textvariable=var, bg=bg, fg=fg,
                     font=("Segoe UI", 11, "bold"), anchor=tk.E, width=8
                     ).pack(side=tk.RIGHT, ipady=7, padx=8)

    def _legend_section(self, p):
        self._sec(p, "🎨  Color Legend")
        card = self._card(p)
        inner = tk.Frame(card, bg=COLORS["card_bg"], padx=12, pady=10)
        inner.pack(fill=tk.X)

        for color, name in [
            (COLORS["start"],    "S  —  Start Node"),
            (COLORS["goal"],     "G  —  Goal Node"),
            (COLORS["agent"],    "●  —  Agent (moving)"),
            (COLORS["visited"],  "     Visited / Explored"),
            (COLORS["path"],     "     Final Path"),
            (COLORS["new_wall"], "     Newly Spawned Wall"),
            (COLORS["wall"],     "     Static Wall"),
            (COLORS["free"],     "     Free Cell"),
        ]:
            row = tk.Frame(inner, bg=COLORS["card_bg"])
            row.pack(fill=tk.X, pady=2)
            sw = tk.Frame(row, bg=color, width=22, height=22,
                          highlightbackground="#a0aec0", highlightthickness=1)
            sw.pack(side=tk.LEFT, padx=(0,10))
            sw.pack_propagate(False)
            tk.Label(row, text=name, bg=COLORS["card_bg"], fg=COLORS["sidebar_fg"],
                     font=("Segoe UI", 10)).pack(side=tk.LEFT, anchor=tk.W)

    def resize_grid(self):
        self.rows = self.rows_var.get()
        self.cols = self.cols_var.get()
        self.grid = [[0]*self.cols for _ in range(self.rows)]
        self.start = (1,1); self.goal = (self.rows-2, self.cols-2)
        self._clear_state(); self.draw_grid()
        self.sv_status.set(f"  Grid resized to {self.rows} × {self.cols}")

    def generate_random(self):
        self._clear_state()
        d = self.density_var.get()
        self.grid = [[0]*self.cols for _ in range(self.rows)]
        for r in range(self.rows):
            for c in range(self.cols):
                if (r,c) not in (self.start, self.goal) and random.random() < d:
                    self.grid[r][c] = 1
        self.draw_grid()
        self.sv_status.set("  Random map generated  —  press  ▶ Run Search")

    def clear_walls(self):
        self.grid = [[0]*self.cols for _ in range(self.rows)]
        self._clear_state(); self.draw_grid()
        self.sv_status.set("  All walls cleared")

    def _clear_state(self):
        self.is_moving = False; self.path = []; self.visited = []
        self.agent_pos = None; self.agent_step = 0; self.replan_count = 0
        self.sv_visited.set("—"); self.sv_path.set("—")
        self.sv_time.set("—"); self.sv_replans.set("—")

    def reset_viz(self):
        self._clear_state(); self.draw_grid()
        self.sv_status.set("  Visualization reset  —  ready to run")

    def _cell(self, x, y):
        c, r = x // CELL_SIZE, y // CELL_SIZE
        return (r, c) if 0 <= r < self.rows and 0 <= c < self.cols else None

    def on_click(self, event):
        if self.is_moving: return
        cell = self._cell(event.x, event.y)
        if not cell: return
        r, c = cell; mode = self.edit_mode.get()
        if mode == "wall":
            if (r,c) not in (self.start, self.goal):
                self.grid[r][c] = 0 if self.grid[r][c] == 1 else 1
        elif mode == "start":
            if (r,c) != self.goal and self.grid[r][c] != 1: self.start = (r,c)
        elif mode == "goal":
            if (r,c) != self.start and self.grid[r][c] != 1: self.goal = (r,c)
        self.path = []; self.visited = []; self.agent_pos = None
        self.draw_grid()

    def on_drag(self, event):
        if self.is_moving or self.edit_mode.get() != "wall": return
        cell = self._cell(event.x, event.y)
        if not cell: return
        r, c = cell
        if (r,c) not in (self.start, self.goal): self.grid[r][c] = 1
        self.draw_grid()

    def draw_grid(self):
        self.grid_canvas.delete("all")
        w = self.cols * CELL_SIZE; h = self.rows * CELL_SIZE
        self.grid_canvas.config(width=w, height=h)
        ps = set(self.path); vs = set(self.visited)

        for r in range(self.rows):
            for c in range(self.cols):
                x1 = c*CELL_SIZE+PAD; y1 = r*CELL_SIZE+PAD
                x2 = x1+CELL_SIZE-PAD*2; y2 = y1+CELL_SIZE-PAD*2
                nd = (r, c)
                if nd == self.start:         color = COLORS["start"]
                elif nd == self.goal:        color = COLORS["goal"]
                elif self.agent_pos == nd:   color = COLORS["agent"]
                elif self.grid[r][c] == 2:   color = COLORS["new_wall"]
                elif self.grid[r][c] == 1:   color = COLORS["wall"]
                elif nd in ps:               color = COLORS["path"]
                elif nd in vs:               color = COLORS["visited"]
                else:                        color = COLORS["free"]

                rad = 5
                pts = [x1+rad,y1, x2-rad,y1, x2,y1, x2,y1+rad,
                       x2,y2-rad, x2,y2, x2-rad,y2, x1+rad,y2,
                       x1,y2, x1,y2-rad, x1,y1+rad, x1,y1]
                self.grid_canvas.create_polygon(pts, fill=color, outline="", smooth=True)

                mx, my = (x1+x2)//2, (y1+y2)//2
                if nd == self.start:
                    self.grid_canvas.create_text(mx, my, text="S",
                        fill="#004433", font=("Segoe UI", 11, "bold"))
                elif nd == self.goal:
                    self.grid_canvas.create_text(mx, my, text="G",
                        fill="#4a0020", font=("Segoe UI", 11, "bold"))
                elif self.agent_pos == nd:
                    self.grid_canvas.create_oval(mx-8,my-8,mx+8,my+8,
                        fill="#f5c842", outline="#c09000", width=2)

    def run_search(self):
        if self.is_moving: return
        h_fn = manhattan if self.heuristic.get() == "Manhattan" else euclidean
        algo = self.algorithm.get(); diag = self.diagonal.get()
        t0 = time.time()
        fn = run_astar if algo == "A*" else run_greedy
        path, visited = fn(self.grid, self.rows, self.cols,
                           self.start, self.goal, h_fn, diag)
        elapsed = int((time.time()-t0)*1000)
        self.sv_visited.set(str(len(visited)))
        self.sv_path.set(str(len(path)))
        self.sv_time.set(f"{elapsed} ms")
        self.sv_replans.set("0")
        if not path:
            messagebox.showwarning("No Path",
                "No path found.\nTry removing walls or regenerating the map.")
            self.sv_status.set("  ✗  No path found — check your map"); return
        self.visited = visited; self.path = path
        self.agent_pos = self.start; self.agent_step = 0; self.replan_count = 0
        self.draw_grid()
        self.sv_status.set(
            f"  {algo}  →  path: {len(path)} steps  |  "
            f"explored: {len(visited)} nodes  |  {elapsed} ms")
        self.is_moving = True
        delay = self.speed_var.get()
        self.root.after(delay, self.step_dynamic if self.dynamic_var.get() else self.step_static)

    def step_static(self):
        if not self.is_moving: return
        if self.agent_step >= len(self.path)-1:
            self.agent_pos = self.goal; self.is_moving = False
            self.draw_grid(); self.sv_status.set("  ✅  Goal reached!"); return
        self.agent_step += 1; self.agent_pos = self.path[self.agent_step]
        self.draw_grid(); self.root.after(self.speed_var.get(), self.step_static)

    def step_dynamic(self):
        if not self.is_moving: return
        if self.agent_step >= len(self.path)-1:
            self.agent_pos = self.goal; self.is_moving = False; self.draw_grid()
            self.sv_status.set(f"  ✅  Goal reached!  |  Re-plans: {self.replan_count}"); return
        if random.random() < self.spawn_prob.get(): self._spawn()
        self.agent_step += 1; self.agent_pos = self.path[self.agent_step]
        self.draw_grid(); self.root.after(self.speed_var.get(), self.step_dynamic)

    def _spawn(self):
        free = [(r,c) for r in range(self.rows) for c in range(self.cols)
                if self.grid[r][c]==0 and (r,c) not in (self.start, self.goal, self.agent_pos)]
        if not free: return
        wr, wc = random.choice(free)
        ahead = set(self.path[self.agent_step:])
        self.grid[wr][wc] = 1
        if (wr,wc) not in ahead: return
        self.grid[wr][wc] = 2
        h_fn = manhattan if self.heuristic.get() == "Manhattan" else euclidean
        fn = run_astar if self.algorithm.get() == "A*" else run_greedy
        new_path, new_vis = fn(self.grid, self.rows, self.cols,
                               self.agent_pos, self.goal, h_fn, self.diagonal.get())
        self.replan_count += 1; self.sv_replans.set(str(self.replan_count))
        if not new_path:
            self.grid[wr][wc] = 1; self.is_moving = False
            self.sv_status.set("  ✗  All paths blocked — agent is stuck!")
            messagebox.showwarning("Blocked", "New wall blocked all routes."); return
        self.grid[wr][wc] = 1
        self.path = new_path; self.visited = new_vis; self.agent_step = 0
        self.sv_visited.set(str(len(new_vis))); self.sv_path.set(str(len(new_path)))
        self.sv_status.set(
            f"  ⚡ Re-plan #{self.replan_count} from {self.agent_pos}  →  "
            f"new path: {len(new_path)} steps")


def main():
    root = tk.Tk()
    root.configure(bg=COLORS["bg"])
    PathfinderApp(root)
    root.mainloop()

main()