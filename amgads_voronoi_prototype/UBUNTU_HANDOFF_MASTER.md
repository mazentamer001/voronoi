# MASTER TECHNICAL HANDOFF — 2D Voronoi Global Path Planner (Windows → Ubuntu Continuation)

> **Purpose:** Complete, self-contained technical handoff so a new Antigravity session on **Ubuntu** can continue seamlessly with zero lost context, zero re-derivation, and exact fidelity to the user's codebase, dataset, mentor constraints, and incremental learning workflow.

---

## 1. Project Identity, Mission & Strict Scope Boundaries
* **Team / Competition:** ASURT Formula Student AI / Driverless (Trackdrive discipline, 10 laps).
* **Goal:** Architect, benchmark, and implement a **Global Path Planner** using **2D Voronoi** as the core centerline skeleton engine.
* **Strict Pipeline Boundaries (DO NOT VIOLATE):**
  * **Starts strictly AFTER SLAM:** Consumes the closed-loop cone map (`[x, y, color]`, optional SLAM confidence) + optional Lap-1 driven poses (`lap1_poses`) and `ego_pose [x, y, yaw]` at loop closure.
  * **Ends at Trajectory Latch/Export:** Outputs an immutable closed-loop global trajectory `[s, x, y, psi, kappa, vx, ax]` (+ optional emergency stop profile) for the downstream Laps 2–10 controller.
  * **Strictly OUT OF SCOPE:** Do NOT put Perception CNNs, LiDAR clustering, Kalman/GraphSLAM solvers, or 50 Hz steering/throttle actuator controllers inside the planner architecture or code.

---

## 2. Ubuntu Migration Checklist & Environment Setup

### 2.1 Folders to Copy from Windows → Ubuntu
Copy these two folders from Windows `D:\Racing team\classical planning\Voronio planning\` to your Ubuntu workspace (e.g., `~/fsai_voronoi/`):
1. **`Implelmenting_the_unified_planner/`** — contains:
   * `voronoi_prototype/` (active Python codebase, docs, preview PNGs, and this handoff file)
   * `inputs/inputs/inputs/` (senior's 958-track JSON benchmark dataset; `inputs.zip` also exists if easier to transfer and unzip on Ubuntu)
2. **`PAPERS TRAIIL2/`** — contains the 3 core PDFs + `EXTRACT_DIGRAMS/` (all verified `.drawio` / `.pdf` diagrams, `FUNCTION_EXPLANATIONS.md`, `VORONOI_STUDY_SHEET.md`).

### 2.2 Path Fix Required on Ubuntu
* **`voronoi_prototype/test_phase_a.py` (line 10):** Currently hardcodes Windows path:
  ```python
  INPUTS_ROOT = Path(r"D:\Racing team\classical planning\Voronio planning\Implelmenting_the_unified_planner\inputs\inputs\inputs")
  ```
  Replace with a portable relative path (e.g., `Path(__file__).resolve().parent.parent / "inputs" / "inputs" / "inputs"`) or env var `VORONOI_INPUTS_ROOT`.

### 2.3 Python & Ubuntu Dependencies
* **Active Phase A & B dependencies (tested on Python 3.14; works on Ubuntu Python 3.10+):**
  ```bash
  python3 -m venv .venv && source .venv/bin/activate
  pip install numpy scipy matplotlib pytest
  ```
* **Future Phase C–E dependencies (when integrating TUM `tph`):**
  ```bash
  pip install trajectory-planning-helpers quadprog
  # Note: quadprog builds Cython extensions on Ubuntu -> ensure `sudo apt install build-essential python3-dev`
  ```
* **Matplotlib on Ubuntu:** Use `matplotlib.use("Agg")` in batch/headless benchmark scripts; for interactive zooming on Ubuntu desktop/X11/Wayland ensure `python3-tk` or `PyQt5` is installed.
* **Delete Windows `__pycache__/`** after copying to Ubuntu (`find . -name "__pycache__" -exec rm -rf {} +`).

---

## 3. Verified Literature & Reference Set (3 Papers + 1 Repo)

### 3.1 Excluded / Deferred Sources (Do NOT Re-Add for v1)
* **AMZ Driverless IROS 2020 (`andresen2020.pdf`):** Excluded — local 15 m Lap-1 Autocross planner + SLAM only; does not specify AMZ's global Trackdrive optimizer.
* **FaSTTUBe Repo 2 (`papalotis/ft-fsd-path-planning`):** Excluded — local 20 m receding-horizon MPC planner with no global loop optimization or velocity profiler.
* **eForce Prague Thesis (Horáček, 2022):** Deferred to v2 (optional reference if upgrading from Min-Curvature QP to Minimum-Time NLP).

### 3.2 Kept Sources & Exact Verified Extractions
All diagrams and 1-to-1 box explanations live in `PAPERS TRAIIL2/EXTRACT_DIGRAMS/`:
* `00_UNIFIED_VORONOI_GLOBAL_PLANNER.{pdf,drawio}` — Unified 5-phase candidate blueprint
* `01_starkstrom_augsburg_clc.{pdf,drawio}` — Paper 1
* `02_ka_raceing_2022_planning.{pdf,drawio}` — Paper 2 (Sec. VI only)
* `03_tum_heilmeier_2019_paper.{pdf,drawio}` — Paper 3
* `04_repo1_tum_trajectory_planning_helpers.{pdf,drawio}` — Companion Repo 1 (`tph`)
* `FUNCTION_EXPLANATIONS.md` (1-to-1 with Diagrams 1–4, cleaned of AMZ/FaSTTUBe) & `VORONOI_STUDY_SHEET.md`

#### Paper 1 — StarkStrom Augsburg CLC (Ivanov & Markgraf, 2024, `2405.16369v1.pdf`)
* **Status:** User completed full audit & notes.
* **What it actually is:** Color-blind backtracking DFS (`EPP`, `it_max = 2500`, warmstarted across Lap-1 20 Hz updates) + greedy heuristics (`NVD`, `LRD`) + online fixed/mutable width matching + 2-layer `RankNet` MLP (8 geometric variance features).
* **Why we do NOT use its engine:** Exponential worst-case DFS (`O(|V|!)`, `< 100 m` depth without warmstarting) + requires ML training data (270k labeled lanes). 2D Voronoi computes the whole ~350 m track in one shot in `O(N log N)` (~1–2 ms) with zero ML training and directly yields centerline + clearances.
* **What we EXTRACTED (experimentally verified on 9 official FSD tracks — 0% ground-truth violations):**
  1. **Color-blind philosophy (Sec. III-A):** Long-range cone colors fail and wrong colors are spatially correlated → never hard-require cone color; treat color only as a **soft confidence/cost weight**.
  2. **4 Hard Geometric Soundness Rules (Sec. IV-A, VI Eq. 6, VIII-C):**
     * `d_max = 5.5 m` — max same-boundary cone spacing (FSD rulebook `5.0 m` + `0.5 m` SLAM noise buffer).
     * `w_min = 2.5 m`, `w_max = 6.5 m` — valid track width (`C_width`, rulebook min `3.0 m` widened for noise).
     * `phi_max = 90°` — max turn angle between consecutive boundary segments (`C_seg`).
     * `C_poly` — driving-lane polygon must be simple (no self-intersection / figure-8 crossing).
  3. **Start-anchor backup (Sec. IV-C):** `r_start = 2.0 m` around `car_pose`, `bearing > 0` = left, `bearing < 0` = right.
  4. **Closed-loop seam validation (Sec. IV-E):** Verify the start/finish closing segment passes all 4 geometric rules too.
  5. **Loop ranking intuition (Sec. VII):** Between competing loops, the true track is **longest** with **lowest variance** in width, spacing, and turn angles.
  6. **Critical warning (Fig. 3b):** Inside-track ghost cones split triangulation (Delaunay/Voronoi) edges and punch holes in the centerline — must be handled explicitly.

#### Paper 2 — KA-RaceIng (Alvarez et al., 2022, `KA-RaceIng_Alvarez_2022_arXiv2210.10933.pdf`, Sec. VI & Fig. 2 ONLY)
* **User Study Status:** **NOT yet audited/locked by user** (user only read a 30-second intro and intentionally paused reading to focus on getting a working Phase A + B Voronoi path first; treat as a candidate reference only until user reviews it).
* **Agent-extracted reference notes:**
  * Ran **LiDAR-only** in 2021 competitions (`< 1%` perception FP, `< 15 cm` GraphSLAM RMSE).
  * Divide-and-Conquer **Delaunay triangulation** (exact mathematical dual of 2D Voronoi) → triangle filtering/sorting → cross-edge midpoints → smoothing → fast custom **TDMA** parametric cubic spline (`s, psi, kappa`).
  * **Parallel `Race line` (Heilmeier min-curvature QP, `> 10%` lap-time gain on narrow FSD tracks) + `Middle path` safety fallback (Fig. 2)** so control always has a valid path if QP fails or lags.
  * **Aero G-G-S velocity profiler** (tire friction, aero drag & downforce/lift, 80 kW power limit; achieved `> 70 km/h`, `1.6 g`).

#### Paper 3 + Repo 1 — TUM FTM Heilmeier et al. (2019/2020, `heilmeier2019.pdf`) + `TUMFTM/trajectory_planning_helpers` (`tph`)
* **User Study Status:** **NOT yet studied/locked by user** (deferred until AFTER Phase A & B produce a working Voronoi path; treat `tph` as a candidate downstream back-end, NOT a locked decision until user audits & benchmarks it).
* **Exact Phase B → Phase C Handoff Format Expected by `tph` (kept in mind so Phase B stays compatible):**
  * Unclosed periodic `np.ndarray` of shape **`[M, 4]`** = **`[x, y, w_tr_right, w_tr_left]`** (meters, ordered in driving direction, without duplicating row 0 at the end).
* **Agent-extracted `tph` reference pipeline for future Phases C–E (do NOT jump here until Phase A + B work):**
  1. `import_veh_dyn_info` (`ggv.csv`, `ax_max_machines.csv`).
  2. `interp_track(track, stepsize=ds_prep)` (`0.5–1.0 m`) → `spline_approximation(k_reg=3, s_reg=10, stepsize_reg=ds_opt)` (`0.3–0.5 m` for FS-AI) with **signed track-width compensation** (`w_r += side * d`, `w_l -= side * d` via `side_of_line`).
  3. `calc_splines(path_cl, use_dist_scaling=True)` → `coeffs_x, coeffs_y, M [4N,4N], normvec [N,2]`.
  4. **Gates:** `check_normals_crossing(track_reg, normvec, horizon=10) == False` (Fig. 18 hairpin normal crossing check; if True, raise `s_reg` to pull refline inward) AND pinch guard `all(-(w_r - w_veh/2) <= (w_l - w_veh/2))`.
  5. `iqp_handler` / `opt_min_curv`: Exact squared-curvature QP (`-2 x' x'' y' y''` term, steering limit `|kappa_ref + E_k alpha| <= kappa_bound`, damped early iterations `1/3, 2/3, 1.0` until `iter >= 3` and `dkappa_max <= 0.005–0.01 rad/m`).
  6. `create_raceline` + `calc_head_curv_an` → `calc_vel_profile(..., closed=True)` (2-lap concatenated forward motor+tire-drag & backward braking+drag solver on Aero GGV) → `calc_ax_profile` (`ax_i = (v_{i+1}^2 - v_i^2)/(2 l_i)`) + `calc_t_profile`.
  7. Optional GPS-trace clearing concept from Sec. 3.3 (inspired `clear_driven_corridor`) + parallel emergency-stop profile from Sec. 3.6.

---

## 4. Senior's Benchmark Dataset — Exact Schema & Empirical Findings
Location: `inputs/inputs/inputs/` (**958 total JSON tracks**)

| Folder | Files | Exact Keys | Color Values Observed | Empirical Behavior Discovered |
| --- | :---: | --- | --- | --- |
| `JSON/train/` | 142 | `x, y, color` | `blue, yellow, orange_big` | Clean tracks (e.g. `track (1).json` = 470 cones, `track (102).json` = 728 cones); 3 files lack `orange_big`. |
| `noisy_inputs/noise_in_position/` | 136 | `x, y, color` | `blue, yellow, orange_big` | Jittered cone positions; occasional cone spacing pushed slightly `> 5.5 m`. |
| `noisy_inputs/missing_colors/` | 136 | `x, y, color` | `blue, yellow, orange_big, unknown` | Tests `unknown` color resilience. |
| `noisy_inputs/missing_cones/` | 136 | `x, y, color` | `blue, yellow, orange_big` | Missing boundary sections create `> 5.5 m` gaps that snap track into 2–5 disconnected islands (e.g., `track (1).json` splits into islands `[92, 88, 72, 64, 46]`). |
| `noisy_inputs/ghost_cones/` | 136 | `x, y, color` | `blue, yellow, orange_big` | **CRITICAL FINDING:** Ghosts are NOT far away and NOT duplicates! On `track (108).json` (295 cones): `0.0–0.5 m`: 4 cones (2 pairs); `0.5–1.0 m`: 19; `1.0–1.5 m`: 43; `1.5–2.5 m`: 54; `2.5–5.5 m`: 175; `> 5.5 m`: **0 cones**. Ghosts sit **`0.5–4.0 m`** from track (both inside the lane and just outside boundaries). |
| `noisy_inputs/swapped_colors/` | 136 | `x, y, color` | `blue, yellow, orange_big` | Random `blue ↔ yellow` flips → **proves hard color filtering WILL FAIL; color must be a soft weight only!** |
| `noisy_inputs/combinations/` | 136 | `x, y, color` | `blue, yellow, unknown` (some have `orange_big`, some don't!) | Mix of all noise modes; `track (121).json` has an 8-cone hairpin tip separated by missing cones. |

**Key Architectural Consequence of the Dataset:**
* **NO `lap1_poses` and NO `ego_pose` exist in these 958 JSON files!**
* Therefore, **Phase A & B MUST work in Cones-Only Mode** (`ego_pose=None`, `lap1_poses=None`) on the 958 JSONs, while supporting **`lap1_poses` + `ego_pose` as optional live upgrades** when plugged into `Simulation-27`.

---

## 5. Current Codebase State (`voronoi_prototype/`)

### 5.1 File Inventory
* **`io_utils.py`** — `load_track_json(json_path) -> (cones_xy [N,2], cones_color [N])` + `plot_phase_a_result(...)` (side-by-side raw vs. cleaned cones + dropped outliers + green `start_anchor` star).
* **`phase_a.py` (164 lines)** — **LOCKED & VERIFIED Function 1 ONLY:** `filter_cone_map_and_anchors(...) -> PhaseAResult`.
  * **Exact implementation (matches user's own spec line-for-line):**
    1. Sanitize `NaN`/`Inf` & handle `N == 0` / `N == 1`.
    2. Build `cKDTree(cones_xy)` and deduplicate clusters within **`d_merge = 0.5 m`** using **explicit stack DFS** (`query_ball_point`), averaging `(x, y)` and resolving color via `_resolve_cluster_color` (`orange_big` priority → ignore `unknown` → majority vote among known colors → `'unknown'` only if all unknown).
    3. Build a second `cKDTree(dedup_xy)`, query `k = 2`, drop isolated stray ghosts with `nearest_dist > d_max (5.5 m)`. Optional island filter `min_island_size` (currently defaulted to **`1`** — off by default, see Section 5.2).
    4. Lock `start_anchor`: priority **`ego_pose [x, y, yaw]` → `orange_big` centroid `[x, y, nan]` → `None`**, recording `anchor_source`.
* **`test_phase_a.py`** — Runs Function 1 on clean `track (1).json` and `ghost_cones/track (1).json` and saves PNG previews.
* **`docs/PHASE_A_FUNC1_DOCS.md`** — Function 1 engineering documentation (note: still references `min_island_size = 10` before the final `min_island_size = 1` adjustment — update if desired).
* **`docs/images/`** — Contains all verified visual runs (`bug_before_after_missing_cones_track1.png`, `demo_clear_driven_corridor.png`, `run1_clean.png`..`run4_combinations.png`, `run_showcase_phase_a.png`, `run_showcase_phase_a_fixed.png`, `run_missing_cones_track1_fixed.png`).

### 5.2 Complete Function 1 Benchmark & Bug-Fix History (958 Tracks)
1. **Iteration 1 (`keep_largest_island=True` at `d_max=5.5 m`):**
   * **Catastrophic bug caught by 958-track benchmark:** `missing_cones` dropped to **61.7% kept** (94/136 tracks lost `> 20` real cones; `missing_cones/track (1).json` split into 5 pieces `[92, 88, 72, 64, 46]` and deleted **320 / 412** real cones = 78% of the track!). `noise_in_position` broke 20/136 tracks; `combinations` broke 51/136 tracks.
2. **Iteration 2 (`min_island_size=10`):**
   * Jumped `missing_cones` kept % from `61.7%` → **`98.37%`**, `noise_in_position` `94.0%` → **`99.85%`**, `combinations` `80.2%` → **`98.75%`**, `missing_colors` & `swapped_colors` **`100.00%`**.
   * **Second bug caught by visual inspection of `combinations/track (121).json` (`run_showcase_phase_a.png`):** An **8-cone real hairpin tip** separated by a `> 5.5 m` missing-cone gap was still deleted because `8 < 10`.
3. **Iteration 3 — Current Locked Default (`min_island_size=1`):**
   * Restored **100% of real hairpin cones** (`combinations/track (121).json`: `263 → 259` kept, `4` dups merged, `0` real cones dropped; `missing_cones/track (1).json`: `412 → 412` kept).
   * Runtime: `~24–31 ms` including JSON disk load (`~1–2 ms` pure algorithm), `0` crashes across all 958 tracks.

### 5.3 Validated Prototype Experiment: `clear_driven_corridor` (Reverted — Save for Live Simulator Stage)
* Temporarily prototyped `clear_driven_corridor(clean_xy, clean_color, lap1_poses, r_car=1.0, d_outer=4.5)` on `ghost_cones/track (1).json` using a simulated Lap-1 centerline from clean `track (1).json`:
  * **Result (`docs/images/demo_clear_driven_corridor.png`):** Deleted **`34` inside-track ghosts (`< 1.0 m`)** + **`42` outside ghosts (`> 4.5 m`)** = **`76 / 117` (`65%`) ghosts wiped out** with **ZERO real boundary cones lost**, and produced clean color-blind side tags (`LEFT=258, RIGHT=250, UNSURE=0`) via 2D cross product `t_x * v_y - t_y * v_x`.
* Per user's request (`"remove the code"`), removed from `phase_a.py` and deleted `test_corridor_demo.py` so the active prototype stays clean and focused on **Cones-Only Phase A & B** first (re-introduce `clear_driven_corridor` when integrating with `Simulation-27`'s `/odom`).

---

## 6. Team Simulator Integration Contract (`asurt-fsai/Simulation-27`)
Verified directly from `https://github.com/asurt-fsai/Simulation-27` (`README.md` and `ROS_TOPICS.md`, Release `v0.1.70-flat`, CARLA + ROS 2 on Ubuntu 22.04):
* **Map import:** Built-in **Cone Track Importer** accepts CSV/JSON tracks directly on `FlatAsphalt`.
* **Exact ROS 2 Inputs for Global Planner:**
  * `/map/global_cones` (`asurt_msgs/msg/LandmarkArray`, frame `map`) — published by **FakeMAP** (instant full map for testing), **FakeSLAM** (incremental 4.5 m discovery + tunable noise), or **FS-System-26 Cone Mapper**.
  * `/odom` (`nav_msgs/msg/Odometry`) — provides `ego_pose` and lets the node record `lap1_poses` during Lap 1.
* **Built-in Lap-1 & Controller Stack:**
  * Lap 1: **Deep Learning Cone Planner** (`/planning/deep_learning/path`).
  * Laps 2–10 Controllers: **Adaptive Pure Pursuit** / **Simple Pure Pursuit** subscribe directly to the registered planner's `nav_msgs/msg/Path` in frame `map` (e.g., `/planning/voronoi/path` or proposed shared `/planning/path`).
* **Architectural Rule:** Keep `phase_a.py`, `phase_b.py`, `phase_c_d_e.py` **100% pure Python/NumPy/SciPy (zero ROS imports)**. Add a thin `rclpy` wrapper node ONLY after Phase A–E pass offline benchmarks.

---

## 7. Mentor Feedback & User's Exact Working Style (CRITICAL FOR NEW AGENT)

### 7.1 Mentor's Engineering Standard
* User's planning mentor rightly warned against blindly gluing 3 papers into a "Frankenstein" architecture on paper without proving each block works on team data.
* **Required Approach:** Data-driven, benchmark-backed architecture — run every stage across the senior's 7 JSON suites (`958` tracks), measure exact pass/fail numbers, inspect failure plots visually, and keep/tune a rule **only** when it measurably fixes a real failure mode. Be 100% honest when something doesn't work or breaks an edge case!

### 7.2 User's Preferred Collaboration Rhythm (STRICTLY FOLLOW)
1. **One function at a time — NEVER dump the whole pipeline at once.**
2. **User explains their understanding/spec of the function FIRST** → Agent critiques it honestly, points out ALL edge cases & traps → Agent codes **only that function** cleanly → Agent runs visual + batch tests on the senior's JSON tracks → User visually reviews the plots (and often annotates zoomed regions!) → Document the function in `docs/` before moving to the next function.
3. **Keep explanations concise, visual, and jargon-free** — avoid overwhelming menus of 5 options; give 1 clear recommendation when user feels stuck.

---

## 8. Exact Next Step & Technical Roadmap (Start Here on Ubuntu!)

### Immediate Next Task: Phase B — Function 2 (`build_2d_voronoi_graph`)
**Wait for the user to send their understanding/spec of Function 2 first** (or prompt them gently to send their bullet-point spec for `build_2d_voronoi_graph`).

**Known Technical Traps & Design Details to Watch For in Function 2 (`phase_b.py`):**
1. **`scipy.spatial.Voronoi(clean_xy)` mechanics:**
   * `vor.ridge_vertices`: pairs `(v1, v2)` of Voronoi vertex indices (`-1` means infinite outer ray → **drop**).
   * `vor.ridge_points`: pairs `(c_i, c_j)` of the 2 generating cone indices for each ridge.
   * Generating-cone distance: `d = ||clean_xy[c_i] - clean_xy[c_j]||_2`.
   * Width gate (`C_width`, StarkStrom Sec. VI): keep ridges where `w_min <= d <= w_max` (`[2.5, 6.5] m`).
2. **CRITICAL TRAP — Sideways Same-Side Ridges:**
   * Consecutive **same-side** cones (e.g., Blue #1 and Blue #2 on a straight) are *also* spaced `3.0–5.0 m` apart, so their sideways Voronoi ridges **PASS `[2.5, 6.5] m`**!
   * **How to handle without breaking `swapped_colors` or `missing_colors`:**
     * Assign a **soft ridge weight/penalty** (NOT a hard delete!): `blue–yellow` = low cost (preferred), `unknown`/`orange_big` = neutral, `blue–blue`/`yellow–yellow` = high penalty.
     * Combine with **ridge midpoint / length sanity** and **Function 3's iterative degree-1 dead-end spur pruning** (sideways ridges shoot out into open space and terminate in degree-1 dead ends!).
3. **CRITICAL TRAP — Inside-Track Ghost Cones (`ghost_cones` suite):**
   * An inside-track ghost cone sitting `1.8 m` from both boundaries breaks a `3.6 m` centerline ridge into two `< 2.5 m` ridges, punching a **hole** in the Voronoi graph if `w_min = 2.5 m` is applied rigidly without recovery.
   * **Test empirically first!** Plot raw kept Voronoi ridges on `JSON/train/track (1).json`, `ghost_cones/track (108).json`, `missing_cones/track (1).json`, `missing_colors/track (108).json`, `swapped_colors/track (1).json`, and `combinations/track (121).json` so the user can **see** the exact failure modes before deciding on recovery logic (e.g., lower `w_min` fallback, Delaunay/ridge bridging across short gaps, or soft-cost shortest cycle).
4. **Vertex clearance radius:** Store `clearance_r[v] = min_dist(vor.vertices[v], clean_xy)` (distance to nearest cone = exact inscribed circle radius at each Voronoi vertex) so Function 3 can directly construct `[x, y, w_tr_right, w_tr_left]`.

### Full Remaining Roadmap (In Order)
1. **Function 2 (`phase_b.py`):** `build_2d_voronoi_graph` → visual plots + batch diagnostics across all 7 JSON suites + doc file.
2. **Function 3 (`phase_b.py`):** `extract_closed_center_and_widths` (degree-1 spur pruning, dominant smooth closed-cycle extraction, start/direction alignment, `[x, y, w_tr_right, w_tr_left]` output) + **Gate `4b`** (`C_seg <= 90°`, `C_poly` non-self-intersecting, `C_width`, closed seam check, low-variance loop selection).
3. **Full 958-Track Phase A + B Benchmark:** Measure exact pass rates across all 7 suites (`JSON/train` + 6 noisy suites), fix measured failure modes, and freeze mentor-ready Phase A + B architecture diagram.
4. **Phases C, D, E (`tph` Integration):** Wire `[x, y, w_tr_right, w_tr_left]` into `tph` (`interp_track` → `spline_approximation` → `calc_splines` → `check_normals_crossing` → `iqp_handler`/`opt_min_curv` → `calc_vel_profile` closed 2-lap Aero GGV → `calc_ax_profile`/`calc_t_profile`) + Gate `8b` Middle-Path fallback (KA-RaceIng Fig. 2).
5. **Live `Simulation-27` ROS 2 Node (Ubuntu 22.04):** Thin `rclpy` wrapper subscribing to `/map/global_cones` & `/odom` (re-enabling `clear_driven_corridor` + `LEFT/RIGHT/UNSURE` breadcrumb tagging with real `lap1_poses`), publishing `/planning/voronoi/path` (`nav_msgs/msg/Path`, frame `map`) to Adaptive Pure Pursuit.

---

## 9. Copy-Paste First Prompt for the New Ubuntu Antigravity Chat
```text
Read `UBUNTU_HANDOFF_MASTER.md` inside `voronoi_prototype/` carefully before doing anything.
Follow Section 7.2 strictly (one function at a time; let me explain my spec first, critique edge cases honestly, then code & benchmark on our JSON tracks).
First, update the hardcoded Windows `INPUTS_ROOT` path in `test_phase_a.py` to work on Ubuntu and verify `test_phase_a.py` runs cleanly here. Then stop and wait for my spec for Function 2 (`build_2d_voronoi_graph`).
```
