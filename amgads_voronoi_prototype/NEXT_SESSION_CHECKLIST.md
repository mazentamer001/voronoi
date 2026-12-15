# Next Session Checklist — 2D Voronoi Global Path Planner

## Current Status (End of Session)
* **Ubuntu Workspace:** `/home/amgad/FS-AI/voronio planner/Implelmenting_the_unified_planner/voronoi_prototype/`
* **CARLA Simulator (`Simulation-27` `v0.1.83-flat`):** Installed in `~/.local/share/asurt`, verified running on NVIDIA Quadro T1000 (`on-demand` PRIME), JSON tracks bundled in `~/.local/share/asurt/workspace/Assets/Maps/JSON/`.
* **Function 1 (`phase_a.py` — `filter_cone_map_and_anchors`):** LOCKED (`min_island_size=1`).
* **Function 3 (`phase_b.py` — `build_2d_voronoi_graph`):** LOCKED (`w_min=1.0, w_max=8.0, r_max=4.5`, nominal `[2.5, 6.5] m`, soft color + width penalty). Docs: `docs/PHASE_B_FUNC3_DOCS.md`.
* **Function 4 (`phase_b.py` — `extract_closed_center_and_widths` + Gate `4b`):** PROTOTYPE (wrapped in `# === BEGIN FUNC4 PROTOTYPE ===` ... `# === END FUNC4 PROTOTYPE ===`, revertible in one shot). Docs: `docs/PHASE_B_FUNC4_DOCS.md` + `TO BE STUDIED` notes 1–7 in `PAPERS TRAIIL2/EXTRACT_DIGRAMS/EL BTA3 EL HOWA HELW ISA YA RAB YA3NY.txt`.
* **Function 5 (`phase_c.py` — `interp_and_smooth_reftrack`):** PROTOTYPE (periodic cubic B-spline smoothing + signed width compensation, revertible as one file).

---

## Known Weak Points to Solve
1. **Missing cones:** Gaps `> 15–22 m` (4+ missing cones in a row) or missing sections ending in small triangles (e.g., `combinations/track (90).json`) still fail to close in ~12% of `missing_cones` / `combinations` tracks.
2. **Inside-track ghost cones causing `> 90°` spikes:** `clear_driven_corridor` handles these live after Lap 1, **but** we also want a **Cones-Only** solution (works even on FakeMAP at `t = 0` or static JSONs without Lap-1 poses).

---

## Ordered Plan for Next Session
1. **Review Function 4 & Function 5 prototypes together:**
   * Walk through the `TO BE STUDIED` notes (1–7) in `EL BTA3 EL HOWA HELW ISA YA RAB YA3NY.txt` and decide what to keep, simplify, or revert.
   * Fix the 2 known Function 4 prototype regressions before locking: remove the `already_closed_main` bridge-skip guard (which dropped `noise_in_position` from `95.6%` to `83.8%`) and speed up `_prune_local_detours` (skip clean straights so runtime returns from `~800 ms` back to `< 50 ms`).
2. **Connect `Simulation-27` (CARLA) to the Voronoi planner:**
   * Build the thin ROS 2 wrapper node (`/map/global_cones`, `/odom`, `/sim/feedback/lap_count` → `/planning/voronoi/path`) and test driving laps on `FlatAsphalt` with **FakeMAP** + **Pure Pursuit / Stanley Autonomous**.
3. **Implement `clear_driven_corridor` (Function 2) live & measure effectiveness:**
   * Record Lap-1 `/odom` (or `/slam/path`) during Lap 1 and benchmark before vs. after ghost rejection + `LEFT/RIGHT` tagging.
4. **Solve both Cones-Only weak points:**
   * Design & benchmark Cones-Only solutions for (a) long missing-cone gaps and (b) inside-track ghost spikes across all 958 tracks.
