"""Batch-run the Voronoi global planner on tracks i..j in a folder and browse interactively.

Usage:
    # Run tracks 1 to 20 in missing_cones and flip through with Left / Right arrow keys:
    python view_tracks.py maps/noisy_inputs/missing_cones 1 20

    # Run tracks 10 to 25 in ghost_cones:
    python view_tracks.py maps/noisy_inputs/ghost_cones 10 25

    # Run interactively (prompts you to pick a folder and i..j):
    python view_tracks.py

    # Optional flags:
    python view_tracks.py maps/noisy_inputs/combinations 1 15 --no-color
    python view_tracks.py maps/noisy_inputs/ghost_cones 1 15 --strict-colors
    python view_tracks.py maps/JSON/train 1 20 --no-show   # summary only, no window

Controls in the plot window:
    Right Arrow / d / n / Space : next track
    Left  Arrow / a / p         : previous track
    Home / End                  : first / last track
    s                           : toggle B-spline smoothed vs raw Voronoi centerline
    b                           : toggle reconstructed left/right track boundaries
    g                           : toggle gray Voronoi corridor ridges
    o                           : jump to next OPEN or big-jump (>10 m) track
    r                           : reset zoom/pan
    q / Esc                     : quit
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np

from clean_cones import DIST_TOL, OUTLIER_RADIUS
from densify_boundaries import MAX_GAP, MAX_WRAP_GAP
from run_extract_loop import plot_pipeline_result, run_pipeline

_NUM_PAREN_RE = re.compile(r"\((\d+)\)")
_NUM_ANY_RE = re.compile(r"(\d+)")


def _extract_track_num(path: Path) -> int | None:
    """Extract track number from filenames like ``track (13).json`` or ``track_13.json``."""
    m = _NUM_PAREN_RE.search(path.stem)
    if m:
        return int(m.group(1))
    matches = _NUM_ANY_RE.findall(path.stem)
    return int(matches[-1]) if matches else None


def find_tracks_in_range(folder: str | Path, start_i: int | None, end_j: int | None) -> list[tuple[int, Path]]:
    """Return sorted ``(track_num, path)`` pairs in ``folder`` for track numbers ``start_i..end_j``.

    If filenames contain track numbers (e.g. ``track (1).json`` .. ``track (136).json``),
    filters inclusively by track number ``start_i <= num <= end_j``.
    Otherwise falls back to 1-based positional slicing of sorted ``*.json`` files.
    """
    root = Path(folder)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Folder not found: {root}")

    json_files = sorted(root.glob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"No .json files found in {root}")

    numbered = []
    for f in json_files:
        num = _extract_track_num(f)
        if num is not None:
            numbered.append((num, f))

    if numbered:
        numbered.sort(key=lambda item: (item[0], item[1].name))
        lo = start_i if start_i is not None else numbered[0][0]
        hi = end_j if end_j is not None else numbered[-1][0]
        if lo > hi:
            lo, hi = hi, lo
        selected = [(num, f) for num, f in numbered if lo <= num <= hi]
        if not selected:
            avail_min, avail_max = numbered[0][0], numbered[-1][0]
            raise ValueError(
                f"No tracks numbered {lo}..{hi} in {root} (available range: {avail_min}..{avail_max})"
            )
        return selected

    # Fallback: 1-based indexing for non-numbered JSON files
    lo = max(1, start_i) if start_i is not None else 1
    hi = min(len(json_files), end_j) if end_j is not None else len(json_files)
    if lo > hi:
        lo, hi = hi, lo
    return [(k, json_files[k - 1]) for k in range(lo, hi + 1)]


def _compute_loop_stats(p) -> tuple[float, float, float]:
    """Return ``(total_len, max_step, end_gap)`` in metres."""
    loop = p.loop
    if len(loop) < 2:
        return 0.0, 0.0, 0.0
    seg_lens = np.linalg.norm(np.diff(loop, axis=0), axis=1)
    end_gap = float(np.linalg.norm(loop[-1] - loop[0]))
    total_len = float(seg_lens.sum()) + (end_gap if p.closed else 0.0)
    max_step = float(max(seg_lens.max(), end_gap if p.closed else 0.0))
    return total_len, max_step, end_gap


def _prompt_interactive() -> tuple[str, int, int]:
    """Prompt the user in the terminal to pick a map folder and range i..j."""
    maps_root = Path("maps")
    candidates = []
    if maps_root.is_dir():
        for d in sorted(maps_root.rglob("*")):
            if d.is_dir() and any(d.glob("*.json")):
                candidates.append(d)

    if candidates:
        print("Available track folders:")
        for idx, d in enumerate(candidates, start=1):
            n_json = len(list(d.glob("*.json")))
            print(f"  {idx}. {d}  ({n_json} json files)")
        choice = input("\nChoose folder number or type a folder path: ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(candidates):
            folder = str(candidates[int(choice) - 1])
        else:
            folder = choice
    else:
        folder = input("Track folder path: ").strip()

    i_str = input("Start track number i (e.g. 1): ").strip()
    j_str = input("End track number j   (e.g. 20): ").strip()
    return folder, int(i_str), int(j_str)


def run_batch(tracks: list[tuple[int, Path]], pipeline_kwargs: dict) -> list[dict]:
    """Run ``run_pipeline`` on every track in ``tracks`` and print a summary table."""
    results = []
    n_total = len(tracks)
    print(f"\nRunning {n_total} track(s)...\n")
    print(f"{'#':>4s}  {'File':<20s}  {'Status':<6s}  {'Pts':>4s}  {'Length':>8s}  {'MaxStep':>8s}  {'Gate6b':<6s}  {'Time':>6s}")
    print("-" * 76)

    t_all = time.perf_counter()
    for k, (num, path) in enumerate(tracks, start=1):
        t0 = time.perf_counter()
        try:
            p = run_pipeline(str(path), **pipeline_kwargs)
            dt = time.perf_counter() - t0
            total_len, max_step, end_gap = _compute_loop_stats(p)
            status = "CLOSED" if p.closed else "OPEN"
            g6 = "OK" if getattr(p, "smooth_valid", False) else "FAIL"
            flag = " !" if (not p.closed or max_step > 10.0 or g6 != "OK") else ""
            print(
                f"{num:4d}  {path.name:<20s}  {status:<6s}  {len(p.loop):4d}  "
                f"{total_len:7.1f}m  {max_step:7.2f}m  {g6:<6s}  {dt:5.2f}s{flag}",
                flush=True,
            )
            results.append({
                "num": num,
                "path": path,
                "p": p,
                "total_len": total_len,
                "max_step": max_step,
                "end_gap": end_gap,
                "error": None,
            })
        except Exception as exc:
            dt = time.perf_counter() - t0
            print(f"{num:4d}  {path.name:<20s}  ERROR   {str(exc)[:42]}  ({dt:.2f}s)", flush=True)
            results.append({
                "num": num,
                "path": path,
                "p": None,
                "total_len": 0.0,
                "max_step": 0.0,
                "end_gap": 0.0,
                "error": str(exc),
            })

    n_closed = sum(1 for r in results if r["p"] is not None and r["p"].closed)
    n_err = sum(1 for r in results if r["error"] is not None)
    n_jumps = sum(1 for r in results if r["p"] is not None and r["max_step"] > 10.0)
    print("-" * 76)
    print(
        f"Done in {time.perf_counter() - t_all:.1f}s | "
        f"CLOSED: {n_closed}/{n_total} | OPEN: {n_total - n_closed - n_err} | "
        f"Errors: {n_err} | MaxStep > 10m: {n_jumps}\n"
    )
    return results


class TrackCarouselViewer:
    """Interactive Matplotlib viewer with Left/Right arrow navigation across precomputed tracks."""

    def __init__(self, results: list[dict], folder_label: str):
        import matplotlib.pyplot as plt

        # Unbind conflicting Matplotlib default shortcuts so our viewer keys never clash.
        conflicts = {"left", "right", "home", "end", "g", "o", "r", "a", "d", "n", "p", "s", "b", " "}
        for key_opt in (
            "keymap.back",
            "keymap.forward",
            "keymap.home",
            "keymap.grid",
            "keymap.grid_minor",
            "keymap.zoom",
            "keymap.pan",
            "keymap.all_axes",
            "keymap.save",
        ):
            if key_opt in plt.rcParams:
                plt.rcParams[key_opt] = [
                    k for k in plt.rcParams[key_opt] if k not in conflicts
                ]

        self.results = results
        self.folder_label = folder_label
        self.idx = 0
        self.show_ridges = True
        self.show_smooth = True
        self.show_bounds = False

        self.fig, self.ax = plt.subplots(figsize=(10.5, 9.5))
        # Keep a strong reference on the Figure so Matplotlib's weakref CallbackRegistry
        # never garbage-collects the viewer and drops key_press_event callbacks.
        self.fig._track_carousel_viewer = self
        self.fig.subplots_adjust(bottom=0.09, top=0.92)
        self.footer = self.fig.text(
            0.5,
            0.02,
            "← / → : prev / next  |  s : smooth/raw  |  b : bounds  |  "
            "g : ridges  |  o : next issue  |  r : reset  |  q : quit",
            ha="center",
            va="center",
            fontsize=9,
            color="#444444",
        )
        self._cid_key = self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.render()

    def render(self) -> None:
        item = self.results[self.idx]
        self.ax.clear()
        pos_str = f"[{self.idx + 1} / {len(self.results)}]"

        if item["error"] is not None or item["p"] is None:
            self.ax.text(
                0.5,
                0.5,
                f"Error running {item['path'].name}:\n\n{item['error']}",
                ha="center",
                va="center",
                transform=self.ax.transAxes,
                color="red",
                fontsize=11,
            )
            self.ax.set_title(
                f"{pos_str}  {self.folder_label} / {item['path'].name}  |  ERROR",
                color="red",
                fontweight="bold",
            )
        else:
            p = item["p"]
            status = "CLOSED" if p.closed else "OPEN"
            g6 = "Gate6b OK" if getattr(p, "smooth_valid", False) else "Gate6b FAIL"
            n_pts = len(p.smooth_track) if self.show_smooth else len(p.loop)
            title = (
                f"{pos_str}  {self.folder_label} / {item['path'].name}  |  "
                f"{status}  |  {g6}  |  {n_pts} pts  |  {item['total_len']:.1f} m  |  "
                f"max step {item['max_step']:.2f} m"
            )
            plot_pipeline_result(
                self.ax,
                str(item["path"]),
                p,
                show_ridges=self.show_ridges,
                show_smooth=self.show_smooth,
                show_bounds=self.show_bounds,
                title=title,
            )
            self.ax.title.set_color("#1b7f2a" if p.closed else "#c62828")
            self.ax.title.set_fontweight("bold")

        if self.fig.canvas.manager is not None:
            try:
                self.fig.canvas.manager.set_window_title(
                    f"Track Viewer {pos_str} - {item['path'].name}"
                )
            except Exception:
                pass
        self.fig.canvas.draw()

    def step(self, delta: int) -> None:
        self.idx = (self.idx + delta) % len(self.results)
        self.render()

    def jump_next_issue(self) -> None:
        n = len(self.results)
        for offset in range(1, n + 1):
            cand = (self.idx + offset) % n
            item = self.results[cand]
            if item["error"] is not None or (item["p"] is not None and (not item["p"].closed or item["max_step"] > 10.0)):
                self.idx = cand
                self.render()
                return

    def on_key(self, event) -> None:
        import matplotlib.pyplot as plt

        key = (event.key or "").lower()
        if key in ("right", "d", "n", " "):
            self.step(+1)
        elif key in ("left", "a", "p"):
            self.step(-1)
        elif key == "home":
            self.idx = 0
            self.render()
        elif key == "end":
            self.idx = len(self.results) - 1
            self.render()
        elif key == "g":
            self.show_ridges = not self.show_ridges
            self.render()
        elif key == "s":
            self.show_smooth = not self.show_smooth
            self.render()
        elif key == "b":
            self.show_bounds = not self.show_bounds
            self.render()
        elif key == "o":
            self.jump_next_issue()
        elif key == "r":
            self.render()
        elif key in ("q", "escape"):
            plt.close(self.fig)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Run Voronoi global planner on tracks i..j in a folder and flip through with arrow keys."
    )
    ap.add_argument("folder", nargs="?", default=None, help="Folder containing track JSON files")
    ap.add_argument("start_i", nargs="?", type=int, default=None, help="Start track number i (inclusive)")
    ap.add_argument("end_j", nargs="?", type=int, default=None, help="End track number j (inclusive)")
    ap.add_argument("--dist-tol", type=float, default=DIST_TOL)
    ap.add_argument("--outlier-radius", type=float, default=OUTLIER_RADIUS)
    ap.add_argument("--max-gap", type=float, default=MAX_GAP)
    ap.add_argument("--max-wrap-gap", type=float, default=MAX_WRAP_GAP)
    ap.add_argument("--max-close-gap", type=float, default=None)
    ap.add_argument("--strict-colors", action="store_true", help="Strict blue-yellow ridges only")
    ap.add_argument("--no-color", action="store_true", help="Ignore cone colours completely")
    ap.add_argument("--no-show", action="store_true", help="Print batch summary without opening a window")
    ap.add_argument("--save-dir", default=None, help="Optional directory to also save PNGs of every track")
    args = ap.parse_args()

    folder, start_i, end_j = args.folder, args.start_i, args.end_j
    if folder is None:
        folder, start_i, end_j = _prompt_interactive()
    elif start_i is not None and end_j is None:
        end_j = start_i

    tracks = find_tracks_in_range(folder, start_i, end_j)
    pipeline_kwargs = dict(
        dist_tol=args.dist_tol,
        outlier_radius=args.outlier_radius,
        max_gap=args.max_gap,
        max_wrap_gap=args.max_wrap_gap,
        max_close_gap=args.max_close_gap,
        strict_colors=args.strict_colors,
        use_color=not args.no_color,
    )
    results = run_batch(tracks, pipeline_kwargs)

    if args.save_dir:
        import matplotlib
        if args.no_show:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        save_root = Path(args.save_dir)
        save_root.mkdir(parents=True, exist_ok=True)
        for item in results:
            if item["p"] is None:
                continue
            fig, ax = plt.subplots(figsize=(10, 10))
            plot_pipeline_result(ax, str(item["path"]), item["p"])
            out_path = save_root / f"{item['path'].stem}_loop.png"
            fig.savefig(out_path, dpi=130)
            plt.close(fig)
        print(f"Saved plots to {save_root}")

    if args.no_show:
        return

    import matplotlib.pyplot as plt

    folder_label = Path(folder).name
    viewer = TrackCarouselViewer(results, folder_label=folder_label)
    plt.show()
    _ = viewer


if __name__ == "__main__":
    main()
