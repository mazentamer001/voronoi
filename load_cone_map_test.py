"""Unit tests for load_cone_map. Run with: pytest test_load_cone_map.py -v

No ROS2 needed: JSON files and SimpleNamespace objects stand in for the message.
"""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from load_cone_map import load_cone_map, BLUE, YELLOW, UNKNOWN, ORANGE_BIG, _COLOR_MAP


def write_json(tmp_path, data, name="map.json"):
    path = tmp_path / name
    path.write_text(json.dumps(data))
    return str(path)


def fake_landmark(x, y, t):
    """Mimics a landmark with position.x, position.y, type."""
    return SimpleNamespace(position=SimpleNamespace(x=x, y=y), type=t)


# ---------- JSON file input ----------

def test_json_flat_format(tmp_path):
    path = write_json(tmp_path, [
        {"x": 1.0, "y": 2.0, "type": "blue"},
        {"x": 3.0, "y": -4.0, "type": "yellow"},
    ])
    cones = load_cone_map(path)
    assert cones.shape == (2, 3)
    np.testing.assert_array_equal(cones, [[1.0, 2.0, BLUE], [3.0, -4.0, YELLOW]])


def test_json_ros_style_nested_position(tmp_path):
    path = write_json(tmp_path, {"landmarks": [
        {"position": {"x": 5.5, "y": 1.5}, "type": "yellow"},
        {"position": {"x": 6.5, "y": -1.5}, "type": "blue"},
    ]})
    cones = load_cone_map(path)
    np.testing.assert_array_equal(cones, [[5.5, 1.5, YELLOW], [6.5, -1.5, BLUE]])


def test_json_unknown_and_missing_type(tmp_path):
    path = write_json(tmp_path, [
        {"x": 0.0, "y": 0.0, "type": "unknown"},
        {"x": 1.0, "y": 1.0},                      # no type field
        {"x": 2.0, "y": 2.0, "type": "purple"},    # unrecognized
    ])
    cones = load_cone_map(path)
    assert list(cones[:, 2]) == [UNKNOWN, UNKNOWN, UNKNOWN]


def test_json_case_and_whitespace_insensitive(tmp_path):
    path = write_json(tmp_path, [
        {"x": 0, "y": 0, "type": "BLUE"},
        {"x": 1, "y": 1, "type": " Yellow "},
    ])
    cones = load_cone_map(path)
    assert list(cones[:, 2]) == [BLUE, YELLOW]


def test_json_empty_list(tmp_path):
    cones = load_cone_map(write_json(tmp_path, []))
    assert cones.shape == (0, 3)


def test_json_integer_types(tmp_path):
    path = write_json(tmp_path, [
        {"x": 0, "y": 0, "type": 0},
        {"x": 1, "y": 1, "type": 1},
        {"x": 2, "y": 2, "type": 99},  # out of range -> unknown
    ])
    cones = load_cone_map(path)
    assert list(cones[:, 2]) == [BLUE, YELLOW, UNKNOWN]


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_cone_map(str(tmp_path / "does_not_exist.json"))


# ---------- ROS-like message input (no ROS needed) ----------

def test_fake_message_with_landmarks_attr():
    msg = SimpleNamespace(landmarks=[
        fake_landmark(1.0, 2.0, "blue"),
        fake_landmark(3.0, 4.0, "yellow"),
    ])
    cones = load_cone_map(msg)
    np.testing.assert_array_equal(cones, [[1.0, 2.0, BLUE], [3.0, 4.0, YELLOW]])


def test_plain_list_of_landmarks():
    cones = load_cone_map([fake_landmark(0.5, 0.5, "unknown")])
    np.testing.assert_array_equal(cones, [[0.5, 0.5, UNKNOWN]])


def test_empty_message():
    cones = load_cone_map(SimpleNamespace(landmarks=[]))
    assert cones.shape == (0, 3)


# ---------- Output properties ----------

def test_output_dtype_and_shape(tmp_path):
    path = write_json(tmp_path, [{"x": 1, "y": 2, "type": "blue"}] * 5)
    cones = load_cone_map(path)
    assert isinstance(cones, np.ndarray)
    assert cones.dtype == np.float64
    assert cones.shape == (5, 3)


def test_order_preserved(tmp_path):
    data = [{"x": float(i), "y": 0.0, "type": "blue"} for i in range(10)]
    cones = load_cone_map(write_json(tmp_path, data))
    np.testing.assert_array_equal(cones[:, 0], np.arange(10, dtype=float))


def test_color_filtering_works_on_empty_and_full(tmp_path):
    full = load_cone_map(write_json(tmp_path, [
        {"x": 0, "y": 0, "type": "blue"},
        {"x": 1, "y": 1, "type": "yellow"},
    ]))
    empty = load_cone_map(write_json(tmp_path, [], name="empty.json"))
    assert len(full[full[:, 2] == BLUE]) == 1
    assert len(empty[empty[:, 2] == BLUE]) == 0  # no crash on empty


# ---------- Columnar format: {"x": [...], "y": [...], "color": [...]} ----------

def test_json_columnar_format(tmp_path):
    path = write_json(tmp_path, {
        "x": [8.25, 11.76, 5.5],
        "y": [48.44, 49.38, 43.65],
        "color": ["orange_big", "yellow", "blue"],
    })
    cones = load_cone_map(path)
    assert cones.shape == (3, 3)
    np.testing.assert_array_equal(
        cones, [[8.25, 48.44, ORANGE_BIG], [11.76, 49.38, YELLOW], [5.5, 43.65, BLUE]]
    )


def test_json_columnar_empty(tmp_path):
    cones = load_cone_map(write_json(tmp_path, {"x": [], "y": [], "color": []}))
    assert cones.shape == (0, 3)


# ---------- Your real map files ----------
# Put your .json maps in a "maps/" folder next to this file, or point to a
# file/folder with the CONE_MAP_PATH environment variable:
#   CONE_MAP_PATH=~/my_maps python3 -m pytest load_cone_map_test.py -v -s

def _find_real_maps():
    env = os.environ.get("CONE_MAP_PATH")
    base = Path(env).expanduser() if env else Path(__file__).parent / "maps"
    if base.is_file():
        return [base]
    if base.is_dir():
        return sorted(base.glob("*.json"))
    return []


REAL_MAPS = _find_real_maps()


@pytest.mark.skipif(not REAL_MAPS, reason="no real maps found (see comment above)")
@pytest.mark.parametrize("map_path", REAL_MAPS, ids=lambda p: p.name)
def test_real_map_file(map_path):
    cones = load_cone_map(str(map_path))

    # shape / dtype
    assert cones.ndim == 2 and cones.shape[1] == 3
    assert cones.shape[0] > 0, "map loaded but has no cones"
    assert cones.dtype == np.float64

    # no NaN / inf in positions
    assert np.isfinite(cones[:, :2]).all(), "found NaN/inf in x or y"

    # every color id is a known one
    assert set(cones[:, 2]).issubset(set(_COLOR_MAP.values()))

    # cone count matches the raw file, and no color string was silently
    # swallowed as "unknown" because of a typo or new name
    raw = json.loads(map_path.read_text())
    if isinstance(raw, dict) and isinstance(raw.get("x"), list):
        assert len(cones) == len(raw["x"]) == len(raw["y"])
        names = raw.get("color", raw.get("type", []))
        bad = {c for c in names if isinstance(c, str)
               and c.strip().lower() not in _COLOR_MAP}
        assert not bad, f"unrecognized color names in file: {bad}"

    # summary (shown with -s)
    counts = {name: int((cones[:, 2] == cid).sum()) for name, cid in _COLOR_MAP.items()}
    print(f"\n{map_path.name}: {len(cones)} cones {counts}")