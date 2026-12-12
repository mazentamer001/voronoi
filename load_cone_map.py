"""load_cone_map: convert SLAM output (global_landmark_mapper) into an [N, 3] cone array."""
import json
import numpy as np

# Color encoding for the third column
BLUE, YELLOW, UNKNOWN, ORANGE_BIG, ORANGE_SMALL = 0, 1, 2, 3, 4

_COLOR_MAP = {
    "blue": BLUE,
    "yellow": YELLOW,
    "unknown": UNKNOWN,
    "orange_big": ORANGE_BIG,
    "orange_small": ORANGE_SMALL,
}


def _color_to_id(t):
    """Map a landmark `type` (string or int) to a color id."""
    if isinstance(t, (int, np.integer)):
        return int(t) if int(t) in _COLOR_MAP.values() else UNKNOWN
    return _COLOR_MAP.get(str(t).strip().lower(), UNKNOWN)


def _landmarks_from_source(source):
    """Return a list of (x, y, type) from a ROS2 msg, list of landmarks, or file path."""
    # File path (JSON list of {"x","y","type"} or CSV "x,y,type")
    if isinstance(source, str):
        if source.endswith(".json"):
            with open(source) as f:
                data = json.load(f)
            # Columnar format: {"x": [...], "y": [...], "color": [...]}
            if isinstance(data, dict) and isinstance(data.get("x"), list):
                n = len(data["x"])
                colors = data.get("color", data.get("type", ["unknown"] * n))
                return list(zip(data["x"], data["y"], colors))
            data = data.get("landmarks", data) if isinstance(data, dict) else data
            return [
                (
                    d["position"]["x"] if "position" in d else d["x"],
                    d["position"]["y"] if "position" in d else d["y"],
                    d.get("type", "unknown"),
                )
                for d in data
            ]
        rows = np.genfromtxt(source, delimiter=",", dtype=str, ndmin=2)
        return [(float(r[0]), float(r[1]), r[2]) for r in rows]

    # ROS2 message (has .landmarks) or a plain iterable of landmarks
    landmarks = getattr(source, "landmarks", source)
    return [(lm.position.x, lm.position.y, lm.type) for lm in landmarks]


def load_cone_map(source):
    """
    Load the cone map from SLAM output.

    Args:
        source: global_landmark_mapper ROS2 message (with a `landmarks` list, each
                having position.x, position.y, type), a list of such landmarks,
                or a path to a .json / .csv map file.

    Returns:
        cones: np.ndarray of shape [N, 3] -> columns [x, y, color]
               color: 0 = blue, 1 = yellow, 2 = unknown, 3 = orange_big, 4 = orange_small
    """
    items = _landmarks_from_source(source)
    if not items:
        return np.empty((0, 3), dtype=np.float64)

    return np.array(
        [[float(x), float(y), _color_to_id(t)] for x, y, t in items],
        dtype=np.float64,
    )


# --- ROS2 usage example ---
# def callback(self, msg):                      # msg: global_landmark_mapper
#     self.cones = load_cone_map(msg)           # [N,3]: x, y, color