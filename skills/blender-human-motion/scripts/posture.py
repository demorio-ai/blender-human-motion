"""Passive hip envelope and deep knee comparison. No endpoint extrapolation."""
import json
import math
from pathlib import Path

ENVELOPES = json.loads((Path(__file__).resolve().parents[1] / "anatomy/leg-envelopes.json").read_bytes())
HIP_GRID = ENVELOPES["hip"]["grid"]
DEEP = ENVELOPES["knee"]
FRONTAL = [(v["flexion"], *v["abduction"]) for v in HIP_GRID]


def axial_offset(flexion, frontal):
    """Joint-coordinate axial angle minus shortest-swing twist (deg).

    Q = flex * abduction * axial. Projecting Q onto the rest shaft includes
    a signed -2 atan2(sin(f/2) sin(a/2), cos(f/2) cos(a/2)) factor on both
    sides after mirroring. The knee retains its calibrated convention.
    """
    f, a = math.radians(flexion)*.5, math.radians(frontal)*.5
    return math.degrees(2*math.atan2(math.sin(f)*math.sin(a), math.cos(f)*math.cos(a)))


def axial_angle(twist, flexion, frontal):
    if twist is None or flexion is None or abs(frontal) >= 89.999:
        return None
    return (twist + axial_offset(flexion, frontal) + 180.) % 360. - 180.


def hip_bounds(flexion, frontal, bracket, interpolate):
    """Interpolate the variable-width domain without rectangular padding.

    Positive abduction shares AB20 between rows. Negative adduction does
    not always have AD20; map that half by relative distance to its measured
    endpoint. At a tabulated posture this returns the actual graph value.
    """
    interval = bracket(FRONTAL, flexion)
    if interval is None:
        return None, None
    low, high = limits = interpolate(FRONTAL, flexion)
    if frontal < low-.001 or frontal > high+.001:
        return limits, None
    a, b, t = interval
    def bounds(line):
        if frontal < 0:
            x = line[1] * (frontal / low)
        elif frontal > 20:
            x = 20 + (line[2]-20) * ((frontal-20)/(high-20))
        else:
            x = frontal
        row = HIP_GRID[FRONTAL.index(line)]
        return interpolate(row["axial"], max(line[1], min(line[2], x)))
    p, q = bounds(a), bounds(b)
    return limits, tuple(u+t*(v-u) for u,v in zip(p,q))
