"""Synthetic laser scan of the plant drawn on samples/synthetic_pid_1001.png, with ground truth.

The plant is modelled from primitives (geometry.py): tank T-101, pump P-101, exchanger E-101 and
surge drum V-101, the four process lines between them with their valves, instrument taps and
small-bore impulse lines, plus what a real scan also contains and the P&ID leaves out: the floor,
pipe supports, a handrail, and a flange joint in the middle of a run. Some items carry a tag plate
or a stencilled tag, rendered into the point colours.

Scanning is simulated per station: back faces and grazing hits are dropped, an angular depth
buffer removes occluded points and thins far surfaces, and range noise is added. Stations are
merged (already registered) and voxel-downsampled.

  python -m pidtwin.scan.synthetic -o samples/synthetic_scan_1001 [--voxel 0.005] [--labels]
    -> <out>.laz          the point cloud (x, y, z in metres, RGB, intensity)
       <out>.truth.json   scene graph of what is physically there, the scene-id -> P&ID-id map, and the
                          items the P&ID leaves out (pidtwin match --truth reads it)
       <out>.labels.npz   per-point component labels (with --labels; for debugging segmentation)
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from ..graph.schema import Edge, Graph, Node
from . import geometry as geo
from .cloud import voxel_downsample, write_las

# outside diameter and ASME B16.5 class 150 flange diameter (m) per nominal size
OD = {'1/2"': 0.0213, '2"': 0.0603, '3"': 0.0889, '4"': 0.1143}
FLANGE_OD = {'1/2"': 0.089, '2"': 0.152, '3"': 0.191, '4"': 0.229}
FACE_TO_FACE = {"gate": {'2"': 0.178, '3"': 0.203, '4"': 0.229}, "check": {'3"': 0.241},
                "globe": {'3"': 0.298}}

CS, SS = (150, 150, 145), (200, 200, 205)
VALVE, ACTUATOR, PSV_RED = (60, 60, 65), (40, 70, 150), (180, 40, 40)
INSTRUMENT, STEEL, YELLOW = (70, 100, 160), (120, 110, 100), (220, 185, 40)
FLOOR = (150, 145, 135)

STATIONS = [(1.0, -3.0), (5.5, -2.5), (9.5, -2.5), (14.0, -2.6), (18.5, -2.6),
            (3.5, 2.5), (10.0, 2.2), (16.0, 2.6), (20.6, 1.6)]
STATION_HEIGHT = 1.6


class Plant:
    """A plant model: geometry (points labelled by node id) plus the scene graph that describes it."""

    def __init__(self, seed=0, density=40_000):
        self.m = geo.Model(seed, density)
        self.rng = self.m.rng
        self.nodes = {}
        self.edges = []
        self.count = Counter()

    def node(self, nid, category, **kw):
        self.nodes[nid] = {"category": category, **kw}
        return nid

    def new(self, prefix, category, **kw):
        self.count[prefix] += 1
        return self.node(f"{prefix}{self.count[prefix]}", category, **kw)

    def link(self, a, b, kind="process"):
        self.edges.append((a, b, kind))

    def add(self, label, colour, prim, *a, **kw):
        self.m.add(label, colour, prim, *a, **kw)

    # ---- piping ----

    def line(self, a, pts, b, size, colour, kind="process", line_number=None, inline=()):
        """Pipe from node a to node b along polyline pts (long-radius bends at the corners).
        inline: (point on a straight leg, half length, node id) of items the run passes through;
        the items draw themselves over [point - half, point + half]. Returns the pipe node ids."""
        pts = [np.asarray(p, float) for p in pts]
        r, bend = OD[size] / 2, 1.5 * OD[size]
        legs, bends, start = [], [], pts[0]
        for i in range(1, len(pts) - 1):
            din, dout = geo.unit(pts[i] - pts[i - 1]), geo.unit(pts[i + 1] - pts[i])
            ang = np.arccos(np.clip(din @ dout, -1, 1))
            if ang < 1e-6:
                continue
            trim = bend * np.tan(ang / 2)
            s = pts[i] - din * trim
            legs.append((start, s))
            m = geo.unit(dout - din * (din @ dout))
            bends.append((s + bend * m, -m, din, ang))
            start = pts[i] + dout * trim
        legs.append((start, pts[-1]))

        def pipe():
            return self.new("pipe", "pipe", nominal_size=size, line_number=line_number)

        cur = pipe()
        self.link(a, cur, kind)
        ids = [cur]
        for li, (p0, p1) in enumerate(legs):
            d = geo.unit(p1 - p0)
            on = sorted(((q - p0) @ d, h, nid) for q, h, nid in ((np.asarray(q, float), h, nid) for q, h, nid in inline)
                        if np.linalg.norm(np.cross(q - p0, d)) < 1e-6 and -1e-6 <= (q - p0) @ d <= np.linalg.norm(p1 - p0) + 1e-6)
            t = 0.0
            for tq, h, nid in on:
                if tq - h > t + 1e-4:
                    self.add(cur, colour, geo.cylinder, p0 + d * t, p0 + d * (tq - h), r)
                self.link(cur, nid, kind)
                cur = pipe()
                ids.append(cur)
                self.link(nid, cur, kind)
                t = tq + h
            length = np.linalg.norm(p1 - p0)
            if length > t + 1e-4:
                self.add(cur, colour, geo.cylinder, p0 + d * t, p1, r)
            if li < len(bends):
                c, ua, ub, ang = bends[li]
                self.add(cur, colour, geo.torus, c, ua, ub, bend, r, ang)
        self.link(cur, b, kind)
        return ids

    def flanges(self, label, q, d, size, colour):
        """Pair of bolted flanges centred on q."""
        t = 0.022
        for s in (-1, 1):
            self.add(label, colour, geo.ring, q + s * d * (t / 2 + 0.002), d, FLANGE_OD[size] / 2, t, OD[size] / 2)

    def nozzle(self, label, base, d, size, length, colour):
        """Equipment nozzle: stub plus flange; returns the flange face (where the pipe starts)."""
        base, d = np.asarray(base, float), geo.unit(d)
        face = base + d * length
        self.add(label, colour, geo.cylinder, base, face - d * 0.02, OD[size] / 2)
        self.add(label, colour, geo.ring, face - d * 0.011, d, FLANGE_OD[size] / 2, 0.022, OD[size] / 2)
        return face

    # ---- inline items: each draws itself centred on q along direction d and returns its half length

    def gate_valve(self, nid, q, d, size, up=(0, 0, 1), colour=VALVE):
        q, d, up, od = np.asarray(q, float), geo.unit(d), geo.unit(up), OD[size]
        h = FACE_TO_FACE["gate"][size] / 2
        self._valve_ends(nid, q, d, size, h, colour)
        self.add(nid, colour, geo.cylinder, q - d * (h - 0.03), q + d * (h - 0.03), od * 0.65)
        top = q + up * od * 3.0
        self.add(nid, colour, geo.cylinder, q, top, od * 0.45, caps=True)
        self.add(nid, colour, geo.ring, q + up * od * 1.1, up, od * 0.75, 0.02, od * 0.4)
        self.add(nid, STEEL, geo.cylinder, top, top + up * od * 1.4, 0.011)
        u, v = geo.frame(up)
        self.add(nid, colour, geo.torus, top + up * od * 1.2, u, v, od * 1.4, 0.012, geo.TAU)
        return h

    def check_valve(self, nid, q, d, size, up=(0, 0, 1), colour=VALVE):
        q, d, up, od = np.asarray(q, float), geo.unit(d), geo.unit(up), OD[size]
        h = FACE_TO_FACE["check"][size] / 2
        self._valve_ends(nid, q, d, size, h, colour)
        self.add(nid, colour, geo.cylinder, q - d * (h - 0.03), q + d * (h - 0.03), od * 0.7)
        self.add(nid, colour, geo.cylinder, q, q + up * od * 1.1, od * 0.55, caps=True)
        return h

    def control_valve(self, nid, q, d, size, up=(0, 0, 1)):
        q, d, up, od = np.asarray(q, float), geo.unit(d), geo.unit(up), OD[size]
        h = FACE_TO_FACE["globe"][size] / 2
        self._valve_ends(nid, q, d, size, h, VALVE)
        self.add(nid, VALVE, geo.cylinder, q - d * (h - 0.03), q + d * (h - 0.03), od * 0.55)
        self.add(nid, VALVE, geo.head, q, d, od * 0.95, od * 0.95)
        self.add(nid, VALVE, geo.head, q, -d, od * 0.95, od * 0.95)
        self.add(nid, VALVE, geo.cylinder, q, q + up * od * 2.2, od * 0.4, caps=True)
        side = np.cross(up, d)
        yoke = q + up * od * 2.2
        for s in (-1, 1):
            self.add(nid, STEEL, geo.box, yoke + side * s * 0.05 + up * 0.13, (0.02, 0.02, 0.26),
                     np.stack([d, side, up]))
        act = yoke + up * 0.26
        self.add(nid, ACTUATOR, geo.cone, act, act + up * 0.07, 0.06, 0.18)
        self.add(nid, ACTUATOR, geo.cone, act + up * 0.07, act + up * 0.16, 0.18, 0.05)
        self.add(nid, ACTUATOR, geo.disc, act + up * 0.16, up, 0.05)
        return h

    def _valve_ends(self, nid, q, d, size, h, colour):
        for s in (-1, 1):
            self.add(nid, colour, geo.ring, q + s * d * (h - 0.011), d, FLANGE_OD[size] / 2, 0.022, OD[size] / 2)

    def tap(self, nid, q, d, size, branch, colour, branch_size='1/2"'):
        """Small-bore branch connection (instrument tap) on a run; returns (half length, branch start)."""
        q, d, b = np.asarray(q, float), geo.unit(d), geo.unit(branch)
        h = OD[size] * 0.6
        self.add(nid, colour, geo.cylinder, q - d * h, q + d * h, OD[size] / 2)
        start = q + b * (OD[size] / 2 + 0.03)
        self.add(nid, colour, geo.cylinder, q + b * OD[size] * 0.3, start, OD[branch_size] / 2 + 0.006)
        return h, start

    # ---- instruments ----

    def transmitter(self, nid, at, d):
        """Pressure/level/flow transmitter fed from direction -d at point `at`."""
        at, d = np.asarray(at, float), geo.unit(d)
        c = at + d * 0.06
        u, v = geo.frame(d)
        self.add(nid, INSTRUMENT, geo.box, c, (0.12, 0.09, 0.09), np.stack([d, u, v]))
        self.add(nid, INSTRUMENT, geo.cylinder, c + np.array([0, 0, 0.045]), c + np.array([0, 0, 0.13]), 0.055, caps=True)
        return c

    def gauge(self, nid, at, d):
        at, d = np.asarray(at, float), geo.unit(d)
        self.add(nid, STEEL, geo.cylinder, at, at + d * 0.03, 0.012)
        c = at + d * 0.08
        face = np.array([0.0, -1.0, 0.0])
        self.add(nid, (30, 30, 30), geo.cylinder, c - face * 0.02, c + face * 0.015, 0.05)
        self.add(nid, (240, 240, 235), geo.disc, c + face * 0.015, face, 0.046, density=150_000)
        return c

    def temperature(self, nid, at, d):
        at, d = np.asarray(at, float), geo.unit(d)
        self.add(nid, STEEL, geo.cylinder, at, at + d * 0.08, 0.012)
        c = at + d * 0.12
        self.add(nid, INSTRUMENT, geo.cylinder, c - d * 0.04, c + d * 0.04, 0.045, caps=True)
        return c

    # ---- tags ----

    def plate(self, label, text, c, normal=(0, -1, 0), up=(0, 0, 1), w=0.30, h=0.10):
        p, n, s, t = geo.rect(self.rng, 250_000, c, normal, up, w, h)
        self.m.add_textured(label, p, n, _texture(text, s, t, (245, 245, 240), (20, 20, 20), w, h))

    def stencil(self, label, text, center_xy, r, z, angle, w, h, colour, fg=(25, 25, 25)):
        """Paint text onto a vertical cylindrical shell, centred at the given angle and height."""
        n = int(self.rng.poisson(w * h * 250_000))
        s, t = self.rng.random(n), self.rng.random(n)
        a = angle + (s - 0.5) * w / r
        nrm = np.stack([np.cos(a), np.sin(a), np.zeros(n)], 1)
        p = np.stack([center_xy[0] + (r + 0.002) * nrm[:, 0], center_xy[1] + (r + 0.002) * nrm[:, 1],
                      z + (t - 0.5) * h], 1)
        # s runs counter-clockwise, which is left to right seen from outside
        self.m.add_textured(label, p, nrm, _texture(text, s, t, colour, fg, w, h))

    # ---- output ----

    def graph(self):
        """Scene graph with opaque ids S1..Sn (shuffled), and the S-id -> original-id map."""
        p, _, _, lab = self.m.arrays()
        ids = list(self.nodes)
        self.rng.shuffle(ids)
        rename = {x: f"S{i + 1}" for i, x in enumerate(ids)}
        nodes = []
        for x in ids:
            k = self.m.label_index.get(x)
            pos = p[lab == k].mean(0).round(3).tolist() if k is not None else None
            nodes.append(Node(id=rename[x], position=pos, **self.nodes[x]))
        edges = [Edge(src=rename[a], dst=rename[b], kind=k) for a, b, k in self.edges]
        return Graph(source="scene", nodes=nodes, edges=edges), rename


_FONTS = {}


def _texture(text, s, t, bg, fg, w, h):
    """Colour per point from text rendered on a w x h (m) plate; s, t in [0, 1] across it."""
    from PIL import Image, ImageDraw, ImageFont
    px = 1000  # pixels per metre
    W, H = max(int(w * px), 8), max(int(h * px), 8)
    size = int(H * 0.7)
    if size not in _FONTS:
        _FONTS[size] = ImageFont.load_default(size=size)
    img = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(img)
    b = d.textbbox((0, 0), text, font=_FONTS[size])
    d.text(((W - (b[2] - b[0])) / 2 - b[0], (H - (b[3] - b[1])) / 2 - b[1]), text, fill=fg, font=_FONTS[size])
    a = np.asarray(img)
    x = np.clip((s * W).astype(int), 0, W - 1)
    y = np.clip(((1 - t) * H).astype(int), 0, H - 1)
    return a[y, x].astype(np.uint8)


def build_plant(seed=0, density=40_000):
    """The plant on samples/synthetic_pid_1001.png. x east, y north, z up, metres."""
    P = Plant(seed, density)
    X, Y, Z = (np.eye(3)[i] for i in range(3))

    # background: floor and the tank's concrete pad
    P.add("background", FLOOR, geo.rect, (10.5, -0.75, 0.0), Z, Y, 23.0, 8.5, density=4_000)
    P.add("background", FLOOR, geo.cylinder, (2.2, 0, 0), (2.2, 0, 0.2), 1.3, density=10_000)
    P.add("background", FLOOR, geo.disc, (2.2, 0, 0.2), Z, 1.3, density=10_000)

    # T-101 feed tank
    T = P.node("T-101", "equipment", dexpi_class="Tank", tag="T-101")
    tc, tr = np.array([2.2, 0, 0]), 1.1
    P.add(T, (215, 215, 205), geo.cylinder, tc + Z * 0.2, tc + Z * 4.2, tr)
    P.add(T, (215, 215, 205), geo.cone, tc + Z * 4.2, tc + Z * 4.5, tr, 0.05)
    P.stencil(T, "T-101", tc[:2], tr, 2.4, -np.pi / 2, 1.0, 0.30, (215, 215, 205))
    t_out = P.nozzle(T, tc + X * (tr - 0.02) + Z * 0.85, X, '4"', 0.22, (215, 215, 205))
    a_lt = -np.pi / 5
    d_lt = np.array([np.cos(a_lt), np.sin(a_lt), 0])
    lt_noz = P.nozzle(T, tc + d_lt * (tr - 0.02) + Z * 3.2, d_lt, '1/2"', 0.15, (215, 215, 205))

    # P-101 pump on a baseplate
    PU = P.node("P-101", "equipment", dexpi_class="CentrifugalPump", tag="P-101")
    P.add(PU, STEEL, geo.box, (6.55, 0, 0.08), (1.8, 0.55, 0.16))
    P.plate(PU, "P-101", (7.05, -0.195, 0.45), w=0.3, h=0.1)
    blue = (30, 80, 160)
    P.add(PU, blue, geo.box, (6.0, 0, 0.2), (0.18, 0.3, 0.08))
    P.add(PU, blue, geo.cylinder, (5.86, 0, 0.45), (6.1, 0, 0.45), 0.22, caps=True)
    P.add(PU, blue, geo.cylinder, (6.1, 0, 0.45), (6.5, 0, 0.45), 0.09)
    P.add(PU, blue, geo.box, (6.3, 0, 0.27), (0.16, 0.22, 0.2))
    P.add(PU, YELLOW, geo.box, (6.62, 0, 0.42), (0.24, 0.22, 0.2))
    P.add(PU, (60, 100, 170), geo.cylinder, (6.75, 0, 0.45), (7.35, 0, 0.45), 0.19, caps=True)
    P.add(PU, (60, 100, 170), geo.box, (7.05, 0, 0.22), (0.4, 0.34, 0.12))
    p_in = P.nozzle(PU, (5.88, 0, 0.45), -X, '4"', 0.12, blue)
    p_out = P.nozzle(PU, (6.0, 0, 0.66), Z, '3"', 0.14, blue)

    # E-101 shell-and-tube exchanger on two piers
    E = P.node("E-101", "equipment", dexpi_class="HeatExchanger", tag="E-101")
    grey = (190, 190, 185)
    P.add(E, grey, geo.cylinder, (13.25, 0, 2.5), (13.55, 0, 2.5), 0.33, caps=True)
    P.add(E, grey, geo.ring, (13.57, 0, 2.5), X, 0.38, 0.04, 0.3)
    P.add(E, grey, geo.cylinder, (13.55, 0, 2.5), (15.0, 0, 2.5), 0.3)
    P.add(E, grey, geo.head, (15.0, 0, 2.5), X, 0.3, 0.15)
    for x in (13.85, 14.7):
        P.add("background", (175, 170, 160), geo.box, (x, 0, 1.0), (0.3, 0.7, 2.0), density=15_000)
        P.add(E, STEEL, geo.box, (x, 0, 2.12), (0.25, 0.6, 0.24))
    P.plate(E, "E-101", (14.3, -0.306, 2.5), w=0.4, h=0.12)
    e_in = P.nozzle(E, (13.25, 0, 2.5), -X, '3"', 0.2, grey)
    e_out = P.nozzle(E, (15.14, 0, 2.5), X, '3"', 0.16, grey)
    e_steam = P.nozzle(E, (14.6, 0, 2.78), Z, '2"', 0.16, grey)
    e_cond = P.nozzle(E, (13.95, 0, 2.22), -Z, '2"', 0.12, grey)

    # V-101 surge drum on four legs
    V = P.node("V-101", "equipment", dexpi_class="Vessel", tag="V-101")
    vc, vr, white = np.array([17.9, 0, 0]), 0.9, (222, 222, 216)
    P.add(V, white, geo.cylinder, vc + Z * 1.6, vc + Z * 5.2, vr)
    P.add(V, white, geo.head, vc + Z * 5.2, Z, vr, 0.45)
    P.add(V, white, geo.head, vc + Z * 1.6, -Z, vr, 0.45)
    for a in np.pi / 4 + np.arange(4) * np.pi / 2:
        foot = vc + 0.72 * np.array([np.cos(a), np.sin(a), 0])
        P.add(V, STEEL, geo.cylinder, foot, foot + Z * 1.75, 0.07)
    P.stencil(V, "V-101", vc[:2], vr, 3.6, -np.pi / 2, 0.9, 0.28, white)
    v_in = P.nozzle(V, vc - X * (vr - 0.02) + Z * 2.5, -X, '3"', 0.12, white)
    a_pt = np.pi + np.pi / 6
    d_pt = np.array([np.cos(a_pt), np.sin(a_pt), 0])
    v_pt = P.nozzle(V, vc + d_pt * (vr - 0.02) + Z * 4.6, d_pt, '1/2"', 0.15, white)
    v_lg = [P.nozzle(V, vc + X * (vr - 0.02) + Z * z, X, '1/2"', 0.15, white) for z in (2.1, 4.3)]
    v_top = P.nozzle(V, vc + Z * 5.6, Z, '2"', 0.2, white)
    v_out = P.nozzle(V, vc + Z * 1.2, -Z, '2"', 0.15, white)

    # 4"-P-1001-CS: T-101 -> HV-101 -> P-101 suction
    hv = P.node("HV-101", "valve", dexpi_class="GateValve", tag="HV-101")
    q = np.array([4.4, 0, 0.85])
    h = P.gate_valve(hv, q, X, '4"')
    P.plate(hv, "HV-101", q + np.array([0, -0.09, 0.25]), w=0.36, h=0.12)
    P.line(T, [t_out, (5.35, 0, 0.85), (5.35, 0, 0.45), p_in], PU, '4"', CS, line_number='4"-P-1001-CS',
           inline=[(q, h, hv)])

    # 3"-P-1002-CS: P-101 -> CV-101 -> FT-101 tap -> flange joint -> FCV-101 -> E-101
    cv = P.node("CV-101", "valve", dexpi_class="CheckValve", tag="CV-101")
    fcv = P.node("FCV-101", "valve", dexpi_class="OperatedValve", tag="FCV-101")
    tap_pi = P.new("tap", "fitting", type="instrument tap")
    tap_ft = P.new("tap", "fitting", type="instrument tap")
    joint = P.new("flange", "fitting", dexpi_class="Flange", type="flange")
    q_pi, q_cv, q_ft, q_j, q_fcv = (6.0, 0, 1.3), (7.6, 0, 2.5), (9.0, 0, 2.5), (10.2, 0, 2.5), (11.4, 0, 2.5)
    h_pi, b_pi = P.tap(tap_pi, q_pi, Z, '3"', -Y, CS)
    h_cv = P.check_valve(cv, q_cv, X, '3"')
    h_ft, b_ft = P.tap(tap_ft, q_ft, X, '3"', -Y, CS)
    P.flanges(joint, np.array(q_j), X, '3"', CS)
    h_fcv = P.control_valve(fcv, q_fcv, X, '3"')
    P.plate(fcv, "FCV-101", np.array(q_fcv) + np.array([0, -0.2, 0.42]), w=0.4, h=0.12)
    P.line(PU, [p_out, (6.0, 0, 2.5), e_in], E, '3"', CS, line_number='3"-P-1002-CS',
           inline=[(q_pi, h_pi, tap_pi), (q_cv, h_cv, cv), (q_ft, h_ft, tap_ft), (q_j, 0.026, joint),
                   (q_fcv, h_fcv, fcv)])
    for x in (8.3, 12.4):  # T-post pipe supports, not on the P&ID
        P.add("background", YELLOW, geo.box, (x, 0, 1.2), (0.1, 0.1, 2.4), density=15_000)
        P.add("background", YELLOW, geo.box, (x, 0, 2.43), (0.12, 0.5, 0.05), density=15_000)

    # 3"-P-1003-SS: E-101 -> TT-101 thermowell -> V-101
    tap_tt = P.new("tap", "fitting", type="instrument tap")
    q_tt = (15.9, 0, 2.5)
    h_tt, b_tt = P.tap(tap_tt, q_tt, X, '3"', Z, SS, branch_size='1/2"')
    P.line(E, [e_out, v_in], V, '3"', SS, line_number='3"-P-1003-SS', inline=[(q_tt, h_tt, tap_tt)])

    # 2"-P-1004-SS: V-101 -> TO UNIT 200 (leaves the scanned area)
    out = P.new("end", "end")
    P.line(V, [v_out, (17.9, 0, 0.45), (21.6, 0, 0.45)], out, '2"', SS, line_number='2"-P-1004-SS')
    # steam in and condensate out of E-101's shell, both leaving the area to the north
    steam, cond = P.new("end", "end"), P.new("end", "end")
    P.line(steam, [(14.6, 3.2, 3.6), (14.6, 0, 3.6), e_steam], E, '2"', CS)
    P.line(E, [e_cond, (13.95, 0, 1.0), (13.95, 3.2, 1.0)], cond, '2"', CS)

    # PSV-101 on top of V-101, discharging through a short tailpipe
    psv = P.node("PSV-101", "valve", dexpi_class="SafetyValveOrFitting", tag="PSV-101")
    pc = v_top + Z * 0.13
    P.add(psv, PSV_RED, geo.ring, v_top + Z * 0.011, Z, FLANGE_OD['2"'] / 2, 0.022, OD['2"'] / 2)
    P.add(psv, PSV_RED, geo.box, pc, (0.14, 0.14, 0.2))
    P.add(psv, PSV_RED, geo.cylinder, pc + Z * 0.1, pc + Z * 0.42, 0.045, caps=True)
    psv_out = P.nozzle(psv, pc + Y * 0.07, Y, '2"', 0.12, PSV_RED)
    P.plate(psv, "PSV-101", pc + np.array([0, -0.075, 0.0]), w=0.12, h=0.05)
    vent = P.new("end", "end")
    P.line(psv, [psv_out, psv_out + Y * 0.5, psv_out + Y * 0.5 + Z * 0.6], vent, '2"', CS)
    P.link(V, psv)  # bolted straight onto the nozzle

    # instruments on small-bore impulse lines; as on the P&ID, the tubing is not a pipe node but part
    # of the impulse connection, and is drawn as part of the instrument
    def impulse(a, pts, b):
        pts = [np.asarray(p, float) for p in pts]
        for p0, p1 in zip(pts, pts[1:]):
            P.add(b, STEEL, geo.cylinder, p0, p1, OD['1/2"'] / 2)
        P.link(a, b, "impulse")

    lt = P.node("LT-101", "instrument", dexpi_class="ProcessInstrumentationFunction", tag="LT-101")
    lt_at = lt_noz + d_lt * 0.25
    impulse(T, [lt_noz, lt_at], lt)
    c = P.transmitter(lt, lt_at, d_lt)
    P.plate(lt, "LT-101", c + np.array([0, -0.05, -0.1]), w=0.16, h=0.05)

    pi = P.node("PI-101", "instrument", dexpi_class="ProcessInstrumentationFunction", tag="PI-101")
    pi_at = np.array(b_pi) - Y * 0.15
    impulse(tap_pi, [b_pi, pi_at], pi)
    P.gauge(pi, pi_at, -Y)

    ft = P.node("FT-101", "instrument", dexpi_class="ProcessInstrumentationFunction", tag="FT-101")
    ft_at = np.array(b_ft) - Y * 0.2
    impulse(tap_ft, [b_ft, ft_at], ft)
    c = P.transmitter(ft, ft_at, -Y)
    P.plate(ft, "FT-101", c + np.array([0, -0.065, -0.07]), w=0.16, h=0.05)

    tt = P.node("TT-101", "instrument", dexpi_class="ProcessInstrumentationFunction", tag="TT-101")
    P.link(tap_tt, tt, "impulse")
    c = P.temperature(tt, b_tt, Z)
    P.plate(tt, "TT-101", c + np.array([0, -0.05, 0.08]), w=0.16, h=0.05)

    pt = P.node("PT-101", "instrument", dexpi_class="ProcessInstrumentationFunction", tag="PT-101")
    pt_at = v_pt + d_pt * 0.15 - Z * 0.45
    impulse(V, [v_pt, v_pt + d_pt * 0.15, pt_at], pt)
    P.transmitter(pt, pt_at, -Z)

    lg = P.node("LG-101", "instrument", dexpi_class="ProcessInstrumentationFunction", tag="LG-101",
                type="level gauge")
    col = v_lg[0] + X * 0.12
    P.add(lg, STEEL, geo.cylinder, v_lg[0], col, OD['1/2"'] / 2)
    P.add(lg, STEEL, geo.cylinder, v_lg[1], v_lg[1] + X * 0.12, OD['1/2"'] / 2)
    P.add(lg, (90, 90, 95), geo.box, (col[0] + 0.04, 0, 3.2), (0.07, 0.07, 2.4))
    P.plate(lg, "LG-101", (col[0] + 0.04, -0.036, 3.2), w=0.16, h=0.05)
    P.link(V, lg, "impulse")
    P.link(V, lg, "impulse")

    # handrail along the pump bay: tube that looks like pipe but is not
    rail = (230, 200, 40)
    for z in (0.5, 1.0):
        P.add("background", rail, geo.cylinder, (4.9, -1.0, z), (7.9, -1.0, z), 0.024, density=30_000)
    for x in np.linspace(4.9, 7.9, 4):
        P.add("background", rail, geo.cylinder, (x, -1.0, 0), (x, -1.0, 1.0), 0.024, density=30_000)
    return P


def _close_holes(grid):
    """Per cell, the smaller of its own depth and the nearest depth both opposite neighbours share."""
    pad = np.pad(grid, 1, constant_values=np.inf)
    H, W = grid.shape
    nb = lambda dy, dx: pad[1 + dy:1 + dy + H, 1 + dx:1 + dx + W]
    best = grid
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        best = np.minimum(best, np.maximum(nb(dy, dx), nb(-dy, -dx)))
    return best


def scan(points, normals, rgb, labels, stations, res=0.0012, coarse=4, max_range=30.0, seed=0):
    """Simulate a terrestrial scan from each station; returns merged (xyz, rgb, intensity, labels, station)."""
    rng = np.random.default_rng(seed)
    out = {k: [] for k in ("xyz", "rgb", "intensity", "labels", "station")}
    n_az = int(np.ceil(2 * np.pi / res))
    for si, s in enumerate(np.asarray(stations, float)):
        v = points - s
        r = np.linalg.norm(v, axis=1)
        ray = v / r[:, None]
        cos = -(normals * ray).sum(1)
        ok = (cos > 0.08) & (r > 0.6) & (r < max_range)
        idx = np.nonzero(ok)[0]
        if not len(idx):
            continue
        rr, rv, cc = r[idx], ray[idx], cos[idx]
        az = np.arctan2(rv[:, 1], rv[:, 0]) + np.pi
        el = np.arcsin(np.clip(rv[:, 2], -1, 1)) + np.pi / 2
        # occlusion: nearest depth per coarse angular cell, keep points close behind it. Random
        # sampling leaves gaps in near surfaces, so a cell also takes the depth that two opposite
        # neighbours agree on (a hole inside a surface; a silhouette edge has only one near side).
        cres = res * coarse
        ce, ca = (el / cres).astype(np.int64), (az / cres).astype(np.int64)
        grid = np.full((ce.max() + 3, n_az // coarse + 3), np.inf)
        np.minimum.at(grid, (ce + 1, ca + 1), rr)
        filled = _close_holes(_close_holes(grid))
        dmin = filled[ce + 1, ca + 1]
        vis = np.nonzero(rr <= dmin + 0.01 + 1.5 * cres * dmin)[0]
        # resolution: one return per fine angular cell (the nearest)
        fk = (el[vis] / res).astype(np.int64) * (n_az + 1) + (az[vis] / res).astype(np.int64)
        o2 = np.lexsort((rr[vis], fk))
        keep = vis[o2[np.r_[True, fk[o2][1:] != fk[o2][:-1]]]]
        gi = idx[keep]
        noise = rng.normal(0, 0.002 + 0.0002 * rr[keep])
        out["xyz"].append(s + rv[keep] * (rr[keep] + noise)[:, None])
        shade = 0.45 + 0.55 * cc[keep]
        out["rgb"].append(np.clip(rgb[gi] * shade[:, None] + rng.normal(0, 4, (len(gi), 3)), 0, 255).astype(np.uint8))
        refl = rgb[gi].mean(1) / 255
        out["intensity"].append(np.clip(refl * cc[keep] * (1 - rr[keep] / (2 * max_range)), 0, 1).astype(np.float32))
        out["labels"].append(labels[gi])
        out["station"].append(np.full(len(gi), si, np.int16))
    if not out["xyz"]:
        return {"xyz": np.zeros((0, 3)), "rgb": np.zeros((0, 3), np.uint8), "intensity": np.zeros(0, np.float32),
                "labels": np.zeros(0, labels.dtype), "station": np.zeros(0, np.int16)}
    return {k: np.concatenate(v) for k, v in out.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--output", default="samples/synthetic_scan_1001")
    ap.add_argument("--voxel", type=float, default=0.005, help="downsample voxel size in metres (0 = keep all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--labels", action="store_true", help="also write per-point labels (.labels.npz)")
    a = ap.parse_args(argv)

    plant = build_plant(a.seed)
    pts, nrm, rgb, lab = plant.m.arrays()
    stations = [(x, y, STATION_HEIGHT) for x, y in STATIONS]
    s = scan(pts, nrm, rgb, lab, stations, seed=a.seed)
    if a.voxel:
        keep = voxel_downsample(s["xyz"], a.voxel)
        s = {k: v[keep] for k, v in s.items()}
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_las(out.with_suffix(".laz"), s["xyz"], s["rgb"], s["intensity"])

    g, rename = plant.graph()
    truth = {
        "cloud": out.with_suffix(".laz").name,
        "stations": [list(map(float, st)) for st in stations],
        # scene id -> P&ID id (the digitizer uses tags as ids), and items the P&ID leaves out
        "map": {rename[x]: x for x, n in plant.nodes.items() if n.get("tag")},
        "hidden": [],
        "extra": [rename[x] for x, n in plant.nodes.items() if n["category"] == "fitting"],
        "graph": json.loads(g.model_dump_json(exclude_none=True)),
    }
    Path(f"{out}.truth.json").write_text(json.dumps(truth, indent=1))
    if a.labels:
        names = np.array([rename.get(x, x) for x in plant.m.labels])
        np.savez_compressed(f"{out}.labels.npz", labels=s["labels"].astype(np.int16), names=names)
    print(f"{len(s['xyz']):,} points from {len(stations)} stations -> {out.with_suffix('.laz')} "
          f"({out.with_suffix('.laz').stat().st_size / 1e6:.1f} MB); {len(g.nodes)} nodes, {len(g.edges)} edges")


if __name__ == "__main__":
    main()
