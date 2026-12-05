"""RGB cube detector. All returned positions are in simulator world metres.

Geometry.real_offset_xy is additive and must be applied by the caller for a real
command-frame estimate. uv is in the input image (u right, v down). Yaw is
modulo pi/2 in the world XY plane. Use a new CubeDetector at each tray setup.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path

import cv2
import numpy as np


COLOURS = ("red", "blue", "yellow")
HUES = {"red": ((0, 5), (172, 179)), "blue": ((95, 129),), "yellow": ((23, 37),)}


def rgb8(image):
    """Accept raw HWC RGB or the node's normalized CHW / 1CHW numpy image."""
    image = np.asarray(image)
    if image.ndim == 4 and len(image) == 1:
        image = image[0]
    if image.ndim == 3 and image.shape[0] == 3 and image.shape[-1] != 3:
        image = image.transpose(1, 2, 0)
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError("expected three RGB channels")
    if image.dtype == np.uint8:
        return np.ascontiguousarray(image)
    if image.dtype.kind == "f" and np.isfinite(image).all() and image.min() >= 0 and image.max() <= 1:
        return np.ascontiguousarray(np.rint(image * 255), dtype=np.uint8)
    raise ValueError("expected uint8 RGB or normalized floating-point RGB")


def colour_masks(hsv):
    masks = {}
    for colour, ranges in HUES.items():
        result = None
        for low, high in ranges:
            band = cv2.inRange(hsv, (low, 110, 60), (high, 255, 255))
            result = band if result is None else cv2.bitwise_or(result, band)
        masks[colour] = result
    return masks


class Geometry:
    def __init__(self, data):
        self.data = data
        for name in ("front_size", "front_K", "cam_pos", "cam_mat", "surveyed_tray",
                     "playfield_floor_centre", "playfield_half", "die_in_flange",
                     "FLEXION", "open", "preshape", "close"):
            setattr(self, name, np.asarray(data[name]))
        self.ramp_quads = {k: np.asarray(v) for k, v in data["ramp_quads"].items()}
        self.table_z = float(data["table_z"])
        self.real_offset_xy = np.asarray(data.get("real_offset_xy", [0., 0.]))
        self.wrist = data["wrist"]
        # Sample rounded cube corners, then cache the six yaw hypotheses.
        radius = data.get("die_corner_radius", .012)
        signs = np.array(list(product((-1, 1), repeat=3)))
        axes = np.array(list(product((0, 1), repeat=3))[1:])
        axes = axes / np.linalg.norm(axes, axis=1, keepdims=True)
        corners = (data["die_width"]/2 - radius + radius*axes) * signs[:, None, :]
        angles = np.arange(0, 90, 15) * np.pi/180
        rotations = np.column_stack((np.zeros((len(angles), 2)), angles))
        self.silhouettes = transform(corners.reshape(-1, 3), rotations)

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text()))

    def intrinsics(self, shape):
        h, w = shape[:2]
        sx, sy = np.array([w, h]) / self.front_size
        return self.front_K * [sx, sy, sx, sy]

    def project(self, xyz, shape):
        fx, fy, cx, cy = self.intrinsics(shape)
        local = (np.asarray(xyz) - self.cam_pos) @ self.cam_mat
        return np.stack((cx - fx * local[..., 0] / local[..., 2],
                         cy + fy * local[..., 1] / local[..., 2]), axis=-1)

    def on_plane(self, uv, shape, z=None):
        fx, fy, cx, cy = self.intrinsics(shape)
        u, v = np.asarray(uv).T
        rays = np.column_stack(((u - cx) / fx, (cy - v) / fy, -np.ones_like(u))) @ self.cam_mat.T
        return self.cam_pos + rays * (((self.table_z if z is None else z) - self.cam_pos[2]) / rays[:, 2:3])


def transform(points, pose):
    """Transform one set of tray points for each pose, retaining batch dimensions."""
    poses = np.asarray(pose)
    angle = poses[..., 2, None]
    c, s = np.cos(angle), np.sin(angle)
    x, y, z = np.asarray(points).T
    return np.stack((x * c - y * s + poses[..., 0, None],
                     x * s + y * c + poses[..., 1, None],
                     np.broadcast_to(z, c.shape[:-1] + z.shape)), axis=-1)


def fill_polygon(mask, uv, value):
    # Fixed-point vertices keep subpixel precision. Pixel centres in geometry are at i+0.5.
    cv2.fillConvexPoly(mask, np.rint((uv - 0.5) * 16).astype(np.int32), value, shift=4)


@dataclass
class Detection:
    """counts includes masked pixels of each colour; n_pixels is retained blob support.

    uv is the observed pixel centroid. Project xyz to mark the physical die centre.
    """
    xyz: np.ndarray
    yaw: float
    colour: str
    n_pixels: int
    counts: dict[str, int]
    uv: np.ndarray


class CubeDetector:
    def __init__(self, geo):
        self.geo = geo
        self.pose = None
        self.score = 0.
        self._region_key = None
        self._fit_quads = np.vstack([geo.ramp_quads[name] for name in ("red_ramp", "blue_ramp")])

    @property
    def tray_pose(self):
        return self.geo.surveyed_tray if self.pose is None else self.pose

    def ramp_outlines(self, shape):
        return {name: self.geo.project(transform(q, self.tray_pose), shape)
                for name, q in self.geo.ramp_quads.items()}

    def fit_tray(self, front_rgb):
        """Fit red and blue ramp outlines by mean IoU. Keep last accepted pose on a bad frame."""
        image = cv2.resize(rgb8(front_rgb), (192, 108), interpolation=cv2.INTER_AREA)
        masks = colour_masks(cv2.cvtColor(image, cv2.COLOR_RGB2HSV))
        obs = [masks[colour] for colour in ("red", "blue")]
        shape = image.shape[:2]
        observed_area = [cv2.countNonZero(m) for m in obs]
        raster = np.empty(shape, dtype=np.uint8)

        def scores(candidates):
            uv = self.geo.project(transform(self._fit_quads, candidates), shape).reshape(-1, 2, 4, 2)
            result = np.zeros(len(candidates))
            for i, outlines in enumerate(uv):
                for polygon, mask, count in zip(outlines, obs, observed_area):
                    raster.fill(0)
                    fill_polygon(raster, polygon, 255)
                    common = cv2.countNonZero(cv2.bitwise_and(raster, mask))
                    result[i] += 0.5 * common / max(1, count + cv2.countNonZero(raster) - common)
            return result

        coarse = self.pose is None
        if coarse:
            grid = np.meshgrid(np.linspace(-.06, .06, 7), np.linspace(-.06, .06, 7),
                               np.deg2rad(np.linspace(-6, 6, 5)), indexing="ij")
            candidates = self.geo.surveyed_tray + np.stack(grid, axis=-1).reshape(-1, 3)
            values = scores(candidates)
            idx = np.argmax(values)
            best, score = candidates[idx], values[idx]
        else:
            best = self.pose
            score = scores(best[None])[0]

        step = np.array([.01, .01, np.deg2rad(1.)]) * (1. if coarse else .4)
        for _ in range(24):
            offsets = np.diag(step)
            candidates = best + np.vstack((offsets, -offsets))
            values = scores(candidates)
            idx = np.argmax(values)
            if values[idx] > score + 1e-8:
                best, score = candidates[idx], values[idx]
            else:
                step *= .5
                if step[0] < .0005:
                    break
        if score >= .25:
            self.pose, self.score = best, float(score)
        return (None if self.pose is None else self.pose.copy()), float(score)

    def _region(self, shape):
        key = (*shape, *self.tray_pose)
        if key != self._region_key:
            floor = self.geo.playfield_floor_centre
            # Search the silhouette, which can straddle a ramp even when its
            # centre is on the floor. Include half the die width beyond the floor.
            hx, hy = self.geo.playfield_half + self.geo.data["playfield_margin"] + .045
            corners = np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]]) + floor[:2]
            plane = np.column_stack((corners, np.full(4, self.geo.table_z)))
            mask = np.zeros(shape, np.uint8)
            fill_polygon(mask, self.geo.project(transform(plane, self.tray_pose), shape), 255)
            ramps = {}
            for name, uv in self.ramp_outlines(shape).items():
                ramp = np.zeros_like(mask)
                centre = uv.mean(axis=0)
                fill_polygon(ramp, centre + 1.055 * (uv - centre), 255)
                ramps[name] = ramp
            self._mask, self._ramps = mask, ramps
            self._region_key = key
        return self._mask, self._ramps

    def _die_masks(self, hsv, ramps, region):
        # The blue die is teal where the ramp is indigo. The robot's cyan LED
        # clips to V255. Yellow die faces extend further into green than wood.
        red = cv2.inRange(hsv, (0, 110, 60), (5, 255, 255))
        red |= cv2.inRange(hsv, (172, 110, 60), (179, 255, 255))
        red[ramps["red_ramp"] != 0] = 0
        blue = cv2.inRange(hsv, (91, 95, 39), (101, 255, 216))
        blue[(ramps["blue_ramp"] != 0) & (hsv[..., 0] > 99)] = 0
        yellow = cv2.inRange(hsv, (23, 105, 75), (37, 255, 255))
        yellow |= cv2.inRange(hsv, (21, 135, 202), (22, 255, 255))
        return {name: cv2.bitwise_and(mask, region) for name, mask in
                zip(COLOURS, (red, blue, yellow))}

    @staticmethod
    def _component(mask, colour, hsv, min_pixels):
        height, width = mask.shape
        scale = width*height / (960*540)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best = None
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < min_pixels*.65 or area > 18000*scale:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            raw_w, raw_h = w*960/width, h*540/height
            if area < (.23 if colour == "yellow" else .30)*w*h or min(raw_w, raw_h) < 12:
                continue
            if raw_w > 162 or raw_h > 164:
                continue
            component = np.zeros((h, w), np.uint8)
            cv2.drawContours(component, [contour - np.array([x, y], np.int32)], 0, 255, -1)
            component &= mask[y:y+h, x:x+w]
            n = cv2.countNonZero(component)
            if n < min_pixels or (best is not None and n <= best[0]):
                continue
            if colour == "yellow":
                # A bright, cooler-yellow core distinguishes the die from both
                # ramp speckles and the darker brass fitting on the wrist.
                local_hsv = hsv[y:y+h, x:x+w]
                core = cv2.inRange(local_hsv, (24, 105, 135), (37, 255, 255))
                if cv2.countNonZero(core & component) < max(5, .13*n):
                    # A well-lit face can be nearly uniform H23. Accept it
                    # only with a sizeable, predominantly yellow component.
                    face = cv2.inRange(local_hsv, (23, 130, 145), (37, 255, 255))
                    if n < 1050*scale or cv2.countNonZero(face & component) < .65*n:
                        continue
            best = n, cv2.findNonZero(component).reshape(-1, 2) + [x+.5, y+.5]
        return best

    def _fit_centre(self, start, uv, colour, hsv, ramps):
        """Fit a projected die silhouette around the visible patch, allowing hand occlusion."""
        # Use a small common image grid for scoring even when given a raw frame.
        size = 224
        shape = (size, size)
        centre = self.geo.project(start, shape)
        outlines = self.geo.project(start + self.geo.silhouettes, shape)
        # Saturated floor and other ramps are negative evidence. Grey/dark
        # pixels can belong to a covering arm. Same-colour ramp is ambiguous.
        background = (hsv[..., 1] >= 85) & (hsv[..., 2] >= 45)
        evidence = np.where(background, -1., -.05).astype(np.float32)
        evidence[(ramps[colour+"_ramp"] > 0) & background] = -.35
        u, v = uv.astype(int).T
        evidence[v, u] = 2.5
        if evidence.shape != shape:
            evidence = cv2.resize(evidence, shape, interpolation=cv2.INTER_AREA)
        best_score = -np.inf
        point = centre
        for outline in outlines:
            hull = cv2.convexHull(outline.astype(np.float32)).reshape(-1, 2)
            lo = np.floor(hull.min(0)).astype(int)
            hi = np.ceil(hull.max(0)).astype(int)
            radius = np.maximum(3, np.ceil((hi-lo)*.52).astype(int))
            a = np.maximum(0, lo-radius)
            b = np.minimum(size, hi+radius+1)
            patch = evidence[a[1]:b[1], a[0]:b[0]]
            template = np.zeros((hi[1]-lo[1]+1, hi[0]-lo[0]+1), np.uint8)
            if any(t > p for t, p in zip(template.shape, patch.shape)):
                continue
            fill_polygon(template, hull-lo, 1)
            scores = cv2.matchTemplate(patch, template.astype(np.float32), cv2.TM_CCORR)
            yy, xx = np.ogrid[:scores.shape[0], :scores.shape[1]]
            dx, dy = xx+a[0]-lo[0], yy+a[1]-lo[1]
            # Prefer the observed centre when several offsets explain the same pixels.
            scores -= .05*template.sum()*((dx/radius[0])**2 + (dy/radius[1])**2)
            _, score, _, (x, y) = cv2.minMaxLoc(scores)
            if score > best_score:
                best_score = score
                point = centre + [dx[0, x], dy[y, 0]]
        return self.geo.on_plane(point[None], shape)[0]

    def locate(self, front_rgb):
        image = rgb8(front_rgb)
        shape = image.shape[:2]
        region, ramps = self._region(shape)
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        masks = self._die_masks(hsv, ramps, region)
        counts = {colour: cv2.countNonZero(mask) for colour, mask in masks.items()}
        scale = np.prod(shape) / (540 * 960)
        best = None
        for colour, mask in masks.items():
            # A small red sliver at the red ramp's foot is ambiguous.
            min_pixels = max(12, int((350 if colour == "red" else 230) * scale))
            candidate = self._component(mask, colour, hsv, min_pixels)
            if candidate and (best is None or candidate[0] > best[0]):
                best = candidate[0], colour, candidate[1], min_pixels
        if best is None:
            return None
        _, colour, uv, min_pixels = best
        xy = self.geo.on_plane(uv, shape)[:, :2]
        near = np.linalg.norm(xy - np.median(xy, axis=0), axis=1) < .065
        if near.sum() < min_pixels:
            return None
        xy, uv = xy[near], uv[near]
        yaw = np.deg2rad(cv2.minAreaRect(xy.astype(np.float32))[2]) % (np.pi / 2)
        median = np.r_[np.median(xy, axis=0), self.geo.table_z]
        xyz = self._fit_centre(median, uv, colour, hsv, ramps)
        return Detection(xyz, float(yaw), colour, len(uv), counts, uv.mean(axis=0))

    def held_colour(self, wrist_rgb):
        """Single-frame centre ROI colour fractions. This identifies colour, not grasp success."""
        image = rgb8(wrist_rgb)
        h, w = image.shape[:2]
        roi = image[round(h*120/540):round(h*420/540), round(w*420/960):round(w*760/960)]
        roi = cv2.resize(roi, (170, 150), interpolation=cv2.INTER_AREA)
        hue, s, v = cv2.split(cv2.cvtColor(roi, cv2.COLOR_RGB2HSV))
        scores = {
            "red": float((((hue < 8) | (hue > 168)) & (s > 120) & (v > 60)).mean()),
            "blue": float(((hue > 90) & (hue < 130) & (s > 70) & (v > 40)).mean()),
            "yellow": float(((hue > 18) & (hue < 38) & (s > 110) & (v > 90)).mean()),
        }
        best = max(scores, key=scores.get)
        return (best if scores[best] > .08 else None), scores
