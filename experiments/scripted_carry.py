"""Scripted carry -> release -> retreat for the hybrid meta mode (H1).

A learned policy approaches, grasps and lifts. Once the meta layer has confirmed the lift and read the cube colour
(wrist camera), this takes over: rise to the carry height, travel to that colour's drop pose (median release pose of
the real demonstrations, real robot frame), settle, open the hand, wait, rise, return to the home pose. Then the meta
layer hands control back to the learned policy.

Pure numpy; all poses are flange xyz + xyzw in the node's world frame. Normal waypoint steps are bounded.
Timeouts hand control back at the measured pose, preserving the grip if the drop pose was not reached.
"""
from __future__ import annotations

import math

import numpy as np

RISE, TRAVEL, SETTLE, OPEN, WAIT, RETREAT, HOME, DONE = range(8)
PHASES = ("rise", "travel", "settle", "open", "wait", "retreat", "home", "done")


def _slerp_step(q_from, q_to, max_angle):
    q_from, q_to = np.asarray(q_from, float), np.asarray(q_to, float)
    q_from = q_from / np.linalg.norm(q_from)
    q_to = q_to / np.linalg.norm(q_to)
    if np.dot(q_from, q_to) < 0:
        q_to = -q_to
    d = min(1.0, abs(float(np.dot(q_from, q_to))))
    ang = 2.0 * math.acos(d)                       # rotation angle between the two orientations
    if ang <= max_angle or ang < 1e-6:
        return q_to / np.linalg.norm(q_to)
    t = max_angle / ang
    half = ang / 2
    q = (math.sin((1 - t) * half) * q_from + math.sin(t * half) * q_to) / math.sin(half)
    return q / np.linalg.norm(q)


def _step(p_from, p_to, max_step):
    d = np.asarray(p_to, float) - np.asarray(p_from, float)
    n = float(np.linalg.norm(d))
    return np.asarray(p_to, float) if n <= max_step else np.asarray(p_from, float) + d * (max_step / n)


def _angle(q1, q2):
    dot = abs(float(np.dot(q1, q2))) / (np.linalg.norm(q1) * np.linalg.norm(q2))
    return 2.0 * math.acos(min(1.0, dot))


class ScriptedCarry:
    """drop: {colour: pose(7)}, home: pose(7), hand_open / hand_hold: (17,). Speeds in m per 10 Hz tick."""

    def __init__(self, drop, home, hand_open, carry_z=None, travel_step=0.025, rot_step=0.08, vertical_step=0.015,
                 settle_tol=0.03, settle_ticks=4, settle_timeout=25, open_ticks=6, wait_ticks=5, retreat_dz=0.10,
                 home_tol=0.03, phase_timeout=60, speed=1.0, log=print, bounds=None, rot_tol=0.12,
                 return_home=True):
        self.return_home = bool(return_home)   # False: hand back to the learned policy right after the retreat
        self.drop = {c: np.asarray(p, float) for c, p in drop.items()}
        self.home = np.asarray(home, float)
        self.hand_open = np.asarray(hand_open, float)
        for name, pose in [("home", self.home), *self.drop.items()]:
            if (pose.shape != (7,) or not np.isfinite(pose).all()
                    or not np.isclose(np.linalg.norm(pose[3:]), 1., atol=.001)):
                raise ValueError(f"carry: {name} pose must be finite XYZ and unit XYZW")
            if bounds is not None and (np.any(pose[:3] < bounds[0]) or np.any(pose[:3] > bounds[1])):
                raise ValueError(f"carry: {name} pose is outside the enabled workspace")
        self.z_ceiling = np.inf if bounds is None else bounds[1][2]
        self.rot_tol = rot_tol
        self.carry_z = carry_z            # None: max(start z + 0.04, drop z)
        s = float(speed)
        positive = (s, travel_step, rot_step, vertical_step, settle_tol, home_tol, rot_tol)
        timers = (settle_ticks, settle_timeout, open_ticks, wait_ticks, phase_timeout)
        if (not np.isfinite(positive).all() or min(positive) <= 0
                or any(not isinstance(t, int) or t < 1 for t in timers)
                or not np.isfinite(retreat_dz) or retreat_dz < 0
                or (carry_z is not None and not np.isfinite(carry_z))):
            raise ValueError("carry: invalid speed, waypoint, tolerance or phase duration")
        self.travel_step, self.rot_step, self.vertical_step = travel_step * s, rot_step * s, vertical_step * s
        self.settle_tol, self.settle_ticks = settle_tol, settle_ticks
        self.settle_timeout = max(1, int(settle_timeout / s))
        self.open_ticks, self.wait_ticks = open_ticks, wait_ticks
        self.retreat_dz, self.home_tol = retreat_dz, home_tol
        self.phase_timeout = max(1, int(phase_timeout / s))
        self.log = log
        self.phase = DONE

    def start(self, colour, flange, hand_hold, drop_offset_xy=None):
        """Begin a carry from the measured flange pose holding the hand at `hand_hold` (the current grip command).
        `drop_offset_xy` (m) shifts the drop target, e.g. by how far the fitted tray moved from the demo median."""
        self.colour = colour
        self.target = self.drop[colour].copy()
        if drop_offset_xy is not None:
            self.target[:2] += np.asarray(drop_offset_xy, float)
        self.cmd = np.asarray(flange, float).copy()
        self.hand_hold = np.asarray(hand_hold, float).copy()
        self.last_hand = self.hand_hold
        cz = self.carry_z if self.carry_z is not None else max(self.cmd[2] + 0.04, self.target[2])
        self.cz = min(self.z_ceiling, max(cz, self.cmd[2], self.target[2]))
        self.aborted = False
        self.phase, self.ticks, self.ok = RISE, 0, 0
        self.log(f"carry: start -> {colour} drop {np.round(self.target[:3], 3).tolist()} carry_z {self.cz:.3f}")

    @property
    def done(self):
        return self.phase == DONE

    def _go(self, goal, step):
        pos = _step(self.cmd[:3], goal[:3], step)
        quat = _slerp_step(self.cmd[3:], goal[3:], self.rot_step)
        self.cmd = np.r_[pos, quat]

    def _next(self, phase):
        self.phase, self.ticks, self.ok = phase, 0, 0

    def _abort(self, flange):
        self.log(f"carry: aborted during {PHASES[self.phase]}; returning control")
        self.cmd = flange.copy()
        self.aborted = True
        self._next(DONE)

    def _at(self, flange, goal, tol):
        return np.linalg.norm(flange[:3] - goal[:3]) < tol and _angle(flange[3:], goal[3:]) < self.rot_tol

    def act(self, flange, *, resume_hand=None, hand_is_open=None):
        """One tick: returns (arm pose (7,), hand (17,))."""
        flange = np.asarray(flange, float)
        if resume_hand is not None:
            # A discarded tick may have advanced the phase without publishing its hand command.
            self.cmd, self.ok = flange.copy(), 0
            lost_grip = self.phase < OPEN and hand_is_open
            displaced_at_release = self.phase in (OPEN, WAIT) and not self._at(flange, self.target, self.settle_tol)
            if lost_grip or displaced_at_release:
                self._abort(flange)
                self.last_hand = np.asarray(resume_hand, float).copy()
                return self.cmd.copy(), self.last_hand.copy()
            if self.phase == TRAVEL and flange[2] < self.cz - 0.02:
                self._next(RISE)
        self.ticks += 1
        hand = self.hand_hold
        if self.phase == RISE:
            goal = np.r_[self.cmd[:2], self.cz, self.cmd[3:]]
            self._go(goal, self.vertical_step)
            if flange[2] >= self.cz - 0.02:
                self._next(TRAVEL)
            elif self.ticks >= self.phase_timeout:
                self._abort(flange)
        elif self.phase == TRAVEL:
            goal = np.r_[self.target[:2], max(self.cz, self.target[2]), self.target[3:]]
            self._go(goal, self.travel_step)
            if self._at(flange, goal, self.settle_tol):
                self._next(SETTLE)
            elif self.ticks >= self.phase_timeout:
                self._abort(flange)
        elif self.phase == SETTLE:
            self._go(self.target, self.vertical_step)
            near = self._at(flange, self.target, self.settle_tol)
            self.ok = self.ok + 1 if near else 0
            if self.ok >= self.settle_ticks:
                self._next(OPEN)
            elif self.ticks >= self.settle_timeout:
                self._abort(flange)
        elif self.phase == OPEN:
            if self.ticks == 1 and not self._at(flange, self.target, self.settle_tol):
                self._abort(flange)
            else:
                hand = self.hand_open
                self._go(self.target, self.vertical_step)
                if self.ticks >= self.open_ticks:
                    self._next(WAIT)
        elif self.phase == WAIT:
            hand = self.hand_open
            if self.ticks >= self.wait_ticks and (hand_is_open is None or hand_is_open):
                self.retreat_goal = np.r_[self.cmd[:2], min(self.z_ceiling, self.cmd[2] + self.retreat_dz), self.cmd[3:]]
                self._next(RETREAT)
            elif self.ticks >= max(self.phase_timeout, self.wait_ticks):
                self._abort(flange)
        elif self.phase == RETREAT:
            hand = self.hand_open
            self._go(self.retreat_goal, self.vertical_step * 1.5)
            if flange[2] >= self.retreat_goal[2] - 0.03:
                if self.return_home:
                    self._next(HOME)
                else:
                    self._next(DONE)
                    self.log("carry: done (no return home)")
            elif self.ticks >= self.phase_timeout:
                self._abort(flange)
        elif self.phase == HOME:
            hand = self.hand_open
            self._go(self.home, self.travel_step)
            at = self._at(flange, self.home, self.home_tol)
            self.ok = self.ok + 1 if at else 0
            if self.ok >= 3:
                self._next(DONE)
                self.log("carry: done")
            elif self.ticks >= self.phase_timeout:
                self._abort(flange)
        else:
            hand = self.last_hand
        self.last_hand = hand
        return self.cmd.copy(), hand.copy()
