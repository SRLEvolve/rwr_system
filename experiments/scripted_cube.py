"""Image-driven C0 child. Absolute station flange xyz/xyzw and ORCA radians at 10 Hz."""
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from cube_detector import CubeDetector, Geometry


@dataclass(frozen=True)
class Motion:
    dt: float = .1
    travel: float = .25
    angular: float = 1.2
    leash: float = .06
    arrival: float = .018
    angle_tol: float = np.deg2rad(9)
    seat_tol: float = .012
    seat_wait: float = 1.5
    reaim: float = .02
    same_spot: float = .035
    verify_ticks: int = 3
    wrist_votes: int = 2
    tries_per_face: int = 3
    face_angle: float = np.pi / 2
    faces: int = 4
    closing_s: float = 1.
    thumb_lead_s: float = .25
    opening_s: float = .5
    release_speed: float = .03
    release_settle_ticks: int = 2
    retreat_m: float = .10
    open_flex: float = .30
    flex: tuple = (6, 7, 9, 10, 12, 13, 15, 16)
    timeouts: dict = field(default_factory=lambda: dict(FIND=4., PREGRASP=7., DESCEND=7., CLOSE=2.,
        LIFT=6., VERIFY=1.5, RETRY=2., CARRY=10., RELEASE=2., RETREAT=9.))


def shift_z(pose, dz):
    p = pose.copy()
    p[2] += dz
    return p


def step_pose(ref, measured, goal, distance, angle, leash):
    """Advance a Cartesian reference with a measured-position leash and shortest-arc rotation."""
    d = goal[:3] - ref[:3]
    length = np.linalg.norm(d)
    step = min(distance, max(0., leash - np.linalg.norm(ref[:3] - measured[:3])))
    pos = ref[:3] + d * min(1., step / max(length, 1e-12))
    start, end = Rotation.from_quat([ref[3:], goal[3:]])
    delta = (end * start.inv()).as_rotvec()
    quat = (Rotation.from_rotvec(delta * min(1., angle/max(np.linalg.norm(delta), 1e-12))) * start).as_quat()
    if np.dot(quat, ref[3:]) < 0:
        quat *= -1
    return np.r_[pos, quat]


class ScriptedCube:
    def __init__(self, geometry: dict, stats: dict, colour="red", speed=1.0, log=print):
        self.m = Motion()
        self.det = CubeDetector(Geometry(geometry))
        self.stats = stats["colours"]
        # Earlier ctrl_v1 bundles use the original front-camera verification.
        self.wrist_gate = stats.get("lift_verification")
        self.verify_window = deque(maxlen=self.m.verify_ticks)
        self.real_offset = np.asarray(geometry.get("real_offset_xy", stats["pairing"]["real_offset_xy"]))
        self.lever = np.asarray(geometry["die_in_flange"])
        self.open, self.pre, self.closed = (np.array(geometry[k], float) for k in ("open", "preshape", "close"))
        self.colour_name = colour
        self.explicit_colour = False
        self.log = log
        self.set_speed(speed)
        self.reset_policy()

    def set_colour(self, c):
        if c not in self.stats:
            raise ValueError(f"unknown colour {c}")
        self.colour_name = c
        self.explicit_colour = True
        if self.phase in ("PREGRASP", "DESCEND", "RETRY") and c != self.cycle_colour:
            self._go("FIND", "new pickup colour")

    def set_speed(self, s):
        if not np.isfinite(s) or s <= 0:
            raise ValueError("speed must be positive and finite")
        self.speed = float(s)

    def reset_policy(self):
        self.phase = "FIND"
        self.elapsed = self.at_seat = 0.
        self.ref = self.seat = self.spot = self.last_det = None
        self.prev_xyz = None
        self.tries = self.present = self.absent = self.leg = 0
        self.cycle_colour = self.colour_name
        self.event = ""
        self.fit_due = True
        self.verify_window.clear()

    def start_episode(self):
        self.explicit_colour = False
        self.det = CubeDetector(self.det.geo)
        self.reset_policy()

    def _go(self, phase, event=""):
        self.phase, self.elapsed, self.leg, self.at_seat = phase, 0., 0, 0.
        self.present = self.absent = 0
        self.settled = 0
        self.event = event
        self.verify_window.clear()
        if event:
            self.log(f"C0 {event} -> {phase}")

    def _aim(self, hit):
        d = self.stats[self.cycle_colour]
        fit = d["pairing"]
        self.spot = np.array(hit.xyz[:2])
        base = Rotation.from_quat(d["grasp"]["mean_xyzw"])
        a = self.m.face_angle
        yaw = (hit.yaw - fit["demo_yaw_rad"] + a/2) % a - a/2
        spread = np.deg2rad(d["grasp"]["angle_from_mean_deg"]["p90"])
        yaw = np.clip(yaw, -spread, spread) + (self.tries // self.m.tries_per_face % self.m.faces)*a
        turn = Rotation.from_euler("z", yaw)
        orientation = turn * base
        # Only the flange-to-die lever rotates. The fitted camera translation stays in world axes.
        offset = np.asarray(fit["corrected_cube_to_mean_flange_xy"])
        xy = self.spot + self.real_offset + offset + (base.apply(self.lever)-orientation.apply(self.lever))[:2]
        self.seat = np.r_[xy, d["grasp"]["xyz"]["median"][2], orientation.as_quat()]

    def _near(self, measured, goal):
        angle = (Rotation.from_quat(goal[3:]) * Rotation.from_quat(measured[3:]).inv()).magnitude()
        return np.linalg.norm(measured[:3]-goal[:3]) <= self.m.arrival and angle <= self.m.angle_tol

    def _track(self, measured, goal, speed=None):
        m = self.m
        self.ref = step_pose(self.ref, measured, goal, (m.travel if speed is None else speed)*m.dt*self.speed,
                             m.angular*m.dt*self.speed, m.leash)

    def _verify_lift(self, seen, wrist_colour, measured_hand, timeout):
        """Return pass and, on a definitive miss or timeout, the reason to reopen."""
        m = self.m
        self.present = self.present+1 if seen else 0
        self.absent = 0 if seen else self.absent+1
        if self.wrist_gate is None:
            passed = self.absent >= m.verify_ticks
            if self.present >= m.verify_ticks:
                return False, "VERIFY cube at spot"
            return passed, "VERIFY uncertain" if timeout else ""

        threshold = self.wrist_gate.get("min_finger_gap_rad")
        flex = list(m.flex)
        gap = float(np.mean(self.closed[flex]-measured_hand[flex]))
        self.verify_window.append((wrist_colour == self.cycle_colour, not seen, gap))
        if len(self.verify_window) < m.verify_ticks:
            return False, ""
        wrist, clear, gaps = zip(*self.verify_window)
        wrist_ok = sum(wrist) >= m.wrist_votes
        blocked = threshold is None or sum(g > threshold for g in gaps) >= m.wrist_votes
        # A disappearing floor detection corroborates two wrist votes. Unanimous wrist
        # evidence can resolve a contradictory front projection of the raised die.
        supported = sum(clear) >= m.wrist_votes or all(wrist)
        if wrist_ok and blocked and supported:
            return True, ""
        if not wrist_ok and self.present >= m.verify_ticks:
            return False, "VERIFY cube at spot, wrist unconfirmed"
        if timeout:
            if not wrist_ok:
                return False, "VERIFY wrist unconfirmed"
            return False, "VERIFY finger gap" if not blocked else "VERIFY conflicting front"
        return False, ""

    def _tick(self, p, h, hit, wrist_colour=None):
        m = self.m
        phase = self.phase
        d = self.stats[self.cycle_colour]
        measured_speed = np.inf if self.prev_xyz is None else np.linalg.norm(p[:3]-self.prev_xyz)/m.dt
        self.prev_xyz = p[:3].copy()
        self.elapsed += m.dt
        timeout = self.elapsed >= m.timeouts[phase] / self.speed
        hand = self.open
        if phase == "FIND":
            self.ref = p.copy()
            hand = h.copy() if hit is None else self.open
            if hit is not None:
                if not self.explicit_colour and np.mean(h[list(m.flex)]) <= m.open_flex:
                    self.colour_name = hit.colour
                self.cycle_colour = self.colour_name
                self._aim(hit)
                self._go("PREGRASP")
            elif timeout:
                self._go("FIND", "FIND timeout")
                self.fit_due = True
        elif phase == "PREGRASP":
            if hit is not None and hit.colour == self.cycle_colour and np.linalg.norm(hit.xyz[:2]-self.spot) > m.reaim:
                self._aim(hit)
            goal = shift_z(self.seat, d["hover_m"]["median"])
            if p[2] < goal[2]-m.arrival and np.linalg.norm(p[:2]-goal[:2]) > m.reaim:
                goal[:2] = self.ref[:2]
            self._track(p, goal)
            if self._near(p, shift_z(self.seat, d["hover_m"]["median"])):
                self._go("DESCEND")
        elif phase == "DESCEND":
            hand = self.pre
            self._track(p, self.seat, d["descent_m_s"]["median"])
            if np.linalg.norm(self.ref[:3]-self.seat[:3]) < 1e-6:
                self.at_seat += m.dt
            if np.linalg.norm(p[:3]-self.seat[:3]) <= m.seat_tol or self.at_seat + 1e-9 >= m.seat_wait:
                self._go("CLOSE")
        elif phase == "CLOSE":
            u = np.full_like(self.pre, (self.elapsed-m.thumb_lead_s)/(m.closing_s-m.thumb_lead_s))
            u[1:5] = self.elapsed/(m.closing_s-m.thumb_lead_s)
            u[0] = self.elapsed/m.closing_s
            u = np.clip(u, 0., 1.)
            hand = self.pre + u*u*(3.-2.*u)*(self.closed-self.pre)
            if self.elapsed + 1e-9 >= m.closing_s:
                self.lift = shift_z(self.ref, d["lift_m"]["median"])
                self._go("LIFT")
        elif phase == "LIFT":
            hand = self.closed
            self._track(p, self.lift, d["lift_m_s"]["median"])
            if self._near(p, self.lift):
                self._go("VERIFY")
        elif phase == "VERIFY":
            hand = self.closed
            seen = hit is not None and hit.colour == self.cycle_colour and np.linalg.norm(hit.xyz[:2]-self.spot) <= m.same_spot
            passed, reason = self._verify_lift(seen, wrist_colour, h, timeout)
            if passed:
                self.drop = np.r_[d["release"]["xyz"]["median"], d["release"]["mean_xyzw"]]
                z = max(self.lift[2], self.drop[2])
                self.via = self.lift.copy()
                self.via[2] = z
                self.across = self.drop.copy()
                self.across[2] = z
                self._go("CARRY")
            elif reason:
                self.tries += 1
                self._go("RETRY", reason)
        elif phase == "RETRY":
            if self.elapsed + 1e-9 >= m.opening_s:
                if hit is None:
                    self._go("FIND")
                else:
                    self._aim(hit)
                    self._go("PREGRASP")
        elif phase == "CARRY":
            hand = self.closed
            goal = (self.via, self.across, self.drop)[self.leg]
            self._track(p, goal)
            near = self._near(p, goal)
            if self.leg == 2:
                self.settled = self.settled+1 if near and measured_speed <= m.release_speed else 0
                if self.settled >= m.release_settle_ticks:
                    self._go("RELEASE")
            elif near:
                self.leg += 1
        elif phase == "RELEASE":
            if self.elapsed + 1e-9 >= m.opening_s:
                self.retreat = shift_z(p, m.retreat_m)
                self._go("RETREAT")
        elif phase == "RETREAT":
            goal = self.retreat if self.leg == 0 else np.r_[d["home"]["xyz"]["median"], d["home"]["median_xyzw"]]
            self._track(p, goal)
            if self._near(p, goal):
                if self.leg == 0:
                    self.leg = 1
                else:
                    self.tries = 0
                    self._go("FIND")
        if self.phase == phase and timeout and phase != "FIND":
            # For a held die keep the hand closed and replan from feedback. Release only at the drop pose.
            if phase == "LIFT":
                self.tries += 1
                self._go("RETRY", "LIFT timeout over pickup")
            elif phase == "CARRY":
                self.ref = p.copy()
                self.via = p.copy()
                self.via[2] = max(p[2], self.across[2])
                self._go(phase, phase+" timeout")
            elif phase not in ("CLOSE", "RELEASE", "RETRY", "VERIFY"):
                self._go("FIND", phase+" timeout")
        return self.ref, hand

    @torch.inference_mode()
    def predict_action(self, obs, dbg_info=None):
        front = obs["side_view_images"][0].detach().cpu().numpy()
        if self.fit_due:
            pose, _ = self.det.fit_tray(front)
            self.fit_due = pose is None
        return self.predict_with_detection(obs, dbg_info, self.det.locate(front))

    def predict_with_detection(self, obs, dbg_info, detection):
        """MetaPolicy already evaluated the same front image. Reuse that detection for this tick."""
        p, h = (obs[k][0].detach().cpu().numpy().astype(float) for k in ("qpos_arm", "qpos_hand"))
        self.last_det, self.event = detection, ""
        phase = self.phase
        wrist = None
        if phase == "VERIFY" and self.wrist_gate is not None:
            wrist, _ = self.det.held_colour(obs["wrist_view_images"][0].detach().cpu().numpy())
        arm, hand = self._tick(p, h, detection, wrist)
        if dbg_info is not None:
            dbg_info["scripted_phase"] = np.array(phase.encode("ascii"))  # HDF5 scalar byte string
        return {"actions_arm": torch.from_numpy(arm.copy())[None],
                "actions_hand": torch.from_numpy(hand.copy())[None]}
