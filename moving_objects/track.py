"""Lets pi0.5 follow an object that moves.

A plan of pi0.5 belongs to the picture it was made from. While the model thinks and the arm carries the plan out, the object moves on. Track measures
where the object is in every step and gives the hand the same extra movement, so the plan stays aligned with the object. The model itself is unchanged.

    track = Track()
    track.see(xy, sureness)                  # every step of the arm (50 ms): place of the object in m, for example from finder.py
    track.new_plan(asked)                    # when a plan arrives: the step whose picture it was made from
    action = track.shift(action, step, hand) # before every action is sent to the arm
"""
import numpy as np

FULL = .0125                                                                  # m: way of the hand in one step at a command of 1 (LIBERO's controller)


class Track:
    def __init__(self, delay=1, reach=.16, sure=.04, spread=.012):
        """delay: a measurement is known so many steps later. reach: follow only when the hand is closer to the object than this (m).
        sure: below this sureness the object counts as covered. spread: places further than this from a straight line (m) are not extended by their speed."""
        self.delay, self.reach, self.sure, self.spread = delay, reach, sure, spread
        self.places, self.last, self.base = [], None, None                    # measured places; last good one; where the object was in the picture of the plan
        self.total, self.given, self.log = np.zeros(2), np.zeros(2), {}       # extra way of the hand: altogether, since the picture of this plan, before every step
        self.closed = 0                                                       # so many steps ago the fingers were told to close

    def see(self, xy, sureness=1.0):
        self.places.append(np.asarray(xy[:2], float) if sureness >= self.sure else np.full(2, np.nan))

    def now(self, step):
        """Where the object is at this step: a straight line through the last six places, extended over the delay."""
        p = np.array(self.places[:max(1, step - self.delay + 1)][-6:])
        if np.isnan(p).any():
            return self._covered(step)
        if len(p) < 3:
            return p[-1]
        x = np.arange(len(p)) - (len(p) - 1); speed, place = np.polyfit(x, p, 1)
        straight = np.abs(p - (np.outer(x, speed) + place)).max() < self.spread
        return place + speed * min(self.delay, 3) if straight else p[-1]

    def _covered(self, step):
        """The hand hides the object: go on with the speed of the last six good places, for at most 10 steps."""
        end = max(1, step - self.delay + 1)
        good = np.array([j for j in range(max(0, end - 25), end) if not np.isnan(self.places[j]).any()][-6:], int)
        if len(good) == 0:
            return self.last if self.last is not None else self.base if self.base is not None else np.full(2, np.nan)
        p = np.array([self.places[j] for j in good]); self.last = p[-1]
        if len(good) >= 3:
            speed, place = np.polyfit(good - good[-1], p, 1); self.last = place + speed * min(step - good[-1], 10)
        return self.last

    def new_plan(self, asked):
        p = np.array(self.places[max(0, asked - 1):asked + 2])
        self.base = p.mean(0) if not np.isnan(p).any() else self._covered(asked + self.delay)
        self.given = self.total - self.log.get(asked, self.total)             # what the hand was given since that picture counts already

    def shift(self, action, step, hand):
        """action: 7 numbers of LIBERO (x, y, z, rotation, gripper; above 0 = close). hand: its place in m. Ends when the fingers have been closing for 10 steps."""
        action = np.array(action, float); self.log[step] = self.total.copy()
        self.closed = self.closed + 1 if action[6] > 0 else 0; at = self.now(step)
        if np.isnan(at).any() or np.isnan(self.base).any() or self.closed >= 10 or np.linalg.norm(at - hand[:2]) >= self.reach:
            return action
        extra = np.clip(at - self.base - self.given, -.012, .012)             # at most 1.2 cm per step
        self.given = self.given + extra; self.total = self.total + extra
        action[:2] = np.clip(action[:2] + extra / FULL, -1, 1)
        return action
