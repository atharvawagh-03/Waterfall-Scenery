"""Scenic Waterfall Cycle — Procedural Pixel-Art Animation.

Renders a continuous 4-phase seasonal & day-night cycle inspired by pixel-art
scenic waterfalls:
  1. Snowy Day     - Snowfall, snow-dusted mountains/cliffs/tree, icy banks & icicles
  2. Chilled Night - Deep starry night, glowing full moon, streaking meteors
  3. Sunny Spring  - Bright sunlight, lush green grass & vines, pink cherry blossoms,
                     wind-blown petals, and fluttering butterflies below the tree
  4. Firefly Night - Moonlit cherry blossoms and pulsing fireflies glowing below

Controls:
  Space       Pause / Resume
  1 / 2 / 3/4 Jump to Snowy Day / Chilled Night / Sunny Spring / Firefly Night
  Left/Right  Step backward / forward in time
  G           Toggle subtle pixel-grid display overlay
  H           Toggle bottom status bar
  R           Restart cycle from the beginning
  Esc / Q     Quit
"""

from __future__ import annotations

import argparse
import math
import os
import time
import tkinter as tk
from dataclasses import dataclass
from typing import Dict, Tuple

import cv2
import numpy as np
from PIL import Image, ImageTk

# Internal pixel-art canvas dimensions (portrait 6:7 ratio matching reference)
PW = 192
PH = 224

# Total seamless cycle length in seconds (4 phases x 12s each)
LOOP = 48.0
PHASE_LEN = LOOP / 4.0
TAU = 2.0 * math.pi


def smoothstep(edge0: float, edge1: float, x: np.ndarray | float) -> np.ndarray | float:
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def clamp01(x: np.ndarray | float) -> np.ndarray | float:
    return np.clip(x, 0.0, 1.0)


def lerp(a: np.ndarray | float, b: np.ndarray | float, t: np.ndarray | float) -> np.ndarray | float:
    return a + (b - a) * t


def rgb(r: float, g: float, b: float) -> np.ndarray:
    return np.array([r, g, b], dtype=np.float32)


def value_noise_2d(
    h: int,
    w: int,
    scale_y: float,
    scale_x: float,
    seed: int,
    repeat_y: int = 0,
    repeat_x: int = 0,
) -> np.ndarray:
    """Fast vectorized bilinear value noise over a (h, w) grid."""
    rng = np.random.default_rng(seed)
    gh = max(4, int(math.ceil(h / scale_y)) + 2)
    gw = max(4, int(math.ceil(w / scale_x)) + 2)
    if repeat_y > 0:
        gh = max(2, repeat_y)
    if repeat_x > 0:
        gw = max(2, repeat_x)
    grid = rng.random((gh, gw), dtype=np.float32)

    yy = np.arange(h, dtype=np.float32)[:, None] / scale_y
    xx = np.arange(w, dtype=np.float32)[None, :] / scale_x

    y0 = np.floor(yy).astype(np.int32)
    x0 = np.floor(xx).astype(np.int32)
    fy = yy - y0
    fx = xx - x0
    fy = fy * fy * (3.0 - 2.0 * fy)
    fx = fx * fx * (3.0 - 2.0 * fx)

    if repeat_y > 0:
        y0m = y0 % gh
        y1m = (y0 + 1) % gh
    else:
        y0m = np.clip(y0, 0, gh - 1)
        y1m = np.clip(y0 + 1, 0, gh - 1)
    if repeat_x > 0:
        x0m = x0 % gw
        x1m = (x0 + 1) % gw
    else:
        x0m = np.clip(x0, 0, gw - 1)
        x1m = np.clip(x0 + 1, 0, gw - 1)

    v00 = grid[y0m, x0m]
    v01 = grid[y0m, x1m]
    v10 = grid[y1m, x0m]
    v11 = grid[y1m, x1m]
    return (v00 * (1 - fx) + v01 * fx) * (1 - fy) + (v10 * (1 - fx) + v11 * fx) * fy


def fbm_2d(h: int, w: int, base_scale: float, octaves: int, seed: int) -> np.ndarray:
    acc = np.zeros((h, w), dtype=np.float32)
    amp = 1.0
    norm = 0.0
    scale = base_scale
    for i in range(octaves):
        acc += amp * value_noise_2d(h, w, scale, scale, seed + i * 37)
        norm += amp
        amp *= 0.5
        scale = max(1.5, scale * 0.5)
    return acc / norm


@dataclass
class CycleState:
    t: float
    phase_name: str
    phase_index: int
    winter: float
    spring: float
    day: float
    night: float
    snow_cover: float
    ice_cover: float
    snowfall: float
    meteors: float
    moon: float
    stars: float
    sunlight: float
    petals: float
    butterflies: float
    fireflies: float


def compute_cycle_state(t_raw: float) -> CycleState:
    """Compute smooth cyclic weights for all 4 phases with seamless wrap-around.

    0..12s  : Snowy Day
    12..24s : Chilled Night (Moon & Meteors)
    24..36s : Bright Sunny Day (Cherry Blossom, Petals, Butterflies)
    36..48s : Firefly Night (Moonlit Cherry Blossom & Fireflies)
    """
    t = t_raw % LOOP
    u = t / LOOP  # [0, 1)

    def window_wave(start: float, end: float, fade: float) -> float:
        """Periodic smooth plateau over [start, end] in [0, 1)."""
        # Distance wrapped to [-0.5, 0.5]
        mid = 0.5 * (start + end)
        half = 0.5 * (end - start)
        d = ((u - mid + 0.5) % 1.0) - 0.5
        ad = abs(d)
        if ad <= half - fade:
            return 1.0
        if ad >= half + fade:
            return 0.0
        s = (ad - (half - fade)) / (2.0 * fade)
        return float(1.0 - s * s * (3.0 - 2.0 * s))

    # Winter covers phases 0 & 1 (u in 0.00..0.50); Spring covers 2 & 3 (u in 0.50..1.00)
    winter = window_wave(0.00, 0.50, 0.055)
    spring = 1.0 - winter

    # Day covers Snowy Day (0.00..0.25) and Sunny Day (0.50..0.75)
    day = max(window_wave(0.00, 0.25, 0.045), window_wave(0.50, 0.75, 0.045))
    night = 1.0 - day

    snow_day = window_wave(0.00, 0.25, 0.045)
    chilled_night = window_wave(0.25, 0.50, 0.045)
    sunny_day = window_wave(0.50, 0.75, 0.045)
    firefly_night = window_wave(0.75, 1.00, 0.045)

    # Snow & ice stay present throughout winter, melting rapidly during dawn into sunny spring
    snow_cover = window_wave(0.00, 0.50, 0.05)
    ice_cover = window_wave(-0.01, 0.49, 0.055)

    # Active snowfall strongest in Snowy Day, lighter frost flurries in Chilled Night
    snowfall = float(np.clip(snow_day * 1.0 + chilled_night * 0.35, 0.0, 1.0))
    meteors = chilled_night
    moon = night
    stars = night
    sunlight = sunny_day
    petals = sunny_day
    butterflies = sunny_day
    fireflies = firefly_night

    idx = int(u * 4.0) % 4
    names = ["snowy day", "chilled night", "sunny spring", "firefly night"]

    return CycleState(
        t=t,
        phase_name=names[idx],
        phase_index=idx,
        winter=winter,
        spring=spring,
        day=day,
        night=night,
        snow_cover=snow_cover,
        ice_cover=ice_cover,
        snowfall=snowfall,
        meteors=meteors,
        moon=moon,
        stars=stars,
        sunlight=sunlight,
        petals=petals,
        butterflies=butterflies,
        fireflies=fireflies,
    )


class SceneGeometry:
    """Precomputed pixel-art masks, depth layers, and procedural textures."""

    def __init__(self, h: int = PH, w: int = PW) -> None:
        self.h = h
        self.w = w
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        self.yy = yy
        self.xx = xx

        # Precompute reusable procedural noise maps
        self.noise_coarse = fbm_2d(h, w, 18.0, 4, seed=101)
        self.noise_med = fbm_2d(h, w, 7.0, 3, seed=202)
        self.noise_fine = fbm_2d(h, w, 2.5, 2, seed=303)
        self.dither = ((yy.astype(np.int32) * 3 + xx.astype(np.int32) * 5) % 4) / 4.0

        # Seamless vertical scrolling waterfall ribbons
        self.flow_a = value_noise_2d(h * 2, w, 14.0, 2.4, seed=401, repeat_y=32)
        self.flow_b = value_noise_2d(h * 2, w, 7.5, 1.6, seed=402, repeat_y=48)
        self.flow_c = value_noise_2d(h * 2, w, 4.0, 1.1, seed=403, repeat_y=64)

        # Seamless horizontal surface ripples for the river & plunge pool
        self.horiz_a = value_noise_2d(h, w * 2, 1.6, 12.0, seed=501, repeat_x=32)
        self.horiz_b = value_noise_2d(h, w * 2, 1.2, 7.0, seed=502, repeat_x=48)

        self._build_terrain(yy, xx)
        self._build_water(yy, xx)
        self._build_ground_and_bench(yy, xx)
        self._build_tree(yy, xx)
        self._build_foliage_extras(yy, xx)
        self._precompute_slices()

    def _precompute_slices(self) -> None:
        """Precompute 1D compressed arrays, flat indices, and sky-band slices for 30+ FPS."""
        w = self.w
        def flat_idx(mask: np.ndarray) -> np.ndarray:
            ys, xs = np.nonzero(mask)
            return (ys * w + xs).astype(np.int32)

        self.sky_rows = int(np.max(np.where(self.sky)[0])) + 1 if np.any(self.sky) else 42
        self.sky_sub = self.sky[: self.sky_rows]
        self.sky_yf_sub = clamp01(self.yy[: self.sky_rows] / 42.0)[..., None]
        self.sky_only_sub = self.sky_sub[..., None]

        # Precompute moon distance & halo on sky slice once
        mx, my = 104.0, 14.5
        moon_dist = np.hypot(self.xx[: self.sky_rows] - mx, self.yy[: self.sky_rows] - my)
        self.moon_halo_sub = (np.exp(-(moon_dist / 13.0) ** 2) * 0.45 * self.sky_sub)[..., None]
        self.moon_disc_sub = (smoothstep(6.2, 5.1, moon_dist) * self.sky_sub)[..., None]
        self.moon_tex_sub = (0.94 + 0.06 * self.noise_fine[: self.sky_rows])[..., None]

        self.idx_mtn = flat_idx(self.distant_mtn)
        self.idx_mtn_snow = flat_idx(self.distant_mtn_snow)
        self.idx_rim_trunks = flat_idx(self.rim_trunks)
        self.rim_trunks_noise_1d = self.noise_fine[self.rim_trunks, None]
        self.idx_rim_trees = flat_idx(self.rim_trees)
        self.idx_rim_snow = flat_idx(self.rim_tree_snow)
        self.rim_trees_shade_1d = self.rim_trees_shade[self.rim_trees, None]

        self.idx_recess = flat_idx(self.canyon_recess)
        self.recess_noise_1d = self.noise_med[self.canyon_recess, None]
        self.idx_left = flat_idx(self.left_cliff)
        self.left_factor_1d = clamp01(
            self.left_rock_shade * (0.55 + 0.45 * self.left_rock_sun)
        )[self.left_cliff, None]
        self.idx_right = flat_idx(self.right_cliff)
        self.right_factor_1d = self.right_rock_shade[self.right_cliff, None]
        self.idx_vines = flat_idx(self.vines)
        self.vines_noise_1d = self.noise_fine[self.vines, None]
        self.idx_cliff_snow = flat_idx(self.cliff_snow_mask)
        self.cliff_snow_noise_1d = self.noise_fine[self.cliff_snow_mask, None]
        self.idx_icicles = flat_idx(self.icicles)
        self.icicles_noise_1d = self.noise_fine[self.icicles, None]

        self.idx_ground = flat_idx(self.ground)
        self.ground_shade_1d = self.ground_shade[self.ground, None]
        self.ground_shadow_1d = self.tree_ground_shadow[self.ground, None]
        self.idx_shore = flat_idx(self.shore_bank)
        self.shore_noise_1d = self.noise_fine[self.shore_bank, None]
        self.idx_boulders = flat_idx(self.boulders)
        self.boulder_shade_1d = self.boulder_shade[self.boulders, None]
        self.boulder_top_1d = self.boulder_top[self.boulders, None]
        self.idx_right_bush = flat_idx(self.right_bush)
        self.right_bush_noise_1d = self.noise_fine[self.right_bush, None]
        self.idx_left_bush = flat_idx(self.left_bush)
        self.left_bush_noise_1d = self.noise_fine[self.left_bush, None]
        self.idx_bench = flat_idx(self.bench)
        self.bench_shade_1d = self.bench_shade[self.bench, None]
        self.idx_bench_snow = flat_idx(self.bench_snow)

        self.idx_trunk = flat_idx(self.tree_trunk)
        self.trunk_noise_1d = clamp01(0.45 + 0.45 * self.noise_fine[self.tree_trunk, None])
        self.idx_canopy = flat_idx(self.tree_canopy)
        self.canopy_light_1d = self.canopy_light[self.tree_canopy, None]
        self.canopy_xx_1d = self.xx[self.tree_canopy, None]
        self.canopy_yy_1d = self.yy[self.tree_canopy, None]

        # Waterfall & stream 1D coordinates for masked flow evaluation
        self.wf_ys, self.wf_xs = np.nonzero(self.waterfall)
        self.idx_wf = (self.wf_ys * w + self.wf_xs).astype(np.int32)
        self.wf_u_edge_1d = (
            0.76
            + 0.24
            * (smoothstep(0.0, 0.08, self.wf_u) * smoothstep(1.0, 0.92, self.wf_u))
        )[self.waterfall, None]
        self.wf_center_glow_1d = (1.0 - 0.55 * np.abs(self.wf_u - 0.48) * 2.0)[self.waterfall]
        self.wf_crest_1d = (smoothstep(37.0, 32.0, self.yy) * 0.55)[self.waterfall]
        self.wf_plunge_fade_1d = smoothstep(140.0, 174.0, self.yy[self.waterfall])

        self.wa_ys, self.wa_xs = np.nonzero(self.water_all)
        self.idx_wa = (self.wa_ys * w + self.wa_xs).astype(np.int32)
        self.pool_foam_1d = np.exp(
            -(((self.xx[self.water_all] - 104.0) / 30.0) ** 2 + ((self.yy[self.water_all] - 172.0) / 8.0) ** 2)
        )
        wa_yy = self.yy[self.water_all]
        wa_xx = self.xx[self.water_all]
        shimmer_w = 8.0 + 0.06 * (wa_yy - 165.0)
        self.shimmer_1d = np.exp(-((wa_xx - 107.0 - 4.0 * np.sin(wa_yy * 0.14)) / shimmer_w) ** 2)
        self.idx_ice = flat_idx(self.ice_edge)
        self.ice_edge_noise_1d = self.noise_fine[self.ice_edge, None]

        # Multi-lobed billowing fog field rising from waterfall plunge base
        fog_lobes = [
            (104.0, 162.0, 38.0, 16.0, 1.00),
            (74.0, 165.0, 24.0, 13.0, 0.94),
            (132.0, 163.0, 26.0, 14.0, 0.94),
            (91.0, 149.0, 24.0, 16.0, 0.82),
            (116.0, 147.0, 23.0, 15.0, 0.80),
            (104.0, 135.0, 22.0, 15.0, 0.56),
            (80.0, 154.0, 19.0, 12.0, 0.72),
            (128.0, 152.0, 20.0, 13.0, 0.70),
        ]
        mist_falloff = np.zeros((self.h, self.w), dtype=np.float32)
        for fx, fy, rx, ry, amp in fog_lobes:
            d2 = ((self.xx - fx) / rx) ** 2 + ((self.yy - fy) / ry) ** 2
            mist_falloff = np.maximum(mist_falloff, amp * np.exp(-d2 * 0.95))
        # Soft feather into calm plunge pool ripples below y=174
        mist_falloff *= smoothstep(184.0, 170.0, self.yy)
        mist_mask = (
            (self.waterfall | self.water_all | self.canyon_recess | self.left_cliff | self.right_cliff | self.ground)
            & (mist_falloff > 0.02)
        )
        self.mist_ys, self.mist_xs = np.nonzero(mist_mask)
        self.idx_mist = (self.mist_ys * w + self.mist_xs).astype(np.int32)
        self.mist_falloff_1d = mist_falloff[mist_mask]

        # Sunbeam spatial precomputation (only where beam_fade > 0.01)
        beam_fade = (
            smoothstep(10.0, 48.0, self.yy)
            * (1.0 - smoothstep(145.0, 205.0, self.yy))
            * smoothstep(15.0, 65.0, self.xx)
            * (1.0 - smoothstep(140.0, 185.0, self.xx))
        )
        b_mask = beam_fade > 0.01
        self.idx_beam = flat_idx(b_mask)
        self.beam_coord_1d = (self.xx * 0.85 - self.yy * 0.55)[b_mask]
        self.beam_fade_1d = beam_fade[b_mask]

    def _build_terrain(self, yy: np.ndarray, xx: np.ndarray) -> None:
        h, w = self.h, self.w
        x1 = xx[0]  # 1D x coordinates

        # --- Horizon & canyon rim height profile ---
        # Left cliff top slopes slightly from y=24 at x=0 down to y=32 at x=78
        left_rim_y = 24.5 + 7.5 * smoothstep(5.0, 78.0, x1) + 2.0 * np.sin(x1 * 0.11)
        # Right cliff top rises from y=32 at x=128 up to y=18 at x=191
        right_rim_y = 32.0 - 13.0 * smoothstep(126.0, 188.0, x1) + 1.8 * np.cos(x1 * 0.13)

        # Distant mountain silhouettes behind top rim & behind waterfall crest
        dist_mtn_y = (
            27.0
            - 5.0 * np.exp(-((x1 - 36.0) / 24.0) ** 2)
            - 3.5 * np.exp(-((x1 - 104.0) / 14.0) ** 2)
            - 5.5 * np.exp(-((x1 - 165.0) / 22.0) ** 2)
            + 1.5 * np.sin(x1 * 0.27)
        )
        self.distant_mtn = (yy >= dist_mtn_y[None, :]) & (yy < 36.0)
        self.distant_mtn_snow = (
            self.distant_mtn
            & (yy <= dist_mtn_y[None, :] + 2.2)
            & ((self.noise_fine + 0.15) > 0.35)
        )

        # --- Left & right canyon cliff vertical walls ---
        # Waterfall lip is at y=33 between x=77 and x=131
        y1 = yy[:, 0]
        # Left cliff edge curves inward from x=78 at top to x=44 around y=110, then flares slightly
        left_edge_x = (
            79.0
            - 33.0 * smoothstep(32.0, 118.0, y1)
            - 6.0 * smoothstep(118.0, 175.0, y1)
            + 2.5 * np.sin(y1 * 0.12)
            + 2.0 * np.cos(y1 * 0.29)
        )
        # Right cliff edge stays steep around x=130..136, then carves a dark grotto arch at bottom-right
        right_edge_x = (
            130.0
            + 5.0 * smoothstep(32.0, 105.0, y1)
            + 22.0 * smoothstep(138.0, 168.0, y1)
            - 2.0 * np.sin(y1 * 0.14)
        )

        self.left_cliff = (
            (yy >= left_rim_y[None, :])
            & (xx <= left_edge_x[:, None])
            & (yy < 185.0)
        )
        self.right_cliff = (
            (yy >= right_rim_y[None, :])
            & (xx >= right_edge_x[:, None])
            & (yy < 185.0)
        )

        # Recessed canyon back-wall shadows behind waterfall & cliffs (never sky or black gaps!)
        self.canyon_recess = (
            (yy >= 33.0)
            & (yy < 200.0)
            & (~self.left_cliff)
            & (~self.right_cliff)
        )

        # Left cliff rock strata, crevices & sun-facing highlights
        strata = np.sin(yy * 0.33 + self.noise_coarse * 4.5 + xx * 0.04)
        cracks_l = np.abs(np.sin(xx * 0.24 + self.noise_med * 3.8))
        self.left_rock_shade = clamp01(
            0.48
            + 0.25 * strata
            - 0.25 * smoothstep(0.82, 0.99, cracks_l)
            + 0.22 * (1.0 - smoothstep(25.0, 76.0, xx))
            - 0.22 * smoothstep(left_edge_x[:, None] - 10.0, left_edge_x[:, None], xx)
        )
        # Diagonal canyon shadow cast across lower-right part of left cliff
        diag_shadow = smoothstep(-4.0, 8.0, (yy - 70.0) - (xx - 15.0) * 1.15)
        self.left_rock_sun = clamp01(1.0 - 0.62 * diag_shadow)

        # Right cliff rock texture (deeper crevices, mostly in shade)
        r_strata = np.sin(yy * 0.28 - self.noise_coarse * 3.8)
        r_cracks = np.abs(np.sin(xx * 0.28 + self.noise_med * 4.2))
        self.right_rock_shade = clamp01(
            0.34
            + 0.20 * r_strata
            - 0.26 * smoothstep(0.80, 0.99, r_cracks)
            + 0.16 * smoothstep(132.0, 185.0, xx)
        )

        # Subtle snow layers resting on top rims & horizontal rock ledges
        top_snow_l = self.left_cliff & (yy <= left_rim_y[None, :] + 2.4 + 1.1 * self.noise_fine)
        top_snow_r = self.right_cliff & (yy <= right_rim_y[None, :] + 2.6 + 1.1 * self.noise_fine)
        ledge_snow_l = self.left_cliff & (strata > 0.78) & (self.noise_med > 0.48) & (yy < 140.0)
        ledge_snow_r = self.right_cliff & (r_strata > 0.82) & (self.noise_med > 0.52) & (yy < 136.0)
        self.cliff_snow_mask = top_snow_l | top_snow_r | ledge_snow_l | ledge_snow_r

        # Rim silhouette pine trees & top cliff trees
        self._build_rim_trees(yy, xx, left_rim_y, right_rim_y)

        # Sky mask (strictly above cliffs, canyon recess, distant mountains, and rim trees/trunks)
        self.sky = ~(self.left_cliff | self.right_cliff | self.canyon_recess | self.distant_mtn | self.rim_trees | self.rim_trunks)

    def _build_rim_trees(
        self,
        yy: np.ndarray,
        xx: np.ndarray,
        left_rim_y: np.ndarray,
        right_rim_y: np.ndarray,
    ) -> None:
        rim_foliage = np.zeros((self.h, self.w), dtype=bool)
        rim_trunks = np.zeros((self.h, self.w), dtype=bool)
        rim_snow = np.zeros((self.h, self.w), dtype=bool)
        rim_shade = np.zeros((self.h, self.w), dtype=np.float32)

        def draw_rim_seg(x0: float, y0: float, x1: float, y1: float, r0: float, r1: float) -> None:
            nonlocal rim_trunks
            dx = x1 - x0
            dy = y1 - y0
            len2 = dx * dx + dy * dy + 1e-6
            t_proj = clamp01(((xx - x0) * dx + (yy - y0) * dy) / len2)
            px = x0 + t_proj * dx
            py = y0 + t_proj * dy
            rad = r0 + (r1 - r0) * t_proj
            rim_trunks |= np.hypot(xx - px, yy - py) <= rad

        # Pine / Christmas trees along far left rim (with visible brown trunks!)
        pines = [(8, 25, 14, 5.5), (19, 26, 17, 6.5), (31, 26, 14, 5.5), (43, 27, 11, 4.5)]
        for cx, base_y, height, half_w in pines:
            # Brown trunk anchored on ridge below lowest pine tier
            draw_rim_seg(cx, base_y + 1.0, cx, base_y - height * 0.35, 1.0, 0.7)
            foliage_bot = base_y - 2.5
            for tier in range(3):
                ty_top = foliage_bot - height * 0.85 + tier * (height * 0.23)
                ty_bot = ty_top + height * 0.42
                tw = half_w * (0.42 + 0.29 * tier)
                in_y = (yy >= ty_top) & (yy <= ty_bot)
                frac = clamp01((yy - ty_top) / max(1.0, ty_bot - ty_top))
                mask = in_y & (np.abs(xx - cx) <= tw * frac + 0.4 * self.noise_fine)
                rim_foliage |= mask
                sh = clamp01(0.65 - 0.35 * ((xx - cx) / max(1.0, tw)) - 0.25 * frac + 0.25 * (self.noise_fine - 0.5))
                rim_shade = np.where(mask, sh, rim_shade)
                rim_snow |= mask & (frac < 0.44) & (self.noise_fine > 0.24)

        # Refined cliff-top trees with brown trunks, forked branches & clustered leaf puffs
        cliff_trees = [
            (62.0, 30.0, 9.5, 10.5),
            (146.0, 29.0, 10.5, 11.5),
            (176.0, 21.0, 11.0, 12.5),
        ]
        sub_lobes = [
            (-0.46, -0.92, 0.52, 0.46),
            (0.42, -0.88, 0.50, 0.44),
            (-0.04, -1.25, 0.55, 0.48),
            (-0.18, -0.74, 0.46, 0.40),
            (0.24, -0.70, 0.44, 0.38),
        ]
        canopy_field_all = np.zeros((self.h, self.w), dtype=np.float32)
        for cx, base_y, ry, rx in cliff_trees:
            # Main brown trunk + 3 forked Y-branches reaching into leaf clusters
            trunk_top = base_y - ry * 0.72
            draw_rim_seg(cx, base_y + 1.0, cx + 0.4, trunk_top, 1.35, 0.90)
            draw_rim_seg(cx + 0.2, trunk_top + 1.5, cx - rx * 0.42, trunk_top - ry * 0.28, 0.85, 0.50)
            draw_rim_seg(cx + 0.3, trunk_top + 1.2, cx + rx * 0.38, trunk_top - ry * 0.26, 0.85, 0.50)
            draw_rim_seg(cx + 0.3, trunk_top, cx - 0.4, trunk_top - ry * 0.45, 0.80, 0.45)

            for ox, oy, sx, sy in sub_lobes:
                lx = cx + ox * rx
                ly = base_y + oy * ry
                lrx = sx * rx
                lry = sy * ry
                d = np.sqrt(((xx - lx) / lrx) ** 2 + ((yy - ly) / lry) ** 2)
                val = 1.0 - d + 0.40 * (self.noise_fine - 0.5) + 0.16 * (self.noise_med - 0.5)
                sh = clamp01(0.62 - 0.48 * ((yy - ly) / lry) - 0.25 * ((xx - lx) / lrx) + 0.20 * (self.noise_fine - 0.5))
                better = val > canopy_field_all
                canopy_field_all = np.maximum(canopy_field_all, val)
                rim_shade = np.where(better, sh, rim_shade)
                is_leaf = val > 0.10
                rim_foliage |= is_leaf
                rim_snow |= is_leaf & (yy < ly + lry * 0.08) & (self.noise_fine > 0.28)

        cliff_mask = (~self.left_cliff) & (~self.right_cliff)
        self.rim_trees = rim_foliage & cliff_mask
        # Keep brown trunks & forks visible below foliage and in clefts between leaf clusters
        self.rim_trunks = rim_trunks & cliff_mask & ((~self.rim_trees) | (canopy_field_all < 0.34))
        self.rim_trees = self.rim_trees & (~self.rim_trunks)
        self.rim_tree_snow = rim_snow & self.rim_trees
        self.rim_trees_shade = rim_shade

    def _build_water(self, yy: np.ndarray, xx: np.ndarray) -> None:
        y1 = yy[:, 0]
        # Waterfall starts at y=33, drops down behind rising plunge mist to y=175
        wf_left = 77.5 - 5.5 * smoothstep(33.0, 174.0, y1) + 1.2 * np.sin(y1 * 0.17)
        wf_right = 131.5 + 5.5 * smoothstep(33.0, 174.0, y1) + 1.2 * np.cos(y1 * 0.15)
        self.wf_left = wf_left
        self.wf_right = wf_right

        self.waterfall = (
            (yy >= 32.0)
            & (yy <= 176.0)
            & (xx >= wf_left[:, None])
            & (xx <= wf_right[:, None])
            & (~self.left_cliff)
            & (~self.right_cliff)
        )
        # Normalized horizontal position inside waterfall [0, 1]
        self.wf_u = clamp01((xx - wf_left[:, None]) / np.maximum(1.0, (wf_right - wf_left)[:, None]))

        # Calm plunge basin nestled beneath the waterfall mist, feeding the narrow S-wave stream
        pool_top = 172.0 + 5.0 * smoothstep(26.0, 42.0, np.abs(xx - 106.0)) + 1.5 * (self.noise_med - 0.5)
        pool_hw = 40.0 - 30.0 * smoothstep(173.0, 184.0, yy) + 1.5 * (self.noise_med - 0.5)
        pool_dist = np.abs(xx - 108.0) / np.maximum(1.0, pool_hw)
        self.pool = (yy >= pool_top) & (yy <= 184.0) & (pool_dist <= 1.0)

        # Narrow graceful S-wave river winding from the plunge basin (y=180) to bottom edge (y=224)
        q_river = clamp01((yy - 180.0) / 44.0)
        stream_cx = (
            114.0
            - 16.0 * np.sin(q_river * 1.15 * math.pi)
            + 14.0 * (q_river ** 1.3)
        )
        stream_hw = (
            5.0
            + 7.5 * (q_river ** 1.1)
            + 1.2 * (self.noise_med - 0.5)
        )
        stream_dist = np.abs(xx - stream_cx) / np.maximum(1.0, stream_hw)
        self.stream = (yy >= 179.0) & (stream_dist <= 1.0)
        self.water_all = self.pool | self.stream

        # Shore / shallow edge mask for winter ice & frost
        self.ice_edge = self.water_all & (
            (stream_dist > 0.58)
            | (pool_dist > 0.72)
            | (self.noise_med > 0.67)
        )
        self.stream_dist = stream_dist
        self.stream_cx = stream_cx
        self.pool_d = pool_dist

    def _build_ground_and_bench(self, yy: np.ndarray, xx: np.ndarray) -> None:
        # Left bank slopes smoothly downhill from far-left (y~158) to water horizon (y~181)
        left_bank_top = (
            158.0
            + 23.0 * smoothstep(0.0, 88.0, xx)
            - 1.8 * np.sin(xx * 0.08)
        )
        # Right bank slopes downhill from far-right (y~162) to water horizon (y~181)
        right_bank_top = (
            181.0
            - 19.0 * smoothstep(132.0, 191.0, xx)
            + 1.8 * np.cos(xx * 0.11)
        )

        # Slim warm earthy shoreline border hugging the narrow S-wave stream
        shore_stream = (
            (yy >= 182.0)
            & (self.stream_dist > 1.0)
            & (self.stream_dist <= 1.22 + 0.08 * self.noise_fine)
        )
        shore_pool = (
            (yy >= 178.0)
            & (yy <= 184.0)
            & (self.pool_d > 1.0)
            & (self.pool_d <= 1.14 + 0.06 * self.noise_fine)
        )
        self.shore_bank = (
            (shore_stream | shore_pool)
            & (~self.water_all)
            & (
                ((xx < self.stream_cx) & (yy >= left_bank_top - 3.0))
                | ((xx >= self.stream_cx) & (yy >= right_bank_top - 3.0))
            )
        )

        left_ground = (yy >= left_bank_top) & (~self.water_all) & (~self.shore_bank) & (xx < self.stream_cx)
        right_ground = (yy >= right_bank_top) & (~self.water_all) & (~self.shore_bank) & (xx >= self.stream_cx)
        self.ground = left_ground | right_ground
        self.ground_shade = clamp01(
            0.54
            + 0.28 * (self.noise_med - 0.5)
            + 0.20 * smoothstep(170.0, 218.0, yy)
            - 0.16 * smoothstep(8.0, 80.0, xx)
        )
        self.grass_tuft = self.ground & (self.noise_fine > 0.62)

        # Two mossy/snow-dusted boulders in bottom-left grass (like the screenshots)
        boulder_specs = [(14.0, 206.0, 11.5, 6.2), (31.0, 209.0, 9.0, 5.2)]
        boulder_mask = np.zeros((self.h, self.w), dtype=bool)
        boulder_shade = np.zeros((self.h, self.w), dtype=np.float32)
        boulder_top = np.zeros((self.h, self.w), dtype=np.float32)
        for bx, by, rx, ry in boulder_specs:
            bd = np.sqrt(((xx - bx) / rx) ** 2 + ((yy - by) / ry) ** 2)
            bm = bd + 0.18 * (self.noise_fine - 0.5) <= 1.0
            sh = clamp01(0.55 - 0.45 * ((yy - by) / ry) - 0.25 * ((xx - bx) / rx) + 0.15 * (self.noise_fine - 0.5))
            top_snow = smoothstep(0.15, 0.75, ((by - yy) / ry) + 0.25 * (self.noise_fine - 0.5))
            boulder_shade = np.where(bm, sh, boulder_shade)
            boulder_top = np.where(bm, top_snow, boulder_top)
            boulder_mask |= bm
        self.boulders = boulder_mask
        self.boulder_shade = boulder_shade
        self.boulder_top = boulder_top

        # Crisp, undistorted 3/4 perspective wooden park bench on the slope (x=54..75, y=185..198)
        bx0, by0 = 54, 185
        bench_wood = np.zeros((self.h, self.w), dtype=bool)
        bench_shade = np.zeros((self.h, self.w), dtype=np.float32)
        bench_snow = np.zeros((self.h, self.w), dtype=bool)

        def paint_rect(x0: int, x1: int, y0: int, y1: int, shade: float, snow: bool = False) -> None:
            for xi in range(x0, x1 + 1):
                # Subtle 1px perspective drop on the right third so planks stay crisp without stair-stepping
                drop = 1 if xi >= bx0 + 13 else 0
                for py in range(y0 + drop, y1 + drop + 1):
                    if 0 <= xi < self.w and 0 <= py < self.h:
                        bench_wood[py, xi] = True
                        bench_shade[py, xi] = shade
                        if snow and py == y0 + drop:
                            bench_snow[py, xi] = True

        # Backrest: solid 2px top plank + 1px dark shadow groove + solid 2px lower plank
        paint_rect(bx0 + 1, bx0 + 18, by0, by0, shade=0.96, snow=True)
        paint_rect(bx0 + 1, bx0 + 18, by0 + 1, by0 + 1, shade=0.72)
        paint_rect(bx0 + 1, bx0 + 18, by0 + 2, by0 + 2, shade=0.22)
        paint_rect(bx0 + 1, bx0 + 18, by0 + 3, by0 + 3, shade=0.76)
        paint_rect(bx0 + 1, bx0 + 18, by0 + 4, by0 + 4, shade=0.48)

        # Solid 2px seat deck extending forward-right in 3/4 view
        paint_rect(bx0 + 1, bx0 + 20, by0 + 6, by0 + 6, shade=0.90, snow=True)
        paint_rect(bx0 + 1, bx0 + 20, by0 + 7, by0 + 7, shade=0.38)

        # Sturdy legs, back posts & right-side 3/4 armrest frame
        frame_pixels = [
            # Back-left post & leg
            *((bx0 + 1, py, 0.28) for py in range(by0, by0 + 11)),
            # Front-left leg
            *((bx0 + 3, py, 0.22) for py in range(by0 + 7, by0 + 12)),
            # Back-right post & leg
            *((bx0 + 17, py, 0.28) for py in range(by0 + 1, by0 + 12)),
            # Front-right post & leg
            *((bx0 + 20, py, 0.25) for py in range(by0 + 6, by0 + 13)),
            # Left armrest
            (bx0, by0 + 4, 0.65),
            (bx0 + 1, by0 + 4, 0.65),
            # Right armrest sloping gently forward
            (bx0 + 18, by0 + 4, 0.78),
            (bx0 + 19, by0 + 5, 0.78),
            (bx0 + 20, by0 + 5, 0.62),
        ]
        for fx, fy, fsh in frame_pixels:
            if 0 <= fx < self.w and 0 <= fy < self.h:
                bench_wood[fy, fx] = True
                bench_shade[fy, fx] = fsh

        self.bench = bench_wood
        self.bench_shade = bench_shade
        self.bench_snow = bench_snow

    def _build_tree(self, yy: np.ndarray, xx: np.ndarray) -> None:
        # Hero tree rooted at (37, 185) matching reference silhouette & upper branches
        trunk = np.zeros((self.h, self.w), dtype=bool)

        def draw_segment(x0: float, y0: float, x1: float, y1: float, r0: float, r1: float) -> None:
            nonlocal trunk
            dx = x1 - x0
            dy = y1 - y0
            len2 = dx * dx + dy * dy + 1e-6
            t_proj = clamp01(((xx - x0) * dx + (yy - y0) * dy) / len2)
            px = x0 + t_proj * dx
            py = y0 + t_proj * dy
            rad = r0 + (r1 - r0) * t_proj
            dist = np.hypot(xx - px, yy - py)
            trunk |= dist <= rad

        # Main curved trunk & root flare
        draw_segment(37.0, 186.0, 41.0, 162.0, 3.6, 2.5)
        draw_segment(41.0, 162.0, 43.0, 144.0, 2.5, 1.9)
        draw_segment(37.0, 185.0, 31.0, 188.0, 1.4, 0.5)
        draw_segment(38.0, 185.0, 44.0, 188.0, 1.4, 0.5)

        # Lower forked limbs visibly spreading under the canopy
        draw_segment(41.5, 152.0, 27.0, 138.0, 1.5, 0.75)
        draw_segment(27.0, 138.0, 19.0, 130.0, 0.85, 0.55)
        draw_segment(42.5, 150.0, 56.0, 139.0, 1.5, 0.75)
        draw_segment(56.0, 139.0, 68.0, 135.0, 0.85, 0.55)

        # Upper trunk & distinct Y-shaped branches peeking cleanly among the top leaf bushes
        draw_segment(43.0, 144.0, 42.0, 114.0, 1.7, 0.80)
        draw_segment(42.0, 114.0, 34.0, 100.0, 0.80, 0.50)
        draw_segment(42.0, 114.0, 50.0, 99.0, 0.80, 0.50)
        draw_segment(42.0, 128.0, 25.0, 116.0, 0.95, 0.52)
        draw_segment(42.0, 126.0, 59.0, 116.0, 0.95, 0.52)

        # Distinct bush-like blossom clusters framing the upper branches (matching reference)
        lobes = [
            # Top crown leaf bushes (with clefts so top Y-branches peek through)
            (36.0, 93.0, 13.5, 9.5),
            (59.0, 103.0, 13.5, 10.5),
            (20.0, 107.0, 12.5, 9.5),
            (46.0, 109.0, 13.0, 9.5),
            (32.0, 104.0, 10.5, 8.0),
            # Mid crown bushes
            (25.0, 120.0, 14.0, 10.5),
            (68.0, 123.0, 14.0, 10.0),
            (11.0, 124.0, 11.5, 9.0),
            (41.0, 124.0, 13.0, 10.0),
            (55.0, 128.0, 13.5, 9.5),
            # Lower overhanging leaf bushes
            (20.0, 135.0, 12.0, 8.5),
            (65.0, 139.0, 12.5, 8.5),
            (34.0, 136.0, 11.0, 8.0),
            (50.0, 136.0, 10.5, 7.5),
            (12.0, 139.0, 9.5, 7.0),
        ]

        canopy_field = np.zeros((self.h, self.w), dtype=np.float32)
        canopy_light = np.zeros((self.h, self.w), dtype=np.float32)
        for cx, cy, rx, ry in lobes:
            d = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
            # Crisp fuzzy bush-like leaf silhouette
            val = 1.0 - d + 0.42 * (self.noise_fine - 0.5) + 0.20 * (self.noise_med - 0.5)
            lobe_shade = clamp01(0.58 - 0.52 * ((yy - cy) / ry) - 0.24 * ((xx - cx) / rx))
            better = val > canopy_field
            canopy_field = np.maximum(canopy_field, val)
            canopy_light = np.where(better, lobe_shade, canopy_light)

        # Crisp pixelated bush clusters with natural clefts between upper tufts
        leaf_gap = (canopy_field < 0.14) & (self.noise_fine < 0.42)
        self.tree_canopy = (canopy_field > 0.06) & (~leaf_gap)

        # Keep lower trunk/fork + upper Y-branches visible in clefts & top crown pockets
        upper_branch_peek = (canopy_field < 0.36) & (yy < 138.0)
        self.tree_trunk = trunk & ((~self.tree_canopy) | (yy > 136.0) | upper_branch_peek)

        global_light = clamp01(0.56 - 0.45 * ((yy - 114.0) / 30.0) - 0.22 * ((xx - 42.0) / 35.0))
        self.canopy_light = clamp01(
            0.58 * canopy_light
            + 0.42 * global_light
            + 0.24 * (self.noise_fine - 0.5)
        )
        # Soft feathered canopy + bench contact shadow on the sloping bank
        sh_tree = np.sqrt(((xx - 43.0) / 32.0) ** 2 + ((yy - 186.0) / 8.0) ** 2)
        sh_bench = np.sqrt(((xx - 64.0) / 13.0) ** 2 + ((yy - 196.0) / 3.5) ** 2)
        sh_comb = np.maximum(smoothstep(1.05, 0.35, sh_tree), 0.85 * smoothstep(1.05, 0.30, sh_bench))
        self.tree_ground_shadow = np.where(self.ground, sh_comb, 0.0)

    def _build_foliage_extras(self, yy: np.ndarray, xx: np.ndarray) -> None:
        # Hanging vines from the right cliff top (visible in spring)
        vine_mask = np.zeros((self.h, self.w), dtype=bool)
        icicle_mask = np.zeros((self.h, self.w), dtype=bool)

        vine_cols = [
            (136, 30, 56),
            (142, 29, 64),
            (149, 27, 48),
            (156, 25, 72),
            (164, 24, 52),
            (173, 21, 68),
            (182, 19, 58),
            (187, 18, 44),
        ]
        for vx, y_start, y_end in vine_cols:
            sway_x = vx + 1.4 * np.sin(yy * 0.22 + vx)
            thin = np.abs(xx - sway_x) <= 0.75 + 0.4 * self.noise_fine
            leaf_tuft = (np.abs(xx - sway_x) <= 1.9) & (self.noise_fine > 0.58)
            vine_mask |= (yy >= y_start) & (yy <= y_end) & (thin | leaf_tuft)

        # Winter icicles hanging from right cliff overhang & left rock ledges
        icicle_cols = [
            (134, 32, 46),
            (139, 31, 52),
            (145, 30, 44),
            (152, 29, 58),
            (159, 27, 50),
            (167, 25, 63),
            (175, 22, 49),
            (183, 20, 54),
            (58, 30, 40),
            (67, 31, 42),
            (74, 32, 41),
        ]
        for ix, y_start, y_end in icicle_cols:
            frac = clamp01((yy - y_start) / max(1.0, y_end - y_start))
            half_w = 1.4 * (1.0 - frac) + 0.15
            icicle_mask |= (yy >= y_start) & (yy <= y_end) & (np.abs(xx - ix) <= half_w)

        self.vines = vine_mask & self.right_cliff
        self.icicles = icicle_mask & (self.right_cliff | self.left_cliff)

        # Foreground bushes on far bottom-right and bottom-left banks
        bush_r = ((xx - 183.0) / 14.0) ** 2 + ((yy - 169.0) / 12.0) ** 2
        self.right_bush = (bush_r + 0.3 * (self.noise_fine - 0.5) <= 1.0) & (yy >= 154.0)
        bush_l = ((xx - 4.0) / 10.0) ** 2 + ((yy - 160.0) / 9.0) ** 2
        self.left_bush = (bush_l + 0.3 * (self.noise_fine - 0.5) <= 1.0) & (yy >= 149.0)


class ParticleSystems:
    """Deterministic/seeded particle pools for snow, petals, meteors, fireflies, spray, butterflies."""

    def __init__(self, geo: SceneGeometry) -> None:
        self.geo = geo
        rng = np.random.default_rng(777)

        # 1. Stars in upper sky (above horizon)
        n_stars = 95
        sx = rng.uniform(2.0, PW - 2.0, n_stars).astype(np.float32)
        sy = rng.uniform(1.0, 34.0, n_stars).astype(np.float32)
        # Filter to sky pixels
        valid = geo.sky[np.clip(sy.astype(np.int32), 0, PH - 1), np.clip(sx.astype(np.int32), 0, PW - 1)]
        self.star_x = sx[valid].astype(np.int32)
        self.star_y = sy[valid].astype(np.int32)
        self.star_phase = rng.uniform(0.0, TAU, len(self.star_x)).astype(np.float32)
        self.star_speed = rng.uniform(1.4, 3.8, len(self.star_x)).astype(np.float32)
        self.star_bright = rng.uniform(0.55, 1.0, len(self.star_x)).astype(np.float32)

        # 2. Snowflakes (300 particles)
        n_snow = 300
        self.snow_x0 = rng.uniform(0.0, PW, n_snow).astype(np.float32)
        self.snow_y0 = rng.uniform(0.0, PH, n_snow).astype(np.float32)
        self.snow_vy = rng.uniform(14.0, 32.0, n_snow).astype(np.float32)
        self.snow_vx = rng.uniform(4.0, 12.0, n_snow).astype(np.float32)
        self.snow_ph = rng.uniform(0.0, TAU, n_snow).astype(np.float32)
        self.snow_amp = rng.uniform(2.0, 7.0, n_snow).astype(np.float32)
        self.snow_alpha = rng.uniform(0.55, 1.0, n_snow).astype(np.float32)

        # 3. Wind-blown cherry blossom petals / leaves (56 particles)
        n_petals = 56
        self.petal_t0 = rng.uniform(0.0, 7.0, n_petals).astype(np.float32)
        self.petal_life = rng.uniform(3.2, 6.2, n_petals).astype(np.float32)
        # Start near tree crown & drift rightward across waterfall/stream
        self.petal_x0 = rng.uniform(14.0, 72.0, n_petals).astype(np.float32)
        self.petal_y0 = rng.uniform(98.0, 146.0, n_petals).astype(np.float32)
        self.petal_dx = rng.uniform(48.0, 140.0, n_petals).astype(np.float32)
        self.petal_dy = rng.uniform(42.0, 96.0, n_petals).astype(np.float32)
        self.petal_ph = rng.uniform(0.0, TAU, n_petals).astype(np.float32)
        self.petal_amp = rng.uniform(3.0, 9.0, n_petals).astype(np.float32)
        self.petal_hue = rng.integers(0, 3, n_petals)

        # 4. Waterfall plunge mist & spray droplets (48 particles)
        n_spray = 48
        self.spray_x0 = rng.uniform(72.0, 138.0, n_spray).astype(np.float32)
        self.spray_y0 = rng.uniform(156.0, 173.0, n_spray).astype(np.float32)
        self.spray_ph = rng.uniform(0.0, TAU, n_spray).astype(np.float32)
        self.spray_life = rng.uniform(1.1, 2.4, n_spray).astype(np.float32)
        self.spray_vx = rng.uniform(-11.0, 11.0, n_spray).astype(np.float32)
        self.spray_vy = rng.uniform(-16.0, -5.0, n_spray).astype(np.float32)

        # 5. Meteors / shooting stars (active during Chilled Night)
        self.meteors = [
            {"t0": 0.2, "period": 2.1, "dur": 1.05, "x0": 24.0, "y0": 4.0, "vx": 78.0, "vy": 23.0},
            {"t0": 0.9, "period": 2.6, "dur": 1.00, "x0": 174.0, "y0": 3.0, "vx": -74.0, "vy": 25.0},
            {"t0": 1.6, "period": 3.2, "dur": 1.05, "x0": 116.0, "y0": 2.0, "vx": 70.0, "vy": 21.0},
        ]

        # 6. Fireflies glowing below tree, bench & stream (15 fireflies)
        n_flies = 15
        self.fly_x0 = np.array(
            [18, 28, 36, 48, 57, 68, 76, 86, 94, 112, 128, 144, 158, 168, 180],
            dtype=np.float32,
        )
        self.fly_y0 = np.array(
            [174, 186, 166, 178, 180, 188, 175, 196, 184, 198, 188, 178, 185, 172, 180],
            dtype=np.float32,
        )
        self.fly_kx = rng.uniform(0.55, 1.35, n_flies).astype(np.float32)
        self.fly_ky = rng.uniform(0.60, 1.45, n_flies).astype(np.float32)
        self.fly_kp = rng.uniform(1.10, 2.30, n_flies).astype(np.float32)
        self.fly_phx = rng.uniform(0.0, TAU, n_flies).astype(np.float32)
        self.fly_phy = rng.uniform(0.0, TAU, n_flies).astype(np.float32)
        self.fly_php = rng.uniform(0.0, TAU, n_flies).astype(np.float32)

        # 7. Two butterflies fluttering below the cherry blossom tree
        self.butterflies = [
            {
                "cx": 52.0,
                "cy": 168.0,
                "ax": 18.0,
                "ay": 7.5,
                "fx": 0.55,
                "fy": 0.95,
                "ph": 0.3,
                "wing_col": rgb(1.00, 0.72, 0.25),  # Warm monarch amber-gold
                "edge_col": rgb(0.28, 0.14, 0.08),
            },
            {
                "cx": 30.0,
                "cy": 173.0,
                "ax": 14.0,
                "ay": 6.5,
                "fx": 0.68,
                "fy": 1.10,
                "ph": 2.4,
                "wing_col": rgb(0.62, 0.88, 1.00),  # Delicate sky-pastel blue
                "edge_col": rgb(0.18, 0.26, 0.45),
            },
        ]


class WaterfallRenderer:
    """Renders each animation frame into an RGB uint8 numpy image."""

    def __init__(self, geo: SceneGeometry, particles: ParticleSystems) -> None:
        self.geo = geo
        self.p = particles
        self.last_stats: Dict[str, int | str] = {}
        self._img = np.zeros((geo.h, geo.w, 3), dtype=np.float32)
        self._glow = np.zeros((geo.h, geo.w, 3), dtype=np.float32)

    def render(self, t_raw: float) -> np.ndarray:
        st = compute_cycle_state(t_raw)
        g = self.geo

        img = self._img
        glow = self._glow
        img.fill(0.0)
        glow.fill(0.0)
        img_flat = img.reshape(-1, 3)

        # 1. Sky gradient + clouds + stars + moon + meteors
        self._render_sky(img, glow, st)

        # 2. Distant mountains & canyon rim trees
        self._render_background_silhouette(img_flat, st)

        # 3. Left & right cliffs + vines + icicles + snow caps
        self._render_cliffs(img_flat, st)

        # 4. Waterfall, plunge pool, stream, ice & mist
        spray_count = self._render_waterfall_and_stream(img, img_flat, st)

        # 5. Foreground grassy/snowy banks, wooden bench & right bush
        self._render_foreground(img_flat, st)

        # 6. Hero Tree (Winter snow -> Pink Cherry Blossom -> Moonlit Blossom)
        self._render_tree(img_flat, st)

        # 7. Sunbeams during bright sunny spring day
        if st.sunlight > 0.02:
            self._render_sunbeams(img_flat, st)

        # 8. Dynamic particles: snow, petals, butterflies, fireflies
        snow_count = self._render_snow(img, st)
        petal_count = self._render_petals(img, st)
        butterfly_count = self._render_butterflies(img, st)
        firefly_count = self._render_fireflies(img, glow, st)

        # Combine additive glow & tone-map
        if st.moon > 0.02 or st.fireflies > 0.02 or st.meteors > 0.05:
            img += glow * 0.72
        np.clip(img, 0.0, 1.0, out=img)

        self.last_stats = {
            "phase": st.phase_name,
            "spray": spray_count,
            "snowflakes": snow_count,
            "petals": petal_count,
            "butterflies": butterfly_count,
            "fireflies": firefly_count,
            "t": round(st.t, 2),
        }
        return (img * 255.0).astype(np.uint8)

    def _render_sky(self, img: np.ndarray, glow: np.ndarray, st: CycleState) -> None:
        g = self.geo
        sr = g.sky_rows
        sky_sub = g.sky_sub
        yy_sub = g.yy[:sr]

        # Palette per mood
        day_top = lerp(rgb(0.58, 0.67, 0.78), rgb(0.24, 0.56, 0.88), st.spring)
        day_bot = lerp(rgb(0.84, 0.87, 0.91), rgb(0.68, 0.87, 0.98), st.spring)
        top_col = lerp(day_top, rgb(0.06, 0.08, 0.19), st.night)
        bot_col = lerp(day_bot, rgb(0.16, 0.21, 0.39), st.night)

        sky_col = lerp(top_col, bot_col, g.sky_yf_sub)

        # Drifting soft clouds
        shift_x = int(st.t * 2.2) % g.w
        cloud_n = np.roll(g.noise_coarse[:sr], shift_x, axis=1)
        cloud_band = smoothstep(4.0, 14.0, yy_sub) * (1.0 - smoothstep(22.0, 34.0, yy_sub))
        cloud_mask = smoothstep(0.56, 0.74, cloud_n) * cloud_band
        cloud_col = lerp(rgb(0.92, 0.94, 0.97), rgb(1.0, 0.99, 0.97), st.spring)
        cloud_col = lerp(cloud_col, rgb(0.22, 0.27, 0.46), st.night)
        sky_col = lerp(sky_col, cloud_col, cloud_mask[..., None] * (0.68 * st.day + 0.18 * st.night))

        img[:sr][sky_sub] = sky_col[sky_sub]

        # Twinkling stars at night
        if st.stars > 0.03:
            twinkle = 0.45 + 0.55 * np.sin(st.t * self.p.star_speed + self.p.star_phase)
            sa = clamp01(twinkle * self.p.star_bright * st.stars)
            star_col = lerp(rgb(0.75, 0.85, 1.0), rgb(1.0, 0.98, 0.90), self.p.star_bright[:, None])
            sx = self.p.star_x
            sy = self.p.star_y
            img[sy, sx] = img[sy, sx] * (1.0 - sa[:, None]) + star_col * sa[:, None]

        # Glowing full moon high above waterfall center
        if st.moon > 0.02:
            moon_rgb = rgb(0.97, 0.98, 1.00) * g.moon_tex_sub
            glow_rgb = lerp(rgb(0.45, 0.62, 0.95), rgb(0.60, 0.68, 0.95), st.spring)
            glow[:sr] += glow_rgb * (g.moon_halo_sub * st.moon)
            disc = g.moon_disc_sub * st.moon
            img[:sr] = img[:sr] * (1.0 - disc) + moon_rgb * disc

        # Meteors / shooting stars in Chilled Night
        if st.meteors > 0.05:
            tail_k = np.arange(18, dtype=np.float32)
            tail_f = 1.0 - tail_k / 18.0
            tail_cols = lerp(rgb(0.55, 0.80, 1.0), rgb(1.0, 1.0, 0.96), tail_f[:, None])
            for m in self.p.meteors:
                local_t = (st.t - m["t0"]) % m["period"]
                if local_t <= m["dur"]:
                    fade = math.sin(math.pi * (local_t / m["dur"])) * st.meteors
                    hx = m["x0"] + m["vx"] * local_t
                    hy = m["y0"] + m["vy"] * local_t
                    px = np.rint(hx - m["vx"] * 0.011 * tail_k).astype(np.int32)
                    py = np.rint(hy - m["vy"] * 0.011 * tail_k).astype(np.int32)
                    inb = (px >= 0) & (px < g.w) & (py >= 0) & (py < sr)
                    if np.any(inb):
                        pxv, pyv = px[inb], py[inb]
                        ok = sky_sub[pyv, pxv]
                        if np.any(ok):
                            pxv, pyv = pxv[ok], pyv[ok]
                            a = (fade * (tail_f[inb][ok] ** 1.6))[:, None]
                            mc = tail_cols[inb][ok]
                            img[pyv, pxv] = img[pyv, pxv] * (1.0 - a) + mc * a
                            glow[pyv, pxv] += mc * (a * 0.65)

    def _render_background_silhouette(self, img_flat: np.ndarray, st: CycleState) -> None:
        g = self.geo

        # Distant mountain range
        mtn_col = lerp(lerp(rgb(0.44, 0.50, 0.59), rgb(0.32, 0.52, 0.62), st.spring), rgb(0.11, 0.14, 0.27), st.night)
        img_flat[g.idx_mtn] = mtn_col

        if st.snow_cover > 0.02:
            snow_col = lerp(rgb(0.89, 0.93, 0.98), rgb(0.54, 0.64, 0.82), st.night)
            img_flat[g.idx_mtn_snow] = lerp(img_flat[g.idx_mtn_snow], snow_col, st.snow_cover * 0.85)

        # Rim tree trunks & branches (warm dark brown bark, never green!)
        r_bark_dark = lerp(rgb(0.16, 0.10, 0.08), rgb(0.06, 0.06, 0.10), st.night)
        r_bark_lit = lerp(rgb(0.34, 0.22, 0.15), rgb(0.14, 0.12, 0.19), st.night)
        img_flat[g.idx_rim_trunks] = lerp(r_bark_dark, r_bark_lit, g.rim_trunks_noise_1d)

        # Rim trees foliage (pines & clustered cliff-top trees)
        tree_base = lerp(lerp(rgb(0.22, 0.30, 0.32), rgb(0.24, 0.46, 0.18), st.spring), rgb(0.08, 0.14, 0.19), st.night)
        img_flat[g.idx_rim_trees] = lerp(tree_base * 0.65, tree_base * 1.26, g.rim_trees_shade_1d)

        if st.snow_cover > 0.02:
            snow_col = lerp(rgb(0.92, 0.95, 1.00), rgb(0.58, 0.69, 0.86), st.night)
            img_flat[g.idx_rim_snow] = lerp(img_flat[g.idx_rim_snow], snow_col, st.snow_cover * 0.88)

    def _render_cliffs(self, img_flat: np.ndarray, st: CycleState) -> None:
        g = self.geo

        recess_col = lerp(lerp(rgb(0.24, 0.22, 0.30), rgb(0.20, 0.16, 0.28), st.spring), rgb(0.07, 0.08, 0.16), st.night)
        img_flat[g.idx_recess] = recess_col * (0.85 + 0.25 * g.recess_noise_1d)

        l_dark = lerp(lerp(rgb(0.36, 0.22, 0.20), rgb(0.45, 0.25, 0.19), st.spring), rgb(0.13, 0.11, 0.20), st.night)
        l_lit = lerp(lerp(rgb(0.73, 0.49, 0.39), rgb(0.88, 0.61, 0.40), st.spring), rgb(0.28, 0.25, 0.37), st.night)
        img_flat[g.idx_left] = lerp(l_dark, l_lit, g.left_factor_1d)

        r_dark = lerp(lerp(rgb(0.21, 0.18, 0.28), rgb(0.24, 0.19, 0.32), st.spring), rgb(0.08, 0.08, 0.16), st.night)
        r_lit = lerp(lerp(rgb(0.42, 0.38, 0.49), rgb(0.46, 0.40, 0.56), st.spring), rgb(0.20, 0.20, 0.32), st.night)
        img_flat[g.idx_right] = lerp(r_dark, r_lit, g.right_factor_1d)

        vine_vis = clamp01(st.spring * 1.15)
        if vine_vis > 0.02:
            v_lo = lerp(rgb(0.26, 0.48, 0.16), rgb(0.09, 0.18, 0.15), st.night)
            v_hi = lerp(rgb(0.48, 0.72, 0.22), rgb(0.16, 0.28, 0.21), st.night)
            img_flat[g.idx_vines] = lerp(img_flat[g.idx_vines], lerp(v_lo, v_hi, g.vines_noise_1d), vine_vis)

        if st.snow_cover > 0.02:
            s_lo = lerp(rgb(0.83, 0.88, 0.95), rgb(0.42, 0.52, 0.72), st.night)
            s_hi = lerp(rgb(0.96, 0.98, 1.00), rgb(0.64, 0.75, 0.92), st.night)
            img_flat[g.idx_cliff_snow] = lerp(
                img_flat[g.idx_cliff_snow], lerp(s_lo, s_hi, g.cliff_snow_noise_1d), st.snow_cover * 0.92
            )

        if st.ice_cover > 0.02:
            i_lo = lerp(rgb(0.70, 0.86, 0.96), rgb(0.35, 0.52, 0.76), st.night)
            i_hi = lerp(rgb(0.95, 0.99, 1.00), rgb(0.62, 0.79, 0.96), st.night)
            img_flat[g.idx_icicles] = lerp(
                img_flat[g.idx_icicles], lerp(i_lo, i_hi, g.icicles_noise_1d), st.ice_cover * 0.90
            )

    def _render_waterfall_and_stream(
        self, img: np.ndarray, img_flat: np.ndarray, st: CycleState
    ) -> int:
        g = self.geo
        h, w = g.h, g.w
        h2 = h * 2

        # Evaluate scrolling flow ONLY on waterfall pixels (~7.5k vs 43k)
        wf_ys, wf_xs = g.wf_ys, g.wf_xs
        rib_a = g.flow_a[(wf_ys - int(st.t * 58.0)) % h2, wf_xs]
        rib_b = g.flow_b[(wf_ys - int(st.t * 84.0)) % h2, wf_xs]
        rib_c = g.flow_c[(wf_ys - int(st.t * 112.0)) % h2, wf_xs]
        ribbons = clamp01(0.45 * rib_a + 0.35 * rib_b + 0.20 * rib_c)

        plunge_foam = g.wf_plunge_fade_1d * (0.45 + 0.55 * rib_b)
        foam_intensity = clamp01(0.28 + 0.62 * ribbons * g.wf_center_glow_1d + g.wf_crest_1d + plunge_foam)

        w_deep = lerp(lerp(rgb(0.28, 0.48, 0.68), rgb(0.25, 0.52, 0.78), st.spring), rgb(0.14, 0.23, 0.45), st.night)
        w_foam = lerp(lerp(rgb(0.84, 0.92, 0.98), rgb(0.92, 0.97, 1.00), st.spring), rgb(0.56, 0.71, 0.93), st.night)

        img_flat[g.idx_wf] = lerp(w_deep, w_foam, foam_intensity[:, None]) * g.wf_u_edge_1d

        # Evaluate horizontal river & pool surface ripples flowing horizontally
        w2 = w * 2
        wa_ys, wa_xs = g.wa_ys, g.wa_xs
        rip = (
            0.55 * g.horiz_a[wa_ys, (wa_xs - int(st.t * 20.0)) % w2]
            + 0.45 * g.horiz_b[wa_ys, (wa_xs + int(st.t * 14.0)) % w2]
        )
        stream_val = clamp01(0.18 + 0.56 * rip + 0.65 * g.pool_foam_1d)
        if st.moon > 0.05:
            stream_val = clamp01(stream_val + g.shimmer_1d * (rip > 0.54) * (0.55 * st.moon))

        img_flat[g.idx_wa] = lerp(w_deep * 0.85, w_foam, stream_val[:, None])

        if st.ice_cover > 0.02:
            i_lo = lerp(rgb(0.68, 0.80, 0.92), rgb(0.30, 0.42, 0.64), st.night)
            i_hi = lerp(rgb(0.90, 0.95, 0.99), rgb(0.52, 0.65, 0.84), st.night)
            img_flat[g.idx_ice] = lerp(img_flat[g.idx_ice], lerp(i_lo, i_hi, g.ice_edge_noise_1d), st.ice_cover * 0.84)

        # Billowing rising fog clouds at bottom of waterfall (scrolls upward + drifts)
        fog_up_a = g.flow_a[(g.mist_ys + int(st.t * 16.0)) % h2, (g.mist_xs - int(st.t * 3.0)) % w]
        fog_up_b = g.flow_b[(g.mist_ys + int(st.t * 24.0)) % h2, (g.mist_xs + int(st.t * 2.0)) % w]
        mist_n = 0.35 + 0.65 * smoothstep(0.22, 0.85, 0.55 * fog_up_a + 0.45 * fog_up_b)
        ma_1d = clamp01(g.mist_falloff_1d * mist_n * 1.05)[:, None]
        mist_col = lerp(rgb(0.93, 0.96, 1.00), rgb(0.56, 0.67, 0.92), st.night)
        img_flat[g.idx_mist] = img_flat[g.idx_mist] * (1.0 - ma_1d) + mist_col * ma_1d

        # Vectorized rising animated spray droplets
        p = self.p
        age = (st.t + p.spray_ph) % p.spray_life
        q = age / p.spray_life
        sx = np.rint(p.spray_x0 + p.spray_vx * age).astype(np.int32)
        sy = np.rint(p.spray_y0 + p.spray_vy * age + 9.0 * age * age).astype(np.int32)
        valid = (sx >= 0) & (sx < w) & (sy >= 0) & (sy < h)
        if np.any(valid):
            sxv, syv = sx[valid], sy[valid]
            sa = (np.sin(math.pi * q[valid]) * 0.70)[:, None]
            img[syv, sxv] = img[syv, sxv] * (1.0 - sa) + mist_col * sa
            return int(np.sum(valid))
        return 0

    def _render_foreground(self, img_flat: np.ndarray, st: CycleState) -> None:
        g = self.geo

        # Warm earthy/muddy shoreline border hugging the winding stream
        shore_day = lerp(rgb(0.46, 0.34, 0.31), rgb(0.56, 0.34, 0.23), st.spring)
        shore_night = rgb(0.14, 0.11, 0.15)
        shore_col = lerp(shore_day, shore_night, st.night) * (0.85 + 0.30 * g.shore_noise_1d)
        img_flat[g.idx_shore] = shore_col

        g_dark = lerp(rgb(0.24, 0.44, 0.14), rgb(0.08, 0.16, 0.14), st.night)
        g_lit = lerp(rgb(0.54, 0.77, 0.23), rgb(0.18, 0.32, 0.22), st.night)
        grass_col = lerp(g_dark, g_lit, g.ground_shade_1d)

        snow_dark = lerp(rgb(0.68, 0.76, 0.88), rgb(0.28, 0.37, 0.56), st.night)
        snow_lit = lerp(rgb(0.91, 0.94, 0.99), rgb(0.52, 0.64, 0.82), st.night)
        snow_col = lerp(snow_dark, snow_lit, g.ground_shade_1d)

        ground_col = lerp(grass_col, snow_col, st.snow_cover)
        img_flat[g.idx_ground] = ground_col * (1.0 - 0.34 * g.ground_shadow_1d)

        # Smooth boulders on bottom-left bank
        rock_lo = lerp(rgb(0.26, 0.25, 0.30), rgb(0.09, 0.10, 0.15), st.night)
        rock_hi = lerp(rgb(0.52, 0.50, 0.54), rgb(0.20, 0.22, 0.30), st.night)
        rock_col = lerp(rock_lo, rock_hi, g.boulder_shade_1d)
        if st.snow_cover > 0.02:
            rock_col = lerp(rock_col, snow_lit, g.boulder_top_1d * (st.snow_cover * 0.88))
        img_flat[g.idx_boulders] = rock_col

        # Right and left foreground bushes
        b_lo = lerp(rgb(0.22, 0.44, 0.14), rgb(0.07, 0.15, 0.14), st.night)
        b_hi = lerp(rgb(0.46, 0.68, 0.22), rgb(0.14, 0.26, 0.20), st.night)
        bush_r_spr = lerp(b_lo, b_hi, g.right_bush_noise_1d)
        bush_r_win = lerp(snow_dark, snow_lit, g.right_bush_noise_1d)
        img_flat[g.idx_right_bush] = lerp(bush_r_spr, bush_r_win, st.snow_cover)

        bush_l_spr = lerp(b_lo, b_hi, g.left_bush_noise_1d)
        bush_l_win = lerp(snow_dark, snow_lit, g.left_bush_noise_1d)
        img_flat[g.idx_left_bush] = lerp(bush_l_spr, bush_l_win, st.snow_cover)

        # Wooden park bench (clean shaded 3D planks + snow dusting)
        w_lo = lerp(rgb(0.28, 0.16, 0.09), rgb(0.10, 0.08, 0.12), st.night)
        w_hi = lerp(rgb(0.64, 0.44, 0.25), rgb(0.26, 0.20, 0.24), st.night)
        img_flat[g.idx_bench] = lerp(w_lo, w_hi, g.bench_shade_1d)
        if st.snow_cover > 0.02:
            img_flat[g.idx_bench_snow] = lerp(img_flat[g.idx_bench_snow], snow_lit, st.snow_cover * 0.92)

    def _render_tree(self, img_flat: np.ndarray, st: CycleState) -> None:
        g = self.geo

        bark_dark = lerp(rgb(0.16, 0.10, 0.08), rgb(0.07, 0.06, 0.10), st.night)
        bark_lit = lerp(rgb(0.36, 0.23, 0.16), rgb(0.16, 0.13, 0.20), st.night)
        img_flat[g.idx_trunk] = lerp(bark_dark, bark_lit, g.trunk_noise_1d)

        win_sh = lerp(rgb(0.56, 0.65, 0.82), rgb(0.24, 0.31, 0.50), st.night)
        win_mid = lerp(rgb(0.84, 0.89, 0.96), rgb(0.48, 0.58, 0.78), st.night)
        win_hi = lerp(rgb(0.98, 0.99, 1.00), rgb(0.72, 0.80, 0.94), st.night)

        spr_sh = lerp(rgb(0.76, 0.36, 0.52), rgb(0.28, 0.16, 0.31), st.night)
        spr_mid = lerp(rgb(0.96, 0.62, 0.76), rgb(0.56, 0.34, 0.53), st.night)
        spr_hi = lerp(rgb(1.00, 0.85, 0.91), rgb(0.78, 0.57, 0.73), st.night)

        c_sh = lerp(win_sh, spr_sh, st.spring)
        c_mid = lerp(win_mid, spr_mid, st.spring)
        c_hi = lerp(win_hi, spr_hi, st.spring)

        breeze = 0.05 * np.sin(st.t * 2.6 + g.canopy_xx_1d * 0.18 + g.canopy_yy_1d * 0.11)
        lt = clamp01(g.canopy_light_1d + breeze)

        img_flat[g.idx_canopy] = np.where(
            lt < 0.45,
            lerp(c_sh, c_mid, clamp01(lt / 0.45)),
            lerp(c_mid, c_hi, clamp01((lt - 0.45) / 0.55)),
        )

    def _render_sunbeams(self, img_flat: np.ndarray, st: CycleState) -> None:
        g = self.geo
        beams = 0.5 + 0.5 * np.sin(g.beam_coord_1d * 0.16 + math.sin(st.t * 0.45) * 0.8)
        beams = smoothstep(0.55, 0.96, beams)
        strength = (beams * g.beam_fade_1d * (0.16 * st.sunlight))[:, None]
        img_flat[g.idx_beam] = clamp01(img_flat[g.idx_beam] + rgb(1.00, 0.95, 0.78) * strength)

    def _render_snow(self, img: np.ndarray, st: CycleState) -> int:
        if st.snowfall <= 0.02:
            return 0
        p = self.p
        active = int(round(len(p.snow_x0) * st.snowfall))
        snow_col = lerp(rgb(0.95, 0.97, 1.00), rgb(0.72, 0.83, 0.98), st.night)

        yi = ((p.snow_y0[:active] + p.snow_vy[:active] * st.t) % PH).astype(np.int32)
        xi = (
            (
                p.snow_x0[:active]
                + p.snow_vx[:active] * st.t
                + p.snow_amp[:active] * np.sin(st.t * 1.4 + p.snow_ph[:active])
            )
            % PW
        ).astype(np.int32)
        a = (p.snow_alpha[:active] * st.snowfall)[:, None]
        img[yi, xi] = img[yi, xi] * (1.0 - a) + snow_col * a
        return active

    def _render_petals(self, img: np.ndarray, st: CycleState) -> int:
        if st.petals <= 0.02:
            return 0
        p = self.p
        pal_day = np.array(
            [[1.00, 0.72, 0.84], [1.00, 0.86, 0.92], [0.93, 0.54, 0.72]],
            dtype=np.float32,
        )
        pal_ngt = np.array(
            [[0.75, 0.50, 0.68], [0.84, 0.64, 0.78], [0.58, 0.36, 0.55]],
            dtype=np.float32,
        )
        pal = lerp(pal_day, pal_ngt, st.night)

        age = (st.t - p.petal_t0) % p.petal_life
        q = age / p.petal_life
        gust = 1.0 + 0.35 * np.sin(st.t * 0.9 + p.petal_ph)
        x = p.petal_x0 + p.petal_dx * (q ** 0.92) * gust + p.petal_amp * np.sin(q * TAU * 1.6 + p.petal_ph)
        y = p.petal_y0 + p.petal_dy * (q ** 1.12) + 3.0 * np.cos(q * TAU * 2.2 + p.petal_ph)
        xi = np.rint(x).astype(np.int32)
        yi = np.rint(y).astype(np.int32)
        fade = np.minimum(1.0, q * 6.0) * (1.0 - smoothstep(0.80, 1.0, q)) * st.petals

        valid = (xi >= 0) & (xi < PW) & (yi >= 0) & (yi < PH) & (fade > 0.05)
        if not np.any(valid):
            return 0

        xiv, yiv = xi[valid], yi[valid]
        fv = fade[valid][:, None]
        cols = pal[p.petal_hue[valid]]
        img[yiv, xiv] = img[yiv, xiv] * (1.0 - fv) + cols * fv

        # Second pixel for tilted petal look
        flat = np.sin(q[valid] * TAU * 4.0 + p.petal_ph[valid]) > 0.1
        nx = xiv + flat.astype(np.int32)
        ny = yiv + (~flat).astype(np.int32)
        valid2 = (nx >= 0) & (nx < PW) & (ny >= 0) & (ny < PH)
        if np.any(valid2):
            nxv, nyv = nx[valid2], ny[valid2]
            fv2 = fv[valid2] * 0.75
            img[nyv, nxv] = img[nyv, nxv] * (1.0 - fv2) + (cols[valid2] * 0.92) * fv2
        return int(np.sum(valid))

    def _render_butterflies(self, img: np.ndarray, st: CycleState) -> int:
        if st.butterflies <= 0.04:
            return 0
        vis = float(smoothstep(0.05, 0.35, st.butterflies))
        if vis <= 0.02:
            return 0

        count = 0
        for b in self.p.butterflies:
            cx = b["cx"] + b["ax"] * math.sin(st.t * b["fx"] + b["ph"])
            cy = b["cy"] + b["ay"] * math.sin(st.t * b["fy"] * 2.0 + b["ph"] * 1.7)
            bx, by = int(round(cx)), int(round(cy))
            flap = math.sin(st.t * 14.0 + b["ph"] * 3.0)

            if 0 <= bx < PW and 0 <= by < PH:
                img[by, bx] = img[by, bx] * (1.0 - vis) + b["edge_col"] * vis
            if 0 <= bx < PW and 0 <= by + 1 < PH:
                img[by + 1, bx] = img[by + 1, bx] * (1.0 - vis) + b["edge_col"] * vis

            if flap > -0.2:
                spread = 2 if flap > 0.35 else 1
                wing_offsets = [(-spread, 0), (spread, 0), (-spread, -1), (spread, -1)]
                if spread == 2:
                    wing_offsets += [(-1, 0), (1, 0), (-1, 1), (1, 1)]
            else:
                wing_offsets = [(0, -1), (1, -1)]

            for dx, dy in wing_offsets:
                wx, wy = bx + dx, by + dy
                if 0 <= wx < PW and 0 <= wy < PH:
                    img[wy, wx] = img[wy, wx] * (1.0 - vis) + b["wing_col"] * vis
            count += 1
        return count

    def _render_fireflies(self, img: np.ndarray, glow: np.ndarray, st: CycleState) -> int:
        if st.fireflies <= 0.02:
            return 0
        p = self.p
        x = p.fly_x0 + 9.0 * np.sin(p.fly_kx * st.t + p.fly_phx) + 2.5 * np.cos(1.9 * st.t + p.fly_phy)
        y = p.fly_y0 + 5.5 * np.sin(p.fly_ky * st.t + p.fly_phy)
        pulse = smoothstep(0.18, 0.95, 0.5 + 0.5 * np.sin(p.fly_kp * st.t + p.fly_php))
        alpha = pulse * st.fireflies

        xi = np.rint(x).astype(np.int32)
        yi = np.rint(y).astype(np.int32)
        valid = (alpha > 0.05) & (xi >= 1) & (xi < PW - 1) & (yi >= 1) & (yi < PH - 1)
        if not np.any(valid):
            return 0

        xiv, yiv, av = xi[valid], yi[valid], alpha[valid]
        core_col = rgb(1.00, 0.97, 0.58)
        halo_col = rgb(0.78, 1.00, 0.30)
        ca = np.minimum(1.0, av * 1.15)[:, None]
        img[yiv, xiv] = img[yiv, xiv] * (1.0 - ca) + core_col * ca
        glow[yiv, xiv] += core_col * (av * 1.10)[:, None]
        halo_add = halo_col * (av * 0.65)[:, None]
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            glow[yiv + dy, xiv + dx] += halo_add
        return int(np.sum(av > 0.35))


def apply_pixel_grid(frame_rgb: np.ndarray, scale: int, grid: bool) -> np.ndarray:
    """Upscale pixel-art frame cleanly with optional subtle pixel-cell matrix grid."""
    h, w, _ = frame_rgb.shape
    up = cv2.resize(frame_rgb, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)
    if grid and scale >= 3:
        # In-place 7/8 darkening (~12.5%) along pixel cell edges with zero extra allocations
        rows = up[scale - 1 :: scale]
        rows -= rows >> 3
        cols = up[:, scale - 1 :: scale]
        cols -= cols >> 3
    return up


class WaterfallApp:
    """Tkinter interactive window running the waterfall cycle at 30 FPS."""

    def __init__(self, scale: int = 3, fps: int = 30, start_time: float = 0.0) -> None:
        self.geo = SceneGeometry()
        self.particles = ParticleSystems(self.geo)
        self.renderer = WaterfallRenderer(self.geo, self.particles)

        self.scale = scale
        self.fps = fps
        self.sim_time = start_time
        self.paused = False
        self.show_grid = True
        self.show_hud = True
        self.last_wall = time.perf_counter()
        self.smooth_fps = float(fps)
        self.photo: ImageTk.PhotoImage | None = None

        self.root = tk.Tk()
        self.root.title("Scenic Waterfall Cycle — waterfall.py")
        self.root.configure(bg="#0d0f17")
        self.root.resizable(False, False)

        # Auto-adjust scale if screen is smaller
        scr_h = self.root.winfo_screenheight()
        while self.scale > 2 and (PH * self.scale + 70) > scr_h:
            self.scale -= 1

        self.canvas_w = PW * self.scale
        self.canvas_h = PH * self.scale

        self.image_label = tk.Label(self.root, bd=0, highlightthickness=0, bg="#0d0f17")
        self.image_label.pack()

        self.hud_frame = tk.Frame(self.root, bg="#131622", padx=10, pady=6)
        self.hud_frame.pack(fill=tk.X)

        self.hud_top = tk.Label(
            self.hud_frame,
            text="",
            fg="#c9d4f0",
            bg="#131622",
            font=("Consolas", 10, "bold"),
            anchor="w",
        )
        self.hud_top.pack(fill=tk.X)

        self.hud_bot = tk.Label(
            self.hud_frame,
            text="[Space] Pause  [1-4] Phase  [Left/Right] Scrub  [G] Grid  [H] HUD  [R] Restart  [Q] Quit",
            fg="#6f7a9c",
            bg="#131622",
            font=("Consolas", 8),
            anchor="w",
        )
        self.hud_bot.pack(fill=tk.X)

        self._bind_keys()
        self._tick()

    def _bind_keys(self) -> None:
        self.root.bind("<space>", lambda _e: self._toggle_pause())
        self.root.bind("1", lambda _e: self._jump_phase(0))
        self.root.bind("2", lambda _e: self._jump_phase(1))
        self.root.bind("3", lambda _e: self._jump_phase(2))
        self.root.bind("4", lambda _e: self._jump_phase(3))
        self.root.bind("<Left>", lambda _e: self._scrub(-1.5))
        self.root.bind("<Right>", lambda _e: self._scrub(1.5))
        self.root.bind("g", lambda _e: self._toggle_grid())
        self.root.bind("G", lambda _e: self._toggle_grid())
        self.root.bind("h", lambda _e: self._toggle_hud())
        self.root.bind("H", lambda _e: self._toggle_hud())
        self.root.bind("r", lambda _e: self._restart())
        self.root.bind("R", lambda _e: self._restart())
        self.root.bind("q", lambda _e: self.root.destroy())
        self.root.bind("Q", lambda _e: self.root.destroy())
        self.root.bind("<Escape>", lambda _e: self.root.destroy())

    def _toggle_pause(self) -> None:
        self.paused = not self.paused

    def _jump_phase(self, idx: int) -> None:
        self.sim_time = idx * PHASE_LEN + PHASE_LEN * 0.45

    def _scrub(self, dt: float) -> None:
        self.sim_time = (self.sim_time + dt) % LOOP

    def _toggle_grid(self) -> None:
        self.show_grid = not self.show_grid

    def _toggle_hud(self) -> None:
        self.show_hud = not self.show_hud
        if self.show_hud:
            self.hud_frame.pack(fill=tk.X)
        else:
            self.hud_frame.forget()

    def _restart(self) -> None:
        self.sim_time = 0.0

    def _tick(self) -> None:
        t_start = time.perf_counter()
        dt = min(0.15, max(1e-4, t_start - self.last_wall))
        self.last_wall = t_start
        self.smooth_fps = 0.85 * self.smooth_fps + 0.15 * min(float(self.fps), 1.0 / dt)

        if not self.paused:
            self.sim_time = (self.sim_time + dt) % LOOP

        frame = self.renderer.render(self.sim_time)
        upscaled = apply_pixel_grid(frame, self.scale, self.show_grid)

        pil_img = Image.fromarray(upscaled)
        self.photo = ImageTk.PhotoImage(pil_img)
        self.image_label.configure(image=self.photo)

        if self.show_hud:
            s = self.renderer.last_stats
            extra = ""
            if s["snowflakes"]:
                extra = f"snowflakes {s['snowflakes']}"
            elif s["phase"] == "chilled night":
                extra = "moon & meteors"
            elif s["petals"]:
                extra = f"petals {s['petals']}   butterflies {s['butterflies']}"
            elif s["fireflies"]:
                extra = f"fireflies {s['fireflies']}"

            state_tag = "paused" if self.paused else f"{int(round(self.smooth_fps))} fps"
            self.hud_top.configure(
                text=f"{s['phase']:<15} spray {s['spray']:<3}  {extra:<28} t {s['t']:05.2f}s • {state_tag}"
            )

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        target_ms = 1000.0 / self.fps
        delay_ms = max(1, int(round(target_ms - elapsed_ms)))
        self.root.after(delay_ms, self._tick)

    def run(self) -> None:
        self.root.mainloop()


def export_snapshots(out_dir: str, scale: int = 3) -> None:
    """Render one representative frame per phase to PNG files for verification."""
    os.makedirs(out_dir, exist_ok=True)
    geo = SceneGeometry()
    particles = ParticleSystems(geo)
    renderer = WaterfallRenderer(geo, particles)

    # Sample mid-phase timestamps (specifically matching meteor timing in phase 2)
    samples = [
        ("01_snowy_day.png", 5.5),
        ("02_chilled_night_meteors.png", 17.4),
        ("03_sunny_spring_blossom.png", 30.0),
        ("04_firefly_night.png", 42.0),
    ]
    for filename, t_val in samples:
        frame = renderer.render(t_val)
        upscaled = apply_pixel_grid(frame, scale, grid=True)
        path = os.path.join(out_dir, filename)
        Image.fromarray(upscaled).save(path)
        print(f"Saved {path} | stats={renderer.last_stats}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Scenic Waterfall 4-Phase Cycle Animation")
    parser.add_argument("--scale", type=int, default=3, help="Pixel upscale factor (default: 3)")
    parser.add_argument("--fps", type=int, default=30, help="Target frame rate (default: 30)")
    parser.add_argument("--start", type=float, default=0.0, help="Start time in seconds (0..48)")
    parser.add_argument(
        "--snapshot-dir",
        type=str,
        default="",
        help="Headless mode: save PNG snapshots of all 4 phases to this folder and exit",
    )
    args = parser.parse_args()

    if args.snapshot_dir:
        export_snapshots(args.snapshot_dir, scale=args.scale)
    else:
        app = WaterfallApp(scale=args.scale, fps=args.fps, start_time=args.start)
        app.run()


if __name__ == "__main__":
    main()
