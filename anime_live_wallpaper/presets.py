"""Curated atmospheric animation presets for anime live wallpapers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class AtmospherePreset:
    name: str
    description: str
    mote_count: int
    mote_palette_bgr: Tuple[Tuple[float, float, float], ...]
    particle_kind: str  # "petal" | "feather" | "pixel" | "none"
    particle_count: int
    beam_enabled: bool
    beam_tint_bgr: Tuple[float, float, float]
    shimmer_tint_bgr: Tuple[float, float, float]
    zoom_amp: float
    wind_strength: float
    bloom_base: float
    bloom_amp: float


PRESETS = {
    "lily": AtmospherePreset(
        name="lily",
        description="Dreamy diagonal sunbeam, floating translucent lily petals, lilac & pearl fragrance motes.",
        mote_count=68,
        mote_palette_bgr=(
            (255.0, 244.0, 248.0),  # pearl white
            (255.0, 208.0, 226.0),  # soft lavender-lilac
            (252.0, 224.0, 184.0),  # icy blue
            (196.0, 232.0, 248.0),  # warm cream-gold
            (205.0, 178.0, 248.0),  # pale rose-crimson
        ),
        particle_kind="petal",
        particle_count=11,
        beam_enabled=True,
        beam_tint_bgr=(20.0, 18.0, 16.0),
        shimmer_tint_bgr=(22.0, 18.0, 12.0),
        zoom_amp=0.0075,
        wind_strength=1.0,
        bloom_base=0.035,
        bloom_amp=0.03,
    ),
    "wind": AtmospherePreset(
        name="wind",
        description="Cool azure-ink stream breeze, drifting dark-cyan & gold-rimmed feathers, serene sparks.",
        mote_count=56,
        mote_palette_bgr=(
            (245.0, 236.0, 224.0),  # frost silver
            (236.0, 198.0, 146.0),  # azure blue
            (206.0, 224.0, 166.0),  # jade mist
            (156.0, 208.0, 232.0),  # antique gold
        ),
        particle_kind="feather",
        particle_count=9,
        beam_enabled=True,
        beam_tint_bgr=(22.0, 16.0, 10.0),
        shimmer_tint_bgr=(24.0, 17.0, 10.0),
        zoom_amp=0.008,
        wind_strength=1.15,
        bloom_base=0.03,
        bloom_amp=0.025,
    ),
    "tech": AtmospherePreset(
        name="tech",
        description="Cyber-pastel floating digital snow pixels, neon-pink & cyan-teal light shimmer.",
        mote_count=60,
        mote_palette_bgr=(
            (255.0, 246.0, 250.0),  # pure white
            (200.0, 152.0, 252.0),  # neon rose-pink
            (242.0, 224.0, 120.0),  # digital cyan-teal
            (168.0, 214.0, 248.0),  # silver-gold
        ),
        particle_kind="pixel",
        particle_count=16,
        beam_enabled=True,
        beam_tint_bgr=(18.0, 15.0, 20.0),
        shimmer_tint_bgr=(20.0, 18.0, 22.0),
        zoom_amp=0.0065,
        wind_strength=0.85,
        bloom_base=0.03,
        bloom_amp=0.03,
    ),
    "calm": AtmospherePreset(
        name="calm",
        description="Ultra-minimal breathing camera + subtle bokeh dust motes for maximum clarity behind text.",
        mote_count=40,
        mote_palette_bgr=(
            (255.0, 250.0, 245.0),
            (248.0, 232.0, 215.0),
            (215.0, 234.0, 250.0),
        ),
        particle_kind="none",
        particle_count=0,
        beam_enabled=False,
        beam_tint_bgr=(0.0, 0.0, 0.0),
        shimmer_tint_bgr=(12.0, 12.0, 12.0),
        zoom_amp=0.0055,
        wind_strength=0.65,
        bloom_base=0.02,
        bloom_amp=0.02,
    ),
}
