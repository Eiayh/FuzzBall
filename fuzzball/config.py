"""Configuration dataclasses. One per component; M0 only needs DataConfig.

Values are starting choices, not claimed optima (see docs/SPEC.md).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DataConfig:
    """FuzzShapes: procedural captioned shape videos."""

    height: int = 64
    width: int = 64
    fps: int = 8
    chunk_frames: int = 16  # frames per chunk (2 s at 8 fps)

    radius: float = 6.0  # shape half-extent in px
    margin: float = 1.0  # extra px between shape edge and canvas edge
    min_gap: float = 3.0  # min px gap between object bounding boxes, at all times

    # px / frame for the three speed classes ("normal" is never named in a caption)
    speeds: tuple[tuple[str, float], ...] = (("slow", 0.75), ("normal", 1.5), ("fast", 2.25))

    p_two_objects: float = 0.4
    p_still: float = 0.2  # per object per chunk
    p_recolor: float = 0.3  # per object per chunk (chunks >= 1)
    p_color_unstated: float = 0.3  # initial colour omitted from caption (multimodal case)
    p_speed_stated: float = 0.5  # otherwise speed is sampled and not mentioned

    def speed_px(self, name: str) -> float:
        return dict(self.speeds)[name]

    @property
    def center_lo(self) -> tuple[float, float]:
        m = self.radius + self.margin
        return (m, m)

    @property
    def center_hi(self) -> tuple[float, float]:
        m = self.radius + self.margin
        return (self.width - m, self.height - m)
