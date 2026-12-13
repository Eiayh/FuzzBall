"""FuzzShapes caption grammar: structured prompt <-> caption text.

A caption has one sentence per object; each sentence has one clause per chunk,
joined by ", then ". Example (2 chunks, 2 objects):

    "A red circle moves right quickly, then turns blue and moves down. A square stays still, then moves up."

Clause forms:
    chunk 0:   a [COLOR] SHAPE (stays still | moves DIR [ADVERB])
    chunk k>0: [turns COLOR and] (stays still | moves DIR [ADVERB])

Omitted attributes (initial colour, speed) are *unstated*: the model must pick
a value, which is what makes the continuation multimodal.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

COLORS: dict[str, tuple[int, int, int]] = {
    "red": (255, 0, 0),
    "green": (0, 255, 0),
    "blue": (0, 0, 255),
    "yellow": (255, 255, 0),
    "magenta": (255, 0, 255),
    "cyan": (0, 255, 255),
}
COLOR_NAMES = tuple(COLORS)
SHAPES = ("circle", "square", "triangle")
DIRECTIONS = ("left", "right", "up", "down")
SPEED_NAMES = ("slow", "normal", "fast")
SPEED_WORDS = {"slow": "slowly", "fast": "quickly"}  # "normal" has no word
WORD_TO_SPEED = {w: s for s, w in SPEED_WORDS.items()}


@dataclass(frozen=True)
class Event:
    recolor: Optional[str]  # new colour from this chunk on; None = unchanged (must be None in chunk 0)
    move: Optional[str]  # direction; None = stays still


@dataclass(frozen=True)
class ObjectPrompt:
    shape: str
    color: Optional[str]  # initial colour if stated, else None
    speed: Optional[str]  # "slow" | "fast" if stated, else None
    events: tuple[Event, ...]  # one per chunk


@dataclass(frozen=True)
class ClipPrompt:
    objects: tuple[ObjectPrompt, ...]

    @property
    def n_chunks(self) -> int:
        return len(self.objects[0].events)


def validate_prompt(p: ClipPrompt) -> None:
    if not 1 <= len(p.objects) <= 2:
        raise ValueError("a prompt has 1 or 2 objects")
    n = len(p.objects[0].events)
    if n < 1:
        raise ValueError("a prompt needs at least one chunk")
    for o in p.objects:
        if len(o.events) != n:
            raise ValueError("all objects must have one event per chunk")
        if o.shape not in SHAPES:
            raise ValueError(f"bad shape {o.shape!r}")
        if o.color is not None and o.color not in COLORS:
            raise ValueError(f"bad colour {o.color!r}")
        if o.speed is not None:
            if o.speed not in SPEED_WORDS:
                raise ValueError("only 'slow' and 'fast' can be stated")
            if not any(e.move for e in o.events):
                raise ValueError("a stated speed needs at least one moving chunk")
        if o.events[0].recolor is not None:
            raise ValueError("chunk 0 cannot recolour (the initial colour is the descriptor)")
        for e in o.events:
            if e.recolor is not None and e.recolor not in COLORS:
                raise ValueError(f"bad recolour {e.recolor!r}")
            if e.move is not None and e.move not in DIRECTIONS:
                raise ValueError(f"bad direction {e.move!r}")
    if len(p.objects) == 2 and p.objects[0].shape == p.objects[1].shape:
        if p.objects[0].color is None or p.objects[1].color is None:
            raise ValueError("objects with the same shape must both state their colour")


def _object_sentence(o: ObjectPrompt) -> str:
    adverb = SPEED_WORDS[o.speed] if o.speed else None
    adverb_used = False
    clauses = []
    for k, ev in enumerate(o.events):
        if ev.move is None:
            motion = "stays still"
        else:
            motion = f"moves {ev.move}"
            if adverb and not adverb_used:
                motion += f" {adverb}"
                adverb_used = True
        if k == 0:
            subject = "a " + (f"{o.color} " if o.color else "") + o.shape
            clauses.append(f"{subject} {motion}")
        else:
            clauses.append((f"turns {ev.recolor} and " if ev.recolor else "") + motion)
    s = ", then ".join(clauses)
    return s[0].upper() + s[1:] + "."


def render_caption(p: ClipPrompt) -> str:
    validate_prompt(p)
    return " ".join(_object_sentence(o) for o in p.objects)


_C = "|".join(COLOR_NAMES)
_S = "|".join(SHAPES)
_D = "|".join(DIRECTIONS)
_ADV = "|".join(WORD_TO_SPEED)
_MOTION = rf"(?:stays still|moves (?P<dir>{_D})(?: (?P<adv>{_ADV}))?)"
_FIRST = re.compile(rf"^a (?:(?P<color>{_C}) )?(?P<shape>{_S}) {_MOTION}$")
_LATER = re.compile(rf"^(?:turns (?P<recolor>{_C}) and )?{_MOTION}$")


def parse_caption(caption: str) -> ClipPrompt:
    """Inverse of render_caption. Raises ValueError on anything off-grammar."""
    sentences = [s.strip() for s in caption.strip().lower().split(".") if s.strip()]
    if not sentences:
        raise ValueError("empty caption")
    objects = []
    for sent in sentences:
        clauses = sent.split(", then ")
        m = _FIRST.match(clauses[0])
        if not m:
            raise ValueError(f"cannot parse first clause: {clauses[0]!r}")
        shape, color = m["shape"], m["color"]
        events = [Event(recolor=None, move=m["dir"])]
        advs = [m["adv"]] if m["adv"] else []
        for c in clauses[1:]:
            m = _LATER.match(c)
            if not m:
                raise ValueError(f"cannot parse clause: {c!r}")
            events.append(Event(recolor=m["recolor"], move=m["dir"]))
            if m["adv"]:
                advs.append(m["adv"])
        if len(advs) > 1:
            raise ValueError("speed may be stated at most once per object")
        speed = WORD_TO_SPEED[advs[0]] if advs else None
        objects.append(ObjectPrompt(shape, color, speed, tuple(events)))
    prompt = ClipPrompt(tuple(objects))
    validate_prompt(prompt)
    return prompt
