import pytest

from fuzzball.data.fuzzshapes import make_clip
from fuzzball.data.grammar import ClipPrompt, Event, ObjectPrompt, parse_caption, render_caption, validate_prompt
from fuzzball.data.vocab import UNK, Vocab, max_tokens, tokenize


def test_render_parse_roundtrip_on_generated_clips():
    for split in ("train", "test_comp"):
        for i in range(60):
            for n in (1, 2, 3):
                c = make_clip(split, i, n)
                assert render_caption(parse_caption(c.caption)) == c.caption
                assert parse_caption(c.caption) == c.truth.prompt


def test_known_caption_parses():
    p = parse_caption("A red circle moves right quickly, then turns blue and moves down. A square stays still, then moves up.")
    a, b = p.objects
    assert (a.shape, a.color, a.speed) == ("circle", "red", "fast")
    assert a.events == (Event(None, "right"), Event("blue", "down"))
    assert (b.shape, b.color, b.speed) == ("square", None, None)
    assert b.events == (Event(None, None), Event(None, "up"))


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "A red circle flies right.",
        "A red circle moves right, then turns blue.",  # later clause must state motion
        "A red circle moves right. A blue square stays still, then moves up.",  # chunk counts differ
        "A circle stays still, then moves up quickly, then moves left slowly.",  # speed stated twice
        "A circle stays still. A circle moves left.",  # same shape needs both colours
        "A purple circle moves left.",
        "A circle stays still quickly.",  # speed on a non-moving clause is not grammatical
    ],
)
def test_bad_captions_rejected(bad):
    with pytest.raises(ValueError):
        parse_caption(bad)


def test_validate_rejects_chunk0_recolor_and_unusable_speed():
    with pytest.raises(ValueError):
        validate_prompt(ClipPrompt((ObjectPrompt("circle", None, None, (Event("red", None),)),)))
    with pytest.raises(ValueError):  # stated speed but never moves
        validate_prompt(ClipPrompt((ObjectPrompt("circle", None, "fast", (Event(None, None),)),)))


def test_vocab_covers_all_generated_captions_and_fits_max_len():
    v = Vocab()
    unk = v.stoi[UNK]
    for n in (1, 2, 3, 6):
        for i in range(80):
            c = make_clip("train", i, n)
            ids = v.encode(c.caption, max_len=max_tokens(n))
            assert unk not in ids
            assert v.decode(ids) == " ".join(tokenize(c.caption))


def test_max_tokens_matches_worst_case_caption():
    worst_obj = lambda n: ObjectPrompt(  # noqa: E731
        "triangle", "magenta", "fast", tuple(Event(None if k == 0 else "magenta", "right") for k in range(n))
    )
    for n in (1, 3, 6):
        # two objects of the same shape must state colours; they may share names in this length-only check
        caption = render_caption(ClipPrompt((worst_obj(n), worst_obj(n))))
        assert len(Vocab().encode(caption)) == max_tokens(n)
