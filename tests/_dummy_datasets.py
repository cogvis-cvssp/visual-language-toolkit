"""Tiny on-disk dummy datasets in the real corpora's layouts.

These let the dataset loaders be tested exactly (counts, labels, timings,
filters) on any machine. The real corpora are covered separately by the
``integration`` suite, whose job is only to confirm the real files still match
the layout assumed here.
"""

from __future__ import annotations

import json
from pathlib import Path

# --------------------------------------------------------------------------- ASLDict

ASLDICT_WORDS = {
    # word -> [(entry_id, source)]
    "apple": [("1", "aslpro"), ("2", "signingsavvy")],
    "book": [("1", "aslpro")],
    "car": [("1", "aslpro"), ("2", "handspeak"), ("3", "signingsavvy")],
}


def make_asldict(root: Path, with_videos: bool = True) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    metadata = [
        {
            "word": word,
            "word_page_link": f"https://example.test/{word}",
            "entries": [
                {
                    "entry_id": eid,
                    "entry_word": word,
                    "entry_source": src,
                    "entry_video_link": f"https://cdn.example.test/{word}_{eid}.mp4",
                }
                for eid, src in entries
            ],
        }
        for word, entries in ASLDICT_WORDS.items()
    ]
    (root / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    if with_videos:
        (root / "videos").mkdir(exist_ok=True)
        (root / "videos" / "apple_1.mp4").write_bytes(b"")  # presence only
    return root


# --------------------------------------------------------------------------- BOBSL

# word -> (video ids, centre times, probabilities)
BOBSL_TRAIN = {
    "hello": (["v1", "v2", "v1"], [10.0, 20.0, 30.0], [0.9, 0.5, 0.2]),
    "world": (["v2"], [5.0], [0.8]),
}
BOBSL_VTT = """WEBVTT

00:00:01.000 --> 00:00:03.500
Good evening

00:01:00.250 --> 00:01:02.000
Welcome to
the programme
"""


def make_bobsl(root: Path) -> Path:
    (root / "spottings").mkdir(parents=True, exist_ok=True)
    mouthings = {
        "train": {
            w: {"names": n, "global_times": t, "probs": p} for w, (n, t, p) in BOBSL_TRAIN.items()
        },
        "val": {"hello": {"names": ["v9"], "global_times": [1.0], "probs": [0.7]}},
    }
    (root / "spottings" / "mouthings.json").write_text(json.dumps(mouthings), encoding="utf-8")
    vtt_dir = root / "subtitles" / "audio-aligned"
    vtt_dir.mkdir(parents=True, exist_ok=True)
    for vid in ("v1", "v2"):
        (vtt_dir / f"{vid}.vtt").write_text(BOBSL_VTT, encoding="utf-8")
    (root / "videos").mkdir(exist_ok=True)
    (root / "videos" / "v1.mp4").write_bytes(b"")
    return root


# --------------------------------------------------------------------------- BSLCP

# session -> [(start, end, label, tier)]
BSLCP_SESSIONS = {
    "BF01n": [
        (0.0, 1.0, "HELLO", "RH-IDgloss"),
        (1.5, 2.5, "WORLD", "RH-IDgloss"),
        (0.5, 1.2, "WAVE", "LH-IDgloss"),
    ],
    "BF01c": [(0.0, 2.0, "HELLO", "RH-IDgloss")],
    "CM02n": [(3.0, 4.0, "GOODBYE", "RH-IDgloss")],
}


def make_bslcp(root: Path) -> Path:
    from sltk.data.core import Segment, SegmentList
    from sltk.io.elan import write_eaf

    root.mkdir(parents=True, exist_ok=True)
    for session, segs in BSLCP_SESSIONS.items():
        write_eaf(
            SegmentList([Segment(start=s, end=e, label=lab, tier=t) for s, e, lab, t in segs]),
            root / f"{session}.eaf",
        )
    (root / "BF01n.mov").write_bytes(b"")
    return root
