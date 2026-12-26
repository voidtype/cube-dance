"""Every program in songs/ loads and plays without errors, with no music files needed."""
import os
from pathlib import Path

from cube_dance.songcheck import check_folder, song_files
from cube_dance.songmatch import SongPrograms

FOLDER = Path(__file__).parents[1] / "songs"


def test_every_song_program_plays():
    # GitHub shares the songs out between machines: SONG_PART=2/4 plays the second quarter. Unset plays them all.
    results = check_folder(FOLDER, seconds=4.0, workers=os.cpu_count(), part=os.environ.get("SONG_PART", "1/1"))
    assert results
    assert [f"{r['name']}: {r['error']}" for r in results if r["error"]] == []


def test_the_parts_together_hold_every_song_once():
    parts = [song_files(FOLDER, f"{k}/4") for k in (1, 2, 3, 4)]
    assert sorted(sum(parts, [])) == song_files(FOLDER) and all(parts)


def test_every_song_finds_its_own_program():
    songs = SongPrograms(FOLDER)
    assert not songs.problems
    wrong = []
    for song in songs.programs:
        found = songs.best(song.title, song.artist, song.bpm, song.seconds)
        if found is None or found[0].path != song.path:
            wrong.append((song.name, found and found[0].name))
    assert wrong == []
