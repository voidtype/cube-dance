"""Every program in songs/ loads and plays without errors, with no music files needed."""
import os
from pathlib import Path

from cube_dance.songcheck import check_folder
from cube_dance.songmatch import SongPrograms

FOLDER = Path(__file__).parents[1] / "songs"


def test_every_song_program_plays():
    results = check_folder(FOLDER, seconds=4.0, workers=os.cpu_count())
    assert results
    assert [f"{r['name']}: {r['error']}" for r in results if r["error"]] == []


def test_every_song_finds_its_own_program():
    songs = SongPrograms(FOLDER)
    assert not songs.problems
    wrong = []
    for song in songs.programs:
        found = songs.best(song.title, song.artist, song.bpm, song.seconds)
        if found is None or found[0].path != song.path:
            wrong.append((song.name, found and found[0].name))
    assert wrong == []
