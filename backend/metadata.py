"""Read standard ID3 metadata (artist/title) via mutagen."""

from mutagen.id3 import ID3


def read_all(path: str) -> dict[str, str]:
    """Open *path* once and return its artist/title metadata.

    Missing or unreadable files return empty strings so callers can build a
    track row without special-casing damaged files.
    """
    try:
        id3 = ID3(path)
    except Exception:
        return {"artist": "", "title": ""}

    artist = ""
    title = ""
    if "TIT2" in id3:
        v = str(id3["TIT2"].text[0]).strip()
        if v:
            title = v
    if "TPE1" in id3:
        v = str(id3["TPE1"].text[0]).strip()
        if v:
            artist = v
    return {"artist": artist, "title": title}
