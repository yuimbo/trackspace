"""Fixed prompts. Never construct prompts from individual recording metadata."""

GENRES = {
    "Ambient": ("ambient", "atmospheric ambient music with spacious evolving pads"),
    "Beats": ("beats", "instrumental hip hop beats with a laid back groove"),
    "Breaks_Nonlinear": ("breakbeat", "electronic breakbeat with syncopated drums"),
    "Classic Prog": ("classic progressive house", "old school progressive house with long melodic builds"),
    "Deep House": ("deep house", "deep house music with warm chords and a smooth groove"),
    "Dnb": ("drum and bass", "fast drum and bass with rolling breakbeats and sub bass"),
    "Downtempo": ("downtempo", "chilled downtempo electronic music with a slow groove"),
    "Dub": ("dub", "dub music with heavy bass and spacious echo effects"),
    "Dub Techno": ("dub techno", "minimal dub techno with reverberating chords and deep kicks"),
    "Dubstep": ("dubstep", "dubstep with half time drums and wobbling bass"),
    "Future Bass": ("future bass", "future bass with bright synth chords and punchy drops"),
    "Garage": ("UK garage", "UK garage with shuffled two step percussion and bouncing bass"),
    "Minmal": ("minimal house", "stripped back minimal house with sparse percussion"),
    "Neo_Trance": ("neo trance", "modern neo trance music with dreamy arpeggiated synths"),
    "Organica": ("organic house", "organic electronic music with acoustic percussion"),
    "Prog_House": ("progressive house", "melodic progressive house with layered synths"),
    "Progressive": ("progressive", "progressive electronic dance music with a gradual build"),
    "Psytrance": ("psytrance", "psychedelic trance with fast rolling bass and swirling effects"),
    "Tech House": ("tech house", "tech house with a groovy bassline and crisp percussion"),
    "Techno": ("techno", "driving hypnotic techno with a pounding four on the floor kick"),
    "Trance": ("trance", "uplifting trance with soaring synth melodies"),
}
AXES = {
    "brightness": ("dark and muffled, with little treble", "bright, with prominent high frequencies"),
    "bass": ("thin, with little bass", "bass heavy, with a powerful low end"),
    "bpm": ("slow tempo", "fast tempo"),
    "mood": ("calm and soothing", "tense and aggressive"),
    "texture": ("organic acoustic instruments", "synthetic electronic sounds"),
    "space": ("dry and intimate", "spacious, with reverb and echoes"),
    "voice": ("instrumental music", "prominent singing vocals"),
}
MEASURED = ("brightness", "bass", "bpm")


def prompts():
    result = [p for pair in GENRES.values() for p in pair]
    result += [p for pair in AXES.values() for p in pair]
    result += [f"{tag}, {p}" for tag, _ in GENRES.values()
               for axis in MEASURED for p in AXES[axis]]
    return result
