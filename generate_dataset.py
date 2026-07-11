import subprocess, os, random, json

random.seed(42)

OUT_DIR = "dataset/audio"
os.makedirs(OUT_DIR, exist_ok=True)

# Carrier sentences (short, emotion-neutral content -> like RAVDESS's fixed statements)
SENTENCES = [
    "Kids are talking by the door",
    "Dogs are sitting by the door",
    "The weather is changing fast today",
    "She walked into the room slowly",
    "I cannot believe what just happened",
    "Please close the window before you leave",
    "The train arrives at nine in the morning",
    "He forgot his keys on the table again",
    "We are going to the market later",
    "The children played in the garden all day",
    "It is getting late and we should go",
    "The coffee is still too hot to drink",
]

# Voices used to simulate different "actors" (gender/accent variety)
VOICES = ["en-us", "en-gb", "en-gb-x-rp", "en-us-nyc"]

# Emotion -> (pitch 0-99, speed wpm, amplitude 0-200, gap between words in 10ms units)
EMOTIONS = {
    "neutral":   {"p": 50, "s": 150, "a": 100, "g": 5},
    "calm":      {"p": 42, "s": 120, "a": 85,  "g": 8},
    "happy":     {"p": 68, "s": 178, "a": 130, "g": 3},
    "sad":       {"p": 32, "s": 105, "a": 75,  "g": 10},
    "angry":     {"p": 58, "s": 195, "a": 180, "g": 2},
    "fearful":   {"p": 64, "s": 188, "a": 90,  "g": 3},
    "disgust":   {"p": 38, "s": 135, "a": 105, "g": 6},
    "surprised": {"p": 74, "s": 175, "a": 140, "g": 3},
}

manifest = []
count = 0
for emotion, params in EMOTIONS.items():
    for v_idx, voice in enumerate(VOICES):
        for s_idx, sentence in enumerate(SENTENCES):
            # small per-sample jitter for natural variety within a class
            pitch = max(0, min(99, params["p"] + random.randint(-4, 4)))
            speed = max(80, params["s"] + random.randint(-8, 8))
            amp = max(20, min(200, params["a"] + random.randint(-8, 8)))
            gap = params["g"]

            fname = f"{emotion}_{voice.replace('/', '-')}_{s_idx:02d}.wav"
            fpath = os.path.join(OUT_DIR, fname)

            cmd = [
                "espeak-ng", "-v", voice,
                "-p", str(pitch), "-s", str(speed), "-a", str(amp), "-g", str(gap),
                "-w", fpath, sentence
            ]
            subprocess.run(cmd, check=True, capture_output=True)
            manifest.append({
                "file": fname, "emotion": emotion, "voice": voice,
                "sentence": sentence, "pitch": pitch, "speed": speed, "amplitude": amp
            })
            count += 1

with open("dataset/manifest.json", "w") as f:
    json.dump(manifest, f, indent=2)

print(f"Generated {count} audio files across {len(EMOTIONS)} emotions.")
