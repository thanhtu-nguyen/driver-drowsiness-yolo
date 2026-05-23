"""Generate a simple alarm.wav without external dependencies."""
import math
import wave
from pathlib import Path

sample_rate = 44100
duration = 0.8
frequency = 1200
amplitude = 16000
out = Path("assets/alarm.wav")
out.parent.mkdir(exist_ok=True)

with wave.open(str(out), "w") as wav:
    wav.setnchannels(1)
    wav.setsampwidth(2)
    wav.setframerate(sample_rate)
    for i in range(int(sample_rate * duration)):
        value = int(amplitude * math.sin(2 * math.pi * frequency * i / sample_rate))
        wav.writeframesraw(value.to_bytes(2, byteorder="little", signed=True))
print(f"Created {out}")
