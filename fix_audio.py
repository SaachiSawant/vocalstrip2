from pathlib import Path
import re
p=Path("venv/Lib/site-packages/demucs/audio.py")
t=p.read_text(encoding="utf-8")
print(t[240*4:270*4])
