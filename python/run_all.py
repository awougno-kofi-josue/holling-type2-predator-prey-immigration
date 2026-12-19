"""Run everything: numerical verification, then all figures (written to ../figures)."""
import subprocess, sys
for script in ("verify.py", "figures.py"):
    print("==> running", script); subprocess.run([sys.executable, script], check=True)
print("Done. Now compile ../latex/main.tex with XeLaTeX (needs the 'Fira Sans' font).")
