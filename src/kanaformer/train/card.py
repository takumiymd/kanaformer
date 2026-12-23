"""How fast the graphics card really is, in ten seconds (run it while nothing is training).

A laptop card can be held back while reporting no limit: on 2026-12-18 the RTX 4060 Laptop used
for training did about 10 TFLOP/s at 25 W while reporting 2055 MHz. A full shutdown with the
charger unplugged for a minute brought it to 26 TFLOP/s at 55 W; restarting or changing the
power profile did not. Every training run notes the speed when it starts (run.py).

Usage:
    python -m kanaformer.train.card
"""

import subprocess
import sys
import time

import torch

SLOW = 15  # TFLOP/s


def speed(seconds=4):
    """(TFLOP/s in half precision, what the card says about itself while working)"""
    a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    start = time.time()
    while time.time() - start < seconds:  # let the clock rise
        for _ in range(10):
            a @ a
        torch.cuda.synchronize()
    start, n = time.time(), 0
    while time.time() - start < seconds:
        for _ in range(10):
            a @ a
        torch.cuda.synchronize()
        n += 10
    tflops = n * 2 * 4096**3 / (time.time() - start) / 1e12
    for _ in range(40):
        a @ a
    state = subprocess.run(["nvidia-smi", "--query-gpu=power.draw,clocks.sm,temperature.gpu",
                            "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    torch.cuda.synchronize()
    return tflops, state


def main() -> int:
    tflops, state = speed()
    print(f"{tflops:.1f} TFLOP/s ({state} C): " + ("held back" if tflops < SLOW else "full speed"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
