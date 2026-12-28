# SPDX-License-Identifier: Apache-2.0
"""Sample whole-device NVML usage across loading, warmup and generation."""

import threading
import time

from .placement import M


class Peak:
    """Observed whole-device peak. PyTorch counters are reported separately by mem()."""

    def __init__(self):
        import pynvml

        self.nv = pynvml
        self.done = threading.Event()
        self.samples = []
        self.temps = []
        self.failure = None

    def sample(self):
        used = self.nv.nvmlDeviceGetMemoryInfo(self.handle).used / M
        self.samples.append((time.perf_counter(), used))
        if len(self.samples) % 8 == 1:
            self.temps.append(self.nv.nvmlDeviceGetTemperature(self.handle, 0))
        return used

    def monitor(self):
        try:
            while not self.done.wait(0.014):
                self.sample()
        except Exception as exc:
            self.failure = str(exc)

    def peak(self, since=0):
        current = self.sample()
        if self.failure:
            raise RuntimeError(self.failure)
        return max((v for t, v in self.samples if t >= since), default=current)

    def __enter__(self):
        self.nv.nvmlInit()
        self.handle = self.nv.nvmlDeviceGetHandleByIndex(0)
        self.sample()
        self.thread = threading.Thread(target=self.monitor, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.done.set()
        self.thread.join()
        self.nv.nvmlShutdown()
