"""Taschenrechner-Hardware-Simulator.

Simulates the speed and memory of a real calculator running the chat agent.
Compute time is modeled analytically from MACs (multiply-accumulate ops) and
embedding flash reads; "calc" mode throttles the host to that speed.

All profile values are approximations (community specs); every value can be
overridden on the CLI (see inference.py).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass(frozen=True)
class HardwareProfile:
    key: str
    name: str
    cpu: str
    clock_mhz: float          # CPU clock
    macs_per_cycle: float     # MACs executed per clock cycle (no SIMD assumed)
    ram_mb: float             # total device RAM
    storage_read_mbps: float  # sequential read bandwidth from flash/storage (MB/s)
    fetch_latency_ms: float   # latency per embedding row fetch (random access)
    ram_bandwidth_mbps: float = 800.0  # RAM bandwidth for weight streaming
    notes: str = "approx. specs"


# Realistische Defaults: natives C-Firmware-Szenario. Interpretierte
# Sprachen (MicroPython/Lua auf dem Taschenrechner) sind 10-100x langsamer
# -> --efficiency entsprechend kleiner waehlen (z.B. 0.01).
PROFILES: Dict[str, HardwareProfile] = {
    "hp-prime-g2": HardwareProfile(
        "hp-prime-g2", "HP Prime G2", "ARM Cortex-A7 @ 528 MHz",
        528.0, 1.0, 256.0, 10.0, 0.2, ram_bandwidth_mbps=800.0),
    "ti-nspire-cx2": HardwareProfile(
        "ti-nspire-cx2", "TI-Nspire CX II", "ARM @ ~396 MHz",
        396.0, 1.0, 128.0, 8.0, 0.5, ram_bandwidth_mbps=400.0),
    "casio-fx-cg50": HardwareProfile(
        "casio-fx-cg50", "Casio fx-CG50", "SuperH @ ~118 MHz",
        118.0, 1.0, 2.0, 4.0, 1.0, ram_bandwidth_mbps=150.0),
    "ti-84-plus-ce": HardwareProfile(
        "ti-84-plus-ce", "TI-84 Plus CE", "eZ80 @ 48 MHz",
        48.0, 0.5, 0.24, 2.0, 2.0, ram_bandwidth_mbps=48.0,
        notes="256 KB RAM - model does NOT fit (fit check will fail)"),
}


@dataclass
class TokenStats:
    real_seconds: float = 0.0
    sim_seconds: float = 0.0
    macs: int = 0
    ram_bytes: int = 0      # Gewicht-Streaming aus dem RAM (Roofline)
    io_bytes: int = 0       # Embedding-Fetches vom Flash
    io_ops: int = 0
    loops: int = 0
    core_a: int = 0
    core_b: int = 0


class CalculatorSimulator:
    """Accumulates work per token, converts it to calculator wall-time and
    throttles the host so generation really runs at calculator speed.

    Roofline model: time = max(compute, RAM weight-streaming) + flash I/O.
    `efficiency` (default 0.25) models real-world overheads (pipelines,
    cache misses, kernel/OS) on top of the theoretical peak MAC rate.
    """

    def __init__(self, profile: HardwareProfile, ram_budget_mb: float = 32.0,
                 enabled: bool = True, efficiency: float = 0.25):
        self.profile = profile
        self.ram_budget_mb = ram_budget_mb
        self.enabled = enabled
        self.efficiency = efficiency
        self.tokens: List[TokenStats] = []
        self.prefill = TokenStats()
        self._token_start: Optional[float] = None
        self._pending = TokenStats()
        self._last_ram_mb = 0.0

    # -- per-token accounting ------------------------------------------------
    def begin_token(self) -> None:
        self._token_start = time.perf_counter()
        self._pending = TokenStats()

    def add_macs(self, n: int) -> None:
        self._pending.macs += n

    def add_ram(self, n_bytes: int) -> None:
        self._pending.ram_bytes += n_bytes

    def add_io(self, n_bytes: int, n_ops: int = 1) -> None:
        self._pending.io_bytes += n_bytes
        self._pending.io_ops += n_ops

    def add_loops(self, loops: int, core_a: int, core_b: int) -> None:
        self._pending.loops = loops
        self._pending.core_a = core_a
        self._pending.core_b = core_b

    def _components(self, s: TokenStats) -> Dict[str, float]:
        """Roofline-Zerlegung in Sekunden: compute vs RAM vs flash."""
        p = self.profile
        compute = s.macs / (p.clock_mhz * 1e6 * p.macs_per_cycle * self.efficiency)
        ram = s.ram_bytes / (p.ram_bandwidth_mbps * 1e6)
        flash = (s.io_ops * p.fetch_latency_ms / 1000.0
                 + s.io_bytes / (p.storage_read_mbps * 1e6))
        return {"compute": compute, "ram": ram, "flash": flash}

    def _sim_seconds(self, s: TokenStats) -> float:
        c = self._components(s)
        # Roofline: Berechnung und RAM-Bandbreite ueberlappen, Flash-I/O kommt obendrauf
        return max(c["compute"], c["ram"]) + c["flash"]

    def end_token(self) -> TokenStats:
        assert self._token_start is not None
        self._pending.real_seconds = time.perf_counter() - self._token_start
        self._pending.sim_seconds = self._sim_seconds(self._pending)
        if self.enabled:
            # throttle: sleep the part the calculator would still be busy
            time.sleep(max(0.0, self._pending.sim_seconds - self._pending.real_seconds))
        self.tokens.append(self._pending)
        self._token_start = None
        return self._pending

    def add_prefill(self, macs: int, ram_bytes: int, io_bytes: int, io_ops: int,
                    real_seconds: float) -> None:
        self.prefill = TokenStats(
            real_seconds=real_seconds,
            sim_seconds=self._sim_seconds(TokenStats(macs=macs, ram_bytes=ram_bytes,
                                                     io_bytes=io_bytes,
                                                     io_ops=io_ops)),
            macs=macs, ram_bytes=ram_bytes, io_bytes=io_bytes, io_ops=io_ops)

    # -- reporting ------------------------------------------------------------
    @staticmethod
    def _fmt_ms(seconds: float) -> str:
        if seconds >= 1.0:
            return f"{seconds:.2f} s"
        return f"{seconds * 1000:.1f} ms"

    def ram_fit(self, ram_used_mb: float) -> bool:
        return ram_used_mb <= min(self.ram_budget_mb, self.profile.ram_mb)

    def set_ram_report(self, ram_used_mb: float) -> None:
        self._last_ram_mb = ram_used_mb

    def print_summary(self, ram_report: str, n_prompt_tokens: int) -> None:
        p = self.profile
        gen = self.tokens
        n = len(gen)
        total_real = sum(t.real_seconds for t in gen) + self.prefill.real_seconds
        total_sim = sum(t.sim_seconds for t in gen) + self.prefill.sim_seconds
        total = TokenStats(
            macs=sum(t.macs for t in gen) + self.prefill.macs,
            ram_bytes=sum(t.ram_bytes for t in gen) + self.prefill.ram_bytes,
            io_bytes=sum(t.io_bytes for t in gen) + self.prefill.io_bytes,
            io_ops=sum(t.io_ops for t in gen) + self.prefill.io_ops,
        )
        comp = self._components(total)
        avg_loops = (sum(t.loops for t in gen) / n) if n else 0.0
        core_a = sum(t.core_a for t in gen)
        core_b = sum(t.core_b for t in gen)

        print("\n" + "=" * 68)
        print(f"TASCHENRECHNER-SIMULATION: {p.name} ({p.cpu})")
        print(f"  Takt {p.clock_mhz:.0f} MHz | {p.macs_per_cycle:.1f} MAC/Cycle | "
              f"Effizienz {self.efficiency * 100:.0f}% | "
              f"RAM-BW ~{p.ram_bandwidth_mbps:g} MB/s | Flash-Read ~{p.storage_read_mbps:g} MB/s")
        print("-" * 68)
        print(f"  Prompt:        {n_prompt_tokens} Tokens  |  "
              f"echt {self._fmt_ms(self.prefill.real_seconds)}  |  "
              f"simuliert {self._fmt_ms(self.prefill.sim_seconds)}")
        if n:
            print(f"  Generierung:   {n} Tokens")
            print(f"    Zeit echt:       {self._fmt_ms(total_real)}  "
                  f"({total_real / n:.2f} s/Token, "
                  f"{n / max(total_real, 1e-9):.3f} Tokens/s)")
            print(f"    Zeit simuliert:  {self._fmt_ms(total_sim)}  "
                  f"({total_sim / n:.2f} s/Token, "
                  f"{n / max(total_sim, 1e-9):.3f} Tokens/s)")
            print(f"      davon Berechnung {self._fmt_ms(comp['compute'])} | "
                  f"RAM-Streaming {self._fmt_ms(comp['ram'])} | "
                  f"Flash-I/O {self._fmt_ms(comp['flash'])}")
            print(f"    Ø Loops/Token:   {avg_loops:.1f}  |  "
                  f"Core A: {core_a}  Core B: {core_b}")
        print(f"  MACs gesamt:   {total.macs:,}  |  RAM-Streaming: "
              f"{total.ram_bytes:,} B  |  Embedding-I/O: {total.io_bytes:,} B")
        print(f"  RAM-Budget:    {ram_report}")
        verdict = "PASST" if self.ram_fit(self._last_ram_mb) else "PASST NICHT"
        print(f"  Fit-Check:     {self._last_ram_mb:.2f} MB von "
              f"{min(self.ram_budget_mb, p.ram_mb):g} MB -> {verdict}")
        print("=" * 68)
