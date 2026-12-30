"""
USB link + line parser for the GloveStream firmware (used by flex_diag.py and flex_ohm.py).
Bluetooth is handled by web/sign_recorder.html.

Firmware streams all 8 ADC inputs raw (microvolts):
    A0..A3 = chip at 0x48, B0..B3 = chip at 0x49
Which input belongs to which finger is decided HERE (FINGER_MAP), so the
mapping can be changed or verified without reflashing.
"""

import collections
import ctypes
import os
import threading
import time
from ctypes import wintypes
from dataclasses import dataclass, field

CHANNEL_NAMES = ["A0", "A1", "A2", "A3", "B0", "B1", "B2", "B3"]
FINGER_NAMES = ["f0 Thumb", "f1 Index", "f2 Middle", "f3 Ring", "f4 Pinky"]
FINGER_COLORS = ["#ef4444", "#f59e0b", "#10b981", "#3b82f6", "#a855f7"]

# Finger -> input index (0..7). Thumb=B0, Index=A1, Middle=A0, Ring=A2, Pinky=A3.
DEFAULT_MAP = [4, 1, 0, 2, 3]

LSB_UV = {"ADS1015": 2000, "ADS1115": 125}   # microvolts per count at +/-4.096 V; scaled by fsV from INFO
RAIL_LO_V, RAIL_HI_V = 0.10, 2.04            # 0x48 at +/-2.048 V (fw3/fw4); use GloveLink.rail_hi_v(ch) per input
RAIL_MARGIN_V = 0.008                        # an input this close to its full scale counts as at the rail
FRAME_RE_FAIL = -999999


def parse_map(text: str) -> list:
    """'B0,A1,A0,A2,A3' or '4,1,0,2,3' -> [4,1,0,2,3]."""
    out = []
    for tok in text.split(","):
        tok = tok.strip().upper()
        out.append(CHANNEL_NAMES.index(tok) if tok in CHANNEL_NAMES else int(tok))
    if len(out) != 5 or any(not 0 <= x < 8 for x in out):
        raise ValueError("map needs 5 inputs, e.g. B0,A1,A0,A2,A3")
    return out


@dataclass
class Frame:
    seq: int
    t_ms: int
    uv: list            # 8 ints (None = read failed)
    accel: list
    quat: list
    sgam: str
    flags: int
    busy_us: int
    host_t: float = field(default_factory=time.monotonic)   # when the PC RECEIVED it (arrives in bursts)
    board_t: float = 0.0   # when the board MEASURED it, on the PC clock (set by GloveLink)

    def volts(self, ch: int):
        u = self.uv[ch]
        return None if u is None else u / 1e6


def parse_data(line: str):
    p = line.strip().split(",")
    if len(p) < 21 or p[0] != "D":
        return None
    try:
        uv = [int(x) for x in p[3:11]]
        return Frame(
            seq=int(p[1]), t_ms=int(p[2]),
            uv=[None if u == FRAME_RE_FAIL else u for u in uv],
            accel=[float(x) for x in p[11:14]],
            quat=[float(x) for x in p[14:18]],
            sgam=p[18], flags=int(p[19]), busy_us=int(p[20]),
        )
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Serial: pyserial if installed, else a small Win32 implementation
# ---------------------------------------------------------------------------
class _DCB(ctypes.Structure):
    _fields_ = [
        ("DCBlength", wintypes.DWORD), ("BaudRate", wintypes.DWORD), ("fFlags", wintypes.DWORD),
        ("wReserved", wintypes.WORD), ("XonLim", wintypes.WORD), ("XoffLim", wintypes.WORD),
        ("ByteSize", ctypes.c_ubyte), ("Parity", ctypes.c_ubyte), ("StopBits", ctypes.c_ubyte),
        ("XonChar", ctypes.c_char), ("XoffChar", ctypes.c_char), ("ErrorChar", ctypes.c_char),
        ("EofChar", ctypes.c_char), ("EvtChar", ctypes.c_char), ("wReserved1", wintypes.WORD),
    ]


class _COMMTIMEOUTS(ctypes.Structure):
    _fields_ = [(n, wintypes.DWORD) for n in (
        "ReadIntervalTimeout", "ReadTotalTimeoutMultiplier", "ReadTotalTimeoutConstant",
        "WriteTotalTimeoutMultiplier", "WriteTotalTimeoutConstant")]


class WinSerial:
    SETRTS, CLRRTS, SETDTR, CLRDTR = 3, 4, 5, 6

    def __init__(self, port: str, baudrate: int = 115200):
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                                  wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
        k.CreateFileW.restype = wintypes.HANDLE
        for name, args in (("GetCommState", [wintypes.HANDLE, ctypes.POINTER(_DCB)]),
                           ("SetCommState", [wintypes.HANDLE, ctypes.POINTER(_DCB)]),
                           ("SetCommTimeouts", [wintypes.HANDLE, ctypes.POINTER(_COMMTIMEOUTS)]),
                           ("EscapeCommFunction", [wintypes.HANDLE, wintypes.DWORD]),
                           ("PurgeComm", [wintypes.HANDLE, wintypes.DWORD]),
                           ("CloseHandle", [wintypes.HANDLE])):
            getattr(k, name).argtypes = args
            getattr(k, name).restype = wintypes.BOOL
        rw = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
        k.ReadFile.argtypes = rw
        k.ReadFile.restype = wintypes.BOOL
        k.WriteFile.argtypes = rw
        k.WriteFile.restype = wintypes.BOOL
        self._k = k
        self._h = k.CreateFileW(f"\\\\.\\{port}", 0xC0000000, 0, None, 3, 0, None)
        if not self._h or self._h == ctypes.c_void_p(-1).value:
            raise OSError(f"Cannot open {port} (WinError {ctypes.get_last_error()}). "
                          "Close Arduino Serial Monitor / other glove tools.")
        dcb = _DCB()
        dcb.DCBlength = ctypes.sizeof(_DCB)
        k.GetCommState(self._h, ctypes.byref(dcb))
        dcb.BaudRate, dcb.ByteSize, dcb.Parity, dcb.StopBits = baudrate, 8, 0, 0
        dcb.fFlags = 0x11  # fBinary, DTR enabled, RTS disabled
        if not k.SetCommState(self._h, ctypes.byref(dcb)):
            self.close()
            raise OSError(f"SetCommState failed on {port}")
        to = _COMMTIMEOUTS(20, 0, 200, 0, 500)
        k.SetCommTimeouts(self._h, ctypes.byref(to))
        k.EscapeCommFunction(self._h, self.CLRRTS)
        k.EscapeCommFunction(self._h, self.SETDTR)
        k.PurgeComm(self._h, 0x0008 | 0x0004)
        self._buf = bytearray()

    def write(self, data: bytes):
        n = wintypes.DWORD(0)
        if not self._k.WriteFile(self._h, data, len(data), ctypes.byref(n), None):
            raise OSError("WriteFile failed")

    def readline(self) -> bytes:
        chunk = ctypes.create_string_buffer(1024)
        n = wintypes.DWORD(0)
        deadline = time.monotonic() + 0.35
        while time.monotonic() < deadline:
            i = self._buf.find(b"\n")
            if i != -1:
                line = bytes(self._buf[: i + 1])
                del self._buf[: i + 1]
                return line
            if not self._k.ReadFile(self._h, chunk, 1024, ctypes.byref(n), None):
                raise OSError(f"ReadFile failed (WinError {ctypes.get_last_error()})")
            if n.value == 0:
                return b""
            self._buf.extend(chunk.raw[: n.value])
        return b""

    def pulse_reset(self):
        k = self._k
        k.EscapeCommFunction(self._h, self.CLRDTR)
        k.EscapeCommFunction(self._h, self.SETRTS)
        time.sleep(0.12)
        k.EscapeCommFunction(self._h, self.CLRRTS)
        k.EscapeCommFunction(self._h, self.SETDTR)
        self._buf.clear()

    def close(self):
        if self._h:
            self._k.CloseHandle(self._h)
        self._h = None


def open_serial(port: str, baud: int = 115200):
    try:
        import serial  # type: ignore
    except ImportError:
        if os.name == "nt":
            return WinSerial(port, baud)
        raise RuntimeError("Install pyserial: pip install pyserial")
    s = serial.Serial(port, baud, timeout=0.2)
    s.rts = False
    s.dtr = True
    return s


def _pulse_reset(ser):
    if hasattr(ser, "pulse_reset"):
        ser.pulse_reset()
    else:
        ser.dtr, ser.rts = False, True
        time.sleep(0.12)
        ser.rts, ser.dtr = False, True


# ---------------------------------------------------------------------------
# Background link: reconnects, parses, tracks dropped frames and chip types
# ---------------------------------------------------------------------------
class GloveLink:
    def __init__(self, port: str, baud: int = 115200):
        self.port, self.baud = port, baud
        self.lock = threading.Lock()
        self.running = False
        self.connected = False
        self.error = ""
        self.chips = {"A": "?", "B": "?"}      # from INFO line
        self.chip_evidence = []                # CHIP lines (boot check)
        self.info = ""
        self.bno_ok = None
        self.nominal_hz = 50               # updated from the INFO line
        self.fs_v = 4.096                  # 0x48 full scale, updated from the INFO line (fw3/fw4: 2.048)
        self.fs_v_b = None                 # 0x49 full scale (fw4 INFO fsVB=4.096); None = same as fs_v (fw3)
        self.fw = None                     # firmware version from INFO
        self.last = None
        self.frames = 0
        self.dropped = 0
        self.overruns = 0
        self._last_seq = None
        self._times = collections.deque(maxlen=400)   # board times, for the rate
        self._off = None                               # PC clock minus board clock
        self._listeners = []
        self._ser = None
        self._thread = threading.Thread(target=self._run, daemon=True)

    # --- public -----------------------------------------------------------
    def add_listener(self, fn):
        """fn(frame) is called from the reader thread for every frame."""
        self._listeners.append(fn)

    def start(self):
        self.running = True
        self._thread.start()

    def stop(self):
        self.running = False
        ser, self._ser = self._ser, None
        if ser:
            try:
                ser.close()
            except Exception:
                pass

    def reset_board(self):
        ser = self._ser
        if ser:
            try:
                _pulse_reset(ser)
            except Exception:
                pass

    def rate_hz(self) -> float:
        with self.lock:
            t = list(self._times)
        return (len(t) - 1) / (t[-1] - t[0]) if len(t) >= 2 and t[-1] > t[0] else 0.0  # board-clock rate

    def lsb_v(self, ch: int) -> float:
        chip = self.chips["A" if ch < 4 else "B"]
        return LSB_UV.get(chip, 125) / 1e6 * self.full_scale_v(ch) / 4.096

    def full_scale_v(self, ch: int) -> float:
        """ADC full scale for input ch (0..3 = 0x48, 4..7 = 0x49)."""
        if ch >= 4 and self.fs_v_b is not None:
            return self.fs_v_b
        return self.fs_v

    def rail_hi_v(self, ch: int) -> float:
        """Above this the input is at (or next to) its ADC limit."""
        return self.full_scale_v(ch) - RAIL_MARGIN_V

    def chip_summary(self) -> str:
        return f"0x48={self.chips['A']}  0x49={self.chips['B']}"

    # --- internals --------------------------------------------------------
    def _handle(self, line: str):
        if line.startswith("D,"):
            fr = parse_data(line)
            if fr is None:
                return
            with self.lock:
                if self._last_seq is not None:
                    gap = fr.seq - self._last_seq - 1
                    if gap > 0:
                        self.dropped += gap
                    elif gap < -1:              # board rebooted: seq restarted
                        self.dropped = 0
                self._last_seq = fr.seq
                if fr.flags & 0x08:
                    self.overruns += 1
                # USB delivers frames in bursts, so arrival time is useless for plotting.
                # Map the board's own timestamp onto the PC clock: the smallest
                # (arrival - board time) seen is the true offset (least-delayed frame).
                # It is allowed to creep up slowly to follow clock drift.
                t_board = fr.t_ms / 1000.0
                off = fr.host_t - t_board
                if self._off is None or off < self._off or (self._times and t_board < self._times[-1]):
                    self._off = off
                    if self._times and t_board < self._times[-1]:
                        self._times.clear()              # board rebooted
                else:
                    self._off += 2e-6
                fr.board_t = t_board + self._off
                self.frames += 1
                self.last = fr
                self._times.append(t_board)
            for fn in self._listeners:
                fn(fr)
        elif line.startswith("INFO,"):
            kv = dict(x.split("=", 1) for x in line.strip().split(",")[1:] if "=" in x)
            with self.lock:
                self.info = line.strip()
                for key, slot in (("adcA", "A"), ("adcB", "B")):
                    if key in kv and ":" in kv[key]:
                        self.chips[slot] = kv[key].split(":", 1)[1]
                self.bno_ok = kv.get("bno") == "1"
                if kv.get("rateHz", "").isdigit():
                    self.nominal_hz = int(kv["rateHz"])
                try:
                    self.fs_v = float(kv.get("fsV", self.fs_v))
                    self.fs_v_b = float(kv["fsVB"]) if "fsVB" in kv else None
                except ValueError:
                    pass
                self.fw = kv.get("fw")
                self.chip_evidence = []
        elif line.startswith("CHIP,"):
            with self.lock:
                self.chip_evidence.append(line.strip())

    def _run(self):
        while self.running:
            try:
                ser = open_serial(self.port, self.baud)
                self._ser = ser
                with self.lock:
                    self.connected, self.error = True, ""
                time.sleep(0.15)
                ser.write(b"i")
                last_rx = time.monotonic()
                reset_done = False
                while self.running and self._ser is ser:
                    raw = ser.readline()
                    now = time.monotonic()
                    if raw:
                        last_rx = now
                        self._handle(raw.decode("utf-8", errors="ignore"))
                    elif now - last_rx > 5.0 and not reset_done:
                        _pulse_reset(ser)       # silent for 5 s: reboot the board once
                        reset_done = True
            except Exception as exc:
                with self.lock:
                    self.connected, self.error = False, str(exc)
                self._ser = None
                time.sleep(1.0)
