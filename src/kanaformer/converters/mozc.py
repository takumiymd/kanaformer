"""Mozc, the converter behind fcitx5-mozc, run from the installed /usr/lib/mozc/mozc_server.

This starts a private mozc_server with a throwaway profile in the cache folder, so the
user's own Mozc settings and history (~/.config/mozc) are never read or changed, and
learning is switched off (incognito, no history) so earlier answers cannot change later
ones. Each reading is typed as romaji key by key, then Space converts and Enter commits,
as a person would type it; the committed text is Mozc's first answer.

Mozc's IPC on Linux: one request per connection to the abstract Unix socket
"\\0tmp/.mozc.<key>.session", where <key> is in <profile>/.session.ipc. The client sends a
serialized `mozc.commands.Input`, half-closes the socket, and reads an `Output` until EOF
(google/mozc src/ipc/unix_ipc.cc, ipc_path_manager.cc). The few protobuf fields needed are
encoded here by hand (src/protocol/commands.proto, config.proto).
"""

import os
import shutil
import socket
import subprocess
import time

from kanaformer.converters import Converter, sha256
from kanaformer.paths import cache

SERVER = "/usr/lib/mozc/mozc_server"

# --- protobuf, by hand -----------------------------------------------------------------


def _varint(n):
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _field(num, value):
    if isinstance(value, bool):
        value = int(value)
    if isinstance(value, int):
        return _varint(num << 3) + _varint(value)
    if isinstance(value, str):
        value = value.encode()
    return _varint(num << 3 | 2) + _varint(len(value)) + value


def _read_varint(buf, i):
    shift = n = 0
    while True:
        b = buf[i]
        i += 1
        n |= (b & 0x7F) << shift
        if not b & 0x80:
            return n, i
        shift += 7


def _skip(buf, i, wire):
    if wire == 0:
        return _read_varint(buf, i)[1]
    if wire == 1:
        return i + 8
    if wire == 5:
        return i + 4
    if wire == 2:
        size, i = _read_varint(buf, i)
        return i + size
    if wire == 3:  # a group: skip to its end marker
        while True:
            key, i = _read_varint(buf, i)
            if key & 7 == 4:
                return i
            i = _skip(buf, i, key & 7)
    raise ValueError(f"unexpected wire type {wire}")


def _parse(buf):
    """{field number: [values]} for one message; nested messages stay as bytes."""
    out, i = {}, 0
    while i < len(buf):
        key, i = _read_varint(buf, i)
        num, wire = key >> 3, key & 7
        if wire == 0:
            value, i = _read_varint(buf, i)
        elif wire == 2:
            size, i = _read_varint(buf, i)
            value, i = buf[i:i + size], i + size
        else:
            i = _skip(buf, i, wire)
            continue
        out.setdefault(num, []).append(value)
    return out


# Input.CommandType
CREATE_SESSION, DELETE_SESSION, SEND_KEY, SET_CONFIG, NO_OPERATION = 1, 2, 3, 7, 14
# KeyEvent.SpecialKey
SPACE, ENTER = 4, 5

# --- hiragana to romaji keys --------------------------------------------------------------

_ROWS = {
    "": "あいうえお", "k": "かきくけこ", "s": "さしすせそ", "t": "たちつてと", "n": "なにぬねの",
    "h": "はひふへほ", "m": "まみむめも", "r": "らりるれろ", "g": "がぎぐげご", "z": "ざじずぜぞ",
    "d": "だぢづでど", "b": "ばびぶべぼ", "p": "ぱぴぷぺぽ",
}
ROMAJI = {}
for _consonant, _kana in _ROWS.items():
    for _vowel, _c in zip("aiueo", _kana):
        ROMAJI[_c] = _consonant + _vowel
ROMAJI.update({
    "や": "ya", "ゆ": "yu", "よ": "yo", "わ": "wa", "を": "wo", "ん": "nn", "ゐ": "wyi", "ゑ": "wye",
    "ゔ": "vu", "ぁ": "la", "ぃ": "li", "ぅ": "lu", "ぇ": "le", "ぉ": "lo", "ゃ": "lya", "ゅ": "lyu",
    "ょ": "lyo", "っ": "ltu", "ゎ": "lwa", "ゕ": "lka", "ゖ": "lke", "ー": "-",
    "、": ",", "。": ".", "！": "!", "？": "?", "!": "!", "?": "?", "「": "[", "」": "]",
    "『": "z[", "』": "z]", "・": "z/", "…": "z.", "〜": "z-", "（": "(", "）": ")",
})


def keys_for(reading):
    """The romaji keys that make Mozc compose `reading`, or None if a character has none."""
    out = []
    for c in reading:
        if c in ROMAJI:
            out.append(ROMAJI[c])
        elif c.isascii() and c.isdigit():
            out.append(c)
        else:
            return None
    return "".join(out)


class Mozc(Converter):
    name = "mozc"

    def __init__(self):
        self.profile_home = cache("baselines", "mozc", "home")
        self.proc = None
        self.version = {}

    def describe(self):
        package = subprocess.run(["pacman", "-Q", "fcitx5-mozc"], capture_output=True, text=True).stdout.strip()
        return {"server": SERVER, "server_sha256": sha256(SERVER), "package": package, **self.version,
                "settings": "default config, incognito, no history learning; romaji typing, Space, Enter"}

    # -- server --
    def _start(self):
        shutil.rmtree(self.profile_home, ignore_errors=True)
        # mozc_server exits at once unless its profile folder already exists
        (self.profile_home / ".config" / "mozc").mkdir(parents=True)
        env = {"HOME": str(self.profile_home), "XDG_CONFIG_HOME": str(self.profile_home / ".config"),
               "PATH": os.environ.get("PATH", "/usr/bin"), "LANG": "C.UTF-8"}
        self.proc = subprocess.Popen([SERVER], env=env, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL, start_new_session=True)
        key_file = self.profile_home / ".config" / "mozc" / ".session.ipc"
        deadline = time.time() + 30
        while time.time() < deadline:
            if key_file.exists() and key_file.stat().st_size > 0:
                info = _parse(key_file.read_bytes())
                if 1 in info:
                    self.address = "\0tmp/.mozc." + info[1][0].decode() + ".session"
                    try:
                        self._call(_field(1, NO_OPERATION))
                        return
                    except OSError:
                        pass
            if self.proc.poll() is not None:
                raise RuntimeError("mozc_server exited at start")
            time.sleep(0.1)
        raise RuntimeError("mozc_server did not start")

    def _stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def _call(self, request):
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(30)
            s.connect(self.address)
            s.sendall(request)
            s.shutdown(socket.SHUT_WR)
            chunks = []
            while chunk := s.recv(1 << 16):
                chunks.append(chunk)
        return _parse(b"".join(chunks))

    def _send(self, session, key_event):
        return self._call(_field(1, SEND_KEY) + _field(2, session) + _field(3, key_event)
                          + _field(14, False))

    # -- converting --
    def convert(self, cases):
        self._start()
        try:
            config = _field(20, True) + _field(50, 2)  # incognito_mode, history: NO_HISTORY
            self._call(_field(1, SET_CONFIG) + _field(5, config))
            out = self._call(_field(1, CREATE_SESSION))
            session = out[1][0]
            if 26 in out:
                v = _parse(out[26][0])
                self.version = {"mozc_version": v.get(1, [b""])[0].decode(),
                                "data_version": v.get(2, [b""])[0].decode()}
            answers = []
            for case in cases:
                keys = keys_for(case.reading)
                if keys is None:
                    answers.append(None)
                    continue
                for k in keys:
                    self._send(session, _field(1, ord(k)))
                self._send(session, _field(3, SPACE))
                out = self._send(session, _field(3, ENTER))
                result = _parse(out[4][0]) if 4 in out else {}
                answers.append(result[2][0].decode() if 2 in result else None)
            self._call(_field(1, DELETE_SESSION) + _field(2, session))
            return answers
        finally:
            self._stop()


CONVERTERS = {"mozc": Mozc}
