#!/usr/bin/env python3
"""Measure interactive CLI input-to-render latency through a pseudo-terminal.

The benchmark writes individual keys at a fixed cadence and reconstructs the
terminal screen from the child process's output. A key is complete when the
expected character count first appears on that reconstructed screen. This
captures application and stdout latency, but deliberately excludes the host
terminal emulator, compositor, monitor, and keyboard hardware.
"""

from __future__ import annotations

import argparse
import codecs
import json
import math
import os
import pty
import re
import select
import shlex
import signal
import statistics
import struct
import subprocess
import sys
import termios
import time
import unicodedata
from dataclasses import asdict, dataclass
from fcntl import ioctl
from typing import Callable, Sequence


DEFAULT_TARGETS = (
	("backboard", "bun run dev"),
	("claude", "claude"),
	("codex", "codex"),
)


@dataclass(frozen=True)
class PhaseResult:
	phase: str
	resolved_keys: int
	total_keys: int
	visible_updates: int
	median_ms: float | None
	p95_ms: float | None
	max_ms: float | None
	latencies_ms: list[float]


@dataclass(frozen=True)
class TargetResult:
	name: str
	command: str
	status: str
	echo_enabled: bool | None
	insert: PhaseResult | None
	delete: PhaseResult | None
	error: str | None = None


class VtScreen:
	"""Small VT100/xterm screen model covering the controls used by CLI TUIs."""

	def __init__(self, columns: int, rows: int) -> None:
		self.columns = columns
		self.rows = rows
		self._screen = [[" "] * columns for _ in range(rows)]
		self._row = 0
		self._column = 0
		self._saved = (0, 0)
		self._state = "normal"
		self._control = ""
		self._decoder = codecs.getincrementaldecoder("utf-8")("replace")

	def feed(self, data: bytes) -> None:
		for char in self._decoder.decode(data):
			self._feed_char(char)

	def max_run(self, marker: str) -> int:
		pattern = re.compile(f"{re.escape(marker)}+")
		return max(
			(
				len(match.group(0))
				for row in self._screen
				for match in pattern.finditer("".join(row))
			),
			default=0,
		)

	def cursor_report(self) -> bytes:
		return f"\x1b[{self._row + 1};{self._column + 1}R".encode()

	def _feed_char(self, char: str) -> None:
		if self._state == "osc":
			if char == "\a":
				self._state = "normal"
			elif char == "\x1b":
				self._state = "osc_escape"
			return
		if self._state == "osc_escape":
			self._state = "normal" if char == "\\" else "osc"
			return
		if self._state == "escape":
			if char == "[":
				self._control = ""
				self._state = "csi"
				return
			if char == "]":
				self._state = "osc"
				return
			if char == "7":
				self._saved = (self._row, self._column)
			elif char == "8":
				self._row, self._column = self._saved
			elif char == "c":
				self._clear_screen()
			self._state = "normal"
			return
		if self._state == "csi":
			if "@" <= char <= "~":
				self._apply_csi(self._control, char)
				self._state = "normal"
			else:
				self._control += char
			return

		if char == "\x1b":
			self._state = "escape"
		elif char == "\r":
			self._column = 0
		elif char in ("\n", "\v", "\f"):
			self._line_feed()
		elif char == "\b":
			self._column = max(0, self._column - 1)
		elif char == "\t":
			self._column = min(self.columns - 1, (self._column // 8 + 1) * 8)
		elif ord(char) >= 0x20 and char != "\x7f":
			self._put(char)

	def _apply_csi(self, raw_params: str, command: str) -> None:
		private = raw_params.startswith(("?", ">", "!"))
		cleaned = raw_params[1:] if private else raw_params
		params = [int(value) if value.isdigit() else 0 for value in cleaned.split(";")]
		if not params:
			params = [0]
		amount = params[0] or 1

		if command == "A":
			self._row = max(0, self._row - amount)
		elif command == "B":
			self._row = min(self.rows - 1, self._row + amount)
		elif command == "C":
			self._column = min(self.columns - 1, self._column + amount)
		elif command == "D":
			self._column = max(0, self._column - amount)
		elif command == "E":
			self._row = min(self.rows - 1, self._row + amount)
			self._column = 0
		elif command == "F":
			self._row = max(0, self._row - amount)
			self._column = 0
		elif command in ("G", "`"):
			self._column = min(self.columns - 1, amount - 1)
		elif command in ("H", "f"):
			row = (params[0] or 1) - 1
			column = (params[1] if len(params) > 1 else 1) or 1
			self._row = min(self.rows - 1, max(0, row))
			self._column = min(self.columns - 1, max(0, column - 1))
		elif command == "d":
			self._row = min(self.rows - 1, amount - 1)
		elif command == "J":
			self._erase_display(params[0])
		elif command == "K":
			self._erase_line(params[0])
		elif command == "@":
			line = self._screen[self._row]
			line[self._column : self._column] = [" "] * amount
			del line[self.columns :]
		elif command == "P":
			line = self._screen[self._row]
			del line[self._column : self._column + amount]
			line.extend([" "] * amount)
		elif command == "X":
			end = min(self.columns, self._column + amount)
			self._screen[self._row][self._column : end] = [" "] * (end - self._column)
		elif command == "L":
			for _ in range(min(amount, self.rows - self._row)):
				self._screen.insert(self._row, [" "] * self.columns)
				self._screen.pop()
		elif command == "M":
			for _ in range(min(amount, self.rows - self._row)):
				self._screen.pop(self._row)
				self._screen.append([" "] * self.columns)
		elif command == "S":
			for _ in range(min(amount, self.rows)):
				self._screen.pop(0)
				self._screen.append([" "] * self.columns)
		elif command == "T":
			for _ in range(min(amount, self.rows)):
				self._screen.pop()
				self._screen.insert(0, [" "] * self.columns)
		elif command == "s":
			self._saved = (self._row, self._column)
		elif command == "u":
			self._row, self._column = self._saved
		elif command in ("h", "l") and private and 1049 in params:
			self._clear_screen()

	def _put(self, char: str) -> None:
		width = 0 if unicodedata.combining(char) else (
			2 if unicodedata.east_asian_width(char) in ("W", "F") else 1
		)
		if width == 0:
			return
		if self._column >= self.columns:
			self._column = 0
			self._line_feed()
		self._screen[self._row][self._column] = char
		if width == 2 and self._column + 1 < self.columns:
			self._screen[self._row][self._column + 1] = " "
		self._column += width

	def _line_feed(self) -> None:
		if self._row == self.rows - 1:
			self._screen.pop(0)
			self._screen.append([" "] * self.columns)
		else:
			self._row += 1

	def _clear_screen(self) -> None:
		self._screen = [[" "] * self.columns for _ in range(self.rows)]
		self._row = 0
		self._column = 0

	def _erase_display(self, mode: int) -> None:
		if mode in (2, 3):
			self._screen = [[" "] * self.columns for _ in range(self.rows)]
			return
		if mode == 1:
			for row in range(self._row):
				self._screen[row] = [" "] * self.columns
			self._screen[self._row][: self._column + 1] = [" "] * (
				self._column + 1
			)
			return
		self._screen[self._row][self._column :] = [" "] * (
			self.columns - self._column
		)
		for row in range(self._row + 1, self.rows):
			self._screen[row] = [" "] * self.columns

	def _erase_line(self, mode: int) -> None:
		if mode == 2:
			self._screen[self._row] = [" "] * self.columns
		elif mode == 1:
			self._screen[self._row][: self._column + 1] = [" "] * (
				self._column + 1
			)
		else:
			self._screen[self._row][self._column :] = [" "] * (
				self.columns - self._column
			)


class PtyTarget:
	def __init__(self, command: Sequence[str], cwd: str, columns: int, rows: int) -> None:
		self.command = command
		self.columns = columns
		self.rows = rows
		self.master, slave = pty.openpty()
		ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", rows, columns, 0, 0))
		env = os.environ.copy()
		env["TERM"] = "xterm-256color"
		env["COLORTERM"] = "truecolor"
		env.pop("CI", None)
		self.process = subprocess.Popen(
			command,
			cwd=cwd,
			env=env,
			stdin=slave,
			stdout=slave,
			stderr=slave,
			start_new_session=True,
			close_fds=True,
		)
		os.close(slave)
		os.set_blocking(self.master, False)
		self.screen = VtScreen(columns, rows)
		self.snapshots: list[tuple[float, int]] = []
		self._query_tail = b""

	def write(self, data: bytes) -> None:
		os.write(self.master, data)

	def pump_until(self, deadline: float, marker: str) -> bool:
		received = False
		while time.perf_counter() < deadline:
			if self.process.poll() is not None:
				self._read_ready(marker)
				return received
			timeout = min(0.01, max(0.0, deadline - time.perf_counter()))
			ready, _, _ = select.select([self.master], [], [], timeout)
			if ready:
				received = self._read_ready(marker) or received
		return received

	def echo_enabled(self) -> bool | None:
		try:
			return bool(termios.tcgetattr(self.master)[3] & termios.ECHO)
		except termios.error:
			return None

	def close(self) -> None:
		try:
			os.killpg(self.process.pid, signal.SIGTERM)
		except ProcessLookupError:
			pass
		try:
			self.process.wait(timeout=1)
		except subprocess.TimeoutExpired:
			try:
				os.killpg(self.process.pid, signal.SIGKILL)
			except ProcessLookupError:
				pass
			self.process.wait(timeout=1)
		os.close(self.master)

	def _read_ready(self, marker: str) -> bool:
		received = False
		while True:
			try:
				data = os.read(self.master, 65536)
			except BlockingIOError:
				break
			except OSError:
				break
			if not data:
				break
			received = True
			combined = self._query_tail + data
			self.screen.feed(data)
			self._answer_terminal_queries(combined)
			self._query_tail = combined[-32:]
			self.snapshots.append((time.perf_counter(), self.screen.max_run(marker)))
		return received

	def _answer_terminal_queries(self, data: bytes) -> None:
		if b"\x1b]11;?\x07" in data or b"\x1b]11;?\x1b\\" in data:
			self.write(b"\x1b]11;rgb:0000/0000/0000\x1b\\")
		if b"\x1b[6n" in data:
			self.write(self.screen.cursor_report())
		if b"\x1b[c" in data:
			self.write(b"\x1b[?1;2c")
		if b"\x1b[>c" in data:
			self.write(b"\x1b[>0;1;0c")


def percentile(values: Sequence[float], quantile: float) -> float | None:
	if not values:
		return None
	ordered = sorted(values)
	position = (len(ordered) - 1) * quantile
	lower = math.floor(position)
	upper = math.ceil(position)
	if lower == upper:
		return ordered[lower]
	return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def phase_result(
	phase: str,
	key_times: Sequence[float],
	snapshots: Sequence[tuple[float, int]],
	expected_count: Callable[[int], int],
	visible_counts: Sequence[int],
	include_key: Callable[[int], bool] = lambda _index: True,
) -> PhaseResult:
	latencies: list[float] = []
	for index, key_time in enumerate(key_times, start=1):
		if not include_key(index):
			continue
		target_count = expected_count(index)
		for snapshot_time, count in snapshots:
			if snapshot_time < key_time:
				continue
			visible = count >= target_count if phase == "insert" else count <= target_count
			if visible:
				latencies.append((snapshot_time - key_time) * 1000)
				break
	return PhaseResult(
		phase=phase,
		resolved_keys=len(latencies),
		total_keys=sum(include_key(index) for index in range(1, len(key_times) + 1)),
		visible_updates=sum(
			current != previous
			for previous, current in zip(visible_counts, visible_counts[1:])
		),
		median_ms=statistics.median(latencies) if latencies else None,
		p95_ms=percentile(latencies, 0.95),
		max_ms=max(latencies) if latencies else None,
		latencies_ms=latencies,
	)


def send_burst(
	target: PtyTarget,
	key: bytes,
	count: int,
	interval_seconds: float,
	marker: str,
) -> tuple[list[float], list[tuple[float, int]]]:
	key_times: list[float] = []
	start_snapshot = len(target.snapshots)
	start = time.perf_counter()
	for index in range(count):
		deadline = start + index * interval_seconds
		target.pump_until(deadline, marker)
		key_times.append(time.perf_counter())
		target.write(key)
	target.pump_until(time.perf_counter() + 0.5, marker)
	return key_times, target.snapshots[start_snapshot:]


def measure_target(
	name: str,
	command_text: str,
	cwd: str,
	count: int,
	interval_ms: float,
	startup_wait: float,
	columns: int,
	rows: int,
) -> TargetResult:
	command = shlex.split(command_text)
	if not command:
		return TargetResult(name, command_text, "error", None, None, None, "empty command")

	marker = "z"
	target: PtyTarget | None = None
	try:
		target = PtyTarget(command, cwd, columns, rows)
		startup_deadline = time.perf_counter() + 10
		while time.perf_counter() < startup_deadline:
			if target.pump_until(time.perf_counter() + 0.05, marker):
				break
			if target.process.poll() is not None:
				raise RuntimeError(f"process exited with status {target.process.returncode}")
		else:
			raise RuntimeError("no terminal output within 10 seconds")
		target.pump_until(time.perf_counter() + startup_wait, marker)
		if target.process.poll() is not None:
			raise RuntimeError(f"process exited with status {target.process.returncode}")

		echo = target.echo_enabled()
		if echo:
			raise RuntimeError("terminal echo is still enabled; the interactive prompt is not ready")

		# Every target starts a fresh session with an empty editor. Let any final
		# startup repaint settle before recording the existing marker baseline.
		target.pump_until(time.perf_counter() + 0.25, marker)
		baseline_count = target.screen.max_run(marker)
		if baseline_count >= count:
			raise RuntimeError("the terminal already contains too many consecutive probe characters")

		insert_times, insert_snapshots = send_burst(
			target, marker.encode(), count, interval_ms / 1000, marker
		)
		insert_counts = [value for _, value in insert_snapshots]
		visible_count = target.screen.max_run(marker)
		if visible_count != count:
			raise RuntimeError(
				f"prompt did not show the probe text (expected {count} markers, saw {visible_count})"
			)
		insert = phase_result(
			"insert",
			insert_times,
			insert_snapshots,
			lambda index: index,
			insert_counts,
			lambda index: index > baseline_count,
		)

		# Let the renderer's throttle window expire, then measure held Backspace.
		target.pump_until(time.perf_counter() + startup_wait, marker)
		delete_times, delete_snapshots = send_burst(
			target, b"\x7f", count, interval_ms / 1000, marker
		)
		delete_counts = [value for _, value in delete_snapshots]
		remaining = target.screen.max_run(marker)
		if remaining != baseline_count:
			raise RuntimeError(
				f"prompt did not delete the probe text (expected baseline {baseline_count}, saw {remaining})"
			)
		delete = phase_result(
			"delete",
			delete_times,
			delete_snapshots,
			lambda index: count - index,
			delete_counts,
			lambda index: count - index >= baseline_count,
		)
		return TargetResult(name, command_text, "ok", echo, insert, delete)
	except (FileNotFoundError, OSError, RuntimeError) as error:
		return TargetResult(
			name,
			command_text,
			"error",
			target.echo_enabled() if target else None,
			None,
			None,
			str(error),
		)
	finally:
		if target:
			target.close()


def parse_target(value: str) -> tuple[str, str]:
	name, separator, command = value.partition("=")
	if not separator or not name.strip() or not command.strip():
		raise argparse.ArgumentTypeError("target must have the form name=command")
	return name.strip(), command.strip()


def format_value(value: float | None) -> str:
	return "-" if value is None else f"{value:.1f}"


def print_table(results: Sequence[TargetResult]) -> None:
	print("target      phase    keys  updates  p50 ms  p95 ms  max ms")
	print("----------  -------  ----  -------  ------  ------  ------")
	for result in results:
		if result.status != "ok":
			print(f"{result.name:<10}  error    -     -        -       -       -")
			print(f"  {result.error}")
			continue
		for phase in (result.insert, result.delete):
			assert phase is not None
			keys = f"{phase.resolved_keys}/{phase.total_keys}"
			print(
				f"{result.name:<10}  {phase.phase:<7}  {keys:<4}  "
				f"{phase.visible_updates:<7}  {format_value(phase.median_ms):>6}  "
				f"{format_value(phase.p95_ms):>6}  {format_value(phase.max_ms):>6}"
			)


def main() -> int:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument(
		"--target",
		action="append",
		type=parse_target,
		metavar="NAME=COMMAND",
		help="target to measure; repeat for multiple targets (defaults to backboard, claude, codex)",
	)
	parser.add_argument("--count", type=int, default=36, help="keys per phase (default: 36)")
	parser.add_argument(
		"--interval-ms",
		type=float,
		default=30,
		help="delay between keys (default: 30 ms, about 33 keys/s)",
	)
	parser.add_argument(
		"--startup-wait",
		type=float,
		default=1,
		help="seconds to wait after first output and before deletion (default: 1)",
	)
	parser.add_argument("--columns", type=int, default=120)
	parser.add_argument("--rows", type=int, default=40)
	parser.add_argument("--cwd", default=os.getcwd())
	parser.add_argument("--json", action="store_true", help="emit full JSON results")
	args = parser.parse_args()
	if args.count <= 0 or args.interval_ms <= 0 or args.startup_wait < 0:
		parser.error("count and interval must be positive; startup wait cannot be negative")

	targets = args.target or list(DEFAULT_TARGETS)
	results = [
		measure_target(
			name,
			command,
			args.cwd,
			args.count,
			args.interval_ms,
			args.startup_wait,
			args.columns,
			args.rows,
		)
		for name, command in targets
	]
	if args.json:
		print(json.dumps([asdict(result) for result in results], indent=2))
	else:
		print_table(results)
	return 1 if any(result.status != "ok" for result in results) else 0


if __name__ == "__main__":
	sys.exit(main())
