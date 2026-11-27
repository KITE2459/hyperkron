import collections
from collections import deque, namedtuple
from dataclasses import dataclass
import datetime
import fractions
import lzma
from math import floor, isqrt, sqrt, log10, inf, isfinite
import struct
import numpy as np
from .mappings import note_names, note_names_ex

DEFAULT_NAME = "Hyperchoron"

DEFAULT_DESCRIPTION = f"Exported by Hyperchoron on {datetime.datetime.now().date()}"


def to_numpy(events, sort=True):
	if not isinstance(events, np.ndarray):
		max_len = max(map(len, events))
		padded = [row + [0] * (max_len - len(row)) for row in events]
		data = np.array(padded, dtype=object)
		assert len(data.shape) == 2, (data, data.shape)
		data[:, 0] = np.int32(typecast(data[:, 0], int))
		data[:, 1] = arround_min(typecast(data[:, 1], float))
		if len(data) and isinstance(data[0][2], str):
			data[:, 2] = [getattr(event_types, e.strip().upper(), 0) for e in data[:, 2]]
		data[:, 3] = np.int32(typecast(data[:, 3], int))
		data[:, 4] = np.float32(typecast(data[:, 4], float))
		for i in range(5, data.shape[-1]):
			data[:, i] = np.float32(typecast(data[:, i], float))
		events = data
	if sort:
		timestamps = events[:, 1]
		highest = np.max(timestamps)
		if highest < 65535:
			timestamps = np.uint16(timestamps)
		events = events[np.argsort(timestamps, kind="stable")]
	return events


def round_min(x):
	try:
		y = int(x)
	except (ValueError, OverflowError, TypeError):
		return x
	if x == y:
		return y
	return x


def arround_min(x, atol=1 / 4096):
	if x.dtype == object:
		x = np.float64(x)
	elif x.dtype not in (np.float16, np.float32, np.float64):
		return x
	try:
		if np.allclose(x, np.round(x), atol=atol):
			if x.dtype == np.float64:
				return x.astype(np.int64)
			return x.astype(np.int32)
		return x
	except TypeError:
		print(x.dtype)
		raise


def typecast(data, dtype, default=0):
	for i, x in enumerate(data):
		if type(x) == dtype:
			continue
		try:
			x = dtype(x)
		except (ValueError, TypeError):
			x = default
		data[i] = x
	return data


def is_int(x):
	return type(x) is int or x.is_integer()


def as_int(x):
	if isinstance(x, np.number):
		x = x.item()
	return int(x)


def log2lin(x, min_db=-40):
	if x <= 0:
		return 0
	try:
		return 10.0 ** ((x - 1) * -min_db / 20)
	except OverflowError:
		return inf


def lin2log(y, min_db=-40):
	if y <= 0:
		return 0
	if not isfinite(y):
		return 156
	return 1 + 20 * log10(y) / (-min_db)


def leb128(n):
	"Encodes an integer using LEB128."
	data = bytearray()
	while n:
		data.append(n & 127)
		n >>= 7
		if n:
			data[-1] |= 128
	return data or bytearray(b"\x00")


def decode_leb128(data, mode="cut"): # mode: cut | index
	"Decodes an integer from LEB128 encoded data; optionally returns the remaining data."
	i = n = 0
	shift = 0
	for i, byte in enumerate(data):
		n |= (byte & 0x7F) << shift
		if byte & 0x80 == 0:
			break
		else:
			shift += 7
	if mode == "cut":
		return n, data[i + 1:]
	return n, i + 1


def approximate_gcd(arr, min_value=8):
	if not len(arr):
		return 0, 0

	# Check if any element is >= min_value
	has_element_above_min = np.any(arr >= min_value)
	if not has_element_above_min:
		return np.gcd.reduce(arr), len(arr)

	# Collect non-zero elements
	non_zero = np.nonzero(arr)[0]
	if not len(non_zero):
		return 0, 0  # All elements are zero

	# Generate all possible divisors >= min_value from non-zero elements
	divisors = set()
	for x in np.unique(np.abs(non_zero)):
		# Find all divisors of x
		for i in range(1, int(min(isqrt(x), min_value * 4)) + 1):
			if x in divisors:
				continue
			if x % i == 0:
				if i >= min_value:
					divisors.add(i)

	# If there are no divisors >= min_value, return the GCD of all elements
	if not divisors:
		return np.gcd.reduce(arr), len(arr)

	# Sort divisors in descending order
	sorted_divisors = sorted(divisors, reverse=True)

	max_count = 0
	candidates = []

	# Find the divisor(s) with the maximum count of divisible elements
	for d in sorted_divisors:
		count = np.bincount(arr % d, minlength=d).max()
		if count > max_count:
			max_count = count
			candidates = [d]
		elif count == max_count:
			candidates.append(d)

	# Now find the maximum GCD among the candidates
	max_gcd = 0
	for d in candidates:
		elements = arr[arr % d == 0]
		current_gcd = np.gcd.reduce(elements)
		if current_gcd > max_gcd:
			max_gcd = current_gcd

	return (max_gcd, len(arr) - max_count) if max_gcd >= min_value else (np.gcd.reduce(arr), len(arr))


def sync_tempo(timestamps, milliseconds_per_clock, clocks_per_crotchet, tps, orig_tempo, fine=False, ctx=None):
	step_ms = round(1000 / tps)
	timestamp_collection = timestamps.astype(np.int64)
	min_value = step_ms / milliseconds_per_clock
	if ctx is not None and getattr(ctx, "exact_grid", False):   # exact time: every note goes to the nearest step_ms game-tick slot, the song speed is untouched
		return milliseconds_per_clock, step_ms, min_value, step_ms, orig_tempo
	speed, exclusions = approximate_gcd(timestamp_collection, min_value=min_value * 3 / 4)
	if speed <= 0:
		speed = 1
	use_exact = False
	req = 1 / 8
	if speed > min_value * 1.25 or exclusions > len(timestamp_collection) * req:
		if exclusions >= len(timestamp_collection) * 0.75:
			speed2 = milliseconds_per_clock / step_ms * clocks_per_crotchet
			while speed2 > sqrt(2):
				speed2 /= 2
			step = 1 / speed2
			inclusions = sum((res := x % step) < step / 12 or res > step - step / 12 or (res := x % (step * 4)) < (step * 4) / 12 or res > (step * 4) - (step * 4) / 12 for x in timestamp_collection)
			req = 0 if not ctx.strict_tempo else (max(speed2, 1 / speed2) - 1) * sqrt(2)
			if inclusions < len(timestamp_collection) * req:
				print("Discarding tempo...")
				speed = 1
				use_exact = True
			elif not ctx.strict_tempo:
				speed = speed2
				use_exact = True
		elif speed > min_value * 1.25:
			div = round(speed / min_value - 0.25)
			if div <= 1:
				if ctx.strict_tempo:
					if speed % 3 == 0:
						speed *= 2
						speed //= 3
					else:
						speed *= 0.75
				elif speed > 1:
					speed //= 2
			elif fine or ctx.strict_tempo:
				speed /= div
			elif div > 2:
				speed /= div / 2
	if not use_exact and ctx.strict_tempo and (speed < min_value * 0.85 or speed > min_value * 1.15):
		frac = fractions.Fraction(min_value / speed).limit_denominator(5)
		if frac > 0:
			print("For strict tempo compliance: rescaling speed by:", frac)
			speed = float(speed * frac)
			if min_value != speed:
				milliseconds_per_clock *= min_value / speed
				min_value = speed
	if use_exact:
		real_ms_per_clock = milliseconds_per_clock
	else:
		real_ms_per_clock = round(milliseconds_per_clock * min_value / step_ms) * step_ms
	print("Detected speed scale:", tps, min_value, speed, milliseconds_per_clock, real_ms_per_clock, step_ms, orig_tempo)
	return milliseconds_per_clock, real_ms_per_clock, speed, step_ms, orig_tempo


def quantise_pitch(n, pitch, tick=0):
	p2 = round(pitch)
	if abs(pitch - p2) < 1 / 12 or n.priority >= 1:
		return p2
	low = floor(pitch)
	frac = pitch - low
	return low + (-frac * (low + tick + n.timing) % 1 >= frac)


def transport_note_priority(n, sustained=False, multiplier=8, target=None):
	return n.priority + round(n.velocity * 8) + (target is not None and n.pitch % 12 == target or round(n.pitch / 127)) + sustained * multiplier / 8


def quantise_note(note, tick, tempo, ctx, decay=0.8, mode="linear"):
	velocity = note.velocity
	if velocity <= 0:
		return 0
	linvel = log2lin(velocity)
	if note.priority <= 1:
		linvel *= decay
	if note.priority <= 0:
		linvel *= min(1, 0.9 ** (tempo / 20))
	if (linvel < 1 and not ctx.apply_volumes or linvel < 0.125) and note.priority <= 0:   # quiet real notes (drum ghost hits) used to be dropped pseudo-randomly here: one missing hit shifted the groove
		if (floor(note.pitch) + tick + note.timing) * -velocity % 1 > max(0.25, velocity):
			return 0
		linvel = min(log2lin(note.velocity * decay), linvel / velocity)
	if not ctx.apply_volumes:
		return 1
	match mode:
		case "linear":
			return linvel
		case "log":
			return lin2log(linvel)
	raise NotImplementedError(mode)

HEADER = 0xFF

TEMPO = 0x51

TITLE_T = 0x04

COPYRIGHT_T = 0x02

NOTE_OFF_C = 0x80

NOTE_ON_C = 0x90

POLY_AFTERTOUCH_C = 0xA0

CONTROL_C = 0xB0

PROGRAM_C = 0xC0

CHANNEL_AFTERTOUCH_C = 0xD0

PITCH_BEND_C = 0xE0

END_OF_FILE = 0x0

event_dict = dict(
	header=HEADER,
	tempo=TEMPO,
	title_t=TITLE_T,
	copyright_t=COPYRIGHT_T,

	note_on_c=NOTE_ON_C,
	note_off_c=NOTE_OFF_C,
	poly_aftertouch_c=POLY_AFTERTOUCH_C,
	control_c=CONTROL_C,
	program_c=PROGRAM_C,
	channel_aftertouch_c=CHANNEL_AFTERTOUCH_C,
	pitch_bend_c=PITCH_BEND_C,

	END_OF_FILE=END_OF_FILE,
)

MIDIEvents = namedtuple("MIDIEvents", tuple(t.upper() for t in event_dict))

event_types = MIDIEvents(*event_dict.values())

@dataclass(slots=True)
class NoteSegment:
	priority: int
	modality: int
	instrument_id: int
	instrument_class: int
	pitch: float
	velocity: float
	panning: float
	timing: int

	def __hash__(self):
		n = 0
		for k in reversed(self.__slots__):
			n += getattr(self, k)
			n *= 7
		return round(n)

	def __lt__(self, other):
		return (self.pitch, self.velocity, abs(self.panning)) < (other.pitch, other.velocity, abs(other.panning))

	def __gt__(self, other):
		return (self.pitch, self.velocity, abs(self.panning)) > (other.pitch, other.velocity, abs(other.panning))

	def copy(self):
		return self.__class__(*(getattr(self, k) for k in self.__slots__))

	def is_compressible(self, modality=0):
		if modality != self.modality:
			return False
		if is_int(self.pitch):
			return False
		if self.velocity and (self.velocity < 1 / 127 or self.velocity >= 256 / 127):
			return False
		return True

filters = {"id": lzma.FILTER_LZMA2, "preset": 7 | lzma.PRESET_DEFAULT}

compress_threshold = 86400


class TransportSection(collections.abc.MutableSequence):

	codec = "<BBbeebB"
	compact_codec = "<BBbBBb"
	codec_size = struct.calcsize(codec)
	compact_codec_size = struct.calcsize(compact_codec)

	def __init__(self, beats=None, tick_delay=0):
		self.data = beats or []
		self.tick_delay = fractions.Fraction(tick_delay).limit_denominator(48000)

	def pack_note(self, note):
		meta = ((note.priority & 15) << 4) | note.modality
		return struct.pack(
			self.codec,
			meta,
			note.instrument_id & 255,
			note.instrument_class,
			note.pitch,
			note.velocity,
			round(note.panning * 127),
			note.timing & 255,
		)
	def unpack_note(self, data):
		meta, instrument_id, instrument_class, pitch, velocity, panning, timing = struct.unpack(self.codec, data)
		return NoteSegment(
			p if (p := meta >> 4) != 15 else -1,
			meta & 15,
			instrument_id,
			instrument_class,
			pitch,
			velocity,
			panning / 127,
			timing,
		)

	def pack_note_compact(self, note):
		meta = ((note.priority & 15) << 4) | note.timing & 15
		return struct.pack(
			self.compact_codec,
			meta,
			note.instrument_id & 255,
			note.instrument_class,
			round(note.pitch),
			min(255, round(note.velocity * 255)),
			round(note.panning * 127),
		)
	def unpack_note_compact(self, data, modality=0):
		meta, instrument_id, instrument_class, pitch, velocity, panning = struct.unpack(self.compact_codec, data)
		return NoteSegment(
			p if (p := meta >> 4) != 15 else -1,
			modality,
			instrument_id,
			instrument_class,
			pitch,
			velocity / 255,
			panning / 127,
			meta & 15,
		)

	def compress(self):
		if not isinstance(self.data, (bytes, memoryview)):
			self._len = len(self.data)
			data = deque()
			for beat in self.data:
				modality = beat[0].modality if beat else 0
				if modality >= 16 or not beat or all(note.is_compressible(modality) for note in beat):
					header = leb128(len(beat))
					header.append(modality & 255)
					block = [header]
					block.extend(map(self.pack_note_compact, beat))
					data.extend(block)
				else:
					header = leb128(len(beat))
					header[-1] |= 0x80
					header.append(0)
					block = [header]
					block.extend(map(self.pack_note, beat))
					data.extend(block)
			data = b"".join(data)
			self.data = lzma.compress(data, format=lzma.FORMAT_RAW, filters=[filters], check=lzma.CHECK_NONE)
		return self.data

	def decompress(self):
		if isinstance(self.data, (bytes, memoryview)):
			data = memoryview(lzma.decompress(self.data, format=lzma.FORMAT_RAW, filters=[filters]))
			blocks = []
			while data:
				beat = []
				n, i = decode_leb128(data, mode="index")
				if data[i - 1] == 0 and data[0] != 0:
					data = data[i:]
					size = n * self.codec_size
					block, data = data[:size], data[size:]
					while block:
						beat.append(self.unpack_note(block[:self.codec_size]))
						block = block[self.codec_size:]
				else:
					modality = data[i]
					data = data[i + 1:]
					size = n * self.compact_codec_size
					block, data = data[:size], data[size:]
					while block:
						beat.append(self.unpack_note_compact(block[:self.compact_codec_size], modality=modality))
						block = block[self.compact_codec_size:]
				blocks.append(beat)
			self.data = blocks
		self._len = len(self.data)
		return self.data

	def __len__(self):
		try:
			return self._len
		except AttributeError:
			return len(self.decompress())

	def __iter__(self):
		return iter(self.decompress())

	def __reversed__(self):
		return reversed(self.decompress())

	def __getitem__(self, k):
		if type(k) is int and k >= len(self):
			raise IndexError
		return self.decompress()[k]

	def __setitem__(self, k, v):
		if type(k) is int and k >= len(self):
			raise IndexError
		self.decompress()[k] = v

	def append(self, v):
		self.decompress().append(v)
		self._len += 1

	def insert(self, k, v):
		self.decompress().insert(k, v)
		self._len += 1

	def extend(self, v):
		self.decompress().extend(v)
		self._len += len(v)

	def __delitem__(self, k, **kwargs):
		if type(k) is int and k >= len(self):
			raise IndexError
		try:
			return self.decompress().pop(k, **kwargs)
		finally:
			self._len = len(self.data)


class Transport(collections.abc.MutableSequence):

	def __init__(self, notes=None, tick_delay=0):
		self._tick_delay = tick_delay
		self.sections = []

	def get_metadata(self):
		instrument_activities = {}
		for beat in self:
			poly = {}
			for note in beat:
				instrument = note.instrument_class
				volume = note.velocity
				if instrument != -1:
					try:
						poly[instrument] += 1
					except KeyError:
						poly[instrument] = 1
				else:
					poly.setdefault(instrument, 0)
				try:
					instrument_activities[instrument][0] += volume
					instrument_activities[instrument][1] = max(instrument_activities[instrument][1], poly[instrument])
				except KeyError:
					instrument_activities[instrument] = [volume, poly[instrument]]
		speed_info = (self.tick_delay * 1000, self.tick_delay * 1000, 1, self.tick_delay * 1000, self.tick_delay * 1000000)
		return instrument_activities, speed_info

	@property
	def tick_delay(self):
		return self._tick_delay or (self.sections[0].tick_delay if self.sections else 1)

	@tick_delay.setter
	def set_tick_delay(self, tick_delay):
		self._tick_delay = tick_delay

	def append(self, beat):
		if not self.sections or len(self.sections[-1]) >= compress_threshold:
			if self.sections:
				self.sections[-1].compress()
			self.sections.append(TransportSection(tick_delay=self.tick_delay))
		self.sections[-1].append(beat)

	def extend(self, notes):
		while notes:
			if not self.sections or len(self.sections[-1]) >= compress_threshold:
				if self.sections:
					self.sections[-1].compress()
				self.sections.append(TransportSection(tick_delay=self.tick_delay))
			take = max(0, compress_threshold - len(self.sections[-1]))
			self.sections[-1].extend(notes[:take])
			notes = notes[take:]

	def __len__(self):
		return sum(map(len, self.sections))

	def __iter__(self):
		for s in self.sections:
			yield from s.decompress()

	def __reversed__(self):
		for s in reversed(self.sections):
			yield from reversed(s.decompress())

	def __getitem__(self, k):
		if type(k) is slice:
			out = []
			start, stop, step = k.start, k.stop, k.step
			if start is None:
				start = 0
			if stop is None:
				stop = len(self)
			if step is None:
				step = 1
			assert step > 0
			if start < 0:
				start += len(self)
			if stop < 0:
				stop += len(self)
			idx = 0
			for s in self.sections:
				if idx + len(s) <= start:
					continue
				if idx >= stop:
					break
				out.extend(s[start - idx:stop - idx])
				idx += len(s)
			return out[::step] if step != 1 else out
		if k < 0:
			k += len(self)
		ok = k
		for s in self.sections:
			try:
				return s[k]
			except IndexError:
				s.compress()
				k -= len(s)
		raise IndexError(ok)

	def __setitem__(self, k, v):
		if k < 0:
			k += len(self)
		ok = k
		for s in self.sections:
			try:
				s[k] = v
			except IndexError:
				s.compress()
				k -= len(s)
		raise IndexError(ok)

	def __delitem__(self, k, **kwargs):
		if k < 0:
			k += len(self)
		ok = k
		for s in self.sections:
			try:
				return s.pop(k)
			except IndexError:
				s.compress()
				k -= len(s)
			finally:
				if not s:
					self.sections.remove(s)
		raise IndexError(ok)

	def insert(self, k, v):
		if k < 0:
			k += len(self)
		ok = k
		for s in self.sections:
			if k <= len(s):
				return s.insert(k, v)
			else:
				s.compress()
				k -= len(s)
		raise IndexError(ok)


def transpose(transport, ctx):
	key_info = {}
	mapping = {}
	if not ctx.microtones:
		for tick, beat in enumerate(transport):
			for note in beat:
				note.pitch = quantise_pitch(note, note.pitch, tick)
	# if ctx.invert_key or not ctx.accidentals:
	notes = np.zeros(12, dtype=np.float32)
	for beat in transport:
		seen = np.zeros(12, dtype=np.float32)
		for note in beat:
			if note.instrument_class == -1 or not is_int(note.pitch):
				continue
			p = round(note.pitch % 12)
			v = log2lin(note.velocity) * (0.5 if note.priority <= 0 else 1)
			seen[p] = min(1, seen[p] + v)
		notes += np.sqrt(seen)
	major_scores = [0] * 12
	minor_scores = [0] * 12
	for key in range(12):
		score = 0
		for scale in (0, 0, 0, 2, 4, 4, 5, 7, 7, 9, 11):
			score += notes[(key + scale) % 12]
		for scale in (1, 3, 8):
			score -= notes[(key + scale) % 12]
		major_scores[key] = score
		score = 0
		for scale in (0, 0, 0, 2, 3, 3, 5, 7, 7, 8, 11):
			score += notes[(key + scale) % 12]
		for scale in (4, 4, 6):
			score -= notes[(key + scale) % 12]
		minor_scores[key] = score
	candidates = list(enumerate(major_scores + minor_scores))
	candidates.sort(key=lambda t: t[1], reverse=True)
	key = candidates[0][0]
	key_repr = f"{note_names[key]} Major" if key < 12 else f"{note_names[key - 12]} Minor"
	key_info["key"] = note_names[key] if key < 12 else f"{note_names[key - 12]}m"
	key_info["natural_key"] = natural_key = key if key < 12 else (key - 9) % 12
	key_info["natural_name"] = note_names_ex[natural_key]
	print("Detected key signature:", key_repr)
	if ctx.invert_key:
		inv_key = key + 12 if key < 12 else key - 12
		inv_repr = f"{note_names[inv_key]} Major" if inv_key < 12 else f"{note_names[inv_key - 12]} Minor"
		print("Inverse key:", inv_repr)
		if key < 12:
			mapping[(10 + key) % 12] = 1
			mapping[(4 + key) % 12] = -1
			mapping[(9 + key) % 12] = -1
			mapping[(11 + key) % 12] = -1
		else:
			mapping[(3 + key) % 12] = 1
			mapping[(8 + key) % 12] = 1
			mapping[(10 + key) % 12] = 1
	if not ctx.accidentals:
		mapping[(1 + natural_key) % 12] = 1
		mapping[(3 + natural_key) % 12] = 1
		mapping[(6 + natural_key) % 12] = -1
		mapping[(8 + natural_key) % 12] = 1
		mapping[(10 + natural_key) % 12] = 1
	if mapping or ctx.transpose:
		for beat in transport:
			for i, note in enumerate(beat):
				if not is_int(note.pitch):
					continue
				pitch = note.pitch
				p = pitch % 12
				adj = ctx.transpose + mapping.get(p, 0)
				if adj:
					note.pitch = pitch + adj
					beat[i] = note
	divisions = 4
	scores = [0] * divisions
	for i in range(0, len(transport), divisions):
		priorities = [sum(map(transport_note_priority, beat)) for beat in transport[i:i + divisions]]
		for j in range(divisions):
			if j >= len(priorities):
				break
			scores[j] += priorities[j]
	strongest_beat = scores.index(max(scores))
	if strongest_beat != 0:
		for i in range(4 - strongest_beat):
			transport.insert(0, [])
	return key_info

try:
	from importlib.metadata import version
	__version__ = version("hyperkron")
except Exception:
	__version__ = "0.0.0-unknown"


def get_parser():
	import argparse
	parser = argparse.ArgumentParser(prog="hyperkron", description="MIDI to Minecraft note block (.nbs) converter")
	parser.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")
	parser.add_argument("-i", "--input", nargs="+", required=True, help="Input .mid / .midi file(s), or folder(s) containing them")
	parser.add_argument("-o", "--output", nargs="+", required=True, help="Output .nbs file for a single input, or a folder for several")
	parser.add_argument("-v", "--volume", nargs="?", type=float, default=1, help="Scales volume of all notes up/down as a multiplier, applied before note quantisation. Defaults to 1")
	parser.add_argument("-s", "--speed", nargs="?", type=float, default=1, help="Scales song speed up/down as a multiplier, applied before tempo sync; higher = faster. Defaults to 1")
	parser.add_argument("-r", "--resolution", nargs="?", type=float, default=None, help="Target time resolution of data, in hertz (per-second). Defaults to 40")
	parser.add_argument("-st", "--strict-tempo", action=argparse.BooleanOptionalAction, default=None, help="Snaps the song's tempo to the target specified by --resolution. Defaults to automatic (decided per song, see README.md)")
	parser.add_argument("-t", "--transpose", nargs="?", type=int, default=0, help="Transposes song up/down a certain amount of semitones, applied before instrument material mapping; higher = higher pitched. Defaults to 0")
	parser.add_argument("-ik", "--invert-key", action=argparse.BooleanOptionalAction, default=False, help="Experimental: During transpose step, autodetects song key signature, then inverts it (e.g. C Major <=> C Minor). Defaults to FALSE")
	parser.add_argument("-mt", "--microtones", action=argparse.BooleanOptionalAction, default=None, help="Allows microtones/pitchbends. If disabled, all notes are clamped to integer semitones. Has no effect if --accidentals is FALSE. Defaults to TRUE")
	parser.add_argument("-ac", "--accidentals", action=argparse.BooleanOptionalAction, default=True, help="Allows accidentals. If disabled, all notes are clamped to the closest key signature. Defaults to TRUE")
	parser.add_argument("-av", "--apply-volumes", action=argparse.BooleanOptionalAction, default=True, help="Applies note voluming. If disabled, all notes are either 0%% or 100%% volume with no inbetween. Defaults to TRUE")
	parser.add_argument("-er", "--extended-ranges", action=argparse.BooleanOptionalAction, default=None, help="Extends instruments beyond the vanilla 2-octave note block range (NBS extended keys). Defaults to FALSE")
	parser.add_argument("-d", "--drums", action=argparse.BooleanOptionalAction, default=True, help="Allows percussion channels. Defaults to TRUE")
	parser.add_argument("-as", "--all-sustain", action=argparse.BooleanOptionalAction, default=False, help="Forces all instruments to sustain (re-strike) their notes. Defaults to FALSE")
	return parser
