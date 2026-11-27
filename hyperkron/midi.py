import csv
from dataclasses import dataclass
import fractions
from math import ceil, hypot
import numpy as np
try:
	import tqdm
except ImportError:
	import contextlib
	tqdm = None
else:
	import warnings
	warnings.filterwarnings("ignore", category=tqdm.TqdmWarning)

from .mappings import instrument_mapping, material_map, sustain_map, fs1, nbs_tuning
from .util import round_min, log2lin, lin2log, sync_tempo, transport_note_priority, is_int, as_int, event_types, NoteSegment, Transport


def midi2csv(file):
	import py_midicsv
	csv_list = csv.reader(py_midicsv.midi_to_csv(file, strict=False))
	return list(csv_list)


def merge_uniques(vals1, counts1, vals2, counts2):
    vals = np.concatenate([vals1, vals2])
    counts = np.concatenate([counts1, counts2])
    vals_merged, inv = np.unique(vals, return_inverse=True)
    counts_merged = np.zeros_like(vals_merged, dtype=counts.dtype)
    np.add.at(counts_merged, inv, counts)
    return vals_merged, counts_merged


def clamp_uniques(tup, lim=1024):
	return tup[0][:lim], tup[1][:lim]


def get_step_speed(midi_events, ctx=None):
	assert midi_events[0][2] == event_types.HEADER, f"Invalid MIDI Header: {midi_events[0]}"
	clocks_per_crotchet = int(midi_events[0][5])

	has_bends = np.any(midi_events[:, 2] == event_types.PITCH_BEND_C)
	note_ons, onc = clamp_uniques(np.unique(midi_events[midi_events[:, 2] == event_types.NOTE_ON_C][:, 1], return_counts=True), 1536)
	note_offs, offc = clamp_uniques(np.unique(midi_events[midi_events[:, 2] == event_types.NOTE_OFF_C][:, 1], return_counts=True), 1536)
	onc *= 2
	elements, counts = clamp_uniques(merge_uniques(note_ons, onc, note_offs, offc))
	timestamps = np.repeat(elements, counts)

	orig_tempo = 0
	milliseconds_per_clock = 0
	tempos = {}
	tempoc = midi_events[midi_events[:, 2] == event_types.TEMPO]
	tempot = list(tempoc[:, 1]) + [midi_events[-1][1]]
	deltas = np.diff(tempot)
	changes = tempoc[:, 3]
	for c, t in zip(changes, deltas):
		tempos[c] = tempos.get(c, 0) + t
	if tempos:
		tempo_list = list(tempos.items())
		tempo_list.sort(key=lambda t: t[1], reverse=True)
		orig_tempo = tempo_list[0][0]
		milliseconds_per_clock = orig_tempo / 1000 / clocks_per_crotchet
		if len(tempo_list) > 1:
			print("Multiple tempos detected! Auto-selecting most common from:", tempo_list[:5])
	if not clocks_per_crotchet:
		clocks_per_crotchet = 4 # Default to 4/4 time signature
		print("No time signature found! Defaulting to 4/4...")
	if not milliseconds_per_clock:
		orig_tempo = orig_tempo or 500 * 1000
		milliseconds_per_clock = orig_tempo / 1000 / clocks_per_crotchet # Default to 120 BPM
		print("No BPM found! Defaulting to 120...")
	return sync_tempo(timestamps, milliseconds_per_clock, clocks_per_crotchet, ctx.resolution / ctx.speed, orig_tempo, has_bends, ctx=ctx)


def preprocess(midi_events):
	"Preprocesses a MIDI file to determine the lengths of all notes based on their corresponding note_end_c events, as well as the maximum note velocity and timestamp"
	print(f"Preprocessing ({len(midi_events)} events total)...")
	modality = midi_events[0][7] if len(midi_events[0]) > 7 else 0
	note_lengths = {}
	temp_active = {}
	discard = []
	last_timestamp = midi_events[-1][1]
	for i, e in enumerate(midi_events):
		m = e[2]
		match m:
			case event_types.NOTE_ON_C:
				ti = e[0]
				t = e[1]
				c = int(e[3])
				p = int(e[4])
				h = (ti, c, p)
				velocity = int(e[5])
				if velocity < 1:
					# Treat notes with 0 velocity as note offs
					try:
						actives = temp_active[h]
					except KeyError:
						continue
					t2 = actives.pop(0)
					h2 = (t2, ti, c, p)
					note_lengths[h2] = max(1, t - t2)
					if not actives:
						temp_active.pop(h)
					discard.append(i)
				else:
					temp_active.setdefault(h, []).append(t)
					if len(e) > 7:
						break
			case event_types.NOTE_OFF_C:
				ti = e[0]
				t = e[1]
				c = int(e[3])
				p = int(e[4])
				h = (ti, c, p)
				try:
					actives = temp_active[h]
				except KeyError:
					continue
				t2 = actives.pop(0)
				h2 = (t2, ti, c, p)
				note_lengths[h2] = max(1, t - t2)
				if not actives:
					temp_active.pop(h)
				discard.append(i)
	for k, v in temp_active.items():
		for t in v:
			h2 = (t, *k)
			note_lengths.setdefault(h2, 1)
	midi_events = np.delete(midi_events, discard, axis=0)
	try:
		volume = np.max(midi_events[:, 5][(midi_events[:, 2] == event_types.CONTROL_C) & (midi_events[:, 4] == 7)]) / 127
	except ValueError:
		volume = 1
	try:
		expr = 1
		if nbs_tuning.get("expression", True):
			# If every note-playing channel is under CC11 control, normalise by the loudest expression so the song still peaks at full volume
			cc11 = midi_events[(midi_events[:, 2] == event_types.CONTROL_C) & (midi_events[:, 4] == 11)]
			if len(cc11):
				note_ch = set(np.unique(midi_events[:, 3][midi_events[:, 2] == event_types.NOTE_ON_C]).tolist())
				if note_ch <= set(np.unique(cc11[:, 3]).tolist()):
					expr = max(1, np.max(cc11[:, 5])) / 127
		max_vol = np.max(midi_events[:, 5][midi_events[:, 2] == event_types.NOTE_ON_C]) * volume * expr
	except ValueError:
		max_vol = 1
	return modality, midi_events, note_lengths, max_vol, last_timestamp

@dataclass(slots=True)
class TransportNote:
	modality: int
	instrument_id: int
	pitch: int
	velocity: float
	start: float
	length: float
	channel: int
	sustain: bool
	# Priority is the value used by downstream encoders to determine how the note should be handled. The highest value is 2, where a note should be created regardless of any other factors. A note with priority 1 may be joined with a previous note ending on the same tick, including through pitchbends. A note with priority 0 will always be joined with any notes currently active, and a note with less than 0 priority will not be rendered in discrete note segment outputs (e.g. minecraft or nbs).
	priority: int
	volume: float
	panning: float
	period: int
	offset: int


class ChannelStats:
	__slots__ = ("c")
	@dataclass(slots=True)
	class StatTypes:
		volume: float
		bend: float
		pan: float
		bend_range: float
		fine_tune: float
		coarse_tune: float
		expression: float = 1   # CC11, multiplies the channel volume (CC7)
		@property
		def relative_pitch(self):
			return self.bend + self.fine_tune + self.coarse_tune

	def __init__(self):
		self.c = []

	def __getitem__(self, i):
		try:
			return self.c[i]
		except IndexError:
			pass
		while len(self.c) <= i:
			self.c.append(self.StatTypes(1, 0, 0, 2, 0, 0))
		return self.c[i]


def is_drum_channel(channel):
	"Channel 10, or a channel remapped to 16..31 by load_midi because a GS sysex declared it a rhythm part."
	c = int(channel) & 255
	return c == 9 or 16 <= c < 32


def scan_sysex(file):
	"Minimal SMF scan that only collects sysex payloads (fastmidi drops them)."
	out = []
	try:
		with open(file, "rb") as f:
			d = f.read()
		if d[:4] != b"MThd":
			return out
		ntr = int.from_bytes(d[10:12], "big")
		p = 8 + int.from_bytes(d[4:8], "big")
		def vlq(q):
			v = 0
			while True:
				b = d[q]
				q += 1
				v = (v << 7) | (b & 0x7f)
				if not b & 0x80:
					return v, q
		for _ in range(ntr):
			if d[p:p + 4] != b"MTrk":
				break
			ln = int.from_bytes(d[p + 4:p + 8], "big")
			q = p + 8
			end = min(q + ln, len(d))
			p = q + ln
			run = None
			while q < end:
				_dt, q = vlq(q)
				b = d[q]
				if b == 0xFF:
					l, q2 = vlq(q + 2)
					q = q2 + l
					continue
				if b in (0xF0, 0xF7):
					l, q2 = vlq(q + 1)
					out.append(bytes(d[q2:q2 + l]))
					q = q2 + l
					continue
				if b & 0x80:
					run = b
					q += 1
				if run is None:
					break
				q += 1 if run >> 4 in (0xC, 0xD) else 2
	except (OSError, IndexError):
		pass
	return out


def apply_midi_fixes(file, events):
	"""Things upstream ignores, applied to the raw event table [_, tick, type, channel, a, b, ...]:
	- GS sysex "use for rhythm part": that channel plays a drum kit (remapped to 16 + channel); channel 10 can be made melodic (-> 41)
	- sustain pedal (CC64): note-offs are held until the pedal is released or the same key is struck again"""
	chan_types = (event_types.NOTE_ON_C, event_types.NOTE_OFF_C, event_types.CONTROL_C, event_types.PROGRAM_C, event_types.PITCH_BEND_C, event_types.CHANNEL_AFTERTOUCH_C, event_types.POLY_AFTERTOUCH_C)
	types = events[:, 2]
	is_chan = np.isin(types, chan_types)
	if nbs_tuning.get("gs_drum_channels", True):
		remap = {}
		for x in scan_sysex(file):
			# F0 41 dev 42 12 40 1p 15 vv : part p "use for rhythm" (0 = off, 1/2 = drum map)
			if len(x) >= 8 and x[0] == 0x41 and x[2] == 0x42 and x[3] == 0x12 and x[4] == 0x40 and (x[5] & 0xF0) == 0x10 and x[6] == 0x15:
				part = x[5] & 0x0F
				ch = 9 if part == 0 else part - 1 if part <= 9 else part
				if x[7] and ch != 9:
					remap[ch] = 16 + ch
				elif not x[7] and ch == 9:
					remap[ch] = 41
				else:
					remap.pop(ch, None)
		for ch, new in remap.items():
			sel = is_chan & (events[:, 3] == ch)
			if np.any(sel):
				print(f"GS sysex: channel {ch + 1} is {'a rhythm part' if new < 32 else 'a melodic part'}")
				events[sel, 3] = new
	if nbs_tuning.get("sustain_pedal", True) and events.shape[1] > 7:
		# fastmidi rows are note-ons carrying their length in column 7 (there are no note-off rows)
		ped = events[(types == event_types.CONTROL_C) & (events[:, 4] == 64)]
		if np.any(ped[:, 5] >= 64):
			ped = ped[np.argsort(ped[:, 1], kind="stable")]
			last = int(np.max(events[:, 1]))
			moved = 0
			for c in np.unique(ped[:, 3]).tolist():
				if is_drum_channel(c):
					continue
				# pedal-down intervals of this channel
				spans = []
				start = None
				for e in ped[ped[:, 3] == c]:
					if e[5] >= 64:
						if start is None:
							start = int(e[1])
					elif start is not None:
						spans.append((start, int(e[1])))
						start = None
				if start is not None:
					spans.append((start, last))
				if not spans:
					continue
				downs = np.array([a for a, _ in spans])
				rows = np.flatnonzero((types == event_types.NOTE_ON_C) & (events[:, 3] == c) & (events[:, 5] > 0))
				rows = rows[np.argsort(events[rows, 1], kind="stable")]
				next_strike = {}
				for i in rows[::-1].tolist():
					t = int(events[i, 1])
					p = int(events[i, 4])
					end = t + int(events[i, 7])
					k = int(np.searchsorted(downs, end, side="right")) - 1
					if k >= 0 and end < spans[k][1]:
						new_end = min(spans[k][1], next_strike.get(p, last + 1))   # held until pedal up, or until the key is struck again
						if new_end > end:
							events[i, 7] = new_end - t
							moved += 1
					next_strike[p] = t
			if moved:
				print(f"Sustain pedal: extended {moved} notes")
	return events


def vel2lin(x, modality=0):
	"MIDI velocity (0..1, already scaled by channel volume) -> linear amplitude."
	# Upstream maps velocity linearly onto a 40 dB range (half velocity = -20 dB), which buries every part that is not at the
	# song's top velocity. General MIDI synths follow amplitude = velocity ** 2 (half velocity = -12 dB); the exponent is tunable.
	p = nbs_tuning.get("velocity_exponent")
	if p and modality != 1:
		return max(0.0, x) ** p
	return log2lin(x)


def deconstruct(midi_events, speed_info, ctx=None):
	max_pitch = 101
	allow_stacks = ctx.allow_stacking
	active_notes = {i: [] for i in range(len(material_map))}
	active_notes[-1] = []
	active_nc = 0
	instrument_activities = {}
	latest_timestamp = timestamp_approx = timestamp = 0
	loud = 0
	note_candidates = 0
	_orig_ms_per_clock, real_ms_per_clock, scale, orig_step_ms, orig_tempo = speed_info
	step_ms = orig_step_ms
	modality, midi_events, note_lengths, max_vol, last_timestamp = preprocess(midi_events)
	speed_ratio = real_ms_per_clock / scale / _orig_ms_per_clock
	wait = round(orig_step_ms / speed_ratio, 9)
	print("Tick delay:", wait)
	played_notes = Transport(tick_delay=fractions.Fraction(wait) / 1000)
	ref_levels = ctx.ref_levels = {}   # (tick, pitch class) -> loudness the MIDI asks for (nbs.py rebalances the result towards it)
	instrument_ids = {}
	instrument_map = {}
	channel_stats = ChannelStats()
	print("Processing quantised notes...")
	bar_format = "{l_bar}{bar}| {n:.3g}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}{postfix}]"
	timescale = real_ms_per_clock / scale
	progress = tqdm.tqdm(total=ceil(last_timestamp * timescale / 1000), bar_format=bar_format) if tqdm else contextlib.nullcontext()
	global_index = 0
	curr_frac = round(step_ms)
	tempo = orig_tempo
	leaked_notes = 0
	allowed_leakage = 8
	low_precision = len(midi_events) > 262144
	early_triggers = (event_types.PITCH_BEND_C, event_types.CONTROL_C)
	min_duration = 75

	def parse_note(event):
		channel = event[3]
		c = 0
		if is_drum_channel(channel):
			if not ctx.drums:
				return
			c = -1
		if channel not in instrument_map:
			instrument_ids[channel] = c
			instrument_map[channel] = c
		instrument = instrument_map[channel]
		pitch = event[4]
		panning = 0
		priority = 2
		offset = 0
		instrument_id = None
		if ctx.all_sustain:
			sustain = 1
		else:
			sustain = sustain_map[instrument]
			if instrument not in (-1, 6):
				sustain = sustain or 2
		_modality = modality
		length = 0
		if len(event) > 6:
			if len(event) > 7:
				if len(event) > 8:
					if len(event) > 9:
						if len(event) > 10:
							if len(event) > 11:
								instrument_id = event[11]
							_modality = event[10] or modality
						offset = event[9]
					panning = event[8]
				length_ticks = event[7]
				length = (length_ticks + 0.25) * timescale
			priority = event[6]
		if length == 0:
			length = 0
			if sustain or channel_stats[channel]:
				track = event[0]
				h = (event_timestamp, track, channel, pitch)
				try:
					length = (note_lengths[h] + 0.25) * timescale
				except KeyError:
					raise
					length = 0
			min_sustain = curr_frac * 2.25 if sustain == 2 else curr_frac * 1.25
			if length < min_sustain:
				length = min_sustain
				if sustain == 1:
					sustain = 0
		return TransportNote(
			modality=_modality,
			instrument_id=instrument_id if instrument_id is not None else instrument_ids[channel],
			pitch=pitch,
			velocity=event[5],
			start=timestamp_approx,
			length=length,
			channel=channel,
			sustain=sustain,
			priority=priority,
			volume=0,
			panning=panning,
			period=1,
			offset=offset,
		)

	def tick_notes(active_nc):
		ticked = {}
		long_notes = 0
		max_volume = 0
		total_value = 0
		for notes in active_notes.values():
			for note in notes:
				note.volume = channel_stats[note.channel].volume * channel_stats[note.channel].expression * note.velocity / max_vol * 127
				if note.volume > max_volume:
					max_volume = note.volume
				total_value += note.volume * min(4, note.length)
		for instrument, notes in active_notes.items():
			notes.reverse()
			for i in range(len(notes) - 1, -1, -1):
				note = notes[i]
				volume = note.volume
				if note.length < min_duration:
					note.length = min_duration
					note.sustain = note.sustain and 2
				length = note.length
				panning = max(-1, min(1, note.panning + channel_stats[note.channel].pan))
				end = note.start + note.length
				sms = curr_frac
				needs_sustain = note.sustain
				long = length >= sms * 2
				if note.start + sms * 3 / 4 > timestamp_approx or needs_sustain and timestamp_approx + sms * nbs_tuning.get("sustain_tail", 1.0) <= end:
					pitch = channel_stats[note.channel].relative_pitch + note.pitch
					normalised = pitch + ctx.transpose - fs1
					if normalised > max_pitch:
						pitch -= 12 * -(-(normalised - max_pitch) // 12)   # fold by octaves: keeps the pitch class (upstream clamped)
					elif normalised < -12:
						pitch += 12 * -(-(-12 - normalised) // 12)
					priority = note.priority
					if not allow_stacks:
						if ticked and len(next(iter(ticked))) == 2:
							bucket = (instrument, pitch)
						elif len(ticked) >= 36:
							ticked2 = {}
							for k, v in ticked.items():
								k2 = k[:2]
								try:
									temp = ticked2[k2]
								except KeyError:
									temp = ticked2[k2] = v
								else:
									temp[0] = max(temp[0], v[0])
									temp[2] = temp[2] if temp[1] > v[1] else v[2]
									temp[1] = temp[1] + v[1]
							ticked = ticked2
							bucket = (instrument, pitch)
						else:
							bucket = (instrument, pitch, len(ticked))
					else:
						bucket = (instrument, pitch)
					try:
						temp = ticked[bucket]
					except KeyError:
						temp = ticked[bucket] = [priority, vel2lin(volume / 127, note.modality), panning, note.modality, note.instrument_id, note.offset or len(ticked)]
					else:
						v = vel2lin(volume / 127, note.modality)
						temp[0] = max(temp[0], priority)
						temp[2] = temp[2] if temp[1] > v else panning
						temp[1] = temp[1] + v if abs(timestamp_approx - time) < 1 / 24000 else hypot(temp[1], v)
					long_notes += long
				if timestamp_approx >= end or len(notes) >= 64 and not needs_sustain:
					note.priority = -1
					notes.pop(i)
					active_nc -= 1
				else:
					note.priority = 0 if note.sustain == 1 else -1
					if note.sustain == 2 and (length < sms * 3 or (timestamp_approx - note.start) % (sms * 2) >= sms):
						# Notes that do not have a sustain property should fade out based on their duration
						note.velocity = max(2, note.velocity - sms / (length + sms * 2) * note.velocity * 2)
			notes.reverse()
		return ticked, active_nc

	def to_segments(ticked):
		beat = []
		poly = {}
		for k, v in ticked.items():
			instrument, pitch, *_ = k
			priority, volume, pan, modality, i_id, timing = v
			volume *= ctx.volume
			if ctx.apply_volumes:
				count = max(1, int(volume))
				vel = lin2log(volume / count)
			else:
				count = 1
				vel = min(1, lin2log(volume))
			block = NoteSegment(priority, modality, i_id, instrument, pitch, vel, pan, round(timing))
			for w in range(count):
				beat.append(block)
			if instrument != -1:
				try:
					poly[instrument] += count
				except KeyError:
					poly[instrument] = count
			else:
				poly.setdefault(instrument, 0)
			try:
				instrument_activities[instrument][0] += volume
				instrument_activities[instrument][1] = max(instrument_activities[instrument][1], poly[instrument])
			except KeyError:
				instrument_activities[instrument] = [volume, poly[instrument]]
		return beat

	parameter_number = 0
	rpn_state = {}
	# tempo hysteresis state (see the TEMPO case)
	tempo_ev = midi_events[midi_events[:, 2] == event_types.TEMPO]
	tempo_i = 0
	applied_tempo = orig_tempo
	true_prev = orig_tempo
	last_clock = 0
	clock_drift = 0.0
	cpq = max(1, int(midi_events[0][5]))
	with progress as bar:
		while global_index < len(midi_events) + 1:
			try:
				event = midi_events[global_index]
			except IndexError:
				event = [0, last_timestamp + step_ms * 2, event_types.END_OF_FILE]
			event_timestamp = event[1]
			curr_step = step_ms
			time = event_timestamp * timescale
			mode = event[2]
			if mode in early_triggers or tempo == orig_tempo:
				condition = latest_timestamp - time >= -curr_step / 2
			else:
				condition = latest_timestamp - time >= curr_step / 3 * (leaked_notes >= allowed_leakage) - curr_step / 3
			if condition:
				if event_timestamp > last_timestamp:
					break
				# Process all events at the current timestamp
				match mode:
					case event_types.PROGRAM_C:
						channel = event[3]
						if is_drum_channel(channel):
							pass
						else:
							value = int(event[4])
							instrument_ids[channel] = value
							instrument_map[channel] = instrument_mapping[value]
					case event_types.NOTE_ON_C:
						velocity = event[5]
						if velocity == 0:
							pass
						elif velocity < loud * 0.0625 and active_nc >= 48:
							note_candidates += 1
						else:
							note_candidates += 1
							note = parse_note(event)
							if not note:
								continue
							instrument = instrument_map[note.channel]
							if instrument != -1:
								cs = channel_stats[note.channel]
								key = (len(played_notes), int(cs.relative_pitch + note.pitch) % 12)
								ref_levels[key] = ref_levels.get(key, 0.0) + vel2lin(cs.volume * cs.expression * note.velocity / max_vol, note.modality)
							active_notes[instrument].append(note)
							active_nc += 1
							loud = max(loud, velocity)
						leaked_notes += 1
					case event_types.PITCH_BEND_C:
						channel = event[3]
						value = as_int(event[4])
						offset = round_min(round((value - 8192) / 8192 * channel_stats[channel].bend_range * 1000) / 1000)
						prev = channel_stats[channel].bend
						if offset != prev:
							note_candidates += 1
							channel_stats[channel].bend = offset
							if round(offset) != round(prev) and channel in instrument_map:
								instrument = instrument_map[channel]
								found = []
								for note in active_notes[instrument]:
									if note.channel == channel:
										new_length = float(timestamp_approx + curr_frac * 1.5 - note.start)
										if new_length <= note.length:
											found.append(note)
										if note.instrument_id != -1:
											note.priority = max(note.priority, 1)
											note.sustain = True
								if not found and active_notes[instrument]:
									for note in active_notes[instrument]:
										if note.channel == channel:
											note.length = max(note.length, float(timestamp_approx + curr_frac - note.start))
					case event_types.CONTROL_C if event[4] in (100, 101):
						# RPN select is per channel and has an MSB; upstream kept one global LSB for all channels
						st = rpn_state.setdefault(int(event[3]), [0, 0, False])
						st[0 if event[4] == 101 else 1] = as_int(event[5])
						st[2] = True
					case event_types.CONTROL_C if event[4] in (98, 99):
						rpn_state.setdefault(int(event[3]), [0, 0, False])[2] = False   # NRPN selected: data entry is not for us
					case event_types.CONTROL_C if event[4] == 121:
						# Reset all controllers: pitch bend, expression and RPN selection go back to default (volume and pan stay)
						channel = event[3]
						rpn_state.pop(int(channel), None)
						channel_stats[channel].expression = 1
						if channel_stats[channel].bend:
							channel_stats[channel].bend = 0
							note_candidates += 1
					case event_types.CONTROL_C if event[4] == 6:
						st = rpn_state.get(int(event[3]))
						if st is None or not st[2] or st[0] != 0 or st[1] > 2:
							parameter_number = 3   # nothing selected / NRPN / null RPN (127,127): ignore
						else:
							parameter_number = st[1]
						match parameter_number:
							case 1:
								channel = event[3]
								fine_tune = (as_int(event[5]) - 64) / 63
								channel_stats[channel].fine_tune = fine_tune
							case 2:
								channel = event[3]
								coarse_tune = as_int(event[5]) - 64
								channel_stats[channel].coarse_tune = coarse_tune
							case 3:
								pass
							case 4:
								pass
							case 5:
								pass
							case 6:
								pass
							case _:
								channel = event[3]
								bend_range = as_int(event[5])
								prev = channel_stats[channel].bend_range
								if bend_range != prev:
									note_candidates += 1
									channel_stats[channel].bend_range = bend_range
									if round(bend_range) != round(prev) and channel in instrument_map:
										instrument = instrument_map[channel]
										found = []
										for note in active_notes[instrument]:
											if note.channel == channel:
												new_length = float(timestamp_approx + curr_frac * 1.5 - note.start)
												if new_length <= note.length:
													found.append(note)
												if not note.sustain:
													note.priority = max(note.priority, 1)
													note.sustain = True
										if not found and active_notes[instrument]:
											for note in active_notes[instrument]:
												if note.channel == channel:
													note.length = max(note.length, float(timestamp_approx + curr_frac - note.start))
					case event_types.CONTROL_C if event[4] == 7:
						channel = event[3]
						value = as_int(event[5])
						volume = value / 127
						orig_volume = channel_stats[channel].volume
						if volume >= orig_volume * 1.1 and instrument_map.get(channel) != -1:
							if note_candidates:
								note_candidates += 1
							if channel in instrument_map:
								instrument = instrument_map[channel]
								for note in active_notes[instrument]:
									if note.channel == channel:
										note.priority = max(note.priority, 1)
						channel_stats[channel].volume = volume
					case event_types.CONTROL_C if int(event[4]) == 11 and nbs_tuning.get("expression", True):
						# Expression: upstream ignored it, losing every fade/swell of sequences that mix with CC11
						channel_stats[event[3]].expression = as_int(event[5]) / 127
					case event_types.CONTROL_C if int(event[4]) == 10:
						channel = event[3]
						value = as_int(event[5])
						pan = max(-1, (value - 64) / 63)
						channel_stats[channel].pan = pan
					# case event_types.CONTROL_C:
					# 	print("Unknown control event:", event)
					case event_types.TEMPO:
						tempo = event[3]
						drift_max = nbs_tuning.get("tempo_drift_max")
						if drift_max and nbs_tuning.get("exact_tempo", True):
							# A tempo within a few percent of the one already modelled is not followed, because the grid would stop being regular
							# (16th = 2.04 ticks -> 2,2,2,...,3 gaps). Follow it once the model clock would be off by more than drift_max seconds
							# before the next tempo event, or when the change is large (>= 1/16).
							beats = (event_timestamp - last_clock) / cpq
							clock_drift += beats * (true_prev - applied_tempo) / 1e6
							last_clock = event_timestamp
							true_prev = tempo
							nxt = tempo_ev[tempo_i + 1][1] if tempo_i + 1 < len(tempo_ev) else last_timestamp
							tempo_i += 1
							projected = clock_drift + (nxt - event_timestamp) / cpq * (tempo - applied_tempo) / 1e6
							if abs(tempo / applied_tempo - 1) >= 1 / 16 or abs(projected) >= drift_max:
								applied_tempo = tempo
							tempo = applied_tempo
						ratio = tempo / orig_tempo
						if nbs_tuning.get("exact_tempo", True):
							# Follow the tempo map exactly. Upstream ignored changes below 6.25 % and snapped the rest to n/8 ratios,
							# which made songs with ritardandos or slightly different sections drift by seconds.
							if max(ratio, 1 / ratio) - 1 < 1 / 500:
								ratio = 1
						elif max(ratio, 1 / ratio) - 1 < 1 / 16:
							ratio = 1
						elif ratio > 1:
							r2 = fractions.Fraction(ratio).limit_denominator(8)
							ratio = r2
						elif ratio < 1:
							r2 = fractions.Fraction(1 / ratio).limit_denominator(8)
							ratio = 1 / r2
						new_step = orig_step_ms / ratio
						if type(new_step) is fractions.Fraction:
							temp = float(new_step)
							if new_step == temp:
								new_step = temp
						if is_int(new_step):
							new_step = int(new_step)
						step_ms = new_step
						curr_frac = float(step_ms) if type(step_ms) is fractions.Fraction else step_ms
						if not note_candidates:
							timestamp_approx = timestamp = round(time)
					case event_types.END_OF_FILE:
						pass
				global_index += 1
			else:
				ticked, active_nc = tick_notes(active_nc)
				beat = to_segments(ticked)
				target = min((n.pitch for n in beat), default=0) % 12
				beat.sort(key=lambda note: transport_note_priority(note, target=target), reverse=True)
				played_notes.append(beat)
				timestamp += curr_step
				if is_int(timestamp):
					timestamp_approx = timestamp = int(timestamp)
				else:
					timestamp_approx = float(timestamp)
				if low_precision:
					latest_timestamp = timestamp_approx
				else:
					latest_timestamp = timestamp
				loud *= 0.5
				allowed_leakage = (allowed_leakage - leaked_notes) * 2
				leaked_notes = 0
				for e in midi_events[global_index:]:
					offs = latest_timestamp - e[1] * timescale
					if offs >= -curr_step / 3:
						if e[2] != event_types.NOTE_ON_C:
							continue
						if offs >= 0:
							allowed_leakage += 2
						else:
							allowed_leakage += 1
					else:
						break
				allowed_leakage = max(1, allowed_leakage + 1 >> 1)
				if bar:
					bar.update(curr_step / 1000)
	while played_notes and not played_notes[-1]:
		played_notes.pop(-1)
	while played_notes and not played_notes[0]:
		played_notes.pop(0)
	return played_notes, note_candidates, instrument_activities, speed_info


def load_midi(file):
	print("Importing MIDI...")
	try:
		from . import fastmidi
		transfer = fastmidi.parse_midi_events(file)
		if len(transfer) < 4194304 and not np.any(transfer[:, 1] == 0x51):
			raise InterruptedError
	except (ImportError, InterruptedError):
		return midi2csv(file)
	events = np.pad(transfer, ((0, 0), (1, 1)), mode="constant")
	events[:, 7] = events[:, 6]
	events[:, 6] = 2
	return apply_midi_fixes(file, events)
