import copy
import fractions
import math
import os
import time
import numpy as np
from . import midi, nbs
from .mappings import nbs_tuning
from .util import __version__ as __version__, event_types, to_numpy, transpose, get_parser

MIDI_EXTS = (".mid", ".midi")

AUTO_STRICT_TPS = 25   # nbs output: strict 20 Hz tempo is applied only to songs whose natural tick rate exceeds this
AUTO_STRICT_SPEED_TOL = 0.1   # ...and only if strict tempo keeps the playback speed within 10% of the real tempo
AUTO_GRID_MIN_TPS = 15   # nbs: a coarse own grid below this (e.g. 10 tps) loses too much rhythm detail, use strict 20 Hz instead
TEMPO_STEP_MAX_ERR = 0.10   # nbs + tempo_steps: own grid within 10% of a step is rescaled to it, otherwise strict 20 Hz
TEMPO_GRID_MIN_FIT = 0.0   # minimum share of onsets on the grid. Measured on 172 songs: the fit does not predict rhythm quality (24% fit still hit 100%), own grid beat strict even below 90%, so no gate; fit only breaks ties


def load_file(fi) -> np.ndarray:
	"Reads a .mid/.midi file into the raw event table (fastmidi, falling back to a pure Python parser)."
	if not fi.lower().endswith(MIDI_EXTS):
		raise ValueError(f"Only .mid / .midi input is supported: {fi}")
	return to_numpy(midi.load_midi(fi), sort=False)

def grid_fit(events, grid_clocks):
	"Share of distinct note onsets that sit on a grid of grid_clocks MIDI clocks (dominant phase, tolerance 12% of a step)."
	t = np.unique(events[events[:, 2] == event_types.NOTE_ON_C][:, 1].astype(np.float64))
	if not len(t) or grid_clocks <= 0:
		return 0.0
	bins = int(min(max(8, grid_clocks), 256))
	h, edges = np.histogram(np.mod(t, grid_clocks), bins=bins, range=(0, grid_clocks))
	phase = edges[int(np.argmax(h))] + (edges[1] - edges[0]) / 2
	d = np.abs((t - phase + grid_clocks / 2) % grid_clocks - grid_clocks / 2)
	return float(np.mean(d <= 0.12 * grid_clocks))

def apply_strict(events, ctx, true_tempo, tps=20, exact=False):
	"Strict tempo at 20 Hz, accepted only if the playback speed stays within AUTO_STRICT_SPEED_TOL of the real tempo."
	saved = (ctx.strict_tempo, ctx.resolution, ctx.allow_stacking)
	ctx.strict_tempo = True
	ctx.resolution = tps
	ctx.allow_stacking = True
	ctx.exact_grid = exact
	# Strict tempo may rescale the song speed (seen: a quarter-note-only MIDI played at 2x): accept it only within AUTO_STRICT_SPEED_TOL.
	strict_ms = midi.get_step_speed(events, ctx=ctx)[0]
	true_ms = true_tempo / 1000 / int(events[0][5])
	if abs(strict_ms / true_ms - 1) > AUTO_STRICT_SPEED_TOL:
		print(f"Strict tempo would change the song speed by x{true_ms / strict_ms:.2f}: keeping the song's own tempo grid instead")
		ctx.strict_tempo, ctx.resolution, ctx.allow_stacking = saved

def play_score(clocks, grid_clocks, tps, speed_weight, phase=None):
	"""Predicted quality of putting the note onsets (MIDI clocks) on a grid of grid_clocks per tick and playing it at tps ticks/s in Minecraft (game tick = 50 ms).
	Returns (score, hit, even, speed): hit = onsets whose in-game time is within 25 ms of the ideal time at that tempo, even = share of equal MIDI gaps that stay
	equal in game ticks (a 15 tps tick is 1.33 game ticks -> 1,2,1 gaps), speed = tps / (real tick rate of the grid)... penalised by speed_weight."""
	x = clocks / grid_clocks
	if phase is None:
		h, edges = np.histogram(np.mod(x, 1.0), bins=32, range=(0, 1))
		phase = edges[int(np.argmax(h))] + 1 / 64
	k = np.rint(x - phase + 0.5 - 0.5).astype(np.int64)
	fr = fractions.Fraction(20) / fractions.Fraction(tps).limit_denominator(100)
	p, q = fr.numerator, fr.denominator
	gt = (2 * k * p + q) // (2 * q)
	# graded, not a 25 ms yes/no: rounding onto a 50 ms grid always lands within 25 ms (always 100 %), so only the size of the error tells grids apart
	hit = float(np.mean(np.maximum(0.0, 1 - np.abs(gt * 0.05 - (x - phase) / tps) / 0.025)))
	u, idx = np.unique(clocks, return_index=True)
	gaps, gg = np.diff(u), np.diff(gt[idx])
	pair = (gaps[:-1] > 0) & (np.abs(gaps[:-1] - gaps[1:]) <= 0.03 * gaps[:-1])
	even = float(np.mean(gg[:-1][pair] == gg[1:][pair])) if pair.any() else 1.0
	lost = 1 - len(np.unique(gt)) / max(1, len(np.unique(k)))   # onsets that share a game tick with another one (tempo > 20: 2 ticks per game tick)
	return 0.5 * hit + 0.5 * even - lost - speed_weight, hit, even

def auto_grid(events, ctx):
	"""NBS only: choose the tick grid for this song (called once per song, mutates ctx).
	1. tempo_steps (e.g. 24/22/20/18/16 tps): look at the song's own musical grid at every step's resolution, take the step that needs the
	   smallest speed change. The notes stay exactly on that grid; save_file then scales the playback speed uniformly to the step.
	2. otherwise strict 20 Hz, accepted only if it keeps the speed within AUTO_STRICT_SPEED_TOL.
	3. with no steps configured: the older per-song rule (own grid when it lands at 15..25.5 tps, else strict)."""
	probe = copy.copy(ctx)
	probe.strict_auto = False
	ctx.strict_auto = False
	ms_per_clock, real_ms, scale, step_ms, _tempo = midi.get_step_speed(events, ctx=probe)
	natural_tps = 1000 / (step_ms / (real_ms / scale / ms_per_clock))
	if nbs_tuning.get("force_strict20"):
		# experiment switch: always snap notes to the 50 ms grid at exactly 20 tps
		ctx.snap_steps = (20,)
		print("Forced strict tempo at 20 Hz")
		apply_strict(events, ctx, _tempo)
		return
	steps = nbs_tuning.get("tempo_steps")
	if steps and nbs_tuning.get("tempo_rule") == "halve":
		# Goals (user): NBS tempo <= 20, nothing smeared in game, perceived tempo close to the MIDI. Every candidate (own grid / d for d = 1..16 with the nearest allowed
		# tempos, plus 50 ms grids at 20 and 10 tps) is scored by play_score (hit within 25 ms + evenness - speed change) and the best one wins.
		clocks = np.unique(events[events[:, 2] == event_types.NOTE_ON_C][:, 1].astype(np.float64))
		sw = nbs_tuning.get("speed_weight", 5.0)
		over = tuple(nbs_tuning.get("tempo_over_steps") or ())   # steps above 20 a song may use when its own grid needs them: the score counts the merged notes
		over_w = nbs_tuning.get("over_weight", 0.01)
		all_steps = tuple(sorted(set(steps) | set(over), reverse=True))
		spc = 1 / (natural_tps * scale)   # seconds per MIDI clock
		cands = []
		ratios = sorted({(fractions.Fraction(m, d)) for d in range(1, 13) for m in range(1, d + 1)}, reverse=True)   # own grid x m/d: /2 = every 2nd tick, 2/3 = 8 ticks per beat instead of 12
		for d in ratios:
			T = natural_tps * float(d)
			if T > (max(over) if over else 24) + 1:
				continue
			if T < min(steps) * 0.8:
				continue
			best_r = None
			for r in sorted({max(1, round(T)), max(1, int(T)), int(T) + 1, max(1, round(T * 0.95)), round(T * 1.05)}):
				pr = copy.copy(probe)
				pr.resolution = r
				pr.strict_tempo = False
				m_, r_, sc_, st_, _t_ = midi.get_step_speed(events, ctx=pr)
				g = 1000 / (st_ / (r_ / sc_ / m_))
				if best_r is None or abs(g / T - 1) < abs(best_r[1] / T - 1):
					best_r = (r, g, sc_)
			r, g, sc_ = best_r
			if abs(g / T - 1) > 0.03:
				continue
			for t in {max((x for x in all_steps if x <= g), default=min(all_steps)), min((x for x in all_steps if x >= g), default=max(all_steps))}:
				sc, hit, even = play_score(clocks, sc_, t, sw * abs(t / g - 1) + over_w * max(0, t - 20))
				cands.append((sc, hit, even, g, t, r, str(d)))
		for t in (20, 10):   # strict: notes on the 50 ms / 100 ms game-tick grid, speed untouched
			if t in steps:
				sc, hit, even = play_score(clocks, 1 / (t * spc), t, 0.0, phase=0.0)
				cands.append((sc, hit, even, t, t, 0, "strict"))
		if os.environ.get("HC_DEBUG"):
			for c in sorted(cands, reverse=True)[:6]:
				print("  cand score %.3f hit %.2f even %.2f grid %.2f -> %s tps x%s speed x%.3f" % (c[0], c[1], c[2], c[3], c[4], c[6], c[4] / c[3]))
		sc, hit, even, g, t, r, d = max(cands, key=lambda c: (round(c[0], 4), c[3]))
		ctx.snap_steps = all_steps
		if d == "strict":
			print(f"Natural {natural_tps:.2f} tps: strict {t} tps grid (score {sc:.3f}, hit {100 * hit:.0f}%, even {100 * even:.0f}%)")
			apply_strict(events, ctx, _tempo, tps=t, exact=True)
			return
		print(f"Natural {natural_tps:.2f} tps x {d} -> own grid {g:.2f} tps -> {t} tps (speed x{t / g:.3f}, resolution {r}, score {sc:.3f}, hit {100 * hit:.0f}%, even {100 * even:.0f}%)")
		ctx.resolution = r
		return
	if steps:
		cands = []
		for r in steps:
			pr = copy.copy(probe)
			pr.resolution = r
			pr.strict_tempo = False
			m_, r_, sc_, st_, _t_ = midi.get_step_speed(events, ctx=pr)
			g = 1000 / (st_ / (r_ / sc_ / m_))
			t = min(steps, key=lambda x: abs(math.log(x / g)))
			# the resolution also sets the processing step (round(1000 / r) ms) of deconstruct: when several resolutions give the same grid, take the one
			# whose step is closest to the real tick length (metaknight: 42 ms for a 40.8 ms tick is fine, 36 ms lost 15% of the onsets)
			mismatch = abs(round(1000 / r) * g / 1000 - 1)
			div = nbs_tuning.get("tempo_divisors")
			if div:   # only grids that are the song's own grid divided by a whole number (24.5 -> 12.27 = /2), never e.g. 3/4 of it
				dd = next((d for d in div if abs(g * d / natural_tps - 1) <= 0.03), None)
				if dd is None or g > nbs_tuning.get("tempo_max_tps", 1e9) * 1.02:   # a grid above the limit is never used as is, it has to be divided
					continue
				mismatch = dd
			cands.append((abs(t / g - 1), -round(grid_fit(events, sc_), 3), mismatch, r, t, g))
		# usable = within TEMPO_STEP_MAX_ERR of a step. Of those take the grid the notes sit on best (a grid that cuts a 16th note into 1.5 ticks
		# gives a 1,2,1,2 swing even though every note is within half a tick); fits within 3 points count as equal, then the smallest speed change.
		usable = [c for c in cands if c[0] <= TEMPO_STEP_MAX_ERR and -c[1] >= TEMPO_GRID_MIN_FIT]
		pool = usable or cands
		if nbs_tuning.get("tempo_divisors"):   # smallest speed change first, then the finest division; fit is ignored (a coarser grid drops notes by design)
			fmax = nbs_tuning.get("tempo_fit_err")   # fit first: among grids within this speed change, the one the onsets sit on best (a 16th note cut into 1.5 ticks plays 1,2,1,2); fits within 3 points count as equal
			if fmax and pool:
				near = [c for c in pool if c[0] <= fmax] or pool
				top = max(-c[1] for c in near)
				pool = [c for c in near if -c[1] >= top - 0.03]
			best = min(pool, key=lambda c: (round(c[0], 6), c[2])) if pool else (9, 0, 0, 20, 20, natural_tps)
		else:
			top = max(-c[1] for c in pool)
			best = min((c for c in pool if -c[1] >= top - 0.03), key=lambda c: (round(c[0], 6), c[1], c[2]))
		err, _nf, _mm, r, t, g = best
		fit = -best[1]
		low = nbs_tuning.get("tempo_double_below")
		while low and t <= low:   # a result of 10 tps or less is played with a grid twice as fine at twice the tempo: same speed, twice the notes kept
			best2 = None
			for r2 in sorted({max(1, round(g * 2 * k)) for k in (0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.4)}) if g * 2 <= 20.6 else ():   # the resolution -> grid rate relation is not linear: search around the doubled rate
				pr = copy.copy(probe)
				pr.resolution = r2
				pr.strict_tempo = False
				m_, r_, sc_, st_, _t_ = midi.get_step_speed(events, ctx=pr)
				g2 = 1000 / (st_ / (r_ / sc_ / m_))
				if best2 is None or abs(g2 / (2 * g) - 1) < abs(best2[1] / (2 * g) - 1):
					best2 = (r2, g2)
			if best2 is None or abs(best2[1] / (2 * g) - 1) > 0.03:
				# the song has no grid at twice the rate (rubato, or the grid search does not reach it): put the notes on the 100 ms / 50 ms game-tick slots at exact time instead
				t2 = 20
				print(f"Tempo {t} tps: no grid at twice the rate, strict {t2} tps (speed untouched)")
				ctx.snap_steps = steps
				apply_strict(events, ctx, _tempo, tps=t2, exact=True)
				return
			r, g = best2
			t = min(steps, key=lambda x: abs(math.log(x / g)))
			print(f"Tempo was {t / 2:g} tps or less: doubled the grid to {g:.2f} tps -> {t} tps")
		ctx.snap_steps = steps
		margin = nbs_tuning.get("tempo_strict_margin")
		if margin and err <= TEMPO_STEP_MAX_ERR:
			# onset error in time: distance of every onset to the nearest tick of the chosen grid vs to the nearest 50 ms game tick (strict 20, speed untouched)
			clocks = np.unique(events[events[:, 2] == event_types.NOTE_ON_C][:, 1].astype(np.float64))
			pr = copy.copy(probe)
			pr.resolution = r
			pr.strict_tempo = False
			m_, r_, sc_, st_, _t_ = midi.get_step_speed(events, ctx=pr)
			x = clocks / sc_
			h, edges = np.histogram(np.mod(x, 1.0), bins=32, range=(0, 1))
			ph = edges[int(np.argmax(h))] + 1 / 64
			d = np.abs(x - ph - np.rint(x - ph))
			own = float(np.mean(d / g <= 0.02))
			xs = clocks * (20 * (1 / (natural_tps * scale)))
			strict = float(np.mean(np.abs(xs - np.rint(xs)) / 20 <= 0.02))
			if strict - own > margin:
				print(f"Own grid {g:.2f} tps puts {100 * own:.0f}% of the onsets within 20 ms, strict 20 tps {100 * strict:.0f}%: using strict 20 tps (speed untouched)")
				ctx.snap_steps = steps
				apply_strict(events, ctx, _tempo, tps=20, exact=True)
				return
		min_fit = nbs_tuning.get("tempo_min_fit", TEMPO_GRID_MIN_FIT)   # a grid most onsets are NOT on (kw_boss2: 52 % at 14 tps, evenness 12 %) quantises too hard: exact-time strict 20 is better then
		if err <= TEMPO_STEP_MAX_ERR and fit >= min_fit:
			print(f"Own grid {g:.2f} tps -> {t} tps (speed x{t / g:.3f}, resolution {r}, {100 * fit:.0f}% of onsets on the grid)")
			ctx.resolution = r
			return
		print(f"No usable own grid (best {g:.2f} tps, {100 * err:.0f}% from a step, {100 * fit:.0f}% of onsets on the grid): using strict 20 Hz")
		if min_fit > 0:
			ctx.snap_steps = steps
			apply_strict(events, ctx, _tempo, tps=20, exact=True)
			return
		coarse_tps = None
	else:
		coarse_tps = None
		if natural_tps > AUTO_STRICT_TPS:
			pr = copy.copy(probe)
			pr.resolution = 20
			m20, r20, sc20, st20, _t = midi.get_step_speed(events, ctx=pr)
			coarse_tps = 1000 / (st20 / (r20 / sc20 / m20))
		if coarse_tps is not None and AUTO_GRID_MIN_TPS <= coarse_tps <= AUTO_STRICT_TPS + 0.5:
			print(f"Natural tick rate {natural_tps:.1f} tps > {AUTO_STRICT_TPS}: using the song's own grid at {coarse_tps:.1f} tps (resolution 20)")
			ctx.resolution = 20
			return
		if natural_tps <= AUTO_STRICT_TPS:
			print(f"Natural tick rate {natural_tps:.1f} tps <= {AUTO_STRICT_TPS}: keeping the song's own tempo grid")
			return
		print(f"Natural tick rate {natural_tps:.1f} tps > {AUTO_STRICT_TPS} (own grid at 20 Hz would be {coarse_tps:.1f} tps): applying strict tempo at 20 Hz")
	apply_strict(events, ctx, _tempo)

def snap_tempo(transport, steps):
	"Scale the playback speed uniformly so the NBS tempo is exactly one of the allowed steps. Notes keep their tick positions."
	cur = 1 / float(transport.tick_delay)
	t = min(steps, key=lambda x: abs(math.log(x / cur)))
	print(f"Tempo {cur:.2f} tps -> {t} tps (speed x{t / cur:.3f})")
	new = 1 / fractions.Fraction(t).limit_denominator(100)
	transport._tick_delay = new
	for sec in transport.sections:
		sec.tick_delay = new

def save_file(events, fo, ctx) -> str:
	events = to_numpy(events)
	if ctx.get("strict_auto"):
		auto_grid(events, ctx)
	speed_info = midi.get_step_speed(events, ctx=ctx)
	transport, _nc, instrument_activities, speed_info = midi.deconstruct(events, speed_info, ctx=ctx)
	if ctx.get("snap_steps"):
		snap_tempo(transport, ctx.snap_steps)
	key_info = transpose(transport, ctx)
	nc = nbs.save_nbs(transport, fo, speed_info=speed_info, key_info=key_info, instrument_activities=instrument_activities, ctx=ctx)
	print(f"Saved to {fo}, Final note count: {nc}")
	return fo

class ContextArgs:
	def get(self, k, default=None):
		return getattr(self, k, default)

def fix_args(ctx) -> ContextArgs:
	"Fills in the defaults of everything the converter reads (NBS output only)."
	if ctx.get("volume") is None:
		ctx.volume = 1
	if ctx.get("speed") is None:
		ctx.speed = 1
	if ctx.get("resolution") is None:
		ctx.resolution = 40
	if ctx.get("strict_tempo") is None:
		ctx.strict_tempo = False
		# decided per song in save_file (see auto_grid / TEMPO_STEP_MAX_ERR); passing --strict-tempo or --no-strict-tempo disables that
		ctx.strict_auto = True
	if ctx.get("apply_volumes") is None:
		ctx.apply_volumes = True
	if ctx.get("allow_stacking") is None:
		ctx.allow_stacking = bool(ctx.strict_tempo or not ctx.apply_volumes)
	if ctx.get("transpose") is None:
		ctx.transpose = 0
	if ctx.get("invert_key") is None:
		ctx.invert_key = False
	if ctx.get("microtones") is None:
		ctx.microtones = True
	if ctx.get("extended_ranges") is None:
		ctx.extended_ranges = False   # vanilla note blocks: always force notes into the 2-octave range (no NBS extended keys)
	if ctx.get("accidentals") is None:
		ctx.accidentals = True
	if not ctx.accidentals:
		ctx.microtones = False
	if ctx.get("drums") is None:
		ctx.drums = True
	if ctx.get("all_sustain") is None:
		ctx.all_sustain = False
	return ctx

def collect_inputs(paths) -> list:
	"Files stay as given; a folder contributes its .mid/.midi files (not recursive), sorted."
	files = []
	for p in paths:
		if os.path.isdir(p):
			files.extend(os.path.join(p, f) for f in sorted(os.listdir(p)) if f.lower().endswith(MIDI_EXTS))
		elif p.lower().endswith(MIDI_EXTS):
			if not os.path.isfile(p):
				raise FileNotFoundError(f"Input file does not exist: {p}")
			files.append(p)
		else:
			raise ValueError(f"Only .mid / .midi input is supported: {p}")
	if not files:
		raise ValueError("No .mid / .midi files found in the input")
	return files

def output_paths(files, outputs) -> list:
	"One output path per input: a single output file for a single input, or a folder (or one path per input)."
	def stem(f):
		return os.path.basename(f).rsplit(".", 1)[0] or "untitled"
	if len(outputs) == 1:
		out = outputs[0]
		if out.endswith(("/", "\\")) or os.path.isdir(out) or len(files) > 1:
			os.makedirs(out, exist_ok=True)
			return [os.path.join(out, stem(f) + ".nbs") for f in files]
		outputs = [out]
	if len(outputs) != len(files):
		raise ValueError(f"Expected 1 or {len(files)} outputs, got {len(outputs)}.")
	result = []
	for fo in outputs:
		base = os.path.basename(fo)
		if "." not in base:
			fo += ".nbs"
		elif not fo.lower().endswith(".nbs"):
			raise ValueError(f"Only .nbs output is supported: {fo}")
		parent = os.path.dirname(fo)
		if parent:
			os.makedirs(parent, exist_ok=True)
		result.append(fo)
	return result

def convert_files(**kwargs) -> list:
	ctx = ContextArgs()
	ctx.__dict__.update(kwargs)
	ctx = fix_args(ctx)
	files = collect_inputs(ctx.input)
	targets = output_paths(files, ctx.output)
	print(f"Total input files: {len(files)}")
	outputs = []
	for fi, fo in zip(files, targets):
		ctx2 = copy.copy(ctx)
		ctx2.src_name = os.path.basename(fi)
		ctx2.dest_name = os.path.basename(fo)
		ctx2.song_name = ctx2.dest_name.rsplit(".", 1)[0]
		outputs.append(save_file(load_file(fi), fo, ctx2))
	return outputs

def main():
	parser = get_parser()
	args = parser.parse_args()
	t = time.time()
	outputs = convert_files(**vars(args))
	print(f"{len(outputs)} file(s) converted in {round(time.time() - t, 3)} second(s).")


if __name__ == "__main__":
	main()
