"Writes the converted song as an Open Note Block Studio (.nbs) file."

from .mappings import (
	fixed_instruments, fs1, instrument_codelist, instrument_names, instrument_values, material_map, nbs_gains, nbs_names, nbs_tuning, nbs_values, percussion_mats, pitches,
)
from .util import DEFAULT_DESCRIPTION, DEFAULT_NAME, quantise_note


def get_note_mat(note, odd=False):
	if note.modality == 1 and note.instrument_class != -1:
		nbi = note.instrument_id
		if nbi >= 16:
			return "PLACEHOLDER", 0
		instrument = nbs_values[nbi]
		pitch = note.pitch - pitches[instrument] - fs1
		if 0 <= pitch <= 24:
			return instrument_values[instrument], pitch
	material = material_map[note.instrument_class]
	pitch = note.pitch
	if not material:
		try:
			return percussion_mats[round(pitch)]
		except KeyError:
			print("WARNING: Note", pitch, "not yet supported for drums, discarding...")
			return "PLACEHOLDER", 0
	normalised = pitch - fs1
	if normalised < 0:
		normalised %= 12
	elif normalised > 72:
		normalised = 60 + normalised % 12
	assert 0 <= normalised <= 72, normalised
	ins, mod = divmod(normalised, 12)
	ins = int(ins)
	if mod == 0 and (ins > 5 or ins > 0 and odd):
		mod += 12
		ins -= 1
	elif odd:
		leeway = 1
		if ins > 0 and mod <= leeway and not material[ins - 1].endswith("+"):
			mod += 12
			ins -= 1
		elif ins < 5 and mod >= 24 - leeway and material[ins + 1].endswith("+"):
			mod -= 12
			ins += 1
		elif ins < 5 and mod >= 12 - leeway and material[ins].endswith("+") and material[ins + 1].endswith("+"):
			mod -= 12
			ins += 1
	mat = material[ins]
	replace = {}
	if not odd:
		replace = dict(
			shroomlight="hay_block",
			sculk="emerald_block",
		)
		replace.update({
			"shroomlight+": "hay_block+",
			"sculk+": "emerald_block+",
		})
	elif note.priority <= 0:
		replace = dict(
			bamboo_planks="pumpkin",
			bone_block="gold_block",
			iron_block="amethyst_block",
		)
		replace.update({
			"bamboo_planks+": "pumpkin+",
			"gold_block+": "packed_ice+",
			"bone_block+": "gold_block+",
			"iron_block+": "amethyst_block+",
		})
	if replace:
		try:
			mat = replace[mat]
		except KeyError:
			match mat:
				case "black_wool":
					if mod <= 12:
						mat = "pumpkin"
						mod += 12
					else:
						mat = "amethyst_block"
						mod -= 12
				case "black_wool+":
					if mod >= 0:
						mat = "amethyst_block"
				case "soul_sand":
					if mod <= 12:
						mat = "amethyst_block"
						mod += 12
					else:
						mat = "gold_block"
						mod -= 12
				case "soul_sand+":
					if mod >= 0:
						mat = "gold_block"
	if mat.endswith("+"):
		mat = mat[:-1]
		mod += 12
	return mat, mod

def balance_levels(rec, ref):
	"""Moving the notes onto the tick grid merges and drops them, so chord tones end up louder or quieter than the MIDI asked for. Per (tick, pitch class) the
	NBS loudness (velocity / instrument gain) is compared with what the MIDI onsets of that tick asked for (ref, summed amplitude); the song-wide ratio is
	left alone and every group is pulled to it, at most balance_cap times up or down."""
	if not (nbs_tuning.get("balance") and ref and rec):
		return
	out = {}
	for t, pc, n, g in rec:
		out[(t, pc)] = out.get((t, pc), 0.0) + n.velocity / 100 / g
	best = max(range(12), key=lambda s: sum((t, (pc - s) % 12) in ref for t, pc in out))   # global transposition of the song
	pairs = [(k, ref[(k[0], (k[1] - best) % 12)]) for k in out if (k[0], (k[1] - best) % 12) in ref and ref[(k[0], (k[1] - best) % 12)] > 1e-6]
	if not pairs:
		return
	m = sorted(out[k] / r for k, r in pairs)[len(pairs) // 2]
	cap = nbs_tuning.get("balance_cap", 2.0)
	factor = {k: min(cap, max(1 / cap, r * m / out[k])) for k, r in pairs}
	for t, pc, n, g in rec:
		f = factor.get((t, pc))
		if f:
			n.velocity = max(1, min(100, round(n.velocity * f)))

def save_nbs(transport, output, ctx, **void):
	print("Exporting NBS...")
	tempo = 1 / transport.tick_delay
	import pynbs
	nbs = pynbs.new_file(
		song_name=ctx.song_name,
		tempo=min(655, round(tempo, 3)),
	)
	# pynbs writes these header strings as cp1252: characters outside it (Japanese/Korean file names) would abort the conversion
	safe = lambda text: str(text).encode("cp1252", "replace").decode("cp1252")
	nbs.header.song_name = safe(nbs.header.song_name)
	nbs.header.song_origin = safe(ctx.src_name)
	nbs.header.song_author=DEFAULT_NAME
	nbs.header.description=DEFAULT_DESCRIPTION
	rec = []           # (tick, pitch class, note, instrument gain) of every pitched note, for the level balancing below
	layer_poly = {}    # (instrument class, note block instrument) -> max simultaneous notes
	class_poly = {}    # instrument class -> max simultaneous notes (decides the order of the class groups)
	lkey_ids = {}      # temporary layer id per (class, instrument), resolved to real layers below
	for tick, beat in enumerate(transport):
		current_poly = {}
		seen = {}
		current_class_poly = {}
		beat.sort(key=lambda note: (note.priority, note.pitch), reverse=True)
		for note in beat:
			if note.priority < 0:
				continue
			ins = note.instrument_class
			kwargs = {}
			if note.modality == 1 and note.instrument_class != -1:
				nbi = note.instrument_id
				try:
					instrument = nbs_values[nbi]
				except KeyError:
					continue
				pitch = note.pitch - pitches[instrument] - fs1
			else:
				base, pitch = get_note_mat(note, odd=tick & note.timing & 1)
				if base == "PLACEHOLDER":
					continue
				instrument = instrument_names[base]
				if ctx.extended_ranges and ins != -1:
					instrument2 = fixed_instruments[instrument_codelist[ins]]
					pitch2 = note.pitch - pitches[instrument2] - fs1
					if 0 <= pitch2 < 24:
						pitch = pitch2
						instrument = instrument2
					else:
						pitch2 = note.pitch - pitches[instrument] - fs1
						if -33 <= pitch2 < 55:
							pitch = pitch2
			if instrument == "didgeridoo" and nbs_tuning["didgeridoo_to_bass"]:
				instrument = "bass"
			if note.priority <= 0 and ins not in nbs_tuning["skip_classes"] and tick % nbs_tuning["thin"].get(instrument, 1):
				continue   # thin out sustain re-strikes
			nbi = nbs_names[instrument]
			lkey = (ins, nbi)
			current_poly[lkey] = current_poly.get(lkey, 0) + 1
			current_class_poly[ins] = current_class_poly.get(ins, 0) + 1
			raw_key = round(pitch)
			if raw_key != pitch:
				kwargs["pitch"] = round((pitch - raw_key) * 100)
			volume = quantise_note(note, tick, tempo, ctx, decay=0.9)
			if not volume:
				continue
			if ins != -1:
				volume *= nbs_gains.get(instrument, 1)
				if note.priority <= 0 and ins not in nbs_tuning["skip_classes"]:
					volume *= nbs_tuning["restrike_gain"].get(instrument, 1)
				ramp = nbs_tuning["lowramp"].get(instrument)
				if ramp is not None and raw_key < 12:
					volume *= ramp + (1 - ramp) * max(0, raw_key) / 12
			if volume != 1:
				kwargs["velocity"] = max(1, min(100, round(volume * 100)))   # NBS velocity is 0..100
			panning = int(note.panning * 49) * 2 + (0 if note.priority > 0 else 1 if tick & 1 else -1)
			if panning != 0:
				kwargs["panning"] = panning
			vel = kwargs.get("velocity", 100)
			cents = kwargs.get("pitch", 0)
			dup = seen.get((nbi, raw_key, cents)) if nbs_tuning.get("merge_dupes", True) else None
			if dup is not None:
				dup.velocity = min(100, dup.velocity + vel)   # same sample at the same tick adds up in game: one note with the summed level
				current_poly[lkey] -= 1
				current_class_poly[ins] -= 1
				continue
			rendered = pynbs.Note(
				tick=tick,
				layer=lkey_ids.setdefault(lkey, len(lkey_ids)),
				key=raw_key + 33,
				instrument=nbi,
				**kwargs,
			)
			nbs.notes.append(rendered)
			seen[(nbi, raw_key, cents)] = rendered
			if ins != -1 and note.priority > 0:   # real onsets only: sustain re-strikes have no counterpart in the MIDI levels and would drag the group down
				rec.append((tick, (raw_key + 30) % 12, rendered, nbs_gains.get(instrument, 1) or 1))
		for k, v in current_poly.items():
			layer_poly[k] = max(v, layer_poly.get(k, 0))
		for k, v in current_class_poly.items():
			class_poly[k] = max(v, class_poly.get(k, 0))
	balance_levels(rec, getattr(ctx, "ref_levels", None))
	# Per-song loudness normalisation: scale so the chosen percentile of note velocities reaches 100. Without it a song whose
	# channels sit at low CC7/CC11 values comes out much quieter than the next one in a playlist.
	pct = nbs_tuning.get("normalize_percentile")
	if pct and nbs.notes:
		vels = sorted(note.velocity for note in nbs.notes)
		ref = vels[min(len(vels) - 1, int(len(vels) * pct / 100))]
		if 0 < ref < 100:
			gain = min(nbs_tuning.get("normalize_max_gain", 2.5), 100 / ref)
			print(f"Normalising loudness: velocity x{gain:.2f}")
			for note in nbs.notes:
				note.velocity = max(1, min(100, round(note.velocity * gain)))
	# Layers are grouped by instrument class (same order as before), and inside each class split by note block instrument,
	# so a layer never mixes timbres (e.g. "Wind (flute)", "Wind (bit)", "Wind (bass)").
	class_order = sorted(class_poly.items(), key=lambda tup: (tup[0] != -1, tup[0] != 6, tup[-1]), reverse=True)
	layer_map = [((ins, nbi), layer_poly[(ins, nbi)]) for ins, _ in class_order for nbi in sorted(n for c, n in layer_poly if c == ins)]
	layer_index = 0
	layer_starts = {}
	for (ins, nbi), poly in layer_map:
		layer_starts[(ins, nbi)] = layer_index
		for i in range(poly):
			idx = layer_index + i
			name = f"{instrument_codelist[ins]} ({nbs_values.get(nbi, nbi)})"
			if i:
				name += f"_{i}"
			layer = pynbs.Layer(
				id=idx,
				name=name,
			)
			try:
				nbs.layers[idx] = layer
			except IndexError:
				nbs.layers.append(layer)
		layer_index += poly
	lkey_by_id = {v: k for k, v in lkey_ids.items()}
	current_tick = 0
	used_layers = {}
	for note in nbs.notes:
		t = note.tick
		if t > current_tick:
			current_tick = t
			used_layers.clear()
		lkey = lkey_by_id[note.layer]
		layer = layer_starts[lkey] + used_layers.setdefault(lkey, 0)
		used_layers[lkey] += 1
		note.layer = layer
	nbs.notes.sort(key=lambda note: (note.tick, note.layer))
	counts = {}
	for note in nbs.notes:
		k = (note.instrument, note.key)
		counts.setdefault(k, []).append(note)
	# print("\n".join(f"{k}: {len(v)}" for k, v in counts.items()))
	nbs.save(output)
	return len(nbs.notes)
