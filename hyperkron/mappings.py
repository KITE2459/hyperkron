c4 = 60

fs4 = c4 + 6

fs1 = fs4 - 36

note_names = [
	"C",
	"C#",
	"D",
	"D#",
	"E",
	"F",
	"F#",
	"G",
	"G#",
	"A",
	"A#",
	"B",
]

note_names_ex = [
	"C",
	"Db",
	"D",
	"Eb",
	"E",
	"F",
	"Gb",
	"G",
	"Ab",
	"A",
	"Bb",
	"B",
]

material_map = [
	["bamboo_planks", "black_wool", "black_wool+", "amethyst_block+", "gold_block", "gold_block+"],
	["bamboo_planks", "bamboo_planks+", "glowstone", "glowstone+", "gold_block", "gold_block+"],
	["pumpkin", "pumpkin+", "amethyst_block", "clay", "clay+", "packed_ice+"],
	["pumpkin", "pumpkin+", "emerald_block", "emerald_block+", "gold_block", "gold_block+"],
	["bamboo_planks", "bamboo_planks+", "iron_block", "iron_block+", "soul_sand+", "bone_block+"],
	["bamboo_planks", "black_wool", "emerald_block", "emerald_block+", "packed_ice", "packed_ice+"],
	["netherrack", "netherrack+", "red_stained_glass", "red_stained_glass+", "red_sand", "red_sand+"],
	["bamboo_planks", "black_wool", "shroomlight", "shroomlight+", "gold_block", "gold_block+"],
	["bamboo_planks", "black_wool", "hay_block", "hay_block+", "gold_block", "gold_block+"],
	["pumpkin", "pumpkin+", "amethyst_block", "clay", "clay+", "packed_ice+"],
	["pumpkin", "pumpkin+", "black_wool+", "sculk+", "clay+", "packed_ice+"],
	["pumpkin", "pumpkin+", "sculk", "sculk+", "clay+", "gold_block+"],
	["pumpkin", "pumpkin+", "sculk", "clay", "clay+", "packed_ice+"],
	["bamboo_planks", "black_wool", "emerald_block", "emerald_block+", "gold_block", "gold_block+"],
	None
]

default_instruments = dict(
	harp="Plucked",						# 0
	pling="Piano",						# 1
	flute="Wind",						# 2
	bit="Square Synth",					# 3
	iron_xylophone="Pitched Percussion",# 4
	chime="Bell",						# 5
	basedrum="Unpitched Percussion",	# 6
	banjo="String",						# 7
	u1="Banjo",							# 8
	u2="Voice",							# 9
	didgeridoo="Brass",					#10
	u3="Saw Synth",						#11
	u4="Organ",							#12
	u5="Overdrive Guitar",				#13
	creeper="Drumset",					#-1
)

instrument_codelist = list(default_instruments.values())

default_instruments.update(dict(
	snare="Unpitched Percussion",
	hat="Unpitched Percussion",
	bell="Plucked",
	cow_bell="Pitched Percussion",
	guitar="Plucked",
	bass="Plucked",
	xylophone="Pitched Percussion",
))

fixed_instruments = {v: k for k, v in reversed(default_instruments.items())}

instrument_names = dict(
	amethyst_block="harp",
	sculk="harp",
	shroomlight="harp",
	bamboo_planks="bass",
	red_sand="snare",
	black_concrete_powder="snare",
	heavy_core="snare",
	blue_stained_glass="hat",
	red_stained_glass="hat",
	obsidian="basedrum",
	netherrack="basedrum",
	cobblestone="basedrum",
	gold_block="bell",
	clay="flute",
	packed_ice="chime",
	black_wool="guitar",
	bone_block="xylophone",
	iron_block="iron_xylophone",
	soul_sand="cow_bell",
	pumpkin="didgeridoo",
	emerald_block="bit",
	hay_block="banjo",
	glowstone="pling",
	skeleton_skull="skeleton",
	wither_skeleton_skull="wither_skeleton",
	zombie_head="zombie",
	creeper_head="creeper",
	piglin_head="piglin",
	warped_trapdoor="trapdoor",
	bamboo_trapdoor="trapdoor",
	oak_trapdoor="trapdoor",
	bamboo_fence_gate="fence_gate",
	dropper="dispenser",
)

instrument_values = {v: k for k, v in instrument_names.items()}

nbs_names = {k: i for i, k in enumerate([
	"harp",
	"bass",
	"basedrum",
	"snare",
	"hat",
	"guitar",
	"flute",
	"bell",
	"chime",
	"xylophone",
	"iron_xylophone",
	"cow_bell",
	"didgeridoo",
	"bit",
	"banjo",
	"pling",
])}

nbs_values = {v: k for k, v in nbs_names.items()}

for unsupported in ("skeleton", "wither_skeleton", "zombie", "creeper", "piglin", "trapdoor", "fence_gate", "dispenser"):
	nbs_names[unsupported] = nbs_names["snare"]

nbs_names.update(dict(
	u1=14,
	u2=6,
	u3=13,
	u4=13,
	u5=5,
))

nbs_values.update({i: "creeper" for i in range(16, 32)})

nbs_gains = dict(
	bass=0.6,
	didgeridoo=0.35,
	pling=0.7,
	bit=0.8,
)

nbs_tuning = dict(didgeridoo_to_bass=False, thin={"bass": 2}, lowramp={"bass": 0.3}, restrike_gain={}, skip_classes=(), velocity_exponent=1.5, expression=True, normalize_percentile=95, normalize_max_gain=2.5,
	gs_drum_channels=True, sustain_pedal=True, exact_tempo=False, tempo_steps=tuple(range(20, 3, -1)), force_strict20=False, tempo_drift_max=1.2, tempo_divisors=(1, 2, 3, 4, 5, 6, 8, 10, 12, 16), tempo_max_tps=20, tempo_rule=None, tempo_over_steps=(22, 24, 26, 28), over_weight=0.01, tempo_double_below=10, tempo_min_fit=0, tempo_strict_margin=0, tempo_fit_err=0.05, balance=False, balance_cap=2.0)

import os as _os, json as _json

_tune = _os.environ.get("HYPERKRON_TUNE") or _os.environ.get("HYPERCHORON_TUNE")
if _tune:   # experiment hook: JSON with keys gains/didgeridoo_to_bass/thin/lowramp
	_t = _json.loads(_tune)
	nbs_gains.update(_t.pop("gains", {}))
	nbs_tuning.update(_t)

pitches = dict(
	harp=24,
	bass=0,
	basedrum=0,
	snare=48,
	hat=24,
	guitar=12,
	flute=36,
	bell=48,
	chime=48,
	xylophone=48,
	iron_xylophone=24,
	cow_bell=36,
	didgeridoo=0,
	bit=24,
	banjo=24,
	pling=24,
	creeper=0,
	u1=24,
	u2=36,
	u3=24,
	u4=24,
	u5=12,
)

sustain_map = [
	0,
	0,
	1,
	1,
	0,
	0,
	0,
	1,
	0,
	1,
	1,
	1,
	1,
	1,
	0,
]

instrument_mapping = [
	 1, 1, 1, 4, 3, 3, 8, 8, # Piano
	 5, 5, 5, 4, 4, 5, 5, 1, # CP
	10, 1,11,12,10,11, 7, 3, # Organ
	 0, 0, 0, 1, 1,13,13, 7, # Guitar
	 0, 0, 0, 0, 4, 4,11,10, # Bass
	 7, 7, 7, 7, 3, 0, 0, 6, # Strings
	 2, 2, 2, 2, 9, 9, 9,12, # Ensemble
	10,10,10, 7,10,10,11,10, # Brass
	 7, 7, 7,10,10,10, 2,10, # Reed
	 2, 2, 2, 2, 2, 2, 2, 2, # Pipe
	 3,11,10,11, 3, 9,12,11, # SL
	 2,10,11, 9, 9, 2,10,10, # SP
	 2,12, 2, 2, 2, 2, 9, 2, # SE
	 0, 8, 8, 8, 1,11, 7, 7, # Ethnic
	 0, 6, 6, 6, 6, 6, 6, 6, # Percussive
	 6, 2, 6, 6, 6, 6, 6, 6, # Percussive
]

percussion_mats = {int((data := line.split("#", 1)[0].strip().split("\t"))[0]): (data[1], int(data[2])) for line in """
0	PLACEHOLDER	0
25	black_concrete_powder	8	# Snare Roll (GS)
26	oak_trapdoor	0	# Finger Snap (GS)
27	obsidian	24	# High Q
28	black_concrete_powder	6	# Slap
29	warped_trapdoor	0	# Scratch Push
30	bamboo_trapdoor	0	# Scratch Pull
31	black_concrete_powder	16	# Sticks
32	dropper	0	# Square Click
33	blue_stained_glass	8	# Metronome Click
34	gold_block	18	# Metronome Bell
35	cobblestone	4	# Acoustic Bass Drum
36	cobblestone	8	# Bass Drum 1
37	blue_stained_glass	4	# Side Stick
38	black_concrete_powder	4	# Acoustic Snare
39	oak_trapdoor	0	# Hand Clap
40	black_concrete_powder	8	# Electric Snare
41	obsidian	0	# Low Floor Tom
42	blue_stained_glass	18	# Closed Hi-Hat
43	obsidian	6	# High Floor Tom
44	blue_stained_glass	21	# Pedal Hi-Hat
45	obsidian	12	# Low Tom
46	black_concrete_powder	18	# Open Hi-Hat
47	obsidian	16	# Low-Mid Tom
48	obsidian	20	# Hi-Mid Tom
49	creeper_head	0	# Crash Cymbal 1
50	obsidian	24	# High Tom
51	black_concrete_powder	23	# Ride Cymbal 1
52	black_concrete_powder	20	# Chinese Cymbal
53	black_concrete_powder	19	# Ride Bell
54	blue_stained_glass	19	# Tambourine
55	black_concrete_powder	17	# Splash Cymbal
56	soul_sand	15	# Cowbell
57	creeper_head	0	# Crash Cymbal 2
58	skeleton_skull	0	# Vibraslap
59	black_concrete_powder	24	# Ride Cymbal 2
60	cobblestone	23	# Hi Bongo
61	cobblestone	21	# Low Bongo
62	cobblestone	10	# Mute Hi Conga
63	soul_sand	7	# Open Hi Conga
64	soul_sand	2	# Low Conga
65	obsidian	22	# High Timbale
66	obsidian	6	# Low Timbale
67	bone_block	11	# High Agogo
68	soul_sand	18	# Low Agogo
69	blue_stained_glass	20	# Cabasa
70	blue_stained_glass	22	# Maracas
71	gold_block	20	# Short Whistle
72	packed_ice	17	# Long Whistle
73	blue_stained_glass	12	# Short Guiro
74	bamboo_fence_gate	0	# Long Guiro
75	bone_block	19	# Claves
76	bone_block	14	# Hi Wood Block
77	bone_block	7	# Low Wood Block
78	piglin_head	0	# Mute Cuica
79	zombie_head	0	# Open Cuica
80	bone_block	24	# Mute Triangle
81	packed_ice	24	# Open Triangle
82	blue_stained_glass	16	# Shaker
83	skeleton_skull	0	# Jingle Bell
84	packed_ice	20	# Bell Tree
85	dropper	0	# Castanets
86	obsidian	8	# Mute Surdo
87	obsidian	0	# Open Surdo
""".strip().splitlines()}
