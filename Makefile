# kanaformer: neural kana-kanji conversion for JIME. See README.md and STATUS.md.
# Big files go to ~/.cache/kanaformer (or $KANAFORMER_HOME); nothing here needs root.

VENV := $(HOME)/.cache/kanaformer/venv
PY := $(VENV)/bin/python
KF := $(VENV)/bin/kanaformer
CONVERTERS := jime mozc mitsume-medium mitsume-xsmall karukan-small zenzai-small

.PHONY: venv exams converters baselines report download clean-data readings trials teacher pause progress card

venv:            ## the Python environment (stage 0)
	uv venv $(VENV) --python 3.12
	uv pip install --python $(PY) -e '.[train,dev]'

exams:           ## list the exams and check they are unchanged
	$(KF) exams

converters:      ## build the converters measured against, at pinned versions (about an hour)
	tools/baselines/build.sh

baselines:       ## score every converter on every exam (stage 1; hours)
	for c in $(CONVERTERS); do $(KF) baseline $$c || exit 1; done
	$(KF) report

report:          ## results/README.md from the scores so far
	$(KF) report

download:        ## the FineWeb-2 sample, about 16 GB (stage 2; needs wifi)
	$(PY) -m kanaformer.data.fineweb2 --gb 15

clean-data:      ## clean sentences from the sample (stage 2)
	$(PY) -m kanaformer.data.clean --jobs 8

readings:        ## readings, held-out sites and the character set (stage 3; about 2 hours)
	$(PY) -m kanaformer.data.stage3_downloads
	$(PY) -m kanaformer.data.read --jobs 8
	$(PY) -m kanaformer.data.split
	$(PY) -m kanaformer.data.charset --jobs 8

# Training runs in the background, in a group of its own with a memory limit: it goes on when
# the terminal is closed, and a problem there cannot close the terminal.
# 8G was too little for compiling the 112M model from scratch (ptxas alone took 3.5G, 2026-12-20);
# fewer compile workers and a higher limit.
TRAIN_MEMORY := 12G
trials:          ## stage 4: start or continue the small trials (overnight)
	systemd-run --user --unit=kanaformer-train --collect --quiet -p MemoryMax=$(TRAIN_MEMORY) -p MemorySwapMax=0 \
		-p TimeoutStopSec=120 --setenv=TORCHINDUCTOR_COMPILE_THREADS=4 --working-directory=$(CURDIR) $(PY) -u -m kanaformer.train.trials
	@echo "started; 'make progress' shows how it goes, 'make pause' saves and stops"

teacher:         ## stage 5: start or continue the four-week training
	systemd-run --user --unit=kanaformer-train --collect --quiet -p MemoryMax=$(TRAIN_MEMORY) -p MemorySwapMax=0 \
		-p TimeoutStopSec=120 --setenv=TORCHINDUCTOR_COMPILE_THREADS=4 --working-directory=$(CURDIR) $(PY) -u -m kanaformer.train.teacher
	@echo "started; 'make progress' shows how it goes, 'make pause' saves and stops"

pause:           ## save the training and stop it; the same command continues it
	systemctl --user stop kanaformer-train

progress:        ## what is training, and the scores so far
	@$(PY) -m kanaformer.train.teacher progress

card:            ## the graphics card's real speed (run it while nothing is training)
	@$(PY) -m kanaformer.train.card
