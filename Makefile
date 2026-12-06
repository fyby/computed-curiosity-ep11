# Reproduce everything:  make all   (a few minutes on an Apple M4; the 30-day "passes" run dominates)
# Film tracks (results/film/*.f32, ~24 MB) are not in git; they are regenerated here.
PY ?= python

all:
	$(PY) run.py all --force

validate:
	$(PY) run.py prem diameter validate

results:
	$(PY) run.py results

clean:
	rm -rf results/film

.PHONY: all validate results clean
