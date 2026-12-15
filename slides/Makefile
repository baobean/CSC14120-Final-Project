# Build the slides: make -> slides.pdf (XeLaTeX via latexmk).
# After a new benchmark run: copy its results/timing_all.csv to data/timing_all.csv, then make.

slides.pdf: slides.tex data/generated.tex $(wildcard figures/*)
	latexmk -xelatex -interaction=nonstopmode -halt-on-error slides.tex

data/generated.tex: data/timing_all.csv tools/make_figdata.py
	python3 tools/make_figdata.py

clean:
	latexmk -C slides.tex
	rm -f data/generated.tex data/*.dat

.PHONY: clean
