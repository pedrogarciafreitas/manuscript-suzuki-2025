PROJECT = elsarticle-template-num
PDFLATEX = pdflatex
BIBTEX = bibtex

.PHONY: all
all: build

.PHONY: build
build: $(PROJECT).tex
	@echo "--- Starting LaTeX Compilation for $(PROJECT) ---"
	$(PDFLATEX) $(PROJECT)
	$(PDFLATEX) $(PROJECT)
	$(BIBTEX) $(PROJECT)
	$(PDFLATEX) $(PROJECT)
	$(PDFLATEX) $(PROJECT)
	@echo "--- Compilation Complete. $(PROJECT).pdf is ready. ---"

.PHONY: clean
clean:
	@echo "--- Cleaning intermediate files ---"
	rm -f *.aux *.log *.toc *.out \
	      *.bbl *.blg *.dvi \
	      *.lof *.lot \
	      *.idx *.ilg *.ind \
	      *.gls *.glo *.ist \
	      *.acn *.acr *.alg \
	      *.glg *.run.xml *.synctex.gz \
	      *.glsdefs
	rm -f *.pdfmake 
