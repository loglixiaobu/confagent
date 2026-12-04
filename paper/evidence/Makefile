PYTHON ?= python3
ACL_REV := d5adc823ff0f80f98c80405ca0ab66c68e684409
ACL_STY_SHA := 19dfeddc2c0e448f3926a0bef048a9db3f3611b46265b760caabd7ada4f361de
export SOURCE_DATE_EPOCH := 1796372674
export FORCE_SOURCE_DATE := 1

.PHONY: all assets pdf
all: assets
	$(MAKE) pdf

assets:
	$(PYTHON) build_assets.py

pdf: build/acl.sty build/acl_natbib.bst
	TEXINPUTS="./build:" BSTINPUTS="$(CURDIR)/build:" latexmk -pdf -halt-on-error -interaction=nonstopmode -outdir=build experiments.tex
	cp build/experiments.pdf experiments.pdf

build/acl.sty: HASH = $(ACL_STY_SHA)
build/acl_natbib.bst: HASH = 6fbb306202290f4b68e74ac1460a8b27398500cb6dfeb4492e74c457eae7cd1e
build/acl.sty build/acl_natbib.bst:
	mkdir -p build
	curl -fsSL --retry 3 https://raw.githubusercontent.com/acl-org/acl-style-files/$(ACL_REV)/$(notdir $@) -o $@.tmp
	echo "$(HASH)  $@.tmp" | sha256sum -c -
	mv $@.tmp $@
