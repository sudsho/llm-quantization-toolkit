.PHONY: install test lint quantize serve bench eval clean

install:
	pip install -r requirements.txt

test:
	pytest -q tests/

lint:
	python -m py_compile src/*.py src/quantize/*.py src/serve/*.py

quantize:
	bash scripts/quantize.sh

serve:
	bash scripts/serve.sh

bench:
	bash scripts/bench.sh

eval:
	bash scripts/eval.sh

clean:
	rm -rf __pycache__ .pytest_cache build dist *.egg-info
	find . -name "*.pyc" -delete
