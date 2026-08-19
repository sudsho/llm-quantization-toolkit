.PHONY: install test lint smoke quantize serve bench eval clean

install:
	pip install -r requirements.txt

# Tiny-CPU offline smoke: runs the INT8 quantization core on a toy layer.
# No GPU, no model download, no bitsandbytes / auto-gptq.
smoke:
	python scripts/smoke.py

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
