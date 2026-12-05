PY=.venv/bin/python
export PYOPENGL_PLATFORM=egl

test:
	$(PY) -m pytest -q

report:
	$(PY) -m sightline.report --data data/v2 --results results/v2 --out site

build-smoke:
	$(PY) -m sightline.build --config configs/v2.yaml --split nl_test --out data/smoke --limit 20 --workers 4

.PHONY: test report build-smoke
