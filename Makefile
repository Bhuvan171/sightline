PY=.venv/bin/python
export PYOPENGL_PLATFORM=egl

test:
	$(PY) -m pytest -q

report:
	$(PY) -m sightline.report --data data/v2 --results results/v2 --out site

build-smoke:
	$(PY) -m sightline.build --config configs/v2.yaml --split nl_test --out data/smoke --limit 20 --workers 4

sar-test:
	$(PY) -m pytest -q tests/test_sar.py

sar-build:
	$(PY) -m sightline.sar_build --config configs/sar.yaml --out data/sar --n-scenes 60 --seed 42

sar-report:
	$(PY) -m sightline.sar_metrics --items data/sar/items.jsonl --out-dir results/sar
	$(PY) -m sightline.sar_report --data data/sar --results results/sar --out site/sar.html

sar-panel:
	$(PY) scripts/sar_panel.py

.PHONY: test report build-smoke sar-test sar-build sar-report sar-panel
