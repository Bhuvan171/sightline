PY=.venv/bin/python

test:
	$(PY) -m pytest -q

build:
	$(PY) -m sightline.sar_build --config configs/sar.yaml --out data/sar --n-scenes 60 --seed 42

report:
	$(PY) -m sightline.sar_metrics --items data/sar/items.jsonl --out-dir results/sar
	$(PY) -m sightline.sar_report --data data/sar --results results/sar --out site/index.html

panel:
	$(PY) scripts/sar_panel.py

sar-test: test
sar-build: build
sar-report: report
sar-panel: panel

.PHONY: test build report panel sar-test sar-build sar-report sar-panel
