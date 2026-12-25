.PHONY: install test train docker clean

install:
	python -m pip install -r requirements.txt

test:
	PYTHONPATH=src python -m pytest -q

train:
	PYTHONPATH=src python -m shopper_intent.cli --data data/online_shoppers_intention.csv --out metrics.json

docker:
	docker build -t shopper-intent .
	docker run --rm shopper-intent

clean:
	rm -rf .pytest_cache __pycache__ src/**/__pycache__ tests/__pycache__
