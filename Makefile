.PHONY: install test smoke av2 bench all clean help

help:
	@echo "ScenarioKnowledgeGraph targets:"
	@echo "  install    Install dependencies"
	@echo "  test       Run test suite"
	@echo "  smoke      Run smoke test (200 scenarios)"
	@echo "  av2        Download 4,000 real scenarios and build the graph"
	@echo "  bench      Run the search benchmark on them"
	@echo "  all        Generate, extract, index, benchmark"
	@echo "  clean      Remove generated data"

install:
	pip install -q -e .

test:
	pytest tests/ -v

smoke:
	python -m skg.logs.generator --n 200 --out data/raw_smoke --seed 7
	python -m skg.extract.spark_job --in data/raw_smoke --out data/graph_smoke
	python -c "from skg.graph import MemoryGraphStore; from skg.graph.loader import load_graph_from_parquet; s = MemoryGraphStore(); load_graph_from_parquet(s, 'data/graph_smoke'); print(f'Smoke test: {s.stats()}')"

av2:
	python -m skg.logs.av2 --n 4000 --out data/av2
	python -m skg.extract.spark_job --in data/av2 --out data/av2_graph

bench:
	python scripts/benchmark_av2.py

all: install test smoke av2 bench
	@echo "All targets completed"

clean:
	rm -rf data/{raw,raw_smoke,graph,graph_smoke,index,models,results}/*.{parquet,pkl,npy,json}
	rm -rf build dist *.egg-info
