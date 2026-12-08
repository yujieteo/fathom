.PHONY: all build app test bench-scale eval-pareto eval-ir eval report clean

all: app

build:
	cd engine && cargo build --release
	cd mac && swift build -c release

app:
	./mac/scripts/bundle_app.sh

test:
	cd engine && cargo test --release

bench-scale: build
	mkdir -p evals/results
	./engine/target/release/fathom bench-scale \
		--sizes 10000,100000,500000,1000000 \
		--queries 60 \
		--output-json evals/results/scale_bench.json

eval-pareto: build
	cd runtime && uv sync && uv run python ../evals/run_pareto.py

eval-ir: build
	cd runtime && uv sync && uv run python ../evals/run_evals.py

report:
	cd runtime && uv run python ../evals/generate_report.py

eval: test bench-scale eval-pareto eval-ir report

clean:
	rm -rf engine/target mac/.build build
