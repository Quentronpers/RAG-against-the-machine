export UV_CACHE_DIR = .uv_cache
SRC = src

.PHONY: install download run debug clean fclean re lint lint-strict

install:
	uv sync

VLLM_VERSION = 0.10.1

download:
	mkdir -p data/raw
	curl -L https://github.com/vllm-project/vllm/archive/refs/tags/v$(VLLM_VERSION).tar.gz | tar -xz -C data/raw

run:
	uv run python -m $(SRC) $(ARGS)

debug:
	uv run python -m pdb -m $(SRC) $(ARGS)

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name ".mypy_cache" -exec rm -rf {} +
	rm -rf $(UV_CACHE_DIR)

fclean: clean
	rm -rf .venv
	rm -f uv.lock

re: fclean install

lint:
	uv run flake8 $(SRC)
	uv run mypy --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs $(SRC)

lint-strict:
	uv run flake8 $(SRC)
	uv run mypy --strict $(SRC)