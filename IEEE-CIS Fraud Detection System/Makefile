.PHONY: train train-tuned test api dashboard docker-up docker-down clean

## ── ML ──────────────────────────────────────────────────────────────
train:                          ## Train with default hyper-parameters
	python -m src.models.train

train-tuned:                    ## Train with Optuna hyper-parameter search
	python -m src.models.train --tune

## ── Serving ─────────────────────────────────────────────────────────
api:                            ## Start FastAPI dev server (auto-reload)
	uvicorn app.api:app --host 0.0.0.0 --port 8000 --reload

dashboard:                      ## Start Streamlit dashboard
	streamlit run app/dashboard.py

## ── Docker ──────────────────────────────────────────────────────────
docker-up:                      ## Build & start both containers
	docker compose up --build -d

docker-down:                    ## Stop containers
	docker compose down

## ── Quality ─────────────────────────────────────────────────────────
test:                           ## Run pytest (verbose, short traceback)
	python -m pytest tests/ -v --tb=short

clean:                          ## Remove __pycache__ and .pytest_cache
	python -c "import shutil, pathlib; [shutil.rmtree(p) for p in pathlib.Path('.').rglob('__pycache__') if p.is_dir()]"
	python -c "import shutil, pathlib; [shutil.rmtree(p) for p in pathlib.Path('.').rglob('.pytest_cache') if p.is_dir()]"
