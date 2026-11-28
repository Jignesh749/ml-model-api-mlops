train:
	python -m training.train
serve:
	uvicorn app.main:app --reload
test:
	pytest -q
drift:
	python -m monitoring.drift
docker:
	docker build -t churn-api . && docker run -p 8000:8000 churn-api
