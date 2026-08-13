.PHONY: demo-data train test lint api dashboard

demo-data:
	python scripts/generate_demo_data.py

train:
	python scripts/train.py

test:
	python -m pytest

lint:
	python -m ruff check .

api:
	python -m uvicorn app.main:app --reload

dashboard:
	python -m streamlit run dashboard/app.py
