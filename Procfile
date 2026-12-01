web: python app/seed.py && gunicorn app.server:app --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 180
