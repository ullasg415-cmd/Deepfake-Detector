# TruthLens AI project run instructions

Whenever I ask Copilot to run, start, or launch this project, use:

```text
python -m flask --app backend.app run --host 127.0.0.1 --port 5050
```

Do not use "Run Python File" on `app.py` or another individual Python file.
After the server starts, open `http://127.0.0.1:5050/` in Google Chrome.
Keep the Flask server running in the integrated terminal.
If the port is occupied or startup fails, report the actual error. Never kill unrelated processes automatically.
