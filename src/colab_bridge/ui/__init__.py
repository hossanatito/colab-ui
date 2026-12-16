"""The Gradio dashboard.

Gradio and huggingface_hub phone home by default (usage analytics, version
checks). This is a private local app: switch all of that off before Gradio is
imported.
"""

import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("DO_NOT_TRACK", "1")
