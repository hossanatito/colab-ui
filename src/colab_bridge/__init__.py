"""GC-Labs: run Ollama on a Google Colab GPU and use it locally on Windows."""

__version__ = "0.1.0"
APP_TITLE = "GC-Labs"  # what people see: window, tray, shortcuts, notifications
APP_DIR = "GC-Labs"  # the data folder under %APPDATA%
LEGACY_APP_DIR = "ColabOllamaBridge"  # the data folder before the rename; moved on first start
# Internal identifier, kept across the rename so the stored API key (Credential Manager entry,
# DPAPI-protected file) still works for apps already set up with it.
APP_NAME = "ColabOllamaBridge"
