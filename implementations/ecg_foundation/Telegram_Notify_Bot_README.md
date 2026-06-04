# Telegram Notifier

A lightweight, general-purpose Telegram notification service for Linux. Forward events from any application, script, or process to a Telegram bot chat with minimal effort.

## Features

- **Multiple interfaces**: Python API, CLI tool, Bash integration, optional REST API
- **5 severity levels**: INFO, SUCCESS, WARNING, ERROR, CRITICAL
- **File attachments**: Send text files, logs, images, CSVs, PDFs
- **Reliable delivery**: Message queue, retry with exponential backoff, rate-limit compliance
- **Graceful degradation**: Queues messages when offline, transmits on reconnection
- **Systemd integration**: Auto-start, restart on failure, journal logging
- **Secure**: Never hardcodes secrets, config file permissions enforced

## Installation

```bash
# Install from source
pip install .

# With REST API support
pip install .[rest]
```

## Quick Start

### 1. Create a Telegram Bot

Talk to [@BotFather](https://t.me/BotFather) on Telegram to create a bot and get your token. Then get your chat ID by sending a message to the bot and visiting:

```
https://api.telegram.org/bot<YOUR_TOKEN>/getUpdates
```

### 2. Configure

```bash
mkdir -p ~/.config/telegram-notifier
```

Create `~/.config/telegram-notifier/config.yaml`:

```yaml
telegram:
  token: "YOUR_BOT_TOKEN"
  chat_id: "YOUR_CHAT_ID"

settings:
  retry_attempts: 5
  queue_enabled: true
  queue_directory: "~/.local/share/telegram-notifier"
```

Alternatively, use environment variables:

```bash
export TELEGRAM_BOT_TOKEN="YOUR_TOKEN"
export TELEGRAM_CHAT_ID="YOUR_CHAT_ID"
```

### 3. Send a Notification

**Python:**
```python
from telegram_notifier import notify

notify(level="INFO", app="my-app", message="Hello from Python!")
```

**CLI:**
```bash
notify-cli SUCCESS "Job completed successfully"
notify-cli ERROR "Benchmark failed" --app benchmark
notify-cli WARNING "Disk full" --file /var/log/syslog --caption "System log"
```

**Bash:**
```bash
notify-cli INFO "Backup finished"
```

## Python API

### notify

```python
notify(
    level: str = "INFO",       # INFO, SUCCESS, WARNING, ERROR, CRITICAL
    app: str = "default",      # Application name
    message: str = "",         # Message body
    config_path: str = None,   # Optional config path override
) -> bool
```

### notify_file

```python
notify_file(
    file_path: str,            # Path to file to attach
    level: str = "INFO",
    app: str = "default",
    message: str = "",
    caption: str = None,       # Caption for the file
    config_path: str = None,
) -> bool
```

### Notifier class

For advanced use (custom lifecycle):

```python
from telegram_notifier import Notifier

n = Notifier()
n.send(level="INFO", app="my-app", message="Hello")
n.shutdown()
```

## CLI Reference

```bash
notify-cli [-h] [--app APP] [--file FILE] [--caption CAPTION]
           [--config CONFIG]
           {INFO,SUCCESS,WARNING,ERROR,CRITICAL} [message]
```

## REST API

Start the REST server:

```bash
python -m telegram_notifier.rest
```

Send a notification:

```bash
curl -X POST http://127.0.0.1:5000/notify \
  -H "Content-Type: application/json" \
  -d '{"level": "INFO", "app": "audit", "message": "Validation complete"}'
```

## Systemd Service

```bash
mkdir -p ~/.config/systemd/user/
cp systemd/telegram-notifier.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now telegram-notifier.service
```

## Use Cases

### ML Training Progress
```python
for epoch in range(100):
    train()
    notify(level="INFO", app="trainer", message=f"Epoch {epoch} complete")
notify(level="SUCCESS", app="trainer", message="Training finished")
```

### Exception Handler
```python
try:
    run_pipeline()
except Exception as e:
    notify(level="ERROR", app="pipeline", message=str(e))
```

### Cron Job Completion
```bash
0 2 * * * /usr/bin/backup.sh && notify-cli SUCCESS "Backup complete"
```

## Testing

```bash
pip install pytest
pytest
```

## Configuration Priority

1. Environment variables (highest priority)
2. Config file (`~/.config/telegram-notifier/config.yaml`)
3. Default values (lowest priority)

## Message Format

Messages are sent as formatted Telegram messages:

```
<b>2026-06-01 18:45:00</b>
Host: fedora-a15
App: ecg-trainer
Level: SUCCESS

Training completed.
F1 = 0.9932
```

## License

MIT
