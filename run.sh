#!/usr/bin/env bash
# Запуск бота с авто-перезапуском (Linux / VPS). Использовать внутри tmux.
cd "$(dirname "$0")"
source .venv/bin/activate
while true; do
  python -m bot.main 2>&1 | tee -a bot.log
  echo "Бот упал, перезапуск через 2 с..."; sleep 2
done
