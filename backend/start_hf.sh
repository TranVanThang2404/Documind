#!/bin/bash
set -e

redis-server --daemonize yes
arq worker.WorkerSettings &
exec uvicorn main:app --host 0.0.0.0 --port 7860