#!/bin/bash
set -e

arq worker.WorkerSettings &
exec uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}