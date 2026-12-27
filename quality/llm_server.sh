#!/bin/bash
# Local llama-server for the yardstick, CPU only, this machine only. The CPU lock is taken by the client, the server is idle without requests.
exec "$LLAMA/llama-server" -m "$LLM" --host 127.0.0.1 --port 8091 -t ${T:-14} -tb ${TB:-16} -c 8192 -np 1 --swa-full --no-webui --poll 0
