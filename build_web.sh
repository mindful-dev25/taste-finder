#!/bin/sh
# Builds the React app in a short temp folder (Windows tools fail on very long paths) and copies the result back.
set -e; W="${1:-/tmp/taste-web}"; mkdir -p "$W"; rm -rf "$W/src"; cp -r frontend/src frontend/*.json frontend/index.html frontend/vite.config.ts "$W/"
(cd "$W" && { [ -d node_modules ] || npm ci --no-audit --no-fund; } && npm run build); rm -rf frontend/dist; cp -r "$W/dist" frontend/dist
