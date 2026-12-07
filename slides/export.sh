#!/bin/sh
# Export the slides to PDF with Chrome / Chromium in headless mode.
# macOS:  CHROME="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" sh export.sh
cd "$(dirname "$0")"
CHROME="${CHROME:-google-chrome}"
"$CHROME" --headless=new --disable-gpu --allow-file-access-from-files --virtual-time-budget=15000 \
  --no-pdf-header-footer --print-to-pdf="$PWD/Math412_project_team_Porta_Russo_Albert.pdf" "file://$PWD/deck/index.html"
