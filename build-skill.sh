#!/bin/sh
# Copy the scripts into the skill folder and zip it. Run after changing train.py, qrnet.mjs or index.html.
set -e
cd "$(dirname "$0")"
mkdir -p skills/qrnet/scripts dist
cp train.py qrnet.mjs index.html requirements.txt skills/qrnet/scripts/
rm -f dist/qrnet-skill.zip
(cd skills && zip -q -r -X ../dist/qrnet-skill.zip qrnet -x '*/__pycache__/*' '*.DS_Store')
unzip -l dist/qrnet-skill.zip
