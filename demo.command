#!/bin/zsh
# Double-click to start the demo (macOS). Needs results/main/ copied from Google Drive (see README.md).
cd "$(dirname "$0")"
R=results/main
[[ -f $R/psro_lh_s0_256.pt ]] || { echo "Missing $R/psro_lh_s0_256.pt: copy results/main from Google Drive (README.md)"; read; exit 1; }
args=(--ckpt $R/psro_lh_s0_256.pt)
[[ -f $R/baselines_s0_256.pt ]] && args+=(--baselines $R/baselines_s0_256.pt)
[[ -d $R/figures ]] && args+=(--figures $R/figures)
python3 app.py $args &
until curl -s -o /dev/null http://127.0.0.1:7860; do sleep 1; done   # wait for the server, then open the browser
open http://127.0.0.1:7860
wait
