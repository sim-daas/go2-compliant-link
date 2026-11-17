#!/usr/bin/env bash
# Fetch only the Unitree Go2 model from MuJoCo Menagerie, pinned to a commit.
# Partial clone + sparse checkout: Menagerie is large and we need one folder.
set -euo pipefail
PIN=370c43965323c0944b433b202aac5058b5f907a9
DEST="$(dirname "$0")/../../third_party/mujoco_menagerie"
if [ ! -d "$DEST/.git" ]; then
  git clone -q --filter=blob:none --no-checkout \
      https://github.com/google-deepmind/mujoco_menagerie.git "$DEST"
fi
git -C "$DEST" sparse-checkout set unitree_go2
git -C "$DEST" checkout -q "$PIN"
echo "Go2 model ready: $DEST/unitree_go2/scene.xml"
