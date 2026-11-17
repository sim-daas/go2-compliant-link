#!/usr/bin/env bash
# Fetch the Go2 flat-terrain velocity policy that ships with Isaac Sim 6.1 (PhysX variant).
# Weights are not committed; they are verified against the SHA-256 pinned in Isaac Sim's own policy spec.
set -euo pipefail
BASE=https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.1/Isaac/Samples/Policies/go2
SHA=984c802b8acd68c3199605ff36603f91ac9f3192eb1ebcfd80b0e764831abe0f
DEST="$(dirname "$0")/../../third_party/go2_policy"
mkdir -p "$DEST"
for f in physx_policy.pt physx_env.yaml go2_physx_IO_descriptors.yaml; do
  [ -f "$DEST/$f" ] || curl -fsSL -o "$DEST/$f" "$BASE/$f"
done
echo "$SHA  $DEST/physx_policy.pt" | sha256sum -c -
