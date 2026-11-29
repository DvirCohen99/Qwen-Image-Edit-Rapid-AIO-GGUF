#!/usr/bin/env bash
set -euo pipefail
destination="${1:?Specify an asset directory}"
mkdir -p "$destination"
archive="$(mktemp)"
trap 'rm -f "$archive"' EXIT
curl -fsSL --retry 2 --max-time 90 \
  https://registry.npmjs.org/@mediapipe/tasks-vision/-/tasks-vision-0.10.21.tgz -o "$archive"
tar -xzf "$archive" -C "$destination" --strip-components=1 package/vision_bundle.mjs package/wasm
curl -fsSL --retry 2 --max-time 90 \
  https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/1/selfie_multiclass_256x256.tflite \
  -o "$destination/garment.tflite"
printf '%s  %s\n' c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0 \
  "$destination/garment.tflite" | sha256sum --check --status
curl -fsSL --retry 2 --max-time 90 \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task \
  -o "$destination/pose.task"
