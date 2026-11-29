const side = 256;
const clothes = 4;
const isSkin = label => label === 2 || label === 3;
const assets = '/garment-assets';
let loading, positioning;

async function vision() {
  const bundle = await import(assets + '/vision_bundle.mjs');
  return {bundle, files: await bundle.FilesetResolver.forVisionTasks(assets + '/wasm')};
}

async function segmenter() {
  const {bundle, files} = await vision();
  return bundle.ImageSegmenter.createFromOptions(files, {
    baseOptions: {modelAssetPath: assets + '/garment.tflite', delegate: 'CPU'},
    runningMode: 'IMAGE',
    outputCategoryMask: true,
    outputConfidenceMasks: false,
  });
}

export async function recognizeGarments(image) {
  loading ??= segmenter().catch(error => {loading = null; throw error;});
  const model = await loading;
  const input = document.createElement('canvas');
  input.width = input.height = side;
  const context = input.getContext('2d', {willReadFrequently: true});
  context.drawImage(image, 0, 0, side, side);
  const result = model.segment(input);
  try {
    const mask = result.categoryMask;
    if (mask?.width !== side || mask.height !== side) throw new Error('Invalid garment map');
    return {labels: new Uint8Array(mask.getAsUint8Array()), pixels: context.getImageData(0, 0, side, side).data};
  } finally {
    result.close();
  }
}

export function selectGarment({labels, pixels}, x, y, target) {
  const start = Math.min(side - 1, Math.floor(y * side)) * side +
    Math.min(side - 1, Math.floor(x * side));
  // Background may be disconnected around a person reaching across the frame.
  if (target === 'background') {
    if (labels[start] !== 0) return null;
    return encodeMask(labels.map(label => label === 0 ? 1 : 0));
  }
  if (target === 'skin') return isSkin(labels[start]) ? skinRaster(labels) : null;
  const pickedClass = target === 'portrait' ? 3 : clothes;
  if (labels[start] !== pickedClass) return null;

  const selected = new Uint8Array(labels.length);
  const queue = new Uint32Array(labels.length);
  queue[0] = start;
  selected[start] = 1;
  let end = 1;
  function add(index) {
    if (labels[index] !== pickedClass || selected[index]) return;
    queue[end++] = index;
    selected[index] = 1;
  }
  for (let head = 0; head < end; head++) {
    const pixel = queue[head], column = pixel % side;
    if (column > 0) add(pixel - 1);
    if (column < side - 1) add(pixel + 1);
    if (pixel >= side) add(pixel - side);
    if (pixel < labels.length - side) add(pixel + side);
  }
  if (end < 24 || end > labels.length * .9) return null;
  if (target === 'portrait') return encodeMask(selected, 1);
  // Recover a narrow fringe only when it closely matches adjacent garment fibers.
  // Never expand into protected skin, hair, or another connected component.
  let first = 0;
  for (let ring = 0; ring < 3; ring++) {
    const limit = end;
    function extend(from, to) {
      if (selected[to] || ![0, 5].includes(labels[to])) return;
      const a = from * 4, b = to * 4;
      const dr = pixels[a] - pixels[b], dg = pixels[a + 1] - pixels[b + 1], db = pixels[a + 2] - pixels[b + 2];
      if (dr * dr + dg * dg + db * db > 43 ** 2) return;
      if (Math.abs(dr - dg) + Math.abs(dg - db) > 27) return;
      queue[end++] = to;
      selected[to] = 1;
    }
    for (let index = first; index < limit; index++) {
      const from = queue[index], column = from % side;
      if (column > 0) extend(from, from - 1);
      if (column < side - 1) extend(from, from + 1);
      if (from >= side) extend(from, from - side);
      if (from < labels.length - side) extend(from, from + side);
    }
    first = limit;
  }
  return encodeMask(selected);
}

export async function sourceSkinMask(blob) {
  const url = URL.createObjectURL(blob);
  try {
    const image = new Image();
    image.src = url;
    await image.decode();
    const {labels} = await recognizeGarments(image);
    return skinRaster(labels);
  } finally {
    URL.revokeObjectURL(url);
  }
}

function skinRaster(labels) {
  return encodeMask(labels.map(label => isSkin(label) ? 1 : 0), 1);
}

function encodeMask(selected, maxCoverage = .9) {
  const size = selected.reduce((total, pixel) => total + pixel, 0);
  if (size < 24 || size > selected.length * maxCoverage) return null;
  const mask = document.createElement('canvas');
  mask.width = mask.height = side;
  const context = mask.getContext('2d');
  const raster = context.createImageData(side, side);
  for (let pixel = 0; pixel < selected.length; pixel++) {
    const offset = pixel * 4;
    raster.data[offset] = raster.data[offset + 1] = raster.data[offset + 2] = selected[pixel] * 255;
    raster.data[offset + 3] = 255;
  }
  context.putImageData(raster, 0, 0);
  return mask.toDataURL('image/png').split(',')[1];
}

export async function garmentOverlay(encoded) {
  const image = new Image();
  image.src = 'data:image/png;base64,' + encoded;
  await image.decode();
  const overlay = document.createElement('canvas');
  overlay.width = overlay.height = side;
  const context = overlay.getContext('2d');
  context.drawImage(image, 0, 0);
  const pixels = context.getImageData(0, 0, side, side);
  for (let offset = 0; offset < pixels.data.length; offset += 4) {
    pixels.data[offset + 3] = pixels.data[offset] ? 100 : 0;
    pixels.data[offset] = 177;
    pixels.data[offset + 1] = 244;
    pixels.data[offset + 2] = 110;
  }
  context.putImageData(pixels, 0, 0);
  return overlay;
}


async function poseLandmarker() {
  const {bundle, files} = await vision();
  return bundle.PoseLandmarker.createFromOptions(files, {
    baseOptions: {modelAssetPath: assets + '/pose.task', delegate: 'CPU'},
    runningMode: 'IMAGE',
    numPoses: 1,
  });
}

export async function assessPose(source, output) {
  positioning ??= poseLandmarker().catch(error => {positioning = null; throw error;});
  const detector = await positioning;
  const urls = [source, output].map(blob => URL.createObjectURL(blob));
  try {
    const poses = [];
    for (const url of urls) {
      const image = new Image();
      image.src = url;
      await image.decode();
      poses.push(detector.detect(image).landmarks[0]);
    }
    const [before, after] = poses;
    if (!before || !after) return before ? 'pose_uncertain' : null;
    const indices = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28];
    let drift = 0;
    for (const index of indices) {
      const first = before[index], next = after[index];
      if (first.visibility < .65 || next.visibility < .65) continue;
      if (Math.hypot(first.x - next.x, first.y - next.y) > .065) drift++;
    }
    return drift >= 3 ? 'pose_drift' : null;
  } finally {
    urls.forEach(url => URL.revokeObjectURL(url));
  }
}
