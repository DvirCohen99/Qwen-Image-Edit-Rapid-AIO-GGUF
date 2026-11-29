const side = 256;
const clothes = 4;
let loading;

async function segmenter() {
  const base = '/garment-assets';
  const {FilesetResolver, ImageSegmenter} = await import(base + '/vision_bundle.mjs');
  return ImageSegmenter.createFromOptions(await FilesetResolver.forVisionTasks(base + '/wasm'), {
    baseOptions: {modelAssetPath: base + '/garment.tflite', delegate: 'CPU'},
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
  input.getContext('2d').drawImage(image, 0, 0, side, side);
  const result = model.segment(input);
  try {
    const mask = result.categoryMask;
    if (mask?.width !== side || mask.height !== side) throw new Error('Invalid garment map');
    return new Uint8Array(mask.getAsUint8Array());
  } finally {
    result.close();
  }
}

export function selectGarment(labels, x, y) {
  const start = Math.min(side - 1, Math.floor(y * side)) * side +
    Math.min(side - 1, Math.floor(x * side));
  if (labels[start] !== clothes) return null;

  const selected = new Uint8Array(labels.length);
  const queue = new Uint32Array(labels.length);
  queue[0] = start;
  selected[start] = 1;
  let end = 1;
  function add(index) {
    if (labels[index] !== clothes || selected[index]) return;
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
