const ready = new Promise((resolve, reject) => {
  const request = indexedDB.open('qwen-photo-studio', 1);
  request.onupgradeneeded = () => request.result.createObjectStore('edits', {keyPath: 'id'});
  request.onsuccess = () => resolve(request.result);
  request.onerror = () => reject(request.error);
});
async function pack(blob) {
  return {type: blob.type, bytes: await blob.arrayBuffer()};
}
function unpack(saved) {
  return saved instanceof Blob ? saved : new Blob([saved.bytes], {type: saved.type});
}
export async function database(method, value) {
  const db = await ready;
  if (method === 'put') {
    value = {...value, files: await Promise.all(value.files.map(async f => ({...f, blob: await pack(f.blob)}))),
      outputs: await Promise.all((value.outputs || []).map(pack))};
  }
  return new Promise((resolve, reject) => {
    const tx = db.transaction('edits', ['get','getAll'].includes(method) ? 'readonly' : 'readwrite');
    const store = tx.objectStore('edits');
    if (method === 'getAll') {
      const rows = [];
      const cursor = store.openCursor();
      cursor.onsuccess = () => {
        if (!cursor.result) return;
        const {id, options, status, created} = cursor.result.value;
        rows.push({id,options,status,created});
        cursor.result.continue();
      };
      tx.oncomplete = () => resolve(rows);
    } else {
      const request = store[method](value);
      tx.oncomplete = () => {
        const row = request.result;
        if (method !== 'get' || !row) {resolve(row);return;}
        resolve({...row,files:row.files.map(f=>({...f,blob:unpack(f.blob)})),outputs:(row.outputs||[]).map(unpack)});
      };
    }
    tx.onabort = tx.onerror = () => reject(tx.error || new Error('השמירה במכשיר נכשלה'));
  });
}
