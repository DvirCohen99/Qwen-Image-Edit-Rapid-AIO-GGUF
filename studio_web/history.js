const ready = new Promise((resolve, reject) => {
  const request = indexedDB.open('qwen-photo-studio', 1);
  request.onupgradeneeded = () => request.result.createObjectStore('edits', {keyPath: 'id'});
  request.onsuccess = () => resolve(request.result);
  request.onerror = () => reject(request.error);
});
export async function database(method, ...args) {
  const db = await ready;
  return new Promise((resolve, reject) => {
    const tx = db.transaction('edits', method === 'get' || method === 'getAll' ? 'readonly' : 'readwrite');
    const request = tx.objectStore('edits')[method](...args);
    tx.oncomplete = () => resolve(request.result);
    tx.onabort = tx.onerror = () => reject(tx.error || request.error);
  });
}
