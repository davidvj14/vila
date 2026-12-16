// The CAD kernel, off the page's thread: the same wasm module as the app,
// loaded again in this worker. The page sends construction trees as bytes
// and gets meshes back (see src/cad_wire.rs).
import init, { cad_worker } from "./vila.js";

const ready = init();

self.onmessage = async (event) => {
  await ready;
  try {
    const result = cad_worker(event.data);
    self.postMessage(result, [result.buffer]);
  } catch (e) {
    // A panic leaves the module unusable: say so, and the page starts a new worker.
    self.postMessage(String(e));
    self.close();
  }
};
