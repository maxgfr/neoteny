// Origin-private file system (OPFS) from the Worker, with synchronous access handles (SPEC §9.5).

const DIR = "poucet";

async function dir(): Promise<FileSystemDirectoryHandle> {
  const root = await navigator.storage.getDirectory();
  return root.getDirectoryHandle(DIR, { create: true });
}

export async function readFile(name: string): Promise<Uint8Array | null> {
  try {
    const h = await (await dir()).getFileHandle(name);
    const f = await h.getFile();
    return new Uint8Array(await f.arrayBuffer());
  } catch {
    return null;
  }
}

export async function writeFile(name: string, bytes: Uint8Array): Promise<void> {
  const h = await (await dir()).getFileHandle(name, { create: true });
  // Synchronous access handles exist in dedicated workers only, which is where this runs.
  const anyH = h as FileSystemFileHandle & {
    createSyncAccessHandle?: () => Promise<{
      truncate(n: number): void;
      write(b: Uint8Array, o: { at: number }): number;
      flush(): void;
      close(): void;
    }>;
  };
  if (anyH.createSyncAccessHandle) {
    const s = await anyH.createSyncAccessHandle();
    try {
      s.truncate(0);
      s.write(bytes, { at: 0 });
      s.flush();
    } finally {
      s.close();
    }
  } else {
    const w = await h.createWritable();
    await w.write(bytes as unknown as BufferSource);
    await w.close();
  }
}

export async function removeFile(name: string): Promise<void> {
  try {
    await (await dir()).removeEntry(name);
  } catch {
    /* absent */
  }
}

export async function sha256Hex(bytes: Uint8Array): Promise<string> {
  const d = await crypto.subtle.digest("SHA-256", bytes as unknown as BufferSource);
  return [...new Uint8Array(d)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

/** Download `url` once into OPFS as `name`, checking its SHA-256; later calls read the cache. */
export async function cachedDownload(
  url: string,
  name: string,
  sha256: string,
  bytes: number,
  onProgress: (loaded: number, total: number) => void,
): Promise<Uint8Array> {
  const cached = await readFile(name);
  if (cached && cached.length === bytes && (await sha256Hex(cached)) === sha256) {
    onProgress(bytes, bytes);
    return cached;
  }
  const res = await fetch(url);
  if (!res.ok || !res.body) throw new Error(`${url}: HTTP ${res.status}`);
  const total = Number(res.headers.get("content-length")) || bytes;
  const out = new Uint8Array(total);
  const reader = res.body.getReader();
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    out.set(value, loaded);
    loaded += value.length;
    onProgress(loaded, total);
  }
  const got = out.subarray(0, loaded);
  const h = await sha256Hex(got);
  if (h !== sha256) throw new Error(`${name}: sha256 ${h}, expected ${sha256}`);
  await writeFile(name, got);
  return got;
}
