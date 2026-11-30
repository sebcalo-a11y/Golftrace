const PARTS = [
  "/downloads/mac-apple-silicon-00.part",
  "/downloads/mac-apple-silicon-01.part",
  "/downloads/mac-apple-silicon-02.part",
  "/downloads/mac-apple-silicon-03.part",
  "/downloads/mac-apple-silicon-04.part",
  "/downloads/mac-apple-silicon-05.part",
  "/downloads/mac-apple-silicon-06.part",
  "/downloads/mac-apple-silicon-07.part",
];
const ZIP_SIZE = 97062361;
const DOWNLOAD_HEADERS = {
  "Content-Type": "application/zip",
  "Content-Disposition": 'attachment; filename="Fairway-macOS-Apple-Silicon.zip"',
  "Content-Length": String(ZIP_SIZE),
  "Cache-Control": "public, max-age=3600",
  "X-Fairway-Download-Build": "2026-11-30-full-flight-track",
  "X-Content-Type-Options": "nosniff",
};

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.pathname === "/download/mac") {
      if (request.method !== "GET" && request.method !== "HEAD") {
        return new Response("Method not allowed", { status: 405, headers: { Allow: "GET, HEAD" } });
      }
      if (request.method === "HEAD") return new Response(null, { headers: DOWNLOAD_HEADERS });

      let partIndex = 0;
      let reader = null;
      const body = new ReadableStream({
        async pull(controller) {
          try {
            while (!reader && partIndex < PARTS.length) {
              const asset = await env.ASSETS.fetch(new Request(new URL(PARTS[partIndex++], url.origin)));
              if (!asset.ok || !asset.body) throw new Error("An installer part is missing.");
              reader = asset.body.getReader();
            }
            if (!reader) {
              controller.close();
              return;
            }
            const { done, value } = await reader.read();
            if (done) {
              reader = null;
              return;
            }
            controller.enqueue(value);
          } catch (error) {
            controller.error(error);
          }
        },
        async cancel() {
          if (reader) await reader.cancel();
        },
      });
      return new Response(body, { headers: DOWNLOAD_HEADERS });
    }
    return env.ASSETS.fetch(request);
  },
};
