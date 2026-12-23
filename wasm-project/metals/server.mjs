// A local server for one editable preset, kept outside Jacket's web output.
import express from "express";
import { randomUUID } from "node:crypto";
import { readFile, rename, unlink, writeFile } from "node:fs/promises";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const project = dirname(fileURLToPath(import.meta.url));
const site = join(project, "target/out/web/debug");

// Match the float32 controls in examples/metals/materials.jai.
function validMaterial(m) {
  const within = (x, min, max) =>
    Number.isFinite(x) &&
    Math.fround(x) >= Math.fround(min) &&
    Math.fround(x) <= Math.fround(max);
  const rgb = (c) =>
    Array.isArray(c) && c.length === 3 && c.every((x) => within(x, 0, 1));
  return (
    m &&
    Object.keys(m).length === 7 &&
    rgb(m.baseColor) &&
    rgb(m.scratchColor) &&
    within(m.scratchScale, 5, 80) &&
    within(m.scratchWidth, 0, 0.15) &&
    within(m.specularStrength, 0, 2) &&
    within(m.shininess, 2, 128) &&
    within(m.normalStrength, 0, 0.01)
  );
}

export function metalsApp(directory = project) {
  const app = express();
  const file = join(directory, "material.json");
  app.disable("etag");
  app.get("/material.json", async (_req, res) => {
    res.set("Cache-Control", "no-store");
    try {
      res.type("application/json").send(await readFile(file));
    } catch (err) {
      res.sendStatus(err.code === "ENOENT" ? 204 : 500);
    }
  });

  const json = express.raw({
    type: "application/json",
    limit: "16kb",
    inflate: false,
  });
  app.post("/material.json", json, async (req, res) => {
    if (!req.is("application/json")) return res.sendStatus(415);
    try {
      const text = new TextDecoder("utf-8", { fatal: true }).decode(req.body);
      if (!validMaterial(JSON.parse(text))) return res.sendStatus(422);
    } catch {
      return res.sendStatus(400);
    }

    // Readers always get a complete version, even during an overlapping save.
    const temp = file + "." + randomUUID() + ".tmp";
    try {
      await writeFile(temp, req.body, { flag: "wx" });
      await rename(temp, file);
      res.sendStatus(204);
    } catch {
      await unlink(temp).catch(() => {});
      res.sendStatus(500);
    }
    console.log("Saved material.json");
  });
  app.use(express.static(site));
  app.use((err, _req, res, _next) => res.sendStatus(err.status ?? 500));
  return app;
}

if (
  process.argv[1] &&
  import.meta.url === pathToFileURL(process.argv[1]).href
) {
  const server = metalsApp().listen(
    Number(process.env.PORT ?? 8085),
    "127.0.0.1",
    () => {
      console.log("Metals at http://127.0.0.1:" + server.address().port);
    },
  );
}
