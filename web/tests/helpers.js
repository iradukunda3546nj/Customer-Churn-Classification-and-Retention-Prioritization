import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

export const WEB_DIR = resolve(dirname(fileURLToPath(import.meta.url)), "..");
export const REPO_DIR = resolve(WEB_DIR, "..");

export const readJson = (path) => JSON.parse(readFileSync(resolve(WEB_DIR, path), "utf8"));
export const sha256 = (buf) => createHash("sha256").update(buf).digest("hex");
export const modelSpec = () => readJson("public/data/model.json");
