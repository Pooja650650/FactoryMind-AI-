/**
 * Render the Mermaid diagrams embedded in docs/*.md to PNG files in docs/diagrams/.
 *
 * The Markdown files are the single source of truth: this script extracts the
 * fenced ```mermaid blocks from them, so the PNGs can never drift from the
 * diagrams reviewers read in the repository.
 *
 * Usage (from the project root):
 *   npm install @mermaid-js/mermaid-cli
 *   node docs/render_diagrams.mjs
 *
 * Rendering is fully local (headless Chromium via mermaid-cli). Nothing is
 * uploaded to any external diagram service.
 *
 * Note: the mermaid config disables `useMaxWidth`. Without it mermaid-cli
 * clamps every diagram to the 784px default viewport width and the text comes
 * out unreadably small.
 */

import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, writeFileSync, rmSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const DOCS = dirname(fileURLToPath(import.meta.url));
const ROOT = resolve(DOCS, "..");
const OUT_DIR = join(DOCS, "diagrams");
const TMP_DIR = join(OUT_DIR, ".tmp");

const TARGETS = [
  { source: "architecture.md", block: 0, output: "architecture.png", scale: 1 },
  // Scale 2: this flowchart is the narrowest of the three, so it benefits most
  // from the extra resolution when embedded in the README or a slide.
  { source: "workflow.md", block: 0, output: "workflow.png", scale: 2 },
  { source: "workflow.md", block: 1, output: "sequence.png", scale: 1 },
];

/** Extract the nth ```mermaid fenced block from a Markdown file. */
function extractMermaid(markdown, blockIndex) {
  const blocks = [...markdown.matchAll(/```mermaid\r?\n([\s\S]*?)```/g)].map((m) => m[1]);
  if (blocks.length <= blockIndex) {
    throw new Error(`mermaid block #${blockIndex} not found (file has ${blocks.length})`);
  }
  return blocks[blockIndex];
}

mkdirSync(OUT_DIR, { recursive: true });
mkdirSync(TMP_DIR, { recursive: true });

const configPath = join(TMP_DIR, "mermaid-config.json");
writeFileSync(
  configPath,
  JSON.stringify({
    theme: "base",
    flowchart: { useMaxWidth: false, htmlLabels: true },
    sequence: { useMaxWidth: false },
  }),
  "utf8", // must be UTF-8 without BOM, or mermaid-cli fails to parse the config
);

/**
 * Locate mermaid-cli's entry script and run it with the current Node binary.
 *
 * We deliberately do NOT shell out to the `mmdc`/`npx` wrapper: since Node 20,
 * spawning a `.cmd` file on Windows without `shell: true` fails with EINVAL,
 * and enabling the shell would mean quoting user paths. Resolving the JS entry
 * point and invoking it with `process.execPath` avoids the shell entirely and
 * behaves identically on Windows, macOS and Linux.
 */
function resolveMermaidCli() {
  // Walk up from the project root looking for an installed copy. A direct
  // filesystem search is used rather than require.resolve() because the
  // package's "exports" map blocks subpath access to its package.json.
  let dir = ROOT;
  for (let depth = 0; depth < 6; depth += 1) {
    const pkgDir = join(dir, "node_modules", "@mermaid-js", "mermaid-cli");
    const pkgJson = join(pkgDir, "package.json");

    if (existsSync(pkgJson)) {
      const { bin } = JSON.parse(readFileSync(pkgJson, "utf8"));
      const relative = typeof bin === "string" ? bin : bin?.mmdc;
      const candidates = [relative && join(pkgDir, relative), join(pkgDir, "src", "cli.js")];
      for (const candidate of candidates) {
        if (candidate && existsSync(candidate)) return candidate;
      }
    }

    const parent = dirname(dir);
    if (parent === dir) break;
    dir = parent;
  }

  // Last resort: let Node's own resolution try, in case of a custom layout.
  try {
    const require = createRequire(import.meta.url);
    return require.resolve("@mermaid-js/mermaid-cli/src/cli.js", { paths: [ROOT] });
  } catch {
    throw new Error(
      "@mermaid-js/mermaid-cli not found. Install it from the project root:\n" +
        "  npm install @mermaid-js/mermaid-cli",
    );
  }
}

const mermaidCli = resolveMermaidCli();
let failures = 0;

for (const target of TARGETS) {
  const outputPath = join(OUT_DIR, target.output);
  const tmpPath = join(TMP_DIR, `${target.output}.mmd`);

  try {
    const markdown = readFileSync(join(DOCS, target.source), "utf8");
    writeFileSync(tmpPath, extractMermaid(markdown, target.block), "utf8");

    execFileSync(
      process.execPath,
      [
        mermaidCli,
        "-i", tmpPath,
        "-o", outputPath,
        "-b", "white",
        "-s", String(target.scale),
        "-c", configPath,
        "-q",
      ],
      { cwd: ROOT, stdio: "inherit" },
    );

    console.log(`[ok] ${target.source} #${target.block} -> docs/diagrams/${target.output}`);
  } catch (error) {
    failures += 1;
    console.error(`[fail] ${target.output}: ${error.message}`);
  }
}

rmSync(TMP_DIR, { recursive: true, force: true });

if (failures > 0) {
  console.error(`\n${failures} diagram(s) failed to render.`);
  process.exit(1);
}
console.log("\nAll diagrams rendered to docs/diagrams/.");
