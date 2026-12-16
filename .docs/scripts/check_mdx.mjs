// Compile generated recipe pages with MDX 3 and the remark plugins the docs use,
// so a page that would break the docs build fails here first.
//
// Usage: node .docs/scripts/check_mdx.mjs <file-or-dir> [...]
// Directories are searched for .mdx files. Also checks that every /img/recipes/... image the
// page references exists under <dir>/static when the input dir uses the docs layout.

import { compile } from "@mdx-js/mdx";
import remarkDirective from "remark-directive";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import { existsSync, readFileSync, readdirSync, statSync } from "node:fs";
import path from "node:path";

function collect(target, out) {
  const st = statSync(target);
  if (st.isDirectory()) {
    for (const name of readdirSync(target).sort()) {
      if (name === "node_modules") continue;
      collect(path.join(target, name), out);
    }
  } else if (target.endsWith(".mdx")) {
    out.push(target);
  }
  return out;
}

function staticRootFor(file) {
  // <root>/docs/<section>/recipes/<slug>.mdx -> <root>/static
  const parts = path.resolve(file).split(path.sep);
  const i = parts.lastIndexOf("docs");
  if (i < 0) return null;
  const candidate = path.join(parts.slice(0, i).join(path.sep) || path.sep, "static");
  return existsSync(candidate) ? candidate : null;
}

const args = process.argv.slice(2);
if (args.length === 0) {
  console.error("usage: node check_mdx.mjs <file-or-dir> [...]");
  process.exit(2);
}
const files = args.flatMap((a) => collect(a, []));
if (files.length === 0) {
  console.error("no .mdx files found");
  process.exit(2);
}

let failed = 0;
for (const file of files) {
  const source = readFileSync(file, "utf8");
  const problems = [];
  try {
    // Frontmatter is stripped by Docusaurus before MDX sees the file.
    const body = source.replace(/^---\n[\s\S]*?\n---\n/, (m) => "\n".repeat(m.split("\n").length - 1));
    await compile(body, { remarkPlugins: [remarkGfm, remarkMath, remarkDirective] });
  } catch (err) {
    const where = err.place?.start ?? err.place ?? err.position?.start;
    const line = where?.line ?? err.line ?? "?";
    problems.push(`line ${line}: ${err.reason ?? err.message}`);
  }
  const staticRoot = staticRootFor(file);
  if (staticRoot) {
    for (const m of source.matchAll(/\/img\/recipes\/[^\s)"']+/g)) {
      if (!existsSync(path.join(staticRoot, m[0]))) problems.push(`missing image ${m[0]}`);
    }
  }
  if (problems.length) {
    failed += 1;
    console.log(`FAIL ${file}`);
    for (const p of problems) console.log(`  ${p}`);
  } else {
    console.log(`ok   ${file}`);
  }
}
console.log(`\n${files.length - failed}/${files.length} pages compile`);
process.exit(failed ? 1 : 0);
