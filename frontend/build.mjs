import { build } from "esbuild";
import { copyFileSync, mkdirSync } from "node:fs";
mkdirSync("dist", { recursive: true });
await build({
  entryPoints: ["src/main.tsx"], bundle: true, minify: true, outfile: "dist/app.js", jsx: "automatic",
  define: { "process.env.NODE_ENV": '"production"' }, loader: { ".css": "css" }, target: "es2020",
  legalComments: "linked",
});
copyFileSync("index.html", "dist/index.html");
console.log("Built dist/");
