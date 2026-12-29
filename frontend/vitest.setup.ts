// Load the design-system tokens from theme.css into the happy-dom document so
// runtime token reads (lib/tokens.ts) behave like they do in the browser.
import fs from "node:fs";
import path from "node:path";

const css = fs.readFileSync(path.resolve(__dirname, "src/theme.css"), "utf8");
const re = /(--[\w-]+)\s*:\s*([^;]+);/g;
let match: RegExpExecArray | null;
while ((match = re.exec(css))) {
  document.documentElement.style.setProperty(match[1], match[2].trim());
}
