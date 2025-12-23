import { existsSync, rmSync, cpSync, readdirSync, statSync } from "fs";
import { join } from "path";

const docsDir = "docs";
const storybookStaticDir = "storybook-static";

function copyRecursive(src, dest) {
  const stats = statSync(src);
  if (stats.isDirectory()) {
    if (!existsSync(dest)) {
      try {
        cpSync(src, dest, { recursive: true });
      } catch (error) {
        if (error.code === "EEXIST" || error.code === "EBUSY") {
          const entries = readdirSync(src);
          for (const entry of entries) {
            copyRecursive(join(src, entry), join(dest, entry));
          }
        } else {
          throw error;
        }
      }
    } else {
      const entries = readdirSync(src);
      for (const entry of entries) {
        copyRecursive(join(src, entry), join(dest, entry));
      }
    }
  } else {
    cpSync(src, dest, { force: true });
  }
}

if (existsSync(storybookStaticDir)) {
  if (existsSync(docsDir)) {
    try {
      rmSync(docsDir, { recursive: true, force: true });
    } catch (error) {
      if (error.code !== "EBUSY") {
        throw error;
      }
      console.log("⚠ Docs directory is locked, copying files incrementally...");
    }
  }

  copyRecursive(storybookStaticDir, docsDir);
  console.log(`✓ Copied ${storybookStaticDir} to ${docsDir}`);
} else {
  console.error(
    `✗ ${storybookStaticDir} directory not found. Run 'npm run build-storybook' first.`,
  );
  // eslint-disable-next-line no-undef
  process.exit(1);
}
