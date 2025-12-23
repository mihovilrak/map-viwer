import { existsSync, rmSync, cpSync, readdirSync, statSync } from "fs";
import { join } from "path";

const docsDir = "docs";
const storybookStaticDir = "storybook-static";

// Helper to recursively copy files, handling locked directories
function copyRecursive(src, dest) {
  const stats = statSync(src);
  if (stats.isDirectory()) {
    if (!existsSync(dest)) {
      // Create directory if it doesn't exist
      try {
        cpSync(src, dest, { recursive: true });
      } catch (error) {
        // If directory exists, try to copy individual files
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
      // Directory exists, copy contents
      const entries = readdirSync(src);
      for (const entry of entries) {
        copyRecursive(join(src, entry), join(dest, entry));
      }
    }
  } else {
    // It's a file, copy it
    cpSync(src, dest, { force: true });
  }
}

if (existsSync(storybookStaticDir)) {
  // Try to remove docs directory, but continue if it's locked
  if (existsSync(docsDir)) {
    try {
      rmSync(docsDir, { recursive: true, force: true });
    } catch (error) {
      if (error.code !== "EBUSY") {
        throw error;
      }
      // If locked, just copy files over existing directory
      console.log("⚠ Docs directory is locked, copying files incrementally...");
    }
  }

  // Copy files
  copyRecursive(storybookStaticDir, docsDir);
  console.log(`✓ Copied ${storybookStaticDir} to ${docsDir}`);
} else {
  console.error(
    `✗ ${storybookStaticDir} directory not found. Run 'npm run build-storybook' first.`,
  );
  process.exit(1);
}

