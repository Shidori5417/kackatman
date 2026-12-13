import type { NextConfig } from "next";

// Statik export: sunucu yok, dosya hiçbir yere yüklenmez. Alt dizinde
// (örn. GitHub Pages) yayınlamak için NEXT_PUBLIC_BASE_PATH=/kackatman verin.
const basePath = process.env.NEXT_PUBLIC_BASE_PATH ?? "";

const nextConfig: NextConfig = {
  output: "export",
  basePath,
  images: { unoptimized: true },
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;
