import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "KaçKatman — Bu model GPU'ma sığar mı?",
  description:
    "GGUF dosyanı sürükle-bırak: tarayıcıda, hiçbir yere yüklenmeden başlığı okunur; GPU'na göre önerilen --n-gpu-layers ve llama-server komutu hesaplanır.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="tr" className="h-full antialiased">
      <body className="min-h-full flex flex-col">{children}</body>
    </html>
  );
}
