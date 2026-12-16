import type { NextConfig } from "next";

const apiProxyTarget =
  process.env.API_PROXY_TARGET ||
  process.env.PBS_API_PROXY_TARGET ||
  "http://127.0.0.1:8000";

const nextConfig: NextConfig = {
  output: "standalone",
  async rewrites() {
    // When NEXT_PUBLIC_API_BASE is set, the browser calls the API directly.
    // Otherwise proxy through Next.js (local dev default) to keep same-origin
    // cookies/auth working across localhost/127.0.0.1.
    if (process.env.NEXT_PUBLIC_API_BASE) return [];
    return [
      { source: "/v1/:path*", destination: `${apiProxyTarget}/v1/:path*` },
      { source: "/healthz", destination: `${apiProxyTarget}/healthz` },
      { source: "/readyz", destination: `${apiProxyTarget}/readyz` },
      { source: "/docs", destination: `${apiProxyTarget}/docs` },
      { source: "/docs/:path*", destination: `${apiProxyTarget}/docs/:path*` },
      { source: "/openapi.json", destination: `${apiProxyTarget}/openapi.json` },
    ];
  },
};

export default nextConfig;
