// Cloudflare Pages Function: GET /api/quote?t=MAHABANK.NS,AAPL
// Browsers can't call Yahoo Finance directly (no CORS), so the dashboard asks this same-origin endpoint, which
// fetches the latest price for each ticker server-side. Nothing is stored. Locked to you like the rest of the site
// when Cloudflare Access is on. Returns {"MAHABANK.NS": {"price": 96.4, "time": 1763480000}, ...}.
export async function onRequestGet({ request }) {
  const raw = new URL(request.url).searchParams.get("t") || "";
  const tickers = [...new Set(raw.split(",").map((t) => t.trim()).filter((t) => /^[\w.^&-]{1,20}$/.test(t)))].slice(0, 100);
  const out = {};
  await Promise.all(tickers.map(async (t) => {
    try {
      const res = await fetch(`https://query1.finance.yahoo.com/v8/finance/chart/${encodeURIComponent(t)}?range=1d&interval=1d`,
        { headers: { "User-Agent": "Mozilla/5.0" }, signal: AbortSignal.timeout(8000) });
      if (!res.ok) return;
      const m = (await res.json()).chart.result[0].meta;
      if (m.regularMarketPrice > 0) out[t] = { price: m.regularMarketPrice, time: m.regularMarketTime };
    } catch (_) { /* leave it out: the page falls back to the last close */ }
  }));
  return new Response(JSON.stringify(out), { headers: { "content-type": "application/json", "cache-control": "no-store" } });
}
