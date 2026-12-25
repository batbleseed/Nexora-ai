const fs = require('node:fs');
const path = require('node:path');

const base = (process.env.PAGES_BASE_URL || 'https://batbleseed.github.io/Nexora-ai').replace(/\/+$/, '');
const out = path.resolve('_site');
fs.mkdirSync(out, { recursive: true });
let html = fs.readFileSync('public/landing/index.html', 'utf8')
  .replace('href="/icon.svg"', 'href="./icon.svg"')
  .replace('<a href="/">Open web workspace</a>', '<a href="https://github.com/batbleseed/Nexora-ai/releases">Releases</a>')
  .replace('</head>', `  <link rel="canonical" href="${base}/">\n  <meta property="og:url" content="${base}/">\n</head>`);
fs.writeFileSync(path.join(out, 'index.html'), html);
fs.copyFileSync('public/landing/style.css', path.join(out, 'style.css'));
fs.copyFileSync('public/icon.svg', path.join(out, 'icon.svg'));
fs.writeFileSync(path.join(out, 'robots.txt'), `User-agent: *\nAllow: /\nSitemap: ${base}/sitemap.xml\n`);
fs.writeFileSync(path.join(out, 'sitemap.xml'), `<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9"><url><loc>${base}/</loc></url></urlset>\n`);
