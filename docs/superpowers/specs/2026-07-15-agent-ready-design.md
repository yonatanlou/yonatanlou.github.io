# Making the site agent-ready — design

Goal: make `yonatanlou.github.io` discoverable and consumable by AI agents and
LLM crawlers (ChatGPT, Claude, Perplexity, Gemini, etc.), following the
practices in [jlhernando.com](https://jlhernando.com/blog/make-static-site-agent-ready/)
and [joost.blog](https://joost.blog/agent-ready/).

## Constraint

The site is a static Eleventy build deployed to **GitHub Pages**. GitHub Pages
serves static files only — no custom HTTP headers and no request-time content
negotiation. So techniques that require an edge (HTTP `Link` headers,
`Accept: text/markdown` negotiation, MCP/WebMCP endpoints) are **out of scope**.
Everything below is achievable with static output.

## What we ship

1. **`/robots.txt`** (`public/robots.txt`) — explicit `Allow` for named AI agents
   (GPTBot, ClaudeBot, PerplexityBot, Google-Extended, CCBot, …), a
   `Content-Signal: ai-train=yes, search=yes, ai-input=yes` line, and a
   `Sitemap:` reference. Named-bot blocks repeat their own rules (they do not
   inherit from `User-agent: *`).

2. **`/llms.txt`** (`content/llms.txt.njk`) — llmstxt.org index: site summary,
   a bullet per post (title + description + absolute URL), key pages, and a link
   to `/llms-full.txt`.

3. **`/llms-full.txt`** (`content/llms-full.txt.njk`) — every post's raw
   Markdown (`page.rawInput`) concatenated newest-first.

4. **Per-post Markdown** (`content/blog/post-md.njk`) — for each post, a static
   `…/index.md` with clean, chrome-free source, advertised on the HTML page via
   `<link rel="alternate" type="text/markdown">`.

5. **JSON-LD structured data** (`_includes/structured-data.njk`, included in
   `base.njk`) — `BlogPosting` on posts; `WebSite` + `Person` (with `sameAs`,
   `jobTitle`, `worksFor`, `alumniOf`) elsewhere.

6. **Meta tags** (`base.njk`) — page-aware `<title>`, `author`, canonical URL,
   Open Graph, Twitter Card, and a sitewide `<link rel="describedby" href="/llms.txt">`.

7. **`_data/metadata.js`** — adds default OG `image`, `twitter` handle, and a
   `sameAs` social list reused by the JSON-LD.

## Incidental fix

The newest post's source file had a stray control character (`\003`) at the
start of its filename, producing a broken `%03` URL on the live site. Renamed to
a clean filename.

## Explicitly out of scope

HTTP `Link` headers, `Accept`-based content negotiation, `.well-known/skills.json`,
MCP/WebMCP, `entitymap.json` — either impossible on GitHub Pages or overkill for
a personal blog.
