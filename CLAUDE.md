# CLAUDE.md

Personal site & blog for Yonatan Lourie — `https://yonatanlou.github.io`.

## Stack & deploy

- **Eleventy (11ty) v3** static site generator, ES modules (`"type": "module"`).
- Deployed to **GitHub Pages** via `.github/workflows/gh-pages.yml` (`peaceiris/actions-gh-pages`), which runs `npm run build-ghpages` on push to `main`. PRs build but do not deploy.
- **Static hosting only**: no custom HTTP headers, no request-time content negotiation, no server/edge. Anything requiring those is out of scope here.
- `netlify.toml` / `vercel.json` exist but are not the live pipeline.

## Commands

```bash
npm install
npx @11ty/eleventy --serve   # local dev at http://localhost:8080
npm run build                # build to _site/  (add ELEVENTY_RUN_MODE=build to drop drafts)
```

## Layout

- `content/` — all pages & posts (Eleventy `input` dir). Posts live in `content/blog/**`, each a Markdown file with `title`/`description`/`date` frontmatter; `content/blog/blog.11tydata.js` tags them `posts` and applies `layouts/post.njk`.
- `_includes/layouts/` — `base.njk` (the HTML shell / `<head>`), `home.njk`, `post.njk`.
- `_includes/` — shared partials (e.g. `structured-data.njk`, `postslist.njk`).
- `_data/metadata.js` — site-wide metadata (title, url, author, social `sameAs`, OG image, twitter handle). `_config/filters.js` — custom filters (`readableDate`, `htmlDateString`, `filterTagList`, …).
- `public/` — static assets copied to site root (CSS, `robots.txt`); `content/img/` → `/img`.
- Output goes to `_site/` (gitignored). Never commit `_site/` or `.cache/`.

## Conventions

- Match existing style; keep files small. Comments only when necessary.
- Nunjucks auto-escapes `{{ }}` — use `| safe` when emitting raw Markdown/HTML (e.g. `post.rawInput`).
- Build absolute URLs with `{{ page.url | htmlBaseUrl(metadata.url) }}`.
- Templates that should not appear in collections/sitemap set `eleventyExcludeFromCollections: true`.

## Agent-facing / AI-crawler features

This site is deliberately optimized for AI agents and LLM crawlers (design doc: `docs/superpowers/specs/2026-07-15-agent-ready-design.md`). When adding or changing content, keep these in sync:

- **`public/robots.txt`** — allows named AI agents (GPTBot, ClaudeBot, PerplexityBot, Google-Extended, CCBot, …) with a `Content-Signal: ai-train=yes, search=yes, ai-input=yes` per block, plus the `Sitemap:` line. Named-bot blocks must repeat their own rules (no inheritance from `*`).
- **`content/llms.txt.njk` → `/llms.txt`** — llmstxt.org index: one bullet per post (title + description + absolute URL) and key pages. Auto-generated from `collections.posts`, so new posts appear automatically as long as they have a `description`.
- **`content/llms-full.txt.njk` → `/llms-full.txt`** — every post's raw Markdown (`post.rawInput`) concatenated, newest first.
- **`content/blog/post-md.njk`** — paginates `collections.posts` to emit a clean `<post-url>index.md` for every post, advertised on the HTML page via `<link rel="alternate" type="text/markdown">`.
- **`_includes/structured-data.njk`** — JSON-LD included from `base.njk`: `BlogPosting` on post pages, `WebSite` + `Person` elsewhere. Values are emitted with `| dump` for valid JSON.
- **`base.njk` `<head>`** — page-aware `<title>`, `author`, canonical, Open Graph, Twitter Card, and sitewide `<link rel="describedby" href="/llms.txt">`.

**Every new post needs a `description` in its frontmatter** — it feeds `llms.txt`, the meta description, OG/Twitter, and JSON-LD. Post source filenames must be clean ASCII (a stray control char once produced a broken `%03` URL).

After changing any of the above, rebuild and sanity-check that `/robots.txt`, `/llms.txt`, `/llms-full.txt`, and the per-post `index.md` files are generated and that JSON-LD parses as valid JSON.
