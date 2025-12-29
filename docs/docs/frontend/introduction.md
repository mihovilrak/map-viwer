# Frontend Documentation

The frontend is built with React, TypeScript, and MapLibre GL JS.

## Component Documentation

Interactive component documentation is available via Ladle:

- [Ladle Component Explorer](/ladle/index.html) - Interactive component stories

import IframeEmbed from '@site/src/components/IframeEmbed';

<!-- markdownlint-disable MD033 -->
<IframeEmbed
  src="/ladle/index.html"
  title="Ladle Component Explorer"
  height="800px"
  linkText="Open in new tab"
/>
<!-- markdownlint-enable MD033 -->

## TypeScript API Reference

TypeScript API documentation is generated from source code:

- [TypeDoc API Reference](/docs/frontend/api-reference) - TypeScript API documentation

## Generated OpenAPI Client

A TypeScript client is generated from the backend OpenAPI specification:

- Location: `frontend/src/api-client/index.ts`
- Generated from: `http://localhost:8000/openapi.json`

## Development

```bash
cd frontend
npm install
npm run dev
```

## Building

```bash
npm run build
```

Output: `frontend/dist/`

## Testing

```bash
npm test
npm run test:coverage
```

## Story Development (Ladle)

```bash
npm run ladle
```

Stories are located in `frontend/src/**/*.stories.tsx`
