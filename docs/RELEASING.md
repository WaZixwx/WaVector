# Releasing WaVector

WaVector is published to three places: **PyPI**, the **official MCP Registry**
and **Glama**. One tag drives all of them.

## The flow

```bash
# 1. bump the version in pyproject.toml AND server.json (they must agree)
#    pyproject.toml -> [project] version
#    server.json    -> "version" and packages[].version
# 2. update CHANGELOG.md
git add -A
git commit -m "chore: release v1.0.3"
git tag -a v1.0.3 -m "wavector 1.0.3"
git push origin main
git push origin v1.0.3
```

What happens next, without any further action:

| Target | How | Trigger |
|---|---|---|
| **PyPI** | `.github/workflows/publish.yml` builds and uploads the sdist + wheel (Trusted Publishing, no stored secret) | the `v*` tag |
| **MCP Registry** | `.github/workflows/publish-mcp-registry.yml` publishes `server.json` via GitHub Actions OIDC (no stored secret) | the `v*` tag |
| **GitHub Release** | create it from the tag so the tag has release notes | the `v*` tag |
| **Glama** | the claimed listing re-reads the repository and the README on its next crawl | automatic |

The registry job verifies the tag against `server.json`, verifies the pinned
`mcp-publisher` binary with its Sigstore bundle, waits for the PyPI upload to
be visible (the registry only lists a package that is already public), then
mints a short-lived publish token through OIDC and publishes.

## Why OIDC

The registry's publish token lives for **five minutes**. Authenticating
locally (`mcp-publisher login github`) stores a token that is therefore stale
by the next release, so every manual publish needs a fresh sign-in. The OIDC
job in CI avoids that: the workflow holds no secret at all, and the job can
only prove that the tagged commit belongs to this repository.

## Manual publish (when CI cannot run)

The registry can also be published by hand from a machine that can reach
`registry.modelcontextprotocol.io` **and** `github.com`:

```bash
mcp-publisher login github      # device-code flow, then Authorize in the browser
mcp-publisher publish            # reads ./server.json
```

The device-code flow needs `https://github.com/login/device`. On a network
where `github.com` is unreachable, route it through a proxy:

```bash
HTTPS_PROXY=http://127.0.0.1:7897 HTTP_PROXY=http://127.0.0.1:7897 mcp-publisher login github
```

Re-publishing a version that is already listed (same payload, still active)
needs `--skip-existing`; a changed payload under the same version must be
published as a new version.

## After the release

```bash
pip install wavector==1.0.3        # verify the artifact
wavector doctor                    # paths, embedding backend, store state
```
