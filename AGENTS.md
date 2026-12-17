# Skope API Agent Guide

Skope API is a FastAPI service for dataset metadata, COG raster tiles, and asynchronous time-series extraction and analysis. Application code lives under `timeseries/app/`.

## Working Conventions

- Use the root Make targets; tests and services run through Docker Compose.
- The API serves the dataset releases pinned in `deploy/releases/<environment>.yml` (`docs/specs/release-consumption-v1.md`). At startup it checks each pinned release and composes its registry from their `overview.yml` files; any failed check stops the API.
- The pin's `release_root` is mounted read-only at `/releases` in both the API and TiTiler containers; the Makefile reads it from the pin. A timestep resolves to its COG and band through the release's time-to-band rule (`timeseries/app/vendor/timeaxis.py`, a copy of the release build's).
- Keep TiTiler internal. Public raster requests must pass through the API so identifiers are validated and storage paths remain private.
- Extraction is asynchronous: clients submit, poll status, then analyze. Results expire 24 hours from acceptance; idempotency tombstones remain for another 24 hours while transient Redis survives. See `docs/specs/recoverable-extraction-jobs-v1.md`.
- `base_series` is internal job state used by analysis and must never appear in status responses.
- Keep service logs on standard output and standard error for Docker-managed collection.
- `comses/infrastructure` owns host provisioning. `skope-terraform` is retired.

## Validation And Deployment

Run `make test` for the isolated pytest suite. Render Compose changes for `dev`, `staging`, and `prod` with `make config ENVIRONMENT=<environment>`.

Deploy only through `make deploy-dev`, `make deploy-staging`, or `make deploy-production`. Do not restore `./configure`, `config.mk`, or generated root Compose files.

### Production release standard

Keep production configuration in the repository. Apply the same release
standard to configuration changes and code changes. Review and merge the change
to the default branch, select the tested and scanned CI runtime bundle for that
commit, and verify the staging image from that bundle on staging. Obtain explicit
approval for that specific production deployment before deploying the matching
production image through the [deployment runbook](timeseries/app/README.md#deploy).

### Temporary staging tests

Use temporary runtime overrides only for staging tests. Record the override
values and test results. Restore the previous settings when the experiment
ends, or commit the intended staging settings and deploy a CI-built staging
image before retiring the override.

## Coordinated SKOPE releases

Follow the [shared release sequence](https://github.com/openskope/openskope.github.io/blob/main/AGENTS.md#coordinated-skope-releases) and use its release record.

- Before merging the candidate, update the API's `CITATION.cff` with the
  agreed version, publication date, and GitHub release URL. Preserve existing
  authors and include Manuela Vanegas Ferro (`0000-0002-9165-0783`). Validate
  against the CFF schema. Use an API concept DOI or a verified API version DOI.
  Give the UI maintainer the exact API commit to pin and flag any breaking
  API or dataset metadata changes before staging.
- Select a successful, scanned runtime bundle from default-branch CI for the
  merged API commit, and record its run, attempt, image IDs, and staging and
  production dataset release IDs. Verify any new dataset pins in full. Use the
  environment-specific selectors from that same bundle for staging and
  production through `DEPLOY_IMAGES`. Follow the
  [deployment runbook](timeseries/app/README.md#deploy) and retain the previous
  known-good bundle, commit, and dataset pins for rollback.
- Verify the paired UI/API in staging before production promotion. Use the
  public API `/version` and the UI footer to verify the intended SHAs in both
  environments. Check health, metadata, a representative tile, and a small
  extraction through submission and polling. For incompatible changes, plan
  the deployment as one cutover and roll back the pair if either fails.
- Give the release owner the verified production API SHA and dataset release
  identities for the release notes. Keep the software tag distinct from the
  immutable dataset release IDs. Tag the recorded SHA after production
  verification, release sign-off, and publication authorization.

## Git And Decisions

- Use Conventional Commit messages and keep commits logically scoped. Treat the diff as the record of what changed; commit bodies should capture why and any non-obvious decisions.
- Do not create commits unless the user explicitly asks.
- Use scopes only for established repository areas.
- For non-trivial changes, use concise lowercase `-` bullets for rationale, tradeoffs, or operationally relevant details that are not evident from the diff.
- Omit a body when it would only restate the subject or diff.
- Prefer branch-wide issue references in the pull request description. Do not repeat the same issue footer across every commit in a branch. Add a lowercase commit footer only when standalone traceability matters, such as for a direct fix, backport, or independently cherry-picked change.
- Architectural decisions live in `.agents/decisions/`. Add an ADR only for durable, cross-cutting choices; preserve accepted ADRs and supersede them with a new ADR when a decision changes.
- Consider whether a backend feature or change would be significantly simpler with coordinating frontend changes in `openskope/skopeui`.
