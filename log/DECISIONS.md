# Decisions

Scientific and methodological decisions, numbered, newest at the bottom.

## D001 (2026-12-20): Project setup and conventions
Last Light Out searches the Gaia DR4 epoch data for rare or unexplained variable-star behaviour. It adopts the conventions of an earlier project: a ledger of every test tried (`log/LEDGER.md`), pre-registration of tests before the data that test them are looked at (`prereg/`), a hold-out locked in the data loader by code, manifests (url, bytes, Last-Modified, sha256) for every download, and adversarial review of every pre-registration and every code path near the hold-out.
Method rules carried over from that search: every applicable class is reported for a case (no first-match rule order); thresholds are set per group and tested for robustness against single outlier groups; noise scales are estimated without injected signals present; sensitivity (recovery of injections and known objects) is measured before any search; novelty is claimed only after reading the full texts of prior work.
