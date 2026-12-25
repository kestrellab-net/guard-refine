# Security Policy

## Reporting a Vulnerability

If you discover a soundness bug (such as a false `proved` verdict, incorrect `#SAT` cardinality, or unconfirmed witness), a panic/DoS on untrusted `.wasm` input, or a CLI path-handling defect in `guard-refine`, please report it privately to:

- **Email:** `security@kestrellab.net`
- **OpenPGP Fingerprint:** `D55E B86E 6B62 FF84 E148 A2DA 9388 B561 B23F 7B7E`
- **Public Key:** `https://kestrellab.net/pgp-key.asc`

Please include a minimal `.wasm` reproducer (or WAT source), the exact `guard-refine` command line, and expected vs. observed output. We acknowledge reports within one business day.
