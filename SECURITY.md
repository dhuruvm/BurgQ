# Security Policy

## Supported Versions

| Version | Status | Security Support |
| --- | --- | --- |
| `3.1.x` (LTS) | **Active LTS** | Full security & bug-fix patches through **2029-01-02** (see [LTS Support Policy](docs/LTS_SUPPORT_POLICY.md)) |
| `3.0.x` | Maintenance | Security fixes via upgrade to `3.1.x` LTS |
| `2.0.x` | End of Life | Upgrade to `3.1.x` LTS |

## Cloud Quantum Credentials

- **Never** commit, log, or paste `IBM_QUANTUM_TOKEN`, `QISKIT_IBM_TOKEN`, `AZURE_QUANTUM_RESOURCE_ID`, or any service-account keys into source files, issues, or pull requests.
- Credentials are read strictly from environment variables or the user's official SDK keychain (`QiskitRuntimeService.save_account(...)` / `DefaultAzureCredential`).
- `.gitignore` excludes `.env` and `.env.*` files by default.

## Checkpoint Integrity (`BQCKPT03` / `BQCKPT02`)

- BURG Q binary checkpoints use zero-pickle **`BQCKPT03`** envelopes with authenticated prefix headers (`FLAG_PREFIX_AUTH`), full-payload **SHA-256** verification in Rust (`burgq-serialization`), and optional **Ed25519** detached/embedded signatures verified before deserializing any tensor payload.
- Legacy `BQCKPT01` checkpoints are rejected by default (`allow_unsafe_pickle=False`) and are strictly forbidden whenever `expected_pubkey_hex` is specified.
- Always treat checkpoints downloaded from untrusted third parties with caution and run `burgq inspect-checkpoint <path> [--pubkey-hex <hex>]` before loading.

## Runtime & Agent Hardening (`v3.1.0 LTS`)

- `MathVerifier` uses a bounded AST + LaTeX arithmetic evaluator (no `sympy.sympify` / `eval`).
- `SandboxedPythonVerifier` enforces a temporary working directory, `sys.meta_path` import blocklist, OS process-spawn blocklist, output size cap, process-tree termination on timeout, and POSIX resource limits.
- `ObscuraBrowserEnv` validates `http`/`https` schemes, blocks loopback/private/link-local SSRF targets, and rejects leading-`-` CLI flag injection.
- `burgq.serve` enforces socket timeouts (`408`), bounded concurrency (`503`), LRU rate limiting before authentication (`429`), Bearer authentication on both `/v1/*` and `/metrics` (`401`), and sanitized `500` error responses.

## Reporting a Vulnerability

Please report suspected security vulnerabilities responsibly via GitHub's private Security Advisory feature on [github.com/Obscuro-Studio/BurgQ/security](https://github.com/Obscuro-Studio/BurgQ/security). Do not open public issues for active security vulnerabilities.
