# Security Policy

## Supported Versions

| Version | Supported |
| --- | --- |
| `3.0.x` | Yes |
| `2.0.x` | Security fixes via upgrade to `3.0.x` |

## Cloud Quantum Credentials

- **Never** commit, log, or paste `IBM_QUANTUM_TOKEN`, `QISKIT_IBM_TOKEN`, `AZURE_QUANTUM_RESOURCE_ID`, or any service-account keys into source files, issues, or pull requests.
- Credentials are read strictly from environment variables or the user's official SDK keychain (`QiskitRuntimeService.save_account(...)` / `DefaultAzureCredential`).
- `.gitignore` excludes `.env` and `.env.*` files by default.

## Checkpoint Integrity (`BQCKPT01`)

- BURG Q binary checkpoints use the `BQCKPT01` envelope with a **SHA-256** digest verified in Rust (`burgq-serialization`) before deserializing tensor payloads.
- Always treat checkpoints downloaded from untrusted third parties with caution and run `burgq inspect-checkpoint <path>` before loading.

## Reporting a Vulnerability

Please report suspected security vulnerabilities responsibly via GitHub's private Security Advisory feature on [github.com/Obscuro-Studio/BurgQ/security](https://github.com/Obscuro-Studio/BurgQ/security). Do not open public issues for active security vulnerabilities.
