# Security and credential hygiene

This public repository must never contain passwords, API keys, access tokens, refresh tokens, OAuth client secrets, private keys, service-account credentials, rclone configuration files, or other authentication material.

Authentication used by development scripts is expected to come from interactive login, environment variables, or notebook secret stores. Secret values must never be hard-coded, printed, committed, embedded in notebooks, or included in model/research archives.

The repository `.gitignore` blocks common credential file names and private-key formats, but ignore rules are not a substitute for secret scanning before publication.

If a credential is ever committed, treat it as compromised even if the commit is later deleted: revoke/rotate it immediately and remove it from repository history where appropriate.

## Reporting

If you discover an exposed credential or other sensitive information in this project, do not open a public issue containing the secret. Revoke/rotate the credential first and contact the repository owner privately.
