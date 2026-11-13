# Security policy

## Supported versions

Only the latest release of Visual Language Toolkit receives security fixes. While the project
is in pre-release (versions before 1.0.0), that means the most recent `1.0.0` beta or release
candidate.

## Reporting a vulnerability

Please do not open a public issue for security problems.

Report privately using the **Security** tab of this repository ("Report a vulnerability"). Include
what you found, the affected version, and steps to reproduce it. If you cannot use that form, send
a direct message to a moderator on our [Discord server](https://discord.gg/naTCFCaf8V) asking for a
private channel, and do not post details in public channels.

We aim to acknowledge reports within a week and to tell you what we plan to do about them. This is
a small research project, so response times may vary.

## What counts

The toolkit reads and writes video, HDF5 and ELAN files, downloads model weights, and runs model
code. Reports about unsafe file parsing, unsafe deserialization of model or data files, path
traversal in downloads or archives, and leaked credentials are especially welcome.

Model weights and datasets you download come from third parties and have their own terms; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
