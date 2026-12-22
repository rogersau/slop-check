# Bundled examples

These files are purpose-made synthetic PNG fixtures copied byte-for-byte from
the local test fixtures. They contain no user content or real photographs.

| File                     | Source fixture                                      | What the local checks can show                                                                                                                                                                                                 |
| ------------------------ | --------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `signed-credentials.png` | `tests/fixtures/images/capture-claim-test-root.png` | A real ES256-signed C2PA Content Credentials record with valid signature & asset binding, signed by a public test root outside the production trust policy. Demonstrates the verification checklist and recorded history view. |
| `metadata-clue.png`      | `tests/fixtures/images/metadata-ai-tool.png`        | An unsigned `Software` field names an AI image tool. This is an editable clue, not verified authorship.                                                                                                                        |
| `no-provenance.png`      | `tests/fixtures/images/no-manifest.png`             | No embedded Content Credentials or supported AI metadata. Missing signals cannot prove human authorship.                                                                                                                       |

The examples are demonstration inputs only. They do not establish who made an
image, whether an image is real, or whether any depicted event happened.
