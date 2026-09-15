# Test fixtures

All images here are **purpose-made synthetic fixtures**, not user photos. Each is a
64×64 generated PNG with no personal or identifying content.

| File                                       | Origin                                                                                                                           | Expected local outcome                                                       |
| ------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------- |
| `images/no-manifest.png`                   | Generated PNG, no C2PA data                                                                                                      | No manifest; `not_present`                                                   |
| `images/ai-claim-test-root.png`            | Signed with c2patool using its public test-only certificate; `digitalSourceType` = `trainedAlgorithmicMedia`                     | Valid AI generation claim; `Trusted` only when the test roots are configured |
| `images/capture-claim-test-root.png`       | Signed with c2patool using its public test-only certificate; `digitalSourceType` = `digitalCapture`                              | Valid capture claim; `Trusted` only with the test roots                      |
| `images/corrupted-asset.png`               | `ai-claim-test-root.png` with one byte flipped in the PNG `IDAT` data after signing                                              | Signature intact but asset binding fails; `Invalid`                          |
| `images/contradictory-claim-test-root.png` | Signed with c2patool; one trusted claim records both `digitalCapture` and `trainedAlgorithmicMedia`                              | Two trusted but conflicting findings; `Findings need review`                 |
| `images/remote-manifest.png`               | Signed with c2patool `-s -r https://example.invalid/remote.c2pa`; the manifest was removed and only the remote reference remains | Manifest data is not embedded; `incomplete`, never a negative                |
| `images/metadata-ai-tool.png`              | Generated PNG with a `tEXt` `Software` field naming a common generator                                                           | Unsigned AI-related metadata finding; no credential                          |
| `images/metadata-edit-tool.png`            | Generated PNG with a `tEXt` `Software` field naming an editing tool                                                              | Edit hint only; never an AI finding                                          |
| `images/metadata-params.png`               | Generated PNG with a `tEXt` `parameters` field containing a hostile string                                                       | Field presence recorded; value redacted from findings and the report         |
| `images/metadata-workflow.png`             | Generated PNG with a `tEXt` `workflow` field                                                                                     | AI workflow hint; value redacted                                             |
| `images/metadata-unsigned-software.png`    | Generated PNG with a hostile string in a `tEXt` `Software` field                                                                 | Unknown software hint; rendered as escaped text, never executed              |
| `images/large-dimensions.png`              | Generated PNG header claiming 6000×3000 (18 MP)                                                                                  | Preview skipped; byte-level checks still run                                 |

`manifest.json` records the SHA-256 hash, byte size, synthetic flag and expected
outcome for each fixture. Regeneration changes hashes (manifest instance IDs and
timestamps differ), so commit `manifest.json` together with the images.

## Regenerating

Fixtures are generated with a local c2patool 0.9.12 distribution. The test keys
and test root are **not** committed: they stay in the c2patool release under
`sample/`.

```bash
C2PATOOL_DIR=/path/to/extracted/c2patool-v0.9.12-x86_64-unknown-linux-gnu \
  node scripts/generate-test-fixtures.mjs
```

The script copies the public test roots to `trust/test-roots.pem`, which tests
inject as _user_ anchors. Test roots are never part of the production trust
snapshot in `src/analysis/trust/`.

Licence: c2patool is MIT/Apache-2.0; the generated images are synthetic output
of the script above.
